"""FastAPI application entry point."""

import os
import sqlite3
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response, Header
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from app.ast_analysis import AstSummary, analyze_python_file
from app.chunking import (
    MODEL_INPUT_LIMIT,
    ChunkBudgetError,
    ChunkResult,
    TokenizerUnavailable,
    chunk_source,
)
from app.cst_analysis import CstResult, analyze_python_cst
from app.embeddings import (
    EmbeddingBatch,
    EmbeddingUnavailable,
    EmbeddingVector,
    InvalidEmbeddingInput,
    get_embedding_pipeline,
)
from app.indexing import IndexSnapshot, RefreshResult, get_index, refresh_index
from app.hybrid import Candidate, HybridIndex, HybridResult, concurrent_search
from app.reranking import RerankedResult, rerank
from app.llm import ChatProvider, GenerationSettings
from app.rag import ContextSettings, HistoryTurn, RAGResult, answer_question
from app.repositories import CloneResult, clone_repository
from app.qdrant_store import get_qdrant, synchronize
from app.retrieval import IncompatibleIndex, InvalidVectors, Metric, SearchResult, search_repository
from app.source import SourceFile, parse_extensions, read_source_file
from app.traversal import FileList, list_repository_files, repository_root
from app.vector_store import SQLiteVectorStore, VectorRefreshResult, refresh_vectors


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Codebase Assistant", version="0.1.0")


class CloneRequest(BaseModel):
    github_url: str


class EmbeddingQuery(BaseModel):
    query: str


class SearchRequest(EmbeddingQuery):
    k: int = Field(default=5, ge=1, le=100)
    metric: Metric | None = None
    threshold: FiniteFloat | None = None


class QdrantSearchRequest(EmbeddingQuery):
    k: int = Field(default=5, ge=1, le=100)
    threshold: FiniteFloat | None = None
    hnsw_ef: int | None = Field(default=None, ge=1, le=100000)
    exact: bool = False
    file_path: str | None = None
    language: str | None = None
    qualified_name: str | None = None


class HybridRequest(EmbeddingQuery):
    k: int = Field(default=5, ge=1, le=100)
    rrf_constant: int = Field(default=60, ge=1)
    dense_limit: int = Field(default=30, ge=1, le=1000)
    bm25_limit: int = Field(default=30, ge=1, le=1000)
    symbol_limit: int = Field(default=30, ge=1, le=1000)
    dense_timeout: float = Field(default=30, gt=0, le=120)
    bm25_timeout: float = Field(default=5, gt=0, le=120)
    symbol_timeout: float = Field(default=5, gt=0, le=120)
    file_path: str | None = None
    language: str | None = None
    parent_scope: str | None = None
    qualified_name: str | None = None


class RerankRequest(HybridRequest):
    candidate_limit: int = Field(default=10, ge=1, le=100)
    rerank_timeout: float = Field(default=15, gt=0, le=180)


class RAGRequest(RerankRequest):
    query: str = Field(min_length=1, max_length=20000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=20)


@app.post("/repositories/{repository_id}/rag", response_model=RAGResult)
async def rag_answer(repository_id: str, request: RAGRequest, authorization: str | None = Header(default=None)):
    configured_token = os.getenv("RAG_API_TOKEN", "")
    if not configured_token:
        raise HTTPException(status_code=503, detail="Configure RAG_API_TOKEN to enable generation.")
    supplied = authorization.removeprefix("Bearer ") if authorization else ""
    if not secrets.compare_digest(supplied.encode(), configured_token.encode()):
        raise HTTPException(status_code=401, detail="RAG authorization failed.")
    allowed = {value.strip() for value in os.getenv("RAG_ALLOWED_REPOSITORIES", "").split(",") if value.strip()}
    if repository_id not in allowed:
        raise HTTPException(status_code=403, detail="Repository is not enabled for generation.")
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must contain text.")
    if any(turn.repository_id != repository_id for turn in request.history):
        raise HTTPException(status_code=422, detail="History must belong to the requested repository.")
    try:
        provider = ChatProvider(GenerationSettings.environment())
        context = ContextSettings(
            int(os.getenv("RAG_EXPANSION_SEARCHES", "2")), int(os.getenv("RAG_EXPANSION_CHUNKS", "3")),
            int(os.getenv("RAG_EXPANSION_TOKENS", "512")),
        )
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=503, detail="Generation model or tokenizer is not configured correctly.") from error
    snapshot = qdrant_snapshot(repository_id)
    retrieval_request = RerankRequest(**request.model_dump(exclude={"history"}))
    try:
        retrieved = await reranked_search(repository_id, retrieval_request)
    except Exception:
        return RAGResult(retrieval_status="failed", generation_status="not_started",
                         failures={"retrieval": "Source retrieval failed."})

    def expand():
        from app.reranking import explicit_symbols
        index = HybridIndex(index_storage_root())
        candidates = []
        for name in sorted(explicit_symbols(request.query))[:context.expansion_searches]:
            candidates.extend(index.retrieve(snapshot, name, "symbol", context.expansion_chunks,
                **{key: getattr(request, key) for key in ("file_path", "language", "parent_scope", "qualified_name")}))
        return candidates

    return await answer_question(repository_id, request.query, request.history, retrieved, snapshot,
        provider, expansion=expand, context_settings=context,
        secrets=(provider.settings.api_key, configured_token, os.getenv("QDRANT_API_KEY", "local-development-key")))


@app.post("/repositories/{repository_id}/rerank/search", response_model=RerankedResult)
async def reranked_search(repository_id: str, request: RerankRequest):
    candidates = await hybrid_search(repository_id, HybridRequest(
        **{**request.model_dump(exclude={"candidate_limit", "rerank_timeout"}), "k": request.candidate_limit}
    ))
    return await rerank(repository_id, request.query, candidates, request.candidate_limit,
                        request.k, request.rerank_timeout)


@app.post("/repositories/{repository_id}/hybrid/refresh")
def refresh_hybrid(repository_id: str):
    snapshot = qdrant_snapshot(repository_id)
    try:
        symbols = get_index(repository_storage_root(), index_storage_root(), repository_id, 10000, 0)
        if symbols.total > 10000:
            raise ValueError("Symbol index exceeds the supported refresh limit.")
        python_paths = {chunk.file_path for chunk in snapshot.chunks if chunk.language == "python"}
        if python_paths - {file.path for file in symbols.files}:
            raise ValueError("Refresh the symbol table before building the hybrid index.")
        return HybridIndex(index_storage_root()).refresh(snapshot, symbols.files)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from None


@app.post("/repositories/{repository_id}/hybrid/search", response_model=HybridResult)
async def hybrid_search(repository_id: str, request: HybridRequest):
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must contain text.")
    snapshot = qdrant_snapshot(repository_id)
    index = HybridIndex(index_storage_root())
    filters = {key: getattr(request, key) for key in
               ("file_path", "language", "parent_scope", "qualified_name")}

    def dense():
        pipeline = get_embedding_pipeline()
        result = get_qdrant().search(
            snapshot, pipeline.embed_query(request.query), k=request.dense_limit, **filters
        )
        if result["stale_point_ids"]:
            raise ValueError("Dense index contains stale points. Reconcile Qdrant.")
        return [Candidate(chunk=hit.chunk, score=hit.score) for hit in result["result"].hits]

    return await concurrent_search(
        snapshot, request.query,
        {"dense": dense,
         "bm25": lambda: index.retrieve(snapshot, request.query, "bm25", request.bm25_limit, **filters),
         "symbol": lambda: index.retrieve(snapshot, request.query, "symbol", request.symbol_limit, **filters)},
        {"dense": request.dense_limit, "bm25": request.bm25_limit, "symbol": request.symbol_limit},
        {"dense": request.dense_timeout, "bm25": request.bm25_timeout, "symbol": request.symbol_timeout},
        request.k, request.rrf_constant,
    )


@app.get("/health/qdrant")
def qdrant_health():
    try:
        info = get_qdrant().health()
        return {"status": "ok", "version": info.version}
    except Exception as error:
        raise HTTPException(status_code=503, detail="Qdrant is unavailable.") from error


def qdrant_snapshot(repository_id):
    repository_root(repository_storage_root(), repository_id)
    snapshot = SQLiteVectorStore(index_storage_root()).load(repository_id)
    if snapshot is None:
        raise HTTPException(status_code=409, detail="Build the SQLite embedding snapshot first.")
    return snapshot


@app.post("/repositories/{repository_id}/qdrant/reconcile")
def reconcile_qdrant(repository_id: str):
    try:
        return synchronize(get_qdrant(), qdrant_snapshot(repository_id), index_storage_root())
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=503, detail="Qdrant update failed. Retry reconciliation.") from error


@app.get("/repositories/{repository_id}/qdrant/status")
def qdrant_status(repository_id: str):
    try:
        return get_qdrant().audit(qdrant_snapshot(repository_id))
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=503, detail="Qdrant audit failed.") from error


@app.post("/repositories/{repository_id}/qdrant/search")
def qdrant_search(repository_id: str, request: QdrantSearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must contain text.")
    try:
        snapshot = qdrant_snapshot(repository_id)
        pipeline = get_embedding_pipeline()
        if pipeline.info != snapshot.model:
            raise IncompatibleIndex("Refresh embeddings for the configured model.")
        return get_qdrant().search(
            snapshot, pipeline.embed_query(request.query), request.k, request.threshold,
            request.exact, request.hnsw_ef, file_path=request.file_path,
            language=request.language, qualified_name=request.qualified_name,
        )
    except HTTPException:
        raise
    except InvalidEmbeddingInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except IncompatibleIndex as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except Exception as error:
        raise HTTPException(status_code=503, detail="Qdrant search failed.") from error


def repository_storage_root() -> Path:
    configured = Path(os.environ.get("REPOSITORIES_DIR", "repositories")).expanduser()
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


def index_storage_root() -> Path:
    configured = Path(os.environ.get("INDEXES_DIR", "indexes")).expanduser()
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


@app.get("/health")
def health() -> dict[str, str]:
    """Confirm that the API is running."""
    return {"status": "ok"}


@app.post("/repositories/clone", response_model=CloneResult)
def clone(request: CloneRequest, response: Response) -> CloneResult:
    """Clone a public GitHub repository or reuse a completed clone."""
    try:
        result = clone_repository(request.github_url, repository_storage_root())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    response.status_code = 201 if result.status == "cloned" else 200
    return result


@app.get("/repositories/{repository_id}/files", response_model=FileList)
def list_files(
    repository_id: str,
    limit: int = Query(default=1000, ge=1, le=10000),
) -> FileList:
    """List files in a completed clone using repository-relative paths."""
    return list_repository_files(repository_storage_root(), repository_id, limit)


@app.get("/repositories/{repository_id}/source-files", response_model=FileList)
def list_source_files(
    repository_id: str,
    limit: int = Query(default=1000, ge=1, le=10000),
    extensions: str | None = Query(default=None, description="Comma-separated extensions, e.g. py,ts"),
) -> FileList:
    """List likely source files, optionally filtering by extension."""
    return list_repository_files(
        repository_storage_root(), repository_id, limit, parse_extensions(extensions)
    )


@app.get("/repositories/{repository_id}/source", response_model=SourceFile)
def get_source(repository_id: str, path: str = Query(min_length=1)) -> SourceFile:
    """Read one UTF-8 text file from a cloned repository."""
    return read_source_file(repository_storage_root(), repository_id, path)


@app.get("/repositories/{repository_id}/chunks", response_model=ChunkResult)
def get_chunks(
    repository_id: str,
    path: str = Query(min_length=1),
    max_tokens: int = Query(default=512, ge=1, le=MODEL_INPUT_LIMIT),
    overlap_tokens: int = Query(default=0, ge=0, lt=MODEL_INPUT_LIMIT),
) -> ChunkResult:
    """Build syntax-aware chunks for one stored source file."""
    source = read_source_file(repository_storage_root(), repository_id, path)
    try:
        return chunk_source(source, max_tokens, overlap_tokens)
    except ChunkBudgetError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except TokenizerUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/repositories/{repository_id}/embeddings", response_model=EmbeddingBatch)
def embed_repository_file(
    repository_id: str,
    path: str = Query(min_length=1),
    max_tokens: int = Query(default=512, ge=1, le=MODEL_INPUT_LIMIT),
    overlap_tokens: int = Query(default=0, ge=0, lt=MODEL_INPUT_LIMIT),
) -> EmbeddingBatch:
    """Chunk one stored file and embed its chunks in batches."""
    chunks = get_chunks(repository_id, path, max_tokens, overlap_tokens)
    try:
        return get_embedding_pipeline().embed_chunks(chunks.chunks)
    except EmbeddingUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/embeddings/query", response_model=EmbeddingVector)
def embed_query(request: EmbeddingQuery) -> EmbeddingVector:
    """Encode natural language in the same space as the repository chunks."""
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must contain text.")
    try:
        return get_embedding_pipeline().embed_query(request.query)
    except InvalidEmbeddingInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except EmbeddingUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/repositories/{repository_id}/embeddings/refresh", response_model=VectorRefreshResult)
def refresh_repository_embeddings(
    repository_id: str,
    max_tokens: int = Query(default=512, ge=1, le=MODEL_INPUT_LIMIT),
    overlap_tokens: int = Query(default=0, ge=0, lt=MODEL_INPUT_LIMIT),
) -> VectorRefreshResult:
    storage = repository_storage_root()
    repository_root(storage, repository_id)
    if overlap_tokens >= max_tokens:
        raise HTTPException(status_code=422, detail="Overlap must be smaller than the chunk token budget.")
    try:
        return refresh_vectors(
            storage, SQLiteVectorStore(index_storage_root()), repository_id,
            get_embedding_pipeline(), max_tokens, overlap_tokens,
        )
    except (EmbeddingUnavailable, TokenizerUnavailable) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (OSError, sqlite3.Error, InvalidVectors) as error:
        raise HTTPException(status_code=503, detail="Could not write the embedding snapshot.") from error


@app.post("/repositories/{repository_id}/search", response_model=SearchResult)
def search_repository_code(repository_id: str, request: SearchRequest) -> SearchResult:
    repository_root(repository_storage_root(), repository_id)
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query must contain text.")
    try:
        return search_repository(
            repository_id, request.query, SQLiteVectorStore(index_storage_root()),
            get_embedding_pipeline(), request.k, request.metric, request.threshold,
        )
    except InvalidEmbeddingInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except IncompatibleIndex as error:
        raise HTTPException(status_code=409, detail=str(error)) from None
    except EmbeddingUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (OSError, sqlite3.Error, InvalidVectors, ValidationError) as error:
        raise HTTPException(status_code=503, detail="Could not read or score the embedding snapshot.") from error


@app.get("/repositories/{repository_id}/ast", response_model=AstSummary)
def get_ast(repository_id: str, path: str = Query(min_length=1)) -> AstSummary:
    """Summarize functions, classes, and imports in one Python file."""
    return analyze_python_file(repository_storage_root(), repository_id, path)


@app.get("/repositories/{repository_id}/cst", response_model=CstResult)
def get_cst(
    repository_id: str,
    path: str = Query(min_length=1),
    limit: int = Query(default=500, ge=1, le=2000),
) -> CstResult:
    """Return a bounded Tree-sitter CST for one Python file."""
    return analyze_python_cst(repository_storage_root(), repository_id, path, limit)


@app.post("/repositories/{repository_id}/index/refresh", response_model=RefreshResult)
def refresh_repository_index(
    repository_id: str, force: bool = Query(default=False)
) -> RefreshResult:
    """Build or update a persistent source index for one repository."""
    return refresh_index(repository_storage_root(), index_storage_root(), repository_id, force)


@app.get("/repositories/{repository_id}/index", response_model=IndexSnapshot)
def read_repository_index(
    repository_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> IndexSnapshot:
    """Inspect indexed files, symbols, imports, and parse status."""
    return get_index(repository_storage_root(), index_storage_root(), repository_id, limit, offset)
