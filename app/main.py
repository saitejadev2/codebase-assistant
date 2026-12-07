"""FastAPI application entry point."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel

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
from app.repositories import CloneResult, clone_repository
from app.source import SourceFile, parse_extensions, read_source_file
from app.traversal import FileList, list_repository_files


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Codebase Assistant", version="0.1.0")


class CloneRequest(BaseModel):
    github_url: str


class EmbeddingQuery(BaseModel):
    query: str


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
