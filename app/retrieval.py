"""Exact scoring and repository retrieval over a replaceable vector store."""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel

from app.chunking import CodeChunk
from app.embeddings import EmbeddingModelInfo, EmbeddingPipeline


Metric = Literal["cosine", "dot", "euclidean"]


class InvalidVectors(ValueError):
    """The vectors cannot be scored together."""


class IncompatibleIndex(ValueError):
    """The stored vectors require a different model configuration."""


@dataclass(frozen=True)
class VectorSnapshot:
    repository_id: str
    model: EmbeddingModelInfo
    vectors: np.ndarray
    chunks: list[CodeChunk]
    incomplete: bool = False
    input_hashes: dict[str, str] = field(default_factory=dict)


class VectorStore(Protocol):
    def load(self, repository_id: str) -> VectorSnapshot | None: ...


class SearchHit(BaseModel):
    score: float
    chunk: CodeChunk


class SearchResult(BaseModel):
    repository_id: str
    status: Literal["ok", "insufficient_retrieval_evidence"]
    reason: Literal["index_not_built", "empty_index", "below_threshold"] | None = None
    metric: Metric
    hits: list[SearchHit]
    searched_chunks: int = 0
    index_incomplete: bool = False
    query_embedding_ms: float = 0
    index_load_ms: float = 0
    similarity_search_ms: float = 0
    total_ms: float = 0


def similarity_scores(vectors: np.ndarray, query: np.ndarray, metric: Metric) -> np.ndarray:
    try:
        matrix = np.asarray(vectors)
        vector = np.asarray(query)
        if matrix.dtype.kind not in "fiu" or vector.dtype.kind not in "fiu":
            raise TypeError("Expected real-valued vectors.")
        matrix = matrix.astype(np.float32, copy=False)
        vector = vector.astype(np.float32, copy=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise InvalidVectors("Vectors must be numeric.") from error
    if matrix.ndim != 2 or vector.ndim != 1 or not vector.size or matrix.shape[1] != vector.size:
        raise InvalidVectors("Query and index must have compatible embedding dimensions.")
    if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
        raise InvalidVectors("Embeddings must contain finite values.")
    if metric == "cosine":
        norm = np.sqrt(np.einsum("i,i->", vector, vector, dtype=np.float64))
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
        if norm == 0 or np.any(norms == 0):
            raise InvalidVectors("Cosine similarity requires nonzero vectors.")
        scores = np.clip(np.einsum("ij,j->i", matrix, vector, dtype=np.float64) / norms / norm, -1, 1)
    elif metric == "dot":
        scores = np.einsum("ij,j->i", matrix, vector, dtype=np.float64)
    elif metric == "euclidean":
        difference = np.subtract(matrix, vector, dtype=np.float64)
        scores = np.sqrt(np.einsum("ij,ij->i", difference, difference))
    else:
        raise ValueError(f"Unknown similarity metric: {metric}")
    if not np.isfinite(scores).all():
        raise InvalidVectors("Similarity produced non-finite values.")
    return scores


def top_k(scores: np.ndarray, metric: Metric, k: int, threshold: float | None = None) -> np.ndarray:
    if k < 1 or (threshold is not None and not np.isfinite(threshold)):
        raise ValueError("K must be positive and the threshold must be finite.")
    order_scores = scores if metric == "euclidean" else -scores
    limit = threshold if metric == "euclidean" or threshold is None else -threshold
    candidates = np.flatnonzero(order_scores <= limit) if limit is not None else np.arange(scores.size)
    if candidates.size > k:
        values = order_scores[candidates]
        cutoff = np.partition(values, k - 1)[k - 1]
        better = candidates[values < cutoff]
        ties = candidates[values == cutoff][:k - better.size]
        candidates = np.concatenate((better, ties))
    return candidates[np.lexsort((candidates, order_scores[candidates]))]


def search_repository(
    repository_id: str, query: str, store: VectorStore, pipeline: EmbeddingPipeline,
    k: int = 5, metric: Metric | None = None, threshold: float | None = None,
) -> SearchResult:
    if k < 1 or (threshold is not None and not np.isfinite(threshold)):
        raise ValueError("K must be positive and the threshold must be finite.")
    started = perf_counter()
    selected_metric = metric or pipeline.info.similarity_metric
    result = SearchResult(
        repository_id=repository_id, status="insufficient_retrieval_evidence",
        metric=selected_metric, hits=[],
    )
    snapshot = store.load(repository_id)
    result.index_load_ms = (perf_counter() - started) * 1000
    if snapshot is None:
        result.reason = "index_not_built"
    elif snapshot.repository_id != repository_id or any(
        chunk.repository_id != repository_id for chunk in snapshot.chunks
    ):
        raise InvalidVectors("The index contains chunks from another repository.")
    elif snapshot.model != pipeline.info:
        raise IncompatibleIndex("The stored vectors use a different embedding configuration. Refresh the index.")
    elif not snapshot.chunks:
        result.reason = "empty_index"
        result.index_incomplete = snapshot.incomplete
    else:
        if snapshot.vectors.shape != (len(snapshot.chunks), snapshot.model.dimensions):
            raise InvalidVectors("Stored vector dimensions or chunk count are invalid.")
        result.index_incomplete = snapshot.incomplete
        result.searched_chunks = len(snapshot.chunks)
        query_started = perf_counter()
        vector = pipeline.embed_query(query)
        result.query_embedding_ms = (perf_counter() - query_started) * 1000
        if vector.model != snapshot.model:
            raise IncompatibleIndex("The query and stored vectors use different embedding configurations.")
        ranking_started = perf_counter()
        scores = similarity_scores(snapshot.vectors, vector.vector, selected_metric)
        selected = top_k(scores, selected_metric, k, threshold)
        result.hits = [SearchHit(score=float(scores[i]), chunk=snapshot.chunks[i]) for i in selected]
        result.similarity_search_ms = (perf_counter() - ranking_started) * 1000
        if result.hits:
            result.status = "ok"
        else:
            result.reason = "below_threshold"
    result.total_ms = (perf_counter() - started) * 1000
    return result
