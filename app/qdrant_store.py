"""Qdrant vectors backed by authoritative SQLite source snapshots."""

import hashlib
import os
import time
import uuid
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.retrieval import IncompatibleIndex, InvalidVectors, SearchHit, SearchResult


class QdrantUnavailable(RuntimeError):
    pass


def synchronize(store, snapshot, directory):
    """Durable status journal permits retry after a failed cross-database update."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / "qdrant-sync.sqlite3", timeout=120)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS sync (repository TEXT, collection TEXT, status TEXT, "
                   "PRIMARY KEY(repository, collection))")
        collection = store.collection(snapshot.model)
        db.execute("INSERT OR REPLACE INTO sync VALUES (?, ?, 'pending')",
                   (snapshot.repository_id, collection))
        db.commit()
        try:
            result = store.reconcile(snapshot)
        except Exception:
            db.execute("UPDATE sync SET status='failed' WHERE repository=? AND collection=?",
                       (snapshot.repository_id, collection))
            db.commit()
            raise
        db.execute("UPDATE sync SET status='ready' WHERE repository=? AND collection=?",
                   (snapshot.repository_id, collection))
        return result


@dataclass(frozen=True)
class QdrantSettings:
    url: str = "http://127.0.0.1:6333"
    api_key: str | None = "local-development-key"
    collection_prefix: str = "codebase"
    timeout: float = 10
    retries: int = 3
    m: int = 16
    ef_construct: int = 100
    hnsw_ef: int = 128
    full_scan_threshold: int = 10000
    indexing_threshold: int = 10000
    batch_size: int = 128

    def __post_init__(self):
        if min(self.timeout, self.m, self.ef_construct, self.hnsw_ef, self.batch_size) <= 0:
            raise ValueError("Qdrant limits must be positive.")
        if not 0 <= self.retries <= 5 or min(self.full_scan_threshold, self.indexing_threshold) < 0:
            raise ValueError("Invalid retry or indexing settings.")

    @classmethod
    def from_environment(cls):
        return cls(**{
            field: cast(os.getenv("QDRANT_" + field.upper(), default))
            for field, cast, default in (
                ("url", str, "http://127.0.0.1:6333"),
                ("api_key", str, "local-development-key"),
                ("collection_prefix", str, "codebase"), ("timeout", float, 10),
                ("retries", int, 3), ("m", int, 16), ("ef_construct", int, 100),
                ("hnsw_ef", int, 128), ("full_scan_threshold", int, 10000),
                ("indexing_threshold", int, 10000), ("batch_size", int, 128),
            )
        })


def point_id(repository_id, chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"codebase/{repository_id}/{chunk_id}"))


def chunk_version(chunk):
    return hashlib.sha256(chunk.model_dump_json().encode()).hexdigest()


class QdrantStore:
    def __init__(self, settings=None, client=None):
        self.settings = settings or QdrantSettings.from_environment()
        self.client = client or QdrantClient(
            url=self.settings.url, api_key=self.settings.api_key or None, timeout=self.settings.timeout,
        )

    def call(self, method, **kwargs):
        for attempt in range(self.settings.retries + 1):
            try:
                return getattr(self.client, method)(**kwargs)
            except UnexpectedResponse as error:
                if error.status_code not in {408, 429, 500, 502, 503, 504}:
                    raise
            except (ResponseHandlingException, ConnectionError, TimeoutError):
                pass
            if attempt < self.settings.retries:
                time.sleep(0.2 * 2**attempt)
        raise QdrantUnavailable(f"Qdrant {method} failed after bounded retries.")

    def health(self):
        return self.call("info")

    def collection(self, model, metric=None):
        metric = metric or model.similarity_metric
        digest = hashlib.sha256(f"{model.model_dump_json()}:{metric}".encode()).hexdigest()
        return f"{self.settings.collection_prefix}_{digest[:24]}"

    def ensure_collection(self, model, metric=None):
        metric = metric or model.similarity_metric
        name = self.collection(model, metric)
        distance = {"cosine": models.Distance.COSINE, "dot": models.Distance.DOT,
                    "euclidean": models.Distance.EUCLID}[metric]
        if not self.call("collection_exists", collection_name=name):
            self.call(
                "create_collection", collection_name=name,
                vectors_config=models.VectorParams(size=model.dimensions, distance=distance),
                hnsw_config=models.HnswConfigDiff(
                    m=self.settings.m, ef_construct=self.settings.ef_construct,
                    full_scan_threshold=self.settings.full_scan_threshold,
                ),
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=self.settings.indexing_threshold),
            )
        info = self.call("get_collection", collection_name=name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, models.VectorParams) or vectors.size != model.dimensions or vectors.distance != distance:
            raise IncompatibleIndex("Qdrant collection vector configuration is incompatible.")
        for field in ("repository_id", "file_path", "language", "qualified_name", "parent_scope", "chunk_version"):
            if field not in info.payload_schema:
                self.call("create_payload_index", collection_name=name, field_name=field,
                          field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
        return name

    def filter(self, repository_id, **filters):
        return models.Filter(must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in {"repository_id": repository_id, **filters}.items() if value is not None
        ])

    def upsert(self, snapshot):
        name = self.ensure_collection(snapshot.model)
        if snapshot.vectors.shape != (len(snapshot.chunks), snapshot.model.dimensions):
            raise InvalidVectors("Invalid snapshot dimensions.")
        if not np.isfinite(snapshot.vectors).all() or np.any(np.linalg.norm(snapshot.vectors, axis=1) == 0):
            raise InvalidVectors("Invalid snapshot vectors.")
        for start in range(0, len(snapshot.chunks), self.settings.batch_size):
            points = []
            for index in range(start, min(start + self.settings.batch_size, len(snapshot.chunks))):
                chunk = snapshot.chunks[index]
                if chunk.repository_id != snapshot.repository_id:
                    raise InvalidVectors("Repository mismatch.")
                points.append(models.PointStruct(
                    id=point_id(snapshot.repository_id, chunk.chunk_id),
                    vector=snapshot.vectors[index].tolist(),
                    payload={
                        "repository_id": snapshot.repository_id, "chunk_id": chunk.chunk_id,
                        "symbol_id": chunk.symbol_id, "file_path": chunk.file_path,
                        "language": chunk.language, "qualified_name": chunk.qualified_name,
                        "parent_scope": chunk.parent_scope,
                        "content_hash": chunk.content_hash, "chunk_version": chunk_version(chunk),
                        "embedding_model": snapshot.model.name, "model_revision": snapshot.model.revision,
                        "configuration_hash": snapshot.model.configuration_hash,
                        "embedding_input_hash": snapshot.input_hashes.get(chunk.chunk_id),
                    },
                ))
            self.call("upsert", collection_name=name, points=points, wait=True)

    def retrieve(self, model, repository_id, chunk_ids):
        return self.call("retrieve", collection_name=self.collection(model),
                         ids=[point_id(repository_id, key) for key in chunk_ids], with_payload=True)

    def audit(self, snapshot):
        missing, stale = [], []
        for start in range(0, len(snapshot.chunks), self.settings.batch_size):
            chunks = snapshot.chunks[start:start + self.settings.batch_size]
            found = {str(item.id): item for item in self.retrieve(
                snapshot.model, snapshot.repository_id, [chunk.chunk_id for chunk in chunks]
            )}
            for chunk in chunks:
                point = found.get(point_id(snapshot.repository_id, chunk.chunk_id))
                if point is None:
                    missing.append(chunk.chunk_id)
                elif (point.payload or {}).get("chunk_version") != chunk_version(chunk):
                    stale.append(chunk.chunk_id)
        return {"missing": missing, "stale": stale, "ready": not missing and not stale}

    def delete(self, model, repository_id, chunk_ids):
        return self.call("delete", collection_name=self.collection(model),
                         points_selector=models.PointIdsList(points=[point_id(repository_id, key) for key in chunk_ids]),
                         wait=True)

    def delete_repository(self, model, repository_id):
        return self.call("delete", collection_name=self.collection(model),
                         points_selector=models.FilterSelector(filter=self.filter(repository_id)), wait=True)

    def reconcile(self, snapshot):
        self.ensure_collection(snapshot.model)
        # Idempotent recovery uses the SQLite snapshot as the desired state.
        self.upsert(snapshot)
        expected = {point_id(snapshot.repository_id, chunk.chunk_id) for chunk in snapshot.chunks}
        offset = None
        obsolete = []
        while True:
            points, offset = self.call(
                "scroll", collection_name=self.collection(snapshot.model),
                scroll_filter=self.filter(snapshot.repository_id), limit=256, offset=offset,
                with_payload=False,
            )
            obsolete.extend(str(point.id) for point in points if str(point.id) not in expected)
            if offset is None:
                break
        for start in range(0, len(obsolete), self.settings.batch_size):
            self.call("delete", collection_name=self.collection(snapshot.model),
                      points_selector=models.PointIdsList(points=obsolete[start:start + self.settings.batch_size]), wait=True)
        return {"status": "ready", "upserted": len(expected), "deleted": len(obsolete)}

    def search(self, snapshot, query, k=5, threshold=None, exact=False, hnsw_ef=None, **filters):
        started = time.perf_counter()
        if k < 1 or (threshold is not None and not np.isfinite(threshold)):
            raise ValueError("K must be positive and threshold must be finite.")
        if hnsw_ef is not None and hnsw_ef < 1:
            raise ValueError("hnsw_ef must be positive.")
        if query.model != snapshot.model:
            raise IncompatibleIndex("Query model differs from stored embeddings.")
        vector = np.asarray(query.vector)
        if vector.shape != (snapshot.model.dimensions,) or not np.isfinite(vector).all() or not np.any(vector):
            raise InvalidVectors("Invalid query vector.")
        collection = self.ensure_collection(snapshot.model)
        points = self.call(
            "query_points", collection_name=collection, query=query.vector,
            query_filter=self.filter(snapshot.repository_id, **filters), limit=k, score_threshold=threshold,
            search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef or self.settings.hnsw_ef),
            with_payload=True,
        ).points
        authoritative = {chunk.chunk_id: chunk for chunk in snapshot.chunks}
        hits, stale = [], []
        for point in points:
            payload = point.payload or {}
            chunk = authoritative.get(payload.get("chunk_id"))
            if (
                chunk is None or payload.get("repository_id") != snapshot.repository_id
                or payload.get("chunk_version") != chunk_version(chunk)
                or payload.get("configuration_hash") != snapshot.model.configuration_hash
                or (chunk.chunk_id in snapshot.input_hashes
                    and payload.get("embedding_input_hash") != snapshot.input_hashes[chunk.chunk_id])
            ):
                stale.append(str(point.id))
                continue
            hits.append(SearchHit(score=point.score, chunk=chunk))
        return {
            "result": SearchResult(
                repository_id=snapshot.repository_id, metric=snapshot.model.similarity_metric,
                status="ok" if hits else "insufficient_retrieval_evidence",
                reason=None if hits else "below_threshold", hits=hits,
                index_incomplete=snapshot.incomplete or bool(stale),
                similarity_search_ms=(time.perf_counter() - started) * 1000,
            ),
            "stale_point_ids": stale,
        }


@lru_cache(maxsize=1)
def get_qdrant():
    return QdrantStore()

