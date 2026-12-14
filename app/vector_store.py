"""Persist each repository's completed embedding snapshot in SQLite."""

import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

from app.chunking import CodeChunk, chunk_source
from app.embeddings import EmbeddingModelInfo, EmbeddingPipeline, EmbeddingRecord
from app.retrieval import InvalidVectors, VectorSnapshot
from app.source import COMMON_SOURCE_EXTENSIONS, read_source_file
from app.traversal import list_repository_files


MAX_FILES = 10_000
VECTOR_DTYPE = np.dtype("<f4")


class VectorIndexIssue(BaseModel):
    path: str
    chunk_id: str | None = None
    reason: str


class VectorRefreshResult(BaseModel):
    repository_id: str
    model: EmbeddingModelInfo
    embedded_chunks: int
    scanned_files: int
    incomplete: bool
    issues: list[VectorIndexIssue]


class SQLiteVectorStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def _path(self, repository_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{16}", repository_id):
            raise ValueError("Invalid repository ID.")
        return self.directory / f"{repository_id}.vectors.sqlite3"

    @contextmanager
    def replace(self, repository_id: str, model: EmbeddingModelInfo):
        database = self._path(repository_id)
        database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database, timeout=120)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, model TEXT, incomplete INTEGER)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, metadata TEXT, vector BLOB, "
                "input_hash TEXT, cache_key TEXT, token_count INTEGER)"
            )
            connection.execute("DELETE FROM chunks")
            writer = SnapshotWriter(connection, repository_id, model)
            yield writer
            connection.execute(
                "INSERT OR REPLACE INTO manifest VALUES (1, ?, ?)",
                (model.model_dump_json(), writer.incomplete),
            )

    def load(self, repository_id: str) -> VectorSnapshot | None:
        database = self._path(repository_id)
        if not database.is_file():
            return None
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("BEGIN")
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name='manifest'").fetchone():
                return None
            manifest = connection.execute("SELECT model, incomplete FROM manifest WHERE id=1").fetchone()
            if manifest is None:
                return None
            model = EmbeddingModelInfo.model_validate_json(manifest[0])
            if model.dimensions < 1:
                raise InvalidVectors("Stored embedding dimension is invalid.")
            total = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            vectors = np.empty((total, model.dimensions), dtype=VECTOR_DTYPE)
            chunks = []
            input_hashes = {}
            for index, (metadata, blob, input_hash) in enumerate(
                connection.execute("SELECT metadata, vector, input_hash FROM chunks ORDER BY id")
            ):
                if not isinstance(blob, bytes) or len(blob) != model.dimensions * VECTOR_DTYPE.itemsize:
                    raise InvalidVectors("Stored embedding dimension is invalid.")
                chunk = CodeChunk.model_validate_json(metadata)
                if chunk.repository_id != repository_id:
                    raise InvalidVectors("The index contains chunks from another repository.")
                chunks.append(chunk)
                input_hashes[chunk.chunk_id] = input_hash
                vectors[index] = np.frombuffer(blob, dtype=VECTOR_DTYPE)
        return VectorSnapshot(repository_id, model, vectors, chunks, bool(manifest[1]), input_hashes)


class SnapshotWriter:
    def __init__(self, connection: sqlite3.Connection, repository_id: str, model: EmbeddingModelInfo):
        self.connection = connection
        self.repository_id = repository_id
        self.model = model
        self.incomplete = False

    def add(self, record: EmbeddingRecord) -> None:
        if record.repository_id != self.repository_id or record.chunk.repository_id != self.repository_id:
            raise InvalidVectors("Cannot write a chunk belonging to another repository.")
        if record.model != self.model:
            raise InvalidVectors("Cannot write a vector from another embedding configuration.")
        if record.chunk_id != record.chunk.chunk_id or record.source_content_hash != record.chunk.content_hash:
            raise InvalidVectors("Embedding identity does not match its chunk metadata.")
        vector = np.asarray(record.vector, dtype=VECTOR_DTYPE)
        if (
            vector.shape != (self.model.dimensions,) or not np.isfinite(vector).all()
            or not np.any(vector)
        ):
            raise InvalidVectors("Cannot write a zero, non-finite, or incorrectly sized embedding.")
        self.connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
            (record.chunk_id, record.chunk.model_dump_json(), vector.tobytes(),
             record.embedding_input_hash, record.cache_key, record.token_count),
        )


def refresh_vectors(
    repository_root: Path, store: SQLiteVectorStore, repository_id: str, pipeline: EmbeddingPipeline,
    max_tokens: int = 512, overlap_tokens: int = 0,
) -> VectorRefreshResult:
    # Serialize refreshes of the same repository and keep its previous snapshot
    # visible until the replacement commits.
    embedded = 0
    with store.replace(repository_id, pipeline.info) as writer:
        scan = list_repository_files(repository_root, repository_id, MAX_FILES, COMMON_SOURCE_EXTENSIONS)
        issues = [VectorIndexIssue(path=item.path, reason=item.reason) for item in scan.skipped]
        if scan.truncated:
            issues.append(VectorIndexIssue(path=".", reason=f"Scan exceeded the {MAX_FILES}-file limit."))
        for path in scan.files:
            try:
                source = read_source_file(repository_root, repository_id, path)
                chunks = chunk_source(source, max_tokens, overlap_tokens)
            except HTTPException as error:
                issues.append(VectorIndexIssue(path=path, reason=str(error.detail)))
                continue
            # A file's context can exceed the configured chunking budget.
            except ValueError as error:
                issues.append(VectorIndexIssue(path=path, reason=str(error)))
                continue
            batch = pipeline.embed_chunks(chunks.chunks)
            issues.extend(
                VectorIndexIssue(path=path, chunk_id=item.chunk_id, reason=item.error)
                for item in batch.failures
            )
            for record in batch.records:
                writer.add(record)
                embedded += 1
        writer.incomplete = scan.incomplete or bool(issues)
    return VectorRefreshResult(
        repository_id=repository_id, model=pipeline.info, embedded_chunks=embedded,
        scanned_files=len(scan.files), incomplete=writer.incomplete, issues=issues,
    )
