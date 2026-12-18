"""Persist lexical and symbol mappings and fuse concurrent retrieval rankings."""

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import bm25s
from pydantic import BaseModel, Field

from app.chunking import CodeChunk
from app.qdrant_store import chunk_version


@dataclass(frozen=True)
class LexicalSettings:
    k1: float = 1.5
    b: float = 0.75
    split_identifiers: bool = True
    lowercase_aliases: bool = True

    @classmethod
    def environment(cls):
        settings = cls(
            float(os.getenv("BM25_K1", "1.5")), float(os.getenv("BM25_B", "0.75")),
            os.getenv("BM25_SPLIT_IDENTIFIERS", "true").lower() == "true",
            os.getenv("BM25_LOWERCASE_ALIASES", "true").lower() == "true",
        )
        if not settings.k1 > 0 or not 0 <= settings.b <= 1:
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1.")
        return settings


def code_tokens(text, settings=LexicalSettings()):
    originals = re.findall(r"[\w]+(?:[./\\:-][\w]+)*|===|==|!=|<=|>=|->|=>|::|\+\+", text)
    result = []
    for original in originals:
        aliases = [original]
        if settings.lowercase_aliases:
            aliases.append(original.lower())
        if settings.split_identifiers:
            parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+", original)
            aliases.extend(parts)
            if settings.lowercase_aliases:
                aliases.extend(part.lower() for part in parts)
        result.extend(dict.fromkeys(aliases))
    return result


def snapshot_version(snapshot):
    return hashlib.sha256(json.dumps(
        sorted((chunk.chunk_id, chunk_version(chunk)) for chunk in snapshot.chunks)
    ).encode()).hexdigest()


class Candidate(BaseModel):
    chunk: CodeChunk
    score: float
    symbol_matches: list[str] = Field(default_factory=list)


class FusedHit(BaseModel):
    chunk: CodeChunk
    rrf_score: float
    ranks: dict[str, int]
    scores: dict[str, float]
    methods: list[str]
    symbol_matches: list[str]


def fuse(rankings, k=5, constant=60):
    if k < 1 or constant < 1:
        raise ValueError("K and RRF constant must be positive.")
    merged = {}
    for method in sorted(rankings):
        seen = set()
        rank = 0
        for candidate in rankings[method]:
            key = candidate.chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            if key not in merged:
                merged[key] = FusedHit(
                    chunk=candidate.chunk, rrf_score=0, ranks={}, scores={}, methods=[], symbol_matches=[],
                )
            hit = merged[key]
            hit.rrf_score += 1 / (constant + rank)
            hit.ranks[method] = rank
            hit.scores[method] = candidate.score
            hit.methods.append(method)
            hit.symbol_matches.extend(candidate.symbol_matches)
    return sorted(merged.values(), key=lambda hit: (-hit.rrf_score, hit.chunk.chunk_id))[:k]


@lru_cache(maxsize=8)
def _load_bm25(path):
    return bm25s.BM25.load(path, load_corpus=False, mmap=False)


class HybridIndex:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "hybrid.sqlite3"
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS indexes (repository TEXT PRIMARY KEY, version TEXT, "
                       "settings TEXT, path TEXT, chunks TEXT, symbols TEXT)")

    def refresh(self, snapshot, symbol_files, settings=None):
        settings = settings or LexicalSettings.environment()
        chunks = snapshot.chunks
        if any(chunk.repository_id != snapshot.repository_id for chunk in chunks):
            raise ValueError("Snapshot contains cross-repository chunks.")
        symbol_rows = []
        for file in symbol_files:
            for symbol in file.symbols:
                associated = [
                    chunk.chunk_id for chunk in chunks
                    if chunk.file_path == file.path
                    and chunk.qualified_name == symbol.qualified_name
                    and chunk.start_line <= symbol.line_end and chunk.end_line >= symbol.line_start
                ]
                # File hashes in the existing table are SHA256 of the entire UTF-8 file.
                # Overlapping chunks cannot reconstruct a file. Reconstruct byte ranges instead.
                ranges = sorted((chunk for chunk in chunks if chunk.file_path == file.path),
                                key=lambda chunk: chunk.start_byte)
                covered = bytearray()
                valid = True
                for chunk in ranges:
                    if chunk.start_byte > len(covered):
                        valid = False
                        break
                    covered.extend(chunk.source_code.encode()[max(0, len(covered) - chunk.start_byte):])
                if not valid or hashlib.sha256(covered).hexdigest() != file.content_hash:
                    raise ValueError(f"Symbol index is stale or source coverage is incomplete for {file.path}.")
                for key in associated:
                    symbol_rows.append({"id": key, "name": symbol.name, "qualified": symbol.qualified_name,
                                        "parent": symbol.qualified_name.rpartition(".")[0] or None,
                                        "path": file.path})
        path = self.directory / ("bm25_" + uuid.uuid4().hex)
        if chunks:
            index = bm25s.BM25(k1=settings.k1, b=settings.b, method="lucene")
            index.index([code_tokens(
                "\n".join(filter(None, [chunk.file_path, chunk.qualified_name, chunk.source_code])), settings
            ) for chunk in chunks], show_progress=False)
            index.save(str(path), corpus=None)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("INSERT OR REPLACE INTO indexes VALUES (?, ?, ?, ?, ?, ?)", (
                snapshot.repository_id, snapshot_version(snapshot), json.dumps(asdict(settings)), str(path),
                json.dumps([chunk.model_dump() for chunk in chunks]), json.dumps(symbol_rows),
            ))
        return {"status": "ready", "chunks": len(chunks), "symbol_chunk_mappings": len(symbol_rows)}

    def load(self, snapshot):
        with closing(sqlite3.connect(self.database, timeout=10)) as db:
            row = db.execute("SELECT version, settings, path, chunks, symbols FROM indexes WHERE repository=?",
                             (snapshot.repository_id,)).fetchone()
        if row is None:
            raise ValueError("Refresh the hybrid index first.")
        if row[0] != snapshot_version(snapshot):
            raise ValueError("Hybrid index is stale. Refresh it against the current chunks.")
        if json.loads(row[1]) != asdict(LexicalSettings.environment()):
            raise ValueError("BM25 configuration changed. Refresh the hybrid index.")
        return row

    def retrieve(self, snapshot, query, method, limit=30, **filters):
        row = self.load(snapshot)
        chunks = [CodeChunk.model_validate(item) for item in json.loads(row[3])]
        allowed = {
            chunk.chunk_id for chunk in chunks
            if chunk.repository_id == snapshot.repository_id
            and all(value is None or getattr(chunk, key) == value for key, value in filters.items())
        }
        if method == "bm25":
            if not chunks:
                return []
            index = _load_bm25(row[2])
            tokens = code_tokens(query, LexicalSettings(**json.loads(row[1])))
            ids = index.get_tokens_ids(tokens)
            if not ids:
                return []
            scores = index.get_scores_from_ids(ids)
            candidates = [
                Candidate(chunk=chunk, score=float(scores[i]))
                for i, chunk in enumerate(chunks) if chunk.chunk_id in allowed and scores[i] > 0
            ]
        else:
            tokens = set(code_tokens(query))
            matched = {}
            lookup = {chunk.chunk_id: chunk for chunk in chunks}
            for symbol in json.loads(row[4]):
                if symbol["id"] not in allowed:
                    continue
                if symbol["name"] in tokens or symbol["qualified"] in tokens:
                    candidate = matched.setdefault(
                        symbol["id"], Candidate(chunk=lookup[symbol["id"]], score=1)
                    )
                    candidate.symbol_matches.append(symbol["qualified"])
            candidates = list(matched.values())
        return sorted(candidates, key=lambda item: (-item.score, item.chunk.chunk_id))[:limit]


class HybridResult(BaseModel):
    status: str
    hits: list[FusedHit]
    failures: dict[str, str]
    total_ms: float


async def concurrent_search(snapshot, query, retrievers, limits, timeouts, k=5, constant=60):
    started = perf_counter()
    failures, rankings = {}, {}

    async def run(method, function):
        try:
            candidates = await asyncio.wait_for(asyncio.to_thread(function), timeouts[method])
            authoritative = {chunk.chunk_id: chunk for chunk in snapshot.chunks}
            valid = []
            for candidate in candidates[:limits[method]]:
                chunk = authoritative.get(candidate.chunk.chunk_id)
                if (
                    chunk is None or candidate.chunk.repository_id != snapshot.repository_id
                    or chunk_version(chunk) != chunk_version(candidate.chunk)
                ):
                    failures[method] = "Stale or cross-repository candidates were excluded."
                    continue
                valid.append(candidate)
            rankings[method] = valid
        except TimeoutError:
            failures[method] = "Retriever timed out."
        except Exception as error:
            failures[method] = str(error)

    await asyncio.gather(*(run(method, function) for method, function in retrievers.items()))
    hits = fuse(rankings, k, constant)
    return HybridResult(
        status="ok" if hits else "insufficient_retrieval_evidence",
        hits=hits, failures=failures, total_ms=(perf_counter() - started) * 1000,
    )
