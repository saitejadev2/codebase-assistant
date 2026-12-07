"""Persist a per-repository source index and refresh changed files."""

import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel

from app.ast_analysis import ImportInfo
from app.source import COMMON_SOURCE_EXTENSIONS, read_source_file
from app.symbols import IndexedSymbol, extract_python_symbols
from app.traversal import SkippedPath, list_repository_files, repository_root


logger = logging.getLogger(__name__)
MAX_INDEX_FILES = 10_000
SYMBOL_VERSION = 2


class IndexedFile(BaseModel):
    path: str
    content_hash: str | None
    status: Literal["parsed", "partial", "unsupported", "read_error", "parse_error"]
    error: str | None
    symbols: list[IndexedSymbol]
    imports: list[ImportInfo]
    indexed_at: str


class RefreshResult(BaseModel):
    repository_id: str
    added: int
    updated: int
    unchanged: int
    removed: int
    total: int
    failed: int
    unsupported: int
    scan_incomplete: bool
    skipped: list[SkippedPath]
    truncated: bool


class IndexSnapshot(BaseModel):
    repository_id: str
    total: int
    offset: int
    limit: int
    files: list[IndexedFile]


def _database_path(index_root: Path, repository_id: str) -> Path:
    return index_root / f"{repository_id}.sqlite3"


def _create_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS files (
            path TEXT PRIMARY KEY,
            content_hash TEXT,
            status TEXT NOT NULL,
            error TEXT,
            symbols_json TEXT NOT NULL,
            imports_json TEXT NOT NULL,
            indexed_at TEXT NOT NULL,
            symbol_version INTEGER NOT NULL DEFAULT 0
        )"""
    )
    # Older rows need to be analyzed again even if their source hash still matches.
    if not any(row[1] == "symbol_version" for row in connection.execute("PRAGMA table_info(files)")):
        connection.execute("ALTER TABLE files ADD COLUMN symbol_version INTEGER NOT NULL DEFAULT 0")


def _analyze(content: str, path: str) -> tuple[str, str | None, list[IndexedSymbol], list[ImportInfo]]:
    if Path(path).suffix.lower() != ".py":
        return "unsupported", None, [], []

    symbols, imports, error = extract_python_symbols(content)
    return ("partial" if error else "parsed"), error, symbols, imports


def refresh_index(
    storage_root: Path, index_root: Path, repository_id: str, force: bool = False
) -> RefreshResult:
    repository_root(storage_root, repository_id)
    try:
        index_root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(_database_path(index_root, repository_id), timeout=120)
    except (OSError, sqlite3.Error):
        raise HTTPException(status_code=503, detail="Index storage is unavailable") from None

    added = updated = unchanged = removed = 0
    try:
        connection.execute("BEGIN IMMEDIATE")
        _create_table(connection)
        scan = list_repository_files(
            storage_root, repository_id, MAX_INDEX_FILES, COMMON_SOURCE_EXTENSIONS
        )
        existing = {
            path: (content_hash, status, version)
            for path, content_hash, status, version in connection.execute(
                "SELECT path, content_hash, status, symbol_version FROM files"
            )
        }
        seen = set(scan.files)

        for path in scan.files:
            content_hash: str | None = None
            try:
                source = read_source_file(storage_root, repository_id, path)
            except HTTPException as error:
                status, reason, symbols, imports = "read_error", str(error.detail), [], []
            except Exception:
                logger.exception("Could not read %s during indexing", path)
                status, reason, symbols, imports = "read_error", "Unexpected read error", [], []
            else:
                content_hash = hashlib.sha256(source.content.encode("utf-8")).hexdigest()
                previous = existing.get(path)
                if (
                    not force
                    and previous
                    and previous[0] == content_hash
                    and previous[1] in {"parsed", "partial", "unsupported"}
                    and previous[2] == SYMBOL_VERSION
                ):
                    unchanged += 1
                    continue
                try:
                    status, reason, symbols, imports = _analyze(source.content, path)
                except Exception:
                    logger.exception("Could not analyze %s during indexing", path)
                    status, reason, symbols, imports = (
                        "parse_error", "Unexpected parser error; see server logs", [], []
                    )

            timestamp = datetime.now(timezone.utc).isoformat()
            connection.execute(
                """INSERT INTO files
                   (path, content_hash, status, error, symbols_json, imports_json, indexed_at, symbol_version)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(path) DO UPDATE SET
                     content_hash=excluded.content_hash,
                     status=excluded.status,
                     error=excluded.error,
                     symbols_json=excluded.symbols_json,
                     imports_json=excluded.imports_json,
                     indexed_at=excluded.indexed_at,
                     symbol_version=excluded.symbol_version""",
                (
                    path,
                    content_hash,
                    status,
                    reason,
                    json.dumps([item.model_dump() for item in symbols]),
                    json.dumps([item.model_dump() for item in imports]),
                    timestamp,
                    SYMBOL_VERSION,
                ),
            )
            if path in existing:
                updated += 1
            else:
                added += 1

        if not scan.incomplete:
            for path in existing.keys() - seen:
                connection.execute("DELETE FROM files WHERE path = ?", (path,))
                removed += 1

        total, failed, unsupported = connection.execute(
            """SELECT COUNT(*),
                      COALESCE(SUM(CASE WHEN status IN ('partial', 'read_error', 'parse_error') THEN 1 ELSE 0 END), 0),
                      COALESCE(SUM(CASE WHEN status = 'unsupported' THEN 1 ELSE 0 END), 0)
               FROM files"""
        ).fetchone()
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        logger.exception("Index refresh failed for %s", repository_id)
        raise HTTPException(status_code=503, detail="Index storage is unavailable") from None
    finally:
        connection.close()

    return RefreshResult(
        repository_id=repository_id,
        added=added,
        updated=updated,
        unchanged=unchanged,
        removed=removed,
        total=total,
        failed=failed,
        unsupported=unsupported,
        scan_incomplete=scan.incomplete,
        skipped=scan.skipped,
        truncated=scan.truncated,
    )


def get_index(
    storage_root: Path, index_root: Path, repository_id: str, limit: int, offset: int
) -> IndexSnapshot:
    repository_root(storage_root, repository_id)
    database = _database_path(index_root, repository_id)
    if not database.is_file():
        raise HTTPException(status_code=404, detail="Index has not been built")
    try:
        with closing(sqlite3.connect(database, timeout=30)) as connection:
            total = connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            rows = connection.execute(
                """SELECT path, content_hash, status, error, symbols_json, imports_json, indexed_at
                   FROM files ORDER BY path LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
    except sqlite3.Error:
        logger.exception("Could not read index for %s", repository_id)
        raise HTTPException(status_code=503, detail="Index storage is unavailable") from None

    return IndexSnapshot(
        repository_id=repository_id,
        total=total,
        offset=offset,
        limit=limit,
        files=[
            IndexedFile(
                path=path,
                content_hash=content_hash,
                status=status,
                error=error,
                symbols=json.loads(symbols_json),
                imports=json.loads(imports_json),
                indexed_at=indexed_at,
            )
            for path, content_hash, status, error, symbols_json, imports_json, indexed_at in rows
        ],
    )
