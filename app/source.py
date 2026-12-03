"""Select likely source files and read one text file safely."""

import re
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from app.traversal import IGNORED_DIRECTORIES, repository_root


MAX_SOURCE_BYTES = 1_000_000
COMMON_SOURCE_EXTENSIONS = {
    ".c", ".cpp", ".cs", ".css", ".go", ".h", ".hpp", ".html",
    ".java", ".js", ".json", ".jsx", ".kt", ".kts", ".php",
    ".py", ".rb", ".rs", ".scala", ".sh", ".sql", ".svelte",
    ".swift", ".toml", ".ts", ".tsx", ".vue", ".xml", ".yaml", ".yml",
}


class SourceFile(BaseModel):
    repository_id: str
    path: str
    content: str
    size_bytes: int


def parse_extensions(value: str | None) -> set[str]:
    if value is None:
        return COMMON_SOURCE_EXTENSIONS
    tokens = [token.strip().removeprefix(".").lower() for token in value.split(",")]
    if not tokens or len(tokens) > 30 or any(not re.fullmatch(r"[a-z0-9]+", token) for token in tokens):
        raise HTTPException(status_code=422, detail="Use comma-separated extensions such as py,ts")
    return {f".{token}" for token in tokens}


def read_source_file(storage_root: Path, repository_id: str, relative_path: str) -> SourceFile:
    root = repository_root(storage_root, repository_id)
    parts = relative_path.split("/")
    if (
        not relative_path
        or "\\" in relative_path
        or ":" in relative_path
        or "\0" in relative_path
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise HTTPException(status_code=422, detail="Use a repository-relative file path")
    if any(part.casefold() in IGNORED_DIRECTORIES for part in parts):
        raise HTTPException(status_code=404, detail="File is excluded from traversal")

    path = root
    try:
        for part in parts:
            path = path / part
            if path.is_symlink():
                raise HTTPException(status_code=422, detail="Symbolic links are not supported")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        if path.stat().st_size > MAX_SOURCE_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 1 MB source limit")
        with path.open("rb") as source:
            data = source.read(MAX_SOURCE_BYTES + 1)
    except OSError:
        raise HTTPException(status_code=403, detail="File cannot be read") from None

    if len(data) > MAX_SOURCE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 1 MB source limit")
    if b"\0" in data:
        raise HTTPException(status_code=415, detail="Binary files are not supported")
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=415, detail="File is not valid UTF-8 text") from None

    return SourceFile(
        repository_id=repository_id,
        path=relative_path,
        content=content,
        size_bytes=len(data),
    )
