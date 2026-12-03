"""List files in a cloned repository without following symbolic links."""

import os
import re
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel


IGNORED_DIRECTORIES = {".git", ".venv", "node_modules", "__pycache__"}


class SkippedPath(BaseModel):
    path: str
    reason: str


class FileList(BaseModel):
    repository_id: str
    files: list[str]
    filter_extensions: list[str] | None = None
    ignored_directories: list[str]
    skipped: list[SkippedPath]
    truncated: bool
    incomplete: bool


def repository_root(storage_root: Path, repository_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{16}", repository_id):
        raise HTTPException(status_code=422, detail="Invalid repository ID")

    root = storage_root / repository_id
    if not root.is_dir():
        raise HTTPException(status_code=404, detail="Repository not found")
    return root


def list_repository_files(
    storage_root: Path,
    repository_id: str,
    limit: int,
    extensions: set[str] | None = None,
) -> FileList:
    root = repository_root(storage_root, repository_id)

    files: list[str] = []
    ignored_directories: list[str] = []
    skipped: list[SkippedPath] = []
    truncated = False

    def relative(path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return "."

    def walk_error(error: OSError) -> None:
        path = relative(Path(error.filename)) if error.filename else "."
        skipped.append(SkippedPath(path=path, reason=error.strerror or type(error).__name__))

    def is_symbolic_link(path: Path) -> bool | None:
        try:
            return path.is_symlink()
        except OSError as error:
            skipped.append(
                SkippedPath(path=relative(path), reason=error.strerror or type(error).__name__)
            )
            return None

    for directory, directories, filenames in os.walk(root, onerror=walk_error, followlinks=False):
        current = Path(directory)

        for name in directories[:]:
            path = current / name
            if name.casefold() in IGNORED_DIRECTORIES:
                directories.remove(name)
                ignored_directories.append(relative(path))
            else:
                is_link = is_symbolic_link(path)
                if is_link is None or is_link:
                    directories.remove(name)
                if is_link:
                    skipped.append(SkippedPath(path=relative(path), reason="symbolic link"))
        directories.sort()

        for name in sorted(filenames):
            path = current / name
            is_link = is_symbolic_link(path)
            if is_link is None:
                continue
            if is_link:
                skipped.append(SkippedPath(path=relative(path), reason="symbolic link"))
            elif extensions is not None and path.suffix.lower() not in extensions:
                continue
            elif len(files) < limit:
                files.append(relative(path))
            else:
                truncated = True

    return FileList(
        repository_id=repository_id,
        files=files,
        filter_extensions=sorted(extensions) if extensions is not None else None,
        ignored_directories=ignored_directories,
        skipped=skipped,
        truncated=truncated,
        incomplete=bool(skipped) or truncated,
    )
