"""Validate GitHub URLs and clone repositories into managed storage."""

import hashlib
import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel


logger = logging.getLogger(__name__)
_locks_guard = threading.Lock()
_repository_locks: dict[str, threading.Lock] = {}


class CloneResult(BaseModel):
    repository: str
    repository_id: str
    status: Literal["cloned", "reused"]
    message: str


def parse_github_url(url: str) -> tuple[str, str]:
    """Accept only public-style HTTPS URLs to a GitHub owner/repository."""
    try:
        parts = urlsplit(url)
    except ValueError:
        raise ValueError("Provide a GitHub HTTPS repository URL") from None

    if (
        parts.scheme != "https"
        or parts.netloc.lower() != "github.com"
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Provide a GitHub HTTPS repository URL")

    segments = parts.path.strip("/").split("/")
    if len(segments) != 2:
        raise ValueError("URL must identify a GitHub owner and repository")
    owner, repository = segments
    if repository.lower().endswith(".git"):
        repository = repository[:-4]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", owner):
        raise ValueError("Invalid GitHub owner name")
    if repository in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", repository):
        raise ValueError("Invalid GitHub repository name")
    return owner, repository


def _lock_for(repository_id: str) -> threading.Lock:
    with _locks_guard:
        return _repository_locks.setdefault(repository_id, threading.Lock())


def clone_repository(url: str, storage_root: Path) -> CloneResult:
    owner, repository = parse_github_url(url)
    name = f"{owner}/{repository}"
    repository_id = hashlib.sha256(name.lower().encode("utf-8")).hexdigest()[:16]
    target = storage_root / repository_id
    result = CloneResult(
        repository=name,
        repository_id=repository_id,
        status="reused",
        message="Repository already cloned. Use repository_id in future requests.",
    )

    with _lock_for(repository_id):
        # A target directory appears only after the clone is complete and moved into place.
        if target.is_dir():
            return result
        if target.exists():
            raise HTTPException(status_code=409, detail="Repository storage path is already occupied")

        try:
            storage_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="clone-", dir=storage_root) as temporary:
                checkout = Path(temporary) / "checkout"
                git_result = subprocess.run(
                    [
                        "git", "-c", "credential.helper=", "clone", "--depth", "1", "--",
                        f"https://github.com/{name}.git", str(checkout),
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=120,
                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"},
                    check=False,
                )
                if git_result.returncode != 0:
                    logger.warning("Git clone failed for %s: %s", name, git_result.stderr.strip())
                    raise HTTPException(
                        status_code=502,
                        detail="Git could not clone this public repository. Check the URL and server logs.",
                    )
                try:
                    checkout.replace(target)
                except OSError:
                    if target.is_dir():
                        return result
                    raise
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Git is not installed on the server") from None
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="Git clone timed out") from None
        except OSError:
            logger.exception("Could not store cloned repository %s", name)
            raise HTTPException(status_code=503, detail="Repository storage is unavailable") from None

    result.status = "cloned"
    result.message = "Repository cloned. Use repository_id in future requests."
    return result
