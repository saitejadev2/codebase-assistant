"""FastAPI application entry point."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Response
from pydantic import BaseModel

from app.ast_analysis import AstSummary, analyze_python_file
from app.cst_analysis import CstResult, analyze_python_cst
from app.repositories import CloneResult, clone_repository
from app.source import SourceFile, parse_extensions, read_source_file
from app.traversal import FileList, list_repository_files


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="Codebase Assistant", version="0.1.0")


class CloneRequest(BaseModel):
    github_url: str


def repository_storage_root() -> Path:
    configured = Path(os.environ.get("REPOSITORIES_DIR", "repositories")).expanduser()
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
