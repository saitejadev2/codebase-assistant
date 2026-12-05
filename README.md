# Codebase Assistant

A FastAPI backend for an app that will help developers explore unfamiliar codebases. It can now clone public GitHub repositories into server-managed storage.

## Run locally

Python 3.11 or newer is required. In PowerShell, from this directory:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation. Open `http://127.0.0.1:8000/health` to confirm the server is running; it returns `{"status":"ok"}`.

The application entry point is `app/main.py`. Cloning logic lives in `app/repositories.py`, directory traversal lives in `app/traversal.py`, and source extraction lives in `app/source.py`. We will add codebase search as a separate step.

`requirements.txt` lists the Python packages needed to run the app. Git must also be installed separately for repository cloning.

## Clone a repository

In `/docs`, use `POST /repositories/clone` with a public repository URL:

```json
{"github_url": "https://github.com/owner/repository"}
```

The first successful request returns HTTP 201 with `status: "cloned"` and a `repository_id`. Repeating the request returns HTTP 200 with `status: "reused"`, a message saying the repository is already cloned, and the same `repository_id`. Keep that ID for later repository operations; the API does not maintain a global active repository. Repositories are saved under `repositories/<repository_id>` by default. Change `REPOSITORIES_DIR` in `.env` to use another server-managed directory. `.env` and cloned repositories are ignored by Git.

Only `https://github.com/owner/repository` URLs are accepted. Git must be installed on the server. A failed clone returns an error response, and the server logs the Git error. Cloning stops after two minutes. Concurrent requests for the same repository share the completed clone in this single-process development setup.

## List repository files

After cloning, use the returned ID with `GET /repositories/{repository_id}/files`. For example:

```text
GET /repositories/b6489c40a1b06ac3/files?limit=1000
```

The response contains repository-relative paths such as `src/main.py`. The server starts at the clone's directory, visits each subdirectory, and records file paths. It skips `.git`, `.venv`, `node_modules`, and `__pycache__`, and reports those in `ignored_directories`. It does not follow symbolic links. Paths it cannot inspect are reported in `skipped` with a reason. `truncated` is true when more files exist than the requested limit; `incomplete` is true when files were skipped or truncated. The endpoint does not read file contents.

## Filter and read source code

Use `GET /repositories/{repository_id}/source-files` to list likely source files. It filters the working tree by common code and configuration extensions. To choose extensions yourself, pass a comma-separated list such as `?extensions=py,ts`. The response includes `filter_extensions` so you can see which extensions were applied.

Then fetch one file with `GET /repositories/{repository_id}/source?path=src/main.py`. The response returns the relative path, UTF-8 content, and size in bytes. The path must stay inside the repository; `.git` and other ignored directories and symbolic links cannot be read through this endpoint. A missing file returns 404, an unreadable file returns 403, a file over 1 MB returns 413, and binary or non-UTF-8 content returns 415.

Filtering reduces the paths we need to inspect when understanding or searching code. Fetching one file at a time keeps responses manageable and makes failures easy to identify. This step uses filesystem rules only; it does not need AI.

## Understand one Python file with an AST

Use `GET /repositories/{repository_id}/ast?path=src/main.py` to parse one Python file. The response summarizes classes, functions (including nested functions and async functions), imports, and line numbers. The parser does not run the code. It uses the same path checks and 1 MB text limit as the source endpoint.

An AST lets us identify code structure instead of matching words. For example, it can distinguish a function definition from a comment containing the function's name. This first step supports `.py` files only. Other file types return 415; invalid Python returns 422 with the syntax error's line and column. Adding parsers for other languages and linking symbols across files are later steps.

## Inspect one Python file with a Tree-sitter CST

Use `GET /repositories/{repository_id}/cst?path=src/main.py&limit=500` to inspect the concrete syntax tree of one Python file. The response is a flat, depth-first list of nodes with `index` and `parent_index` links. It includes named grammar nodes and anonymous syntax tokens, their node types, byte offsets, and line/column ranges. Lines start at 1; columns start at 0 and count bytes. `truncated` is true if the requested node limit was reached before the whole tree was returned.

Tree-sitter can return a useful tree for incomplete code. `has_errors` reports whether any syntax errors are present, and individual nodes have `is_error` and `is_missing` flags. This differs from the Python AST endpoint, which rejects syntax errors. This first CST step supports `.py` files only and uses the same source-file path and 1 MB size checks. The parser is created per request so simultaneous users do not share parser state.

Run focused tests with `.venv\Scripts\python -m unittest discover -s tests -v`.
