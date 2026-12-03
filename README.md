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

Run focused tests with `.venv\Scripts\python -m unittest discover -s tests -v`.
