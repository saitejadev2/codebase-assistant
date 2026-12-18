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

Function entries include a signature with parameters, defaults, and annotations when present. Class entries include base expressions. Both include decorators and docstrings when available. Signatures, bases, and decorators are rendered from the AST, so their formatting may differ from the source.

## Inspect one Python file with a Tree-sitter CST

Use `GET /repositories/{repository_id}/cst?path=src/main.py&limit=500` to inspect the concrete syntax tree of one Python file. The response is a flat, depth-first list of nodes with `index` and `parent_index` links. It includes named grammar nodes and anonymous syntax tokens, their node types, byte offsets, and line/column ranges. Lines start at 1; columns start at 0 and count bytes. `truncated` is true if the requested node limit was reached before the whole tree was returned.

Tree-sitter can return a useful tree for incomplete code. `has_errors` reports whether any syntax errors are present, and individual nodes have `is_error` and `is_missing` flags. This differs from the Python AST endpoint, which rejects syntax errors. This first CST step supports `.py` files only and uses the same source-file path and 1 MB size checks. The parser is created per request so simultaneous users do not share parser state.

## Build and refresh the source index

Use `POST /repositories/{repository_id}/index/refresh` to create the index. Call it again after files change. The refresh checks up to 10,000 source files, computes SHA-256 hashes for readable files, and reparses only files whose content changed. Use `?force=true` to reparse all scanned files. The index is stored in `indexes/<repository_id>.sqlite3` by default; `INDEXES_DIR` in `.env` changes that location.

Use `GET /repositories/{repository_id}/index?limit=100&offset=0` to inspect indexed paths, hashes, symbols, imports, parse status, errors, and the last indexing time. Python symbols come from the Tree-sitter CST. The index preserves source spelling for parameter lists, base expressions, decorators, and imports. If Tree-sitter detects a syntax error, the record is marked `partial` with an error. Intact definitions keep their details and damaged definitions can still have names and locations. Other recognized source extensions are recorded as `unsupported` until we add their parsers. Large, binary, or unreadable files get `read_error`; one such file does not stop the refresh.

The response reports added, updated, unchanged, and removed files. A directory scan that skips paths or reaches the 10,000-file limit is marked `scan_incomplete`; the refresh preserves unseen old records because it cannot know whether those files were deleted. Refreshes are explicit, so changes made after a refresh are not reflected until the next one. SQLite transactions keep concurrent refreshes from writing over one another, and readers see the last completed index during a refresh.

The first refresh after upgrading an existing index rebuilds its symbol records with Tree-sitter. Unavailable details on recovered symbols are set to `null`.

## Chunk a source file

Use `GET /repositories/{repository_id}/chunks?path=src/main.py&max_tokens=512&overlap_tokens=32` in `/docs`. Chunking runs on demand for one file. It uses the source reader's UTF-8 and 1 MB limits. The default budget is 512 tokens and overlap defaults to zero.

Python definitions use the same Tree-sitter grammar and symbol naming rules as the index. Complete functions and methods get their own chunks where possible. When a definition contains other definitions, the surrounding code and nested definitions get separate chunks. Oversized suites split at statement boundaries. Oversized individual statements, damaged syntax, and other text languages can use token splitting. Comments, imports, and other module code are included. With overlap disabled, the source ranges cover the file once. With overlap enabled, adjacent fragments in the same scope can share up to the requested number of tokens.

The response includes the exact `embedding_input` measured with `cl100k_base`, including its file and scope header. The maximum supported budget is 8192 tokens for `text-embedding-3-small`. If the budget cannot fit the header and source, the API returns 422. The tokenizer may need network access on first use to cache its public vocabulary. Chunking itself runs locally.

Symbol IDs use the repository, file, scope, symbol kind and name, and the occurrence among same-name siblings. Chunk IDs use that identity and the chunk's position within its scope. Line offsets and source hashes are stored separately. Insertions outside a symbol keep its ID stable, while reordering same-name definitions or changing split boundaries can change what an ID refers to. Chunks are generated per request.

## Generate embeddings

Install the current `requirements.txt` and start the API. In `/docs`, submit `POST /repositories/{repository_id}/embeddings?path=src/main.py` to chunk and embed a stored file. Submit `POST /embeddings/query` with a body such as `{"query":"Where is an HTTP response validated?"}` for a query vector. Python callers can also pass chunks from multiple files to `EmbeddingPipeline.embed_chunks`.

The default model is [Jina Code Embeddings 0.5B](https://huggingface.co/jinaai/jina-code-embeddings-0.5b), pinned to a checkpoint commit. It was trained for natural language to code retrieval and publishes paired query and document prompts. Both use the same model, with L2 normalization and cosine similarity. The checkpoint is approximately 1 GB and its model card lists a CC BY-NC 4.0 license. The first embedding request loads the checkpoint into memory. Weights are cached by Hugging Face and inference runs locally.

| Environment variable | Default or meaning |
| --- | --- |
| `EMBEDDING_MODEL_NAME` | `jinaai/jina-code-embeddings-0.5b` |
| `EMBEDDING_MODEL_REVISION` | Full checkpoint commit SHA, specified alongside a different model |
| `EMBEDDING_DEVICE` | `cpu`; use `cuda` or `cuda:0` with a CUDA enabled PyTorch install |
| `EMBEDDING_BATCH_SIZE` | `8` |
| `EMBEDDING_MAX_TOKENS` | `8192`, capped at the loaded model's sequence limit |
| `EMBEDDING_QUERY_PROMPT` | `nl2code_query` |
| `EMBEDDING_DOCUMENT_PROMPT` | `nl2code_document` |

Use a Sentence Transformers checkpoint with a standard text tokenizer, safetensors weights, and the two configured retrieval prompts. The document text combines source with file path, naming and scope information, and any definition docstring. The pipeline checks the selected model's tokens, including prompt and special tokens, before inference. The earlier chunk budget uses a different tokenizer. If a chunk exceeds the embedding budget, the response records the failure. You can try a smaller chunk budget when source length is the cause. Chunk metadata stays on the record for citations.

The embedding input hash identifies the complete prompted text. The cache key also incorporates the model revision, prompt settings, normalization, dimensions and runtime versions. These keys prepare for reuse in a future index. The current pipeline returns vectors and failures in the response.

Run the local exact cosine demonstration with `.venv\Scripts\python -m scripts.embedding_demo`. It prints ranked functions for two natural language queries against three sample chunks. Run the tests with `.venv\Scripts\python -m unittest discover -s tests -v`.

## Search a cloned repository

1. In `/docs`, clone a public GitHub URL and copy the returned repository ID.
2. Call `POST /repositories/{repository_id}/embeddings/refresh`. This builds a SQLite snapshot under `INDEXES_DIR` using the existing chunker and embedding model. Review `issues` and `incomplete` for any files or chunks that could not be indexed. Refresh again after code or embedding configuration changes.
3. Call `POST /repositories/{repository_id}/search` with a body such as `{"query":"Where is a GitHub URL validated?","k":5}`. Each hit includes a score and the original chunk with its ID, source, file path, and line range.

The optional `metric` accepts `cosine`, `dot`, or `euclidean`. By default, search uses the model's similarity metric. An optional `threshold` is inclusive and acts as a minimum for cosine or dot product and a maximum for Euclidean distance. Empty or filtered results use `insufficient_retrieval_evidence`. This status describes the retrieved evidence and does not establish whether the repository contains the requested functionality.

Refreshes replace the snapshot in one transaction. Search reads the latest committed snapshot and embeds only the query. It loads the repository's vectors and metadata into memory and scores every vector. The first request may also load the model. Reported timings cover query inference, index reading, ranking, and total retrieval after model initialization.

### Evaluate retrieval

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.venv\huggingface'
.venv\Scripts\python.exe -m scripts.retrieval_evaluation all --k 3
```

Run `semantic` for manually labeled code with the real model or `scalability` for synthetic timings and memory. The semantic run reports Precision@K across all queries, including the unrelated question, and Recall@K and MRR across queries with relevant labels. MRR uses the full ranking after any selected threshold. The scalability run measures search over an already loaded matrix. Its memory figures cover the matrix and traced temporary allocations, excluding model weights and SQLite metadata.

## Compare embedding models

For cited answers over retrieved source evidence, see [RAG.md](RAG.md).

For the cross-encoder endpoint and evaluation, see [RERANKING.md](RERANKING.md).

For concurrent dense, BM25, and symbol retrieval with reciprocal rank fusion, see [HYBRID.md](HYBRID.md).

For Qdrant deployment, synchronization, filtering, HNSW settings and benchmarking, see [QDRANT.md](QDRANT.md).

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.venv\huggingface'
$env:OMP_NUM_THREADS = '2'
.venv\Scripts\python.exe -m scripts.model_benchmark --models minilm jina --k 1 3 5 --batch-sizes 1 8 16 32 64
```

The CLI produces `benchmark_report.md` and `benchmark_report.json`. Use `--output` for a different output basename, `--device cuda:0` for CUDA, and `--repeats` and `--warmup` to control measurement counts. The first run can download weights. Set `HF_HUB_OFFLINE=1` for a cache-only run. A failed experiment is recorded and causes a nonzero exit code after the remaining experiments finish.

Both candidates use one manually labeled corpus and identical source spans. The CLI compares source-only input with the app's contextual format. It retains model-specific retrieval prompts and uses normalized vectors and exact cosine scoring. MiniLM is an English semantic search baseline applied to code as plain text. Jina is trained for natural language to code retrieval. JavaScript and Go use the chunker's text fallback. Benchmark code and labels are in `scripts/model_benchmark.py` and `scripts/retrieval_evaluation.py`.

Each experiment verifies the whole corpus against the candidate tokenizer and rejects the experiment if any input exceeds its limit. The report gives Precision@K, Recall@K, Hit Rate@K, binary nDCG@K, and full-ranking MRR on answerable queries. The separate threshold table reports unrelated-query abstention and answerable-query hit rate. The recommendation ranks completed configurations by nDCG, recall, MRR, and median query latency. This is a small fixture and its thresholds and ranking may change on real repositories.

To choose a model manually, set `EMBEDDING_MODEL_NAME` and `EMBEDDING_MODEL_REVISION` to the desired checkpoint and configure both prompt names. For MiniLM, set `EMBEDDING_QUERY_PROMPT=` and `EMBEDDING_DOCUMENT_PROMPT=` in `.env` and `EMBEDDING_MAX_TOKENS=256`. `EMBEDDING_PREPROCESSING` accepts `contextual` or `source_only`. Embedding records carry this mode and include it in compatibility checks. Refresh the repository embeddings after switching configurations.
