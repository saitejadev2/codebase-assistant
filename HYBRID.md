# Hybrid search

This backend currently stores authoritative chunks and symbols in SQLite. It uses Qdrant for dense vectors. The hybrid index reuses those records. It persists a BM25S sparse index and symbol-to-chunk mappings, with an atomic SQLite pointer to each completed index generation.

BM25S uses Lucene BM25 with configurable k1 and b. Its sparse term posting lists avoid reading or tokenizing repository source on each question. The backend caches up to eight loaded BM25 indexes. Repository snapshot and lexical metadata loading still scale with the indexed chunk count.

The tokenizer keeps original identifier, error-code, path, and operator tokens. It adds lowercase aliases and camelCase and snake_case components. Set `BM25_K1` (default 1.5), `BM25_B` (0.75), `BM25_SPLIT_IDENTIFIERS` (true), and `BM25_LOWERCASE_ALIASES` (true) before refreshing. Stemming and stop-word removal are disabled. The supported operator list and path token grammar are in `code_tokens`.

## Run

Start Qdrant using Compose and start FastAPI. In `/docs`, run these requests for the cloned repository.

1. `POST /repositories/{id}/index/refresh` updates the existing symbol table.
2. `POST /repositories/{id}/embeddings/refresh` updates authoritative chunks and vectors.
3. `POST /repositories/{id}/qdrant/reconcile` synchronizes dense vectors.
4. `POST /repositories/{id}/hybrid/refresh` replaces lexical and symbol mappings.
5. `POST /repositories/{id}/hybrid/search` accepts a body such as `{"query":"Where is E_AUTH_401 raised?","k":5}`.

The search request accepts `file_path`, `language`, `parent_scope`, and `qualified_name`. These filters apply before candidate selection. Exact symbol names and qualified names are recognized when present as tokens in the query. Duplicate names retain every matching chunk up to the configured candidate limit.

Set independent `dense_limit`, `bm25_limit`, and `symbol_limit` values and corresponding `dense_timeout`, `bm25_timeout`, and `symbol_timeout` values in seconds. RRF uses `rrf_constant=60` by default. Its contribution is 1/(constant + one-based rank). Missing rankings contribute zero. Duplicate chunk IDs contribute at most once per retriever, and ties sort by chunk ID. The response retains original chunks, ranks, method names, dense and BM25 scores in `scores`, symbol matches, and the final RRF score.

RRF scores indicate rank agreement. They are not probabilities. An empty fused ranking returns `insufficient_retrieval_evidence`. The `failures` object reports retriever errors, timeouts, and stale candidates, including when another retriever returns usable results.

## Consistency and limitations

The refresh validates source hashes before mapping existing symbols to chunks. Each request compares the derived index generation against authoritative chunk versions. Configuration changes or chunk replacement require another refresh. Replacing an index removes deleted records from its active generation. Old immutable BM25 generation files are retained for concurrent readers and currently require offline cleanup as disk usage grows.

There is no PostgreSQL or user authorization layer in this repository. Repository filtering is applied to every retriever. Access control must be added for a multi-user deployment requiring private repository permissions. Python is the current language supported by symbol extraction.

Timeouts stop waiting for a retriever. Python cannot forcibly cancel a running worker thread, so an operation may finish after its deadline. Qdrant has bounded network timeouts and retries. Model inference can occupy a worker until it completes. The hybrid request loads the current SQLite snapshot into memory before starting retrieval.

## Evaluate

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.venv\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
.venv\Scripts\python.exe -m scripts.hybrid_evaluation
```

The experiment extends the existing manually labeled fixture with an error code and an ambiguous-symbol question. It compares dense, BM25, symbol, dense/BM25 fusion, and three-way fusion at K=3. Precision includes unrelated queries. Recall, full-ranking MRR, and binary nDCG use answerable queries. Latency includes retrieval and query embedding when the dense method participates. Runs are sequential across configurations and concurrent within each hybrid request. This small warm-model experiment is a smoke evaluation.
