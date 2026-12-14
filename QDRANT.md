# Qdrant retrieval

Start the service with `docker compose up -d`. The pinned Docker image exposes HTTP on localhost port 6333 and persists data in a named volume. Its default development API key is `local-development-key`. Set `QDRANT_API_KEY` for both Compose and the backend to change it.

Install requirements and start the FastAPI backend. In `/docs`, clone a repository, run `POST /repositories/{id}/embeddings/refresh`, and then run `POST /repositories/{id}/qdrant/reconcile`. The second step stores the authoritative embedding snapshot in SQLite. Reconciliation upserts those vectors to Qdrant and removes obsolete points. Repeat reconciliation after a failed update. A durable SQLite status journal records pending, failed, and ready synchronization attempts.

Call `POST /repositories/{id}/qdrant/search` with `{"query":"Where is a URL validated?","k":5,"hnsw_ef":128,"exact":false}`. Optional fields are `threshold`, `file_path`, `language`, and `qualified_name`. Qdrant applies the repository and optional filters during search. `GET /repositories/{id}/qdrant/status` audits missing and stale point versions. `GET /health/qdrant` validates connectivity and credentials.

SQLite owns source text, full chunk metadata, and the exact baseline vectors. Qdrant owns derived vectors and compact filtering payloads. PostgreSQL and user authorization are absent in this app. Repository isolation here is a query filter, and deployments requiring user access control need an authorization layer.

Collection names include a digest of the complete embedding configuration. Creation derives dimensions and distance from the selected model. Existing collection dimensions and distance are validated. Point IDs are deterministic UUIDs from the repository and chunk IDs. The payload carries chunk identity, model revision and configuration, content and embedding input hashes, and a chunk version derived from full authoritative chunk metadata.

## Configuration

All settings use the `QDRANT_` prefix. The backend accepts `URL`, `API_KEY`, `COLLECTION_PREFIX`, `TIMEOUT` (seconds), `RETRIES`, `BATCH_SIZE`, `M`, `EF_CONSTRUCT`, `HNSW_EF`, `FULL_SCAN_THRESHOLD`, and `INDEXING_THRESHOLD`.

The defaults m=16 and ef_construct=100 provide a starting construction configuration. Increasing m increases graph connectivity and memory. Increasing ef_construct increases construction work and can improve recall. These collection parameters apply when creating a collection. Existing collections retain their construction settings. hnsw_ef is a per-query exploration budget, defaulting to 128. K and thresholds are per-query values. Exact mode requests Qdrant's exact scan.

Qdrant uses the full-scan threshold to choose a scan for small filtered candidate sets. Native HNSW can therefore be bypassed for small repositories. The benchmark uses a 10 KiB full-scan threshold, far below the benchmark candidate set and waits for a green collection and fully indexed vector count. See [Qdrant indexing documentation](https://qdrant.tech/documentation/manage-data/indexing/).

## Validation

Run `.venv\Scripts\python -m unittest discover -s tests -v` for unit tests. Set `QDRANT_INTEGRATION=1` to enable the Docker server tests. Client in-memory tests exercise operations, while Docker exercises native indexing behavior.

Run `.venv\Scripts\python -m scripts.qdrant_benchmark` with the same Hugging Face cache settings used for embedding evaluation. It writes `qdrant_benchmark.json` with synthetic ANN recall against NumPy exact search and separately labeled semantic results from real embeddings. Benchmark collections have unique temporary names and are deleted on completion.

## Consistency and limitations

Each request checks returned versions against the currently loaded SQLite snapshot. Stale hits are excluded and explicitly reported. Missing records are visible in the audit endpoint. Successful synchronization is reported only after all vector operations succeed. Reconciliation can be retried because upserts and deletion are idempotent. Transient requests use bounded exponential backoff, while invalid requests fail immediately.

Qdrant and SQLite have independent commits. Concurrent embedding refreshes and reconciliation can temporarily produce stale or missing vectors. Audit and rerun reconciliation to restore the desired snapshot. This journal is a recovery mechanism for explicit refreshes. Reconciliation loads one repository snapshot into memory, and search currently does so as well. Synchronization readiness refers to completed writes, while HNSW optimization can continue asynchronously.

