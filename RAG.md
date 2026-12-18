# Cited repository answers

The RAG endpoint uses parallel hybrid retrieval, RRF, the cross-encoder's existing fallback, bounded context construction, and a generation provider. SQLite remains authoritative for citation locations. Repository text is supplied as delimited JSON data beneath trusted system instructions. No shell or model tool calls are enabled.

## Configuration

Set these backend variables in the ignored `.env` file.

- `LLM_MODEL` names the generation model served by the provider.
- `LLM_TOKENIZER` names the corresponding tiktoken encoding.
- `LLM_BASE_URL` defaults to `https://api.openai.com/v1`. The provider must support Chat Completions, JSON-object output, temperature, and max_completion_tokens.
- `LLM_API_KEY` holds the provider credential.
- `LLM_CONTEXT_TOKENS` defaults to 8192 and must be within the model's actual context window.
- `LLM_OUTPUT_TOKENS` defaults to 1024 and must fit the model's output limit.
- `LLM_TIMEOUT`, `LLM_RETRIES`, and `LLM_TEMPERATURE` default to 30 seconds, 2, and 0.1.
- `RAG_API_TOKEN` is a separate backend access token required for this endpoint.
- `RAG_ALLOWED_REPOSITORIES` is a comma-separated allowlist of repository IDs enabled for generation.

Choose the model and tokenizer from the provider's documentation. There is deliberately no unverified generation-model default. The provider interface accepts alternative adapters for other tokenizers or wire formats. The implementation uses HTTPX and the existing tiktoken dependency.

After following the hybrid indexing setup, call `POST /repositories/{id}/rag` with `Authorization: Bearer YOUR_RAG_TOKEN` and a JSON body such as `{"query":"Where is read_json defined?","k":5,"candidate_limit":10}`. Swagger exposes the authorization header. Optional history entries contain repository_id, role (user or assistant), and content. Cross-repository history is rejected. All existing retrieval filters and deadlines apply.

To prepare a newly cloned repository, start Qdrant with the existing Docker Compose configuration, then call these POST routes in order: `/repositories/{id}/index/refresh`, `/repositories/{id}/embeddings/refresh`, `/repositories/{id}/qdrant/reconcile`, and `/repositories/{id}/hybrid/refresh`. Each operation must succeed before continuing. Put the returned repository ID in `RAG_ALLOWED_REPOSITORIES`. Start FastAPI with `.venv\Scripts\python -m uvicorn app.main:app --reload`, open `http://127.0.0.1:8000/docs`, and use the RAG route. Install dependencies with `.venv\Scripts\python -m pip install -r requirements.txt` if needed.

## Context and citation strategy

The builder verifies each retrieved chunk against the current snapshot. It deduplicates IDs, groups related symbols, sorts source ranges, and merges overlaps. It favors protected exact symbols and ranked evidence. Formatting, question, history, instructions, reserved output, and conservative message-framing overhead count against the budget. Whole evidence blocks that do not fit are explicitly listed in omitted_chunks. The token count is an estimate of chat framing using the configured model tokenizer, with additional reserved headroom. Provider-reported input and output usage is returned separately when available.

Additional symbol searches are bounded by `RAG_EXPANSION_SEARCHES` (2), `RAG_EXPANSION_CHUNKS` (3), and `RAG_EXPANSION_TOKENS` (512). Expansion looks up names already in the user query through the existing symbol mappings, checks authoritative versions, and respects metadata filters. An unresolved name causes no invented dependency. Expansion is optional and has a three-second deadline.

The model returns structured claims with citation IDs. The backend accepts only IDs present in the supplied context and maps them to authoritative paths and line ranges. Unknown citations or incomplete generation suppress the answer. Existence validation cannot establish that a citation semantically supports a claim or that prose contains only true repository facts. Review these properties separately.

## Security and failure behavior

The access token and repository allowlist are enforced before retrieval and generation. This supplies a shared-token boundary for the new endpoint. Existing search endpoints still lack per-user authorization. Conversation history is client-supplied and treated as untrusted. Private multi-user deployments require authenticated history and per-user repository grants across the application.

The initial secret policy excludes environment, credential, and private-key files and redacts recognized credential literals, private keys, common token formats, and configured backend credentials. Redaction is heuristic and cannot guarantee detection of every secret format. Audit repositories before enabling an external provider. Only selected redacted context is sent to generation. Prompt separation and instructions mitigate injection but cannot guarantee model obedience. Models have no tool access, and unknown citations are rejected.

Empty evidence produces an abstention without a provider call. Partial retrieval failures remain visible. Provider timeouts and transient HTTP failures use bounded retries, then return an explicit generation failure with no generated fallback answer. Context and output limits never trigger silent application truncation. Reranking can fail back to RRF using its existing behavior. Retrieved candidates can still be irrelevant, so the generator is instructed to abstain if the evidence does not answer the question.

## Evaluation

Run `.venv\Scripts\python -m scripts.rag_evaluation mock` for deterministic contract checks. Run `live` with a configured model for real cited generation. The initial cases reuse source fixtures and checked supporting text. Semantic correctness, faithfulness, relevance, completeness, and citation correctness require a human reviewer. Add 0–1 values under human_review in the exported examples and pass the file through `--review`. No LLM judge is used.

For full retrieval evaluation, index a repository containing the fixture files from `scripts/retrieval_evaluation.py` and run `live --repository ID`. Without that flag, verified fixture evidence is supplied directly, isolating generation from retrieval. The report distinguishes retrieval and provider failures, citation validation failures, abstention, token usage, and latency. The direct-evidence timing excludes real retrieval. Live integration tests run only with `RAG_LIVE_TEST=1` and configured provider access.

The current environment has no generation model or credentials configured. Mock outcomes validate the protocol and do not establish model quality. Actual semantic model metrics remain unmeasured until live generation and human review are completed.

The HTTP adapter follows the provider's [Chat Completions contract](https://developers.openai.com/api/reference/resources/chat). A different provider must support the documented request fields or supply its own adapter.
