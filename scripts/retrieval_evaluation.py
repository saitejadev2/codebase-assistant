"""Evaluate manually labeled source and benchmark exact scoring separately."""

import argparse
import json
import tempfile
import tracemalloc
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from dotenv import load_dotenv

from app.embeddings import get_embedding_pipeline
from app.retrieval import search_repository, similarity_scores, top_k
from app.vector_store import SQLiteVectorStore, refresh_vectors


FIXTURE = {
    "maths.py": "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n"
                "        result *= i\n    return result\n",
    "files.py": "def read_json(path):\n    with open(path, encoding='utf-8') as stream:\n"
                "        return json.load(stream)\n\n"
                "def write_json(path, value):\n    with open(path, 'w', encoding='utf-8') as stream:\n"
                "        json.dump(value, stream)\n",
    "sales_discount.py": "def apply(value):\n    return value * 0.9\n",
    "sensor_calibration.py": "def apply(value):\n    return value * 0.9\n",
    "subscriptions.py": (
        "def process_subscription(account):\n"
        + "".join(f"    audit.record('subscription field {i}', account.field_{i})\n" for i in range(36))
        + "    renewal_deadline = account.expires_at - timedelta(days=7)\n"
          "    schedule_renewal(account, renewal_deadline)\n"
    ),
}

# Each label specifies a file, qualified symbol, and optional text anchor in a fragment.
CASES = [
    ("exact_name", "Where is factorial defined?", [("maths.py", "factorial", "")]),
    ("synonym", "Which function deserializes a JSON file from disk?", [("files.py", "read_json", "")]),
    ("large_function", "Where is the subscription renewal deadline set?", [
        ("subscriptions.py", "process_subscription", "renewal_deadline ="),
    ]),
    ("duplicate_code", "Where is the sales discount applied?", [("sales_discount.py", "apply", "")]),
    ("unrelated", "How does the application render a 3D terrain mesh?", []),
    ("multiple_chunks", "Which functions read and write JSON files?", [
        ("files.py", "read_json", ""), ("files.py", "write_json", ""),
    ]),
]


def evaluate_ranking(ranked: list[str], relevant: set[str], k: int) -> dict:
    if k < 1:
        raise ValueError("K must be positive.")
    hits = set(ranked[:k]) & relevant
    first = next((rank for rank, item in enumerate(ranked, 1) if item in relevant), None)
    return {
        "precision_at_k": len(hits) / k,
        "recall_at_k": len(hits) / len(relevant) if relevant else None,
        "reciprocal_rank": (1 / first if first else 0.0) if relevant else None,
    }


def semantic_evaluation(k: int, metric=None, threshold=None) -> dict:
    pipeline = get_embedding_pipeline()
    repo_id = "a" * 16
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        repo = base / repo_id
        repo.mkdir()
        for path, content in FIXTURE.items():
            (repo / path).write_text(content, encoding="utf-8")
        store = SQLiteVectorStore(base / "indexes")
        refresh = refresh_vectors(base, store, repo_id, pipeline, max_tokens=160)
        if refresh.incomplete:
            raise RuntimeError(f"Evaluation fixture was not fully indexed: {refresh.issues}")
        snapshot = store.load(repo_id)
        cases = []
        for category, query, labels in CASES:
            relevant = set()
            for path, name, anchor in labels:
                ids = [
                    chunk.chunk_id for chunk in snapshot.chunks
                    if chunk.file_path == path and chunk.qualified_name == name and anchor in chunk.source_code
                ]
                if len(ids) != 1:
                    raise RuntimeError(f"Expected one chunk for label {(path, name, anchor)}, found {len(ids)}")
                relevant.add(ids[0])
            result = search_repository(repo_id, query, store, pipeline, k, metric, threshold)
            # MRR comes from the full eligible ranking, independent of the display K.
            full = result if k >= len(snapshot.chunks) else search_repository(
                repo_id, query, store, pipeline, len(snapshot.chunks), metric, threshold
            )
            metrics = evaluate_ranking([hit.chunk.chunk_id for hit in full.hits], relevant, k)
            cases.append({
                "category": category, "query": query, "relevant_count": len(relevant),
                "returned": len(result.hits), "status": result.status, **metrics,
                "hits": [{"path": hit.chunk.file_path, "name": hit.chunk.qualified_name,
                          "line": hit.chunk.start_line, "score": hit.score} for hit in result.hits],
                "query_embedding_ms": result.query_embedding_ms, "index_load_ms": result.index_load_ms,
                "similarity_search_ms": result.similarity_search_ms, "total_ms": result.total_ms,
            })
        positives = [case for case in cases if case["relevant_count"]]
        return {
            "model": pipeline.info.name, "metric": result.metric, "threshold": threshold,
            "dimensions": pipeline.info.dimensions, "chunks": len(snapshot.chunks), "k": k,
            "precision_at_k": mean(case["precision_at_k"] for case in cases),
            "recall_at_k": mean(case["recall_at_k"] for case in positives),
            "mrr": mean(case["reciprocal_rank"] for case in positives),
            "median_ms": {key: median(case[key] for case in cases) for key in (
                "query_embedding_ms", "index_load_ms", "similarity_search_ms", "total_ms",
            )},
            "cases": cases,
        }


def scalability_benchmark(repeats: int = 5) -> list[dict]:
    rng = np.random.default_rng(42)
    results = []
    for n, d, k in [(1000, 128, 5), (10000, 384, 10), (10000, 896, 50), (25000, 896, 10)]:
        vectors = rng.standard_normal((n, d), dtype=np.float32)
        query = rng.standard_normal(d, dtype=np.float32)

        def rank():
            return top_k(similarity_scores(vectors, query, "cosine"), "cosine", k)

        rank()
        timings = []
        for _ in range(repeats):
            started = perf_counter()
            rank()
            timings.append((perf_counter() - started) * 1000)
        tracemalloc.start()
        try:
            rank()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        results.append({
            "n": n, "d": d, "k": k, "median_search_ms": round(median(timings), 3),
            "matrix_mib": round(vectors.nbytes / 2**20, 3),
            "traced_temporary_peak_mib": round(peak / 2**20, 3),
        })
        del vectors
    return results


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["semantic", "scalability", "all"], default="all", nargs="?")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--metric", choices=["cosine", "dot", "euclidean"])
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.k < 1 or (args.threshold is not None and not np.isfinite(args.threshold)):
        parser.error("K must be positive and the threshold must be finite.")
    if args.mode in {"semantic", "all"}:
        print(json.dumps({"semantic": semantic_evaluation(args.k, args.metric, args.threshold)}, indent=2))
    if args.mode in {"scalability", "all"}:
        print(json.dumps({"synthetic_scalability": scalability_benchmark()}, indent=2))


if __name__ == "__main__":
    main()
