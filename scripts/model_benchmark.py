"""Compare pinned embedding models on one manually labeled code corpus."""

import argparse
import gc
import json
import platform
import sys
from dataclasses import replace
from math import log2
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from app.chunking import chunk_source
from app.embeddings import EmbeddingSettings, _load_pipeline, get_embedding_pipeline
from app.retrieval import similarity_scores, top_k
from app.source import SourceFile
from scripts.retrieval_evaluation import CASES, FIXTURE, evaluate_ranking


CANDIDATES = {
    "minilm": EmbeddingSettings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        revision="8b3219a92973c328a8e22fadcfa821b5dc75636a",
        max_tokens=256, query_prompt="", document_prompt="",
    ),
    "jina": EmbeddingSettings(),
}
CARDS = {
    "minilm": {"license": "Apache-2.0", "languages": "English text", "dimensions": 384,
               "documented_limit": 256, "format": "Same plain text format for query and document"},
    "jina": {"license": "CC BY-NC 4.0", "languages": "15+ programming languages",
             "dimensions": 896, "documented_limit": 32768,
             "format": "nl2code_query and nl2code_document prompts; benchmark cap 8192"},
}


def dataset():
    sources = {
        **FIXTURE,
        "dedupe.js": "function f(xs) { return [...new Set(xs)]; }\n",
        "sort.js": "function g(xs) { return [...xs].sort(); }\n",
        "unique.go": "package sample\n\nfunc unique(xs []int) []int {\n"
                     " seen := map[int]bool{}\n out := []int{}\n"
                     " for _, x := range xs { if !seen[x] { out = append(out, x); seen[x] = true } }\n"
                     " return out\n}\n",
    }
    cases = [
        *CASES,
        ("opaque_name", "Which JavaScript snippet removes duplicate items from an array?",
         [("dedupe.js", None, "new Set")]),
        ("similar_purpose", "Which JavaScript routine puts array items in lexical order?",
         [("sort.js", None, ".sort()")]),
        ("cross_language", "Show both implementations that discard repeated values.",
         [("dedupe.js", None, "new Set"), ("unique.go", None, "seen[x]")]),
        ("unrelated", "Where does this program decode an MP3 audio stream?", []),
    ]
    chunks = [
        chunk
        for path, code in sources.items()
        for chunk in chunk_source(SourceFile(
            repository_id="benchmark", path=path, content=code, size_bytes=len(code.encode())
        ), max_tokens=160).chunks
        if chunk.source_code.strip()
    ]
    labeled = []
    for category, query, labels in cases:
        relevant = set()
        for path, symbol, anchor in labels:
            matches = [
                chunk.chunk_id for chunk in chunks
                if chunk.file_path == path and chunk.qualified_name == symbol and anchor in chunk.source_code
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one match for {(path, symbol, anchor)}, found {len(matches)}")
            relevant.add(matches[0])
        labeled.append((category, query, relevant))
    return chunks, labeled


def quality(ranking, relevant, k):
    metrics = evaluate_ranking(ranking, relevant, k)
    dcg = sum(1 / log2(rank + 2) for rank, item in enumerate(ranking[:k]) if item in relevant)
    ideal = sum(1 / log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        **metrics,
        "hit_rate_at_k": float(bool(set(ranking[:k]) & relevant)),
        "ndcg_at_k": dcg / ideal if ideal else None,
    }


def memory(device):
    rss = None
    if sys.platform == "win32":
        from ctypes import Structure, WinDLL, byref, c_size_t, sizeof, wintypes

        class Counters(Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, c_size_t) for name in (
                    "peak", "working", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
                    "quota_nonpaged", "pagefile", "peak_pagefile",
                )
            ]

        counters = Counters()
        counters.cb = sizeof(counters)
        kernel = WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        process = kernel.GetCurrentProcess()
        get_memory = WinDLL("psapi").GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD]
        if get_memory(process, byref(counters), counters.cb):
            rss = counters.working
    return {
        "process_rss_mib": round(rss / 2**20, 2) if rss is not None else None,
        "cuda_peak_allocated_mib": (
            round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
            if device.startswith("cuda") else None
        ),
    }


def evaluate(pipeline, records, cases, options):
    if any(record.model != pipeline.info for record in records):
        raise ValueError("Document vectors use an incompatible embedding space.")
    ids = [record.chunk_id for record in records]
    matrix = np.asarray([record.vector for record in records], dtype=np.float32)
    metric = pipeline.info.similarity_metric
    measurements = []
    for _ in range(options.warmup):
        pipeline.embed_query(cases[0][1])
    rows = []
    for category, query, relevant in cases:
        for _ in range(options.repeats):
            started = perf_counter()
            vector = pipeline.embed_query(query)
            encoded = perf_counter()
            if vector.model != pipeline.info:
                raise ValueError("Query vector uses an incompatible embedding space.")
            scores = similarity_scores(matrix, vector.vector, metric)
            ordered = top_k(scores, metric, len(ids))
            measurements.append(((encoded - started) * 1000, (perf_counter() - encoded) * 1000))
        rows.append({
            "category": category, "query": query, "relevant": sorted(relevant),
            "ranked": [ids[index] for index in ordered], "scores": scores[ordered].tolist(),
        })
    positives = [row for row in rows if row["relevant"]]
    negatives = [row for row in rows if not row["relevant"]]
    metrics = {}
    for k in options.k:
        values = [quality(row["ranked"], set(row["relevant"]), k) for row in positives]
        metrics[k] = {key: mean(row[key] for row in values) for key in values[0]}
    thresholds = []
    for threshold in [None, *options.thresholds]:
        def accepted(row):
            return [item for item, score in zip(row["ranked"], row["scores"], strict=True)
                    if threshold is None or score >= threshold]

        thresholds.append({
            "threshold": threshold,
            "unrelated_abstention": mean(not accepted(row) for row in negatives),
            "positive_relevant_hit_at_k": mean(
                bool(set(accepted(row)[:max(options.k)]) & set(row["relevant"])) for row in positives
            ),
        })
    encoding, retrieval = zip(*measurements, strict=True)
    return {
        "quality": metrics, "thresholds": thresholds, "cases": rows,
        "query_median_ms": median(encoding), "query_p95_ms": float(np.percentile(encoding, 95)),
        "retrieval_median_ms": median(retrieval), "raw_float32_bytes": matrix.nbytes,
    }


def run_candidate(name, chunks, cases, options):
    settings = replace(CANDIDATES[name], device=options.device)
    result = {"candidate": name, "model": settings.model_name, "revision": settings.revision,
              "card": CARDS[name], "experiments": {}, "failures": []}
    try:
        if options.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(options.device)
        started = perf_counter()
        base = get_embedding_pipeline(settings)
        result["load_ms"] = (perf_counter() - started) * 1000
        result["after_load_memory"] = memory(options.device)
    except Exception as error:
        result["failures"].append({"stage": "load", "error": str(error)})
        return result
    for mode in ("source_only", "contextual"):
        print(f"  {name}: evaluating {mode}", flush=True)
        try:
            pipeline = base.with_settings(batch_size=1, preprocessing=mode)
            batch = pipeline.embed_chunks(chunks, retry_batches=False)
            if batch.failures:
                raise ValueError(f"Common corpus rejected: {batch.failures}")
            experiment = evaluate(pipeline, batch.records, cases, options)
            experiment["model_info"] = pipeline.info.model_dump()
            experiment["inputs"] = {record.chunk_id: record.embedding_input_hash for record in batch.records}
            experiment["throughput"] = []
            result["experiments"][mode] = experiment
        except Exception as error:
            result["failures"].append({"stage": mode, "error": str(error)})
        if mode not in result["experiments"]:
            gc.collect()
            if options.device.startswith("cuda"):
                torch.cuda.empty_cache()
            continue
        for size in options.batch_sizes:
            workload = [chunks[index % len(chunks)] for index in range(max(options.documents, size))]
            try:
                pipeline = base.with_settings(batch_size=size, preprocessing=mode)
                if options.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats(options.device)
                for _ in range(options.warmup):
                    warm = pipeline.embed_chunks(workload[:size], retry_batches=False)
                    if warm.failures:
                        raise ValueError(str(warm.failures))
                rates = []
                for _ in range(options.repeats):
                    start = perf_counter()
                    measured = pipeline.embed_chunks(workload, retry_batches=False)
                    if measured.failures:
                        raise ValueError(str(measured.failures))
                    rates.append(len(measured.records) / (perf_counter() - start))
                experiment["throughput"].append({
                    "batch_size": size, "documents": len(workload),
                    "documents_per_second": median(rates), **memory(options.device),
                })
                print(f"  {name}: {mode} batch {size} complete", flush=True)
                continue
            except Exception as error:
                result["failures"].append({"stage": mode, "batch_size": size, "error": str(error)})
            gc.collect()
            if options.device.startswith("cuda"):
                torch.cuda.empty_cache()
    return result


def recommendation(results, k):
    eligible = [
        (result, mode, run)
        for result in results for mode, run in result["experiments"].items()
    ]
    if not eligible:
        return None
    result, mode, run = max(eligible, key=lambda item: (
        item[2]["quality"][k]["ndcg_at_k"], item[2]["quality"][k]["recall_at_k"],
        item[2]["quality"][k]["reciprocal_rank"], -item[2]["query_median_ms"],
    ))
    return {"candidate": result["candidate"], "preprocessing": mode, "k": k,
            "alternatives_measured": len(eligible)}


def markdown(report):
    lines = [
        "# Embedding model benchmark", "",
        f"Device: {report['device']}. Runtime: {report['runtime']}. "
        f"{len(report['chunks'])} chunks. Warm-ups: {report['warmup']}. Repeats: {report['repeats']}.",
        "", "## Candidate specifications", "",
        "| Model | License | Documented language coverage | Dimensions | Documented limit | Input format |",
        "|---|---|---|---:|---:|---|",
    ]
    for entry in report["models"]:
        card = entry["card"]
        lines.append(f"| [{entry['model']}](https://huggingface.co/{entry['model']}) | {card['license']} | "
                     f"{card['languages']} | {card['dimensions']} | {card['documented_limit']} | {card['format']} |")
    lines += [
        "", "## Quality and latency", "",
        "| Model | Input | K | Precision | Recall | MRR | Hit rate | nDCG | Load ms | Query median / p95 ms | Search median ms | Raw vector bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in report["models"]:
        for mode, run in entry["experiments"].items():
            for k, scores in run["quality"].items():
                formatted = " | ".join(f"{value:.3f}" for value in scores.values())
                lines.append(f"| {entry['candidate']} | {mode} | {k} | {formatted} | {entry['load_ms']:.1f} | "
                             f"{run['query_median_ms']:.2f} / {run['query_p95_ms']:.2f} | "
                             f"{run['retrieval_median_ms']:.3f} | {run['raw_float32_bytes']} |")
    lines.extend(["", "## Effect of context", ""])
    for entry in report["models"]:
        runs = entry["experiments"]
        if {"contextual", "source_only"} <= runs.keys():
            for k, contextual in runs["contextual"]["quality"].items():
                plain = runs["source_only"]["quality"][k]
                difference = contextual["ndcg_at_k"] - plain["ndcg_at_k"]
                lines.append(f"- {entry['candidate']} at K={k} changed nDCG by {difference:+.3f}.")
    lines.extend(["", "## Memory after loading", "",
                  "| Model | Process RSS MiB | CUDA peak MiB |", "|---|---:|---:|"])
    for entry in report["models"]:
        if measured := entry.get("after_load_memory"):
            lines.append(f"| {entry['candidate']} | {measured['process_rss_mib']} | "
                         f"{measured['cuda_peak_allocated_mib']} |")
    lines += [
        "", "## Batch throughput and memory", "",
        "| Model | Input | Batch | Documents | Documents/s | Process RSS MiB | CUDA peak MiB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for entry in report["models"]:
        for mode, run in entry["experiments"].items():
            for row in run["throughput"]:
                lines.append(f"| {entry['candidate']} | {mode} | {row['batch_size']} | {row['documents']} | "
                             f"{row['documents_per_second']:.2f} | {row['process_rss_mib']} | "
                             f"{row['cuda_peak_allocated_mib']} |")
    lines += [
        "", "## Thresholds on answerable and unrelated queries", "",
        "| Model | Input | Minimum cosine | Unrelated abstention | Answerable hit rate at largest K |",
        "|---|---|---:|---:|---:|",
    ]
    for entry in report["models"]:
        for mode, run in entry["experiments"].items():
            for row in run["thresholds"]:
                lines.append(f"| {entry['candidate']} | {mode} | {row['threshold']} | "
                             f"{row['unrelated_abstention']:.3f} | {row['positive_relevant_hit_at_k']:.3f} |")
    lines.extend(["", "## Failed experiments", ""])
    failures = [f"- {entry['candidate']} · {failure['stage']} · batch "
                f"{failure.get('batch_size', 'n/a')} · {failure['error']}"
                for entry in report["models"] for failure in entry["failures"]]
    lines.extend(failures or ["All requested experiments completed."])
    lines.extend(["", "## Recommendation", ""])
    best = report["recommendation"]
    lines.append(
        f"On this fixture, use **{best['candidate']} / {best['preprocessing']}**. "
        f"Selection prioritizes nDCG and recall at K={best['k']}, then MRR, with median query latency "
        f"as the final tie-breaker. This compares {best['alternatives_measured']} completed configurations."
        if best else "No configuration completed the quality evaluation."
    )
    lines.extend([
        "", "The corpus is a small manually labeled fixture with English questions and Python, JavaScript, "
        "and Go source. Quality metrics use answerable queries. MRR uses the full ranking. "
        "Threshold results use the same fixture and should be calibrated separately for other repositories.",
        "", "Both candidates use normalized vectors and cosine similarity. MiniLM is an English semantic "
        "search baseline applied to code snippets as text. Jina is trained for natural language to code retrieval.",
        "", "Raw storage counts float32 vectors only. RSS is point-in-time process memory on Windows "
        "and includes the runtime and model. CUDA memory is peak PyTorch allocated memory for the batch run. "
        "Load timings include weight loading and any checkpoint download needed for the run. Throughput "
        "includes preprocessing and vector validation. The workload is the same for both models at any given "
        "batch size and repeats fixture chunks to fill that batch.",
        "", "## Reproduce", "", "```powershell",
        "$env:HF_HOME = Join-Path (Get-Location) '.venv\\huggingface'",
        f"$env:OMP_NUM_THREADS = '{report['torch_threads']}'",
        report["command"], "```", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 16, 32, 64])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.35, 0.5])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("benchmark_report"))
    options = parser.parse_args()
    if min(*options.k, *options.batch_sizes, options.repeats, options.documents) < 1 or options.warmup < 1:
        parser.error("K, batch sizes, warm-ups, repeats, and document count must be positive.")
    if any(not -1 <= value <= 1 for value in options.thresholds):
        parser.error("Cosine thresholds must be in [-1, 1].")
    chunks, cases = dataset()
    results = []
    for name in dict.fromkeys(options.models):
        print(f"Benchmarking {name} on {options.device}...", flush=True)
        results.append(run_candidate(name, chunks, cases, options))
        _load_pipeline.cache_clear()
        gc.collect()
    command = ".venv\\Scripts\\python.exe -m scripts.model_benchmark " + " ".join(
        f'"{argument}"' if any(char.isspace() for char in argument) else argument for argument in sys.argv[1:]
    )
    report = {
        "runtime": f"{platform.platform()}, Python {platform.python_version()}, "
                   f"PyTorch {torch.__version__}, NumPy {np.__version__}",
        "device": options.device, "torch_threads": torch.get_num_threads(),
        "warmup": options.warmup, "repeats": options.repeats, "command": command.rstrip(),
        "chunks": [{"id": chunk.chunk_id, "path": chunk.file_path, "start_line": chunk.start_line,
                    "content_hash": chunk.content_hash} for chunk in chunks],
        "models": results, "recommendation": recommendation(results, max(options.k)),
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    options.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(f"Wrote {options.output.with_suffix('.md')} and {options.output.with_suffix('.json')}")
    return 1 if any(entry["failures"] for entry in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
