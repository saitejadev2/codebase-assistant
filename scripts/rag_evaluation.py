"""Run cited-generation checks and export answers for human semantic review."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from dotenv import load_dotenv

from app.chunking import chunk_source
from app.llm import ChatProvider, Completion, GenerationSettings
from app.rag import answer_question
from app.rag import RAGResult
from app.reranking import RerankedHit
from app.retrieval import VectorSnapshot
from app.source import SourceFile
from scripts.retrieval_evaluation import FIXTURE


EXAMPLES = [
    {"question": "How does factorial calculate the result?", "path": "maths.py",
     "truth": "It starts at one and multiplies by each integer from two through n.",
     "support": "for i in range(2, n + 1):", "answerable": True},
    {"question": "How is JSON loaded from a file?", "path": "files.py",
     "truth": "read_json opens the path as UTF-8 text and passes the stream to json.load.",
     "support": "json.load(stream)", "answerable": True},
    {"question": "How does this repository render a terrain mesh?", "path": None,
     "truth": "The supplied fixture has no source evidence for terrain rendering.",
     "support": None, "answerable": False},
]


def review_metrics(rows):
    ratings = [row["human_review"] for row in rows if row.get("human_review")]
    fields = ("answer_correctness", "faithfulness", "relevance", "completeness", "citation_correctness")
    metrics = {}
    for field in fields:
        values = [rating[field] for rating in ratings if field in rating]
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
            raise ValueError("Human review ratings must be numeric values in [0, 1].")
        metrics[field] = mean(values) if values else None
    return metrics


async def evaluate(mode, review_path=None, repository=None, api_url="http://127.0.0.1:8000"):
    try:
        settings = GenerationSettings("mock", "cl100k_base", 4096) if mode == "mock" or repository else GenerationSettings.environment()
    except ValueError:
        report = {"mode": mode, "status": "not_configured", "semantic_metrics": None,
                  "reason": "Configure LLM_MODEL, LLM_TOKENIZER, endpoint credentials and budgets."}
        Path("rag_evaluation_live.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    class FixtureProvider(ChatProvider):
        async def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            example = next(item for item in EXAMPLES if item["question"] == payload["question"])
            references = payload["source_evidence"]
            return Completion(json.dumps({"claims": [{"text": example["truth"],
                "citations": [references[0]["reference_id"]]}], "insufficient_evidence": False}))

    provider = FixtureProvider(settings) if mode == "mock" else ChatProvider(settings)
    rows = []
    for example in EXAMPLES:
        content = FIXTURE[example["path"]] if example["path"] else ""
        if example["support"] and example["support"] not in content:
            raise ValueError("Ground-truth reference is absent from the fixture.")
        chunks = chunk_source(SourceFile(repository_id="fixture", path=example["path"] or "empty.py",
                                         content=content, size_bytes=len(content))).chunks
        hits = [RerankedHit(chunk=chunk, rrf_score=1, ranks={}, scores={}, methods=[], symbol_matches=[],
                           rrf_rank=i, cross_encoder_score=None, final_rank=i) for i, chunk in enumerate(chunks, 1)]
        retrieval = SimpleNamespace(status="ok" if hits else "insufficient_retrieval_evidence",
                                    hits=hits, failures={}, total_ms=0)
        snapshot = VectorSnapshot("fixture", None, np.empty((0, 0)), chunks)
        started = perf_counter()
        if repository:
            import httpx
            async with httpx.AsyncClient(timeout=180) as client:
                response = await client.post(api_url.rstrip("/") + f"/repositories/{repository}/rag",
                    headers={"Authorization": "Bearer " + os.getenv("RAG_API_TOKEN", "")},
                    json={"query": example["question"]})
                response.raise_for_status()
                result = RAGResult.model_validate(response.json())
        else:
            result = await answer_question("fixture", example["question"], [], retrieval, snapshot, provider,
                                           secrets=(settings.api_key,))
        rows.append({"example": example, "result": result.model_dump(),
                     "end_to_end_ms": (perf_counter() - started) * 1000, "human_review": None})
    if review_path:
        reviews = json.loads(Path(review_path).read_text())
        lookup = {row["example"]["question"]: row.get("human_review") for row in reviews["examples"]}
        for row in rows:
            row["human_review"] = lookup.get(row["example"]["question"])
    report = {"mode": mode, "retrieval": "full API retrieval" if repository else "verified fixture evidence supplied directly",
              "semantic_metrics": review_metrics(rows), "examples": rows,
              "mean_latency_ms": mean(row["result"]["total_ms"] for row in rows),
              "mean_end_to_end_ms": mean(row["end_to_end_ms"] for row in rows),
              "provider_failures": sum(row["result"]["generation_status"] == "provider_failed" for row in rows),
              "retrieval_failures": sum(row["result"]["retrieval_status"] == "failed" for row in rows),
              "citation_validation_failures": sum(row["result"]["generation_status"] == "invalid_answer" for row in rows),
              "unanswerable_abstention": mean(row["result"]["insufficient_evidence"] for row in rows
                                              if not row["example"]["answerable"])}
    Path(f"rag_evaluation_{mode}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}, indent=2))


if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["mock", "live"])
    parser.add_argument("--review")
    parser.add_argument("--repository", help="Repository containing the documented fixture source for full API evaluation")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    asyncio.run(evaluate(args.mode, args.review, args.repository, args.api_url))
