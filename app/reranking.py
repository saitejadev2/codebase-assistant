"""Bounded cross-encoder scoring with RRF fallback and exact lookup preservation."""

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from time import perf_counter

import numpy as np
from pydantic import BaseModel

from app.embeddings import _document
from app.hybrid import FusedHit, HybridResult


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankerSettings:
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    device: str = "cpu"
    max_tokens: int = 512
    batch_size: int = 8

    @classmethod
    def environment(cls):
        result = cls(
            os.getenv("RERANKER_MODEL", cls.model), os.getenv("RERANKER_REVISION", cls.revision),
            os.getenv("RERANKER_DEVICE", "cpu"), int(os.getenv("RERANKER_MAX_TOKENS", "512")),
            int(os.getenv("RERANKER_BATCH_SIZE", "8")),
        )
        if not re.fullmatch("[0-9a-f]{40}", result.revision) or min(result.max_tokens, result.batch_size) < 1:
            raise ValueError("Reranker requires a pinned revision and positive token and batch limits.")
        return result


class RerankedHit(FusedHit):
    rrf_rank: int
    cross_encoder_score: float | None
    final_rank: int
    exact_symbol_preserved: bool = False


class RerankedResult(BaseModel):
    status: str
    hits: list[RerankedHit]
    failures: dict[str, str]
    reranking_ms: float
    total_ms: float
    candidates: int
    model: str | None = None
    revision: str | None = None
    verified_symbol_matches: int = 0


def explicit_symbols(query):
    return set(re.findall(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", query))


def protected(hit, query):
    tokens = explicit_symbols(query)
    return bool(
        hit.chunk.symbol_id and any(
            name in tokens and name in {hit.chunk.symbol_name, hit.chunk.qualified_name}
            for name in hit.symbol_matches
        )
    )


def definition_lookup(query):
    return bool(re.search(r"\b(where\s+is|find|locate|definition\s+of|defined)\b", query, re.I))


class Reranker:
    def __init__(self, model, settings):
        self.model, self.settings = model, settings
        self.lock = Lock()
        self.limit = min(settings.max_tokens, model.tokenizer.model_max_length,
                         model.model.config.max_position_embeddings)

    def score(self, query, hits):
        import torch
        pairs = [(query.strip(), _document(hit.chunk, "contextual")) for hit in hits]
        with self.lock:
            for question, document in pairs:
                ids = self.model.tokenizer(
                    question, document, truncation=False, add_special_tokens=True
                )["input_ids"]
                if len(ids) > self.limit:
                    raise ValueError(f"Reranker pair exceeds combined {self.limit}-token budget.")
            scores = self.model.predict(
                pairs, batch_size=self.settings.batch_size, show_progress_bar=False,
                activation_fn=torch.nn.Identity(), convert_to_numpy=True,
            )
        values = np.asarray(scores).reshape(-1)
        if values.size != len(hits) or not np.isfinite(values).all():
            raise ValueError("Invalid cross-encoder scores.")
        return values.tolist()


_load_lock = Lock()


@lru_cache(maxsize=1)
def _load(settings):
    from sentence_transformers import CrossEncoder
    return Reranker(CrossEncoder(
        settings.model, revision=settings.revision, device=settings.device,
        max_length=settings.max_tokens, trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    ), settings)


def get_reranker():
    with _load_lock:
        return _load(RerankerSettings.environment())


async def rerank(repository_id, query, hybrid: HybridResult, candidate_limit=10, k=5, timeout=15,
                 loader=get_reranker):
    if min(candidate_limit, k, timeout) <= 0:
        raise ValueError("Candidate, final result, and timeout limits must be positive.")
    started = perf_counter()
    # Reject foreign metadata before model inference or fallback.
    if any(hit.chunk.repository_id != repository_id for hit in hybrid.hits):
        raise ValueError("Reranking input contains a different repository.")
    unique = list({hit.chunk.chunk_id: hit for hit in reversed(hybrid.hits)}.values())[::-1]
    original_rank = {hit.chunk.chunk_id: rank for rank, hit in enumerate(unique, 1)}
    selected = unique[:candidate_limit]
    exact = [hit for hit in unique if protected(hit, query)]
    # Make room for explicit matches inside the fixed candidate budget.
    selected = (exact + [hit for hit in selected if hit not in exact])[:candidate_limit]
    selected.sort(key=lambda hit: original_rank[hit.chunk.chunk_id])
    failures = dict(hybrid.failures)
    scores = {}
    settings = None
    candidate_count = len(selected)
    if selected:
        def inference():
            runner = loader()
            return runner.settings, runner.score(query, selected)
        try:
            settings, values = await asyncio.wait_for(asyncio.to_thread(inference), timeout)
            scores = {hit.chunk.chunk_id: value for hit, value in zip(selected, values, strict=True)}
            selected.sort(key=lambda hit: (-scores[hit.chunk.chunk_id], original_rank[hit.chunk.chunk_id]))
            retained = [hit for hit in selected if protected(hit, query)]
            if definition_lookup(query):
                selected = retained + [hit for hit in selected if hit not in retained]
            elif retained:
                # Reserve one result for a named symbol in explanatory questions.
                chosen = selected[:k]
                if not any(hit in retained for hit in chosen):
                    chosen = chosen[:max(0, k - 1)] + [retained[0]]
                selected = chosen + [hit for hit in selected if hit not in chosen]
        except Exception as error:
            logger.warning("Reranking failed for repository %s: %s", repository_id, error)
            failures["reranker"] = "Reranking timed out." if isinstance(error, TimeoutError) else str(error)
            selected = unique
    degraded = bool(failures)
    return RerankedResult(
        status=("degraded" if degraded else "ok") if selected else "insufficient_retrieval_evidence",
        hits=[RerankedHit(
            **hit.model_dump(), rrf_rank=original_rank[hit.chunk.chunk_id],
            cross_encoder_score=scores.get(hit.chunk.chunk_id), final_rank=rank,
            exact_symbol_preserved=protected(hit, query),
        ) for rank, hit in enumerate(selected[:k], 1)],
        failures=failures, reranking_ms=(perf_counter() - started) * 1000,
        total_ms=hybrid.total_ms + (perf_counter() - started) * 1000,
        candidates=candidate_count,
        model=settings.model if settings else None, revision=settings.revision if settings else None,
        verified_symbol_matches=len(exact),
    )
