"""Generate and validate local text-to-code embeddings."""

import hashlib
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock
from typing import Iterable, Literal

from pydantic import BaseModel

from app.chunking import CodeChunk


logger = logging.getLogger(__name__)
DEFAULT_MODEL = "jinaai/jina-code-embeddings-0.5b"
DEFAULT_REVISION = "4db235132dafbe56a8b9c5f59b59795ecf58a4a7"
INPUT_FORMAT_VERSION = 1


class EmbeddingUnavailable(RuntimeError):
    """The model could not be loaded or did not produce a usable query vector."""


class InvalidEmbeddingInput(ValueError):
    """An input is empty, malformed, or exceeds the model's token budget."""


@dataclass(frozen=True)
class EmbeddingSettings:
    model_name: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    device: str = "cpu"
    batch_size: int = 8
    max_tokens: int = 8192
    query_prompt: str = "nl2code_query"
    document_prompt: str = "nl2code_document"

    def __post_init__(self) -> None:
        if not self.model_name.strip() or not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("Set an embedding model name and a full checkpoint commit SHA.")
        if self.batch_size < 1 or self.max_tokens < 1:
            raise ValueError("Embedding batch size and token budget must be positive.")
        if not self.query_prompt.strip() or not self.document_prompt.strip():
            raise ValueError("Set both the query and document prompt names.")

    @classmethod
    def from_environment(cls) -> "EmbeddingSettings":
        return cls(
            model_name=os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_MODEL),
            revision=os.getenv("EMBEDDING_MODEL_REVISION", DEFAULT_REVISION),
            device=os.getenv("EMBEDDING_DEVICE", "cpu"),
            batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "8")),
            max_tokens=int(os.getenv("EMBEDDING_MAX_TOKENS", "8192")),
            query_prompt=os.getenv("EMBEDDING_QUERY_PROMPT", "nl2code_query"),
            document_prompt=os.getenv("EMBEDDING_DOCUMENT_PROMPT", "nl2code_document"),
        )


class EmbeddingModelInfo(BaseModel):
    name: str
    revision: str
    dimensions: int
    configuration_hash: str
    max_tokens: int
    similarity_metric: Literal["cosine"] = "cosine"
    normalized: Literal[True] = True


class EmbeddingVector(BaseModel):
    model: EmbeddingModelInfo
    embedding_input_hash: str
    cache_key: str
    token_count: int
    vector: list[float]


class EmbeddingRecord(EmbeddingVector):
    chunk_id: str
    symbol_id: str | None
    repository_id: str
    source_content_hash: str
    chunk: CodeChunk


class EmbeddingFailure(BaseModel):
    input_index: int
    chunk_id: str | None
    error: str


class EmbeddingBatch(BaseModel):
    model: EmbeddingModelInfo
    records: list[EmbeddingRecord]
    failures: list[EmbeddingFailure]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document(chunk: CodeChunk) -> str:
    if not chunk.source_code.strip():
        raise InvalidEmbeddingInput("Chunk source is empty or contains only whitespace.")
    if not chunk.chunk_id.strip() or not chunk.repository_id.strip() or not chunk.file_path.strip():
        raise InvalidEmbeddingInput("Chunk identity and file path are required.")
    if _hash(chunk.source_code) != chunk.content_hash:
        raise InvalidEmbeddingInput("Chunk source does not match its content hash.")

    context = [f"File: {chunk.file_path}"]
    for label, value in (
        ("Symbol", chunk.symbol_name),
        ("Qualified symbol", chunk.qualified_name),
        ("Parent scope", chunk.parent_scope),
        ("Parent class", chunk.parent_class),
        ("Enclosing function", chunk.enclosing_function),
        ("Docstring", chunk.docstring),
    ):
        if value and value.strip():
            context.append(f"{label}: {value}")
    return "\n".join([*context, "Source:", chunk.source_code]).rstrip()


@dataclass(frozen=True)
class PreparedInput:
    body: str
    input_hash: str
    token_count: int


class EmbeddingPipeline:
    def __init__(self, model, settings: EmbeddingSettings, runtime_version: str) -> None:
        self._model = model
        self._settings = settings
        self._inference_lock = Lock()
        dimensions = model.get_sentence_embedding_dimension()
        limit = model.max_seq_length
        if not isinstance(dimensions, int) or dimensions <= 0:
            raise EmbeddingUnavailable("The embedding model must declare a positive vector dimension.")
        if not isinstance(limit, int) or limit <= 0:
            raise EmbeddingUnavailable("The embedding model must declare a maximum sequence length.")
        self._prompts = {}
        for name in (settings.query_prompt, settings.document_prompt):
            prompt = model.prompts.get(name)
            if not isinstance(prompt, str):
                raise EmbeddingUnavailable(f"The embedding model does not provide prompt {name!r}.")
            self._prompts[name] = prompt
        max_tokens = min(settings.max_tokens, limit)
        configuration = {
            "name": settings.model_name, "revision": settings.revision,
            "format_version": INPUT_FORMAT_VERSION, "runtime": runtime_version,
            "query_prompt": [settings.query_prompt, self._prompts[settings.query_prompt]],
            "document_prompt": [settings.document_prompt, self._prompts[settings.document_prompt]],
            "normalize": True, "similarity": "cosine", "precision": "float32",
            "max_tokens": max_tokens, "dimensions": dimensions,
        }
        self.info = EmbeddingModelInfo(
            name=settings.model_name,
            revision=settings.revision,
            dimensions=dimensions,
            configuration_hash=_hash(json.dumps(configuration, sort_keys=True)),
            max_tokens=max_tokens,
        )

    def _prepare(self, body: str, prompt_name: str) -> PreparedInput:
        prompt = self._prompts[prompt_name]
        complete = prompt + body
        with self._inference_lock:
            ids = self._model.tokenizer(
                complete.strip(), truncation=False, add_special_tokens=True
            )["input_ids"]
            count = len(ids)
            if count > self.info.max_tokens:
                raise InvalidEmbeddingInput(
                    f"Input has {count} tokens including its prompt and context. Limit is {self.info.max_tokens}."
                )
            # Verify the encoder sees the same tokens. An incompatible tokenizer or
            # hidden preprocessing limit must never silently change the input.
            if hasattr(self._model, "preprocess"):
                features = self._model.preprocess([body], prompt=prompt)
            else:
                features = self._model.tokenize([complete])
            actual = features["input_ids"][0]
            if [int(token) for token in actual] != list(ids):
                raise InvalidEmbeddingInput("Model preprocessing changed or truncated the input tokens.")
        return PreparedInput(body, _hash(complete), count)

    def _encode(self, inputs: list[PreparedInput], prompt_name: str):
        with self._inference_lock:
            return self._model.encode(
                [item.body for item in inputs],
                prompt_name=prompt_name,
                batch_size=self._settings.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

    def _vector(self, prepared: PreparedInput, values) -> EmbeddingVector:
        if getattr(values, "ndim", 1) != 1:
            raise EmbeddingUnavailable("Model returned a malformed vector.")
        try:
            vector = [float(value) for value in values]
        except (TypeError, ValueError, OverflowError) as error:
            raise EmbeddingUnavailable("Model returned a malformed vector.") from error
        if len(vector) != self.info.dimensions:
            raise EmbeddingUnavailable("Model returned an incompatible vector dimension.")
        if not all(math.isfinite(value) for value in vector) or not math.isclose(
            math.hypot(*vector), 1.0, abs_tol=0.005
        ):
            raise EmbeddingUnavailable("Model returned a non-finite or non-normalized vector.")
        return EmbeddingVector(
            model=self.info,
            embedding_input_hash=prepared.input_hash,
            cache_key=_hash(f"{self.info.configuration_hash}:{prepared.input_hash}"),
            token_count=prepared.token_count,
            vector=vector,
        )

    def embed_query(self, query: str) -> EmbeddingVector:
        if not isinstance(query, str) or not query.strip():
            raise InvalidEmbeddingInput("Query must contain text.")
        try:
            prepared = self._prepare(query.strip(), self._settings.query_prompt)
            vectors = self._encode([prepared], self._settings.query_prompt)
            if len(vectors) != 1:
                raise EmbeddingUnavailable("Model returned the wrong number of query vectors.")
            return self._vector(prepared, vectors[0])
        except UnicodeError:
            raise InvalidEmbeddingInput("Query must contain valid UTF-8 text.") from None
        except (InvalidEmbeddingInput, EmbeddingUnavailable):
            raise
        except Exception as error:
            logger.exception("Query embedding failed")
            raise EmbeddingUnavailable("Query embedding failed.") from error

    def embed_chunks(self, chunks: Iterable[CodeChunk]) -> EmbeddingBatch:
        batch = EmbeddingBatch(model=self.info, records=[], failures=[])
        pending: list[tuple[int, CodeChunk, PreparedInput]] = []
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, CodeChunk):
                batch.failures.append(EmbeddingFailure(
                    input_index=index, chunk_id=None, error="Expected a code chunk."
                ))
                continue
            try:
                prepared = self._prepare(_document(chunk), self._settings.document_prompt)
            except (InvalidEmbeddingInput, UnicodeError) as error:
                batch.failures.append(EmbeddingFailure(
                    input_index=index, chunk_id=chunk.chunk_id, error=str(error)
                ))
                continue
            except Exception:
                logger.exception("Could not tokenize chunk %s", chunk.chunk_id)
                batch.failures.append(EmbeddingFailure(
                    input_index=index, chunk_id=chunk.chunk_id, error="Chunk tokenization failed."
                ))
                continue
            pending.append((index, chunk, prepared))
            if len(pending) == self._settings.batch_size:
                self._embed_batch(pending, batch)
                pending.clear()
        if pending:
            self._embed_batch(pending, batch)
        batch.failures.sort(key=lambda failure: failure.input_index)
        return batch

    def _embed_batch(self, pending: list[tuple[int, CodeChunk, PreparedInput]], batch: EmbeddingBatch) -> None:
        try:
            vectors = self._encode([item[2] for item in pending], self._settings.document_prompt)
            if len(vectors) != len(pending):
                raise EmbeddingUnavailable("Model returned the wrong number of chunk vectors.")
        except Exception:
            if len(pending) > 1:
                middle = len(pending) // 2
                self._embed_batch(pending[:middle], batch)
                self._embed_batch(pending[middle:], batch)
                return
            index, chunk, _ = pending[0]
            logger.exception("Inference failed for chunk %s", chunk.chunk_id)
            batch.failures.append(EmbeddingFailure(
                input_index=index, chunk_id=chunk.chunk_id, error="Chunk inference failed."
            ))
            return

        for (index, chunk, prepared), values in zip(pending, vectors, strict=True):
            try:
                vector = self._vector(prepared, values)
            except EmbeddingUnavailable as error:
                batch.failures.append(EmbeddingFailure(
                    input_index=index, chunk_id=chunk.chunk_id, error=str(error)
                ))
                continue
            batch.records.append(EmbeddingRecord(
                **vector.model_dump(),
                chunk_id=chunk.chunk_id,
                symbol_id=chunk.symbol_id,
                repository_id=chunk.repository_id,
                source_content_hash=chunk.content_hash,
                chunk=chunk,
            ))


_load_lock = Lock()


@lru_cache(maxsize=1)
def _load_pipeline(settings: EmbeddingSettings) -> EmbeddingPipeline:
    try:
        import sentence_transformers
        import torch
        import transformers
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            settings.model_name,
            revision=settings.revision,
            device=settings.device,
            trust_remote_code=False,
            similarity_fn_name="cosine",
            model_kwargs={"torch_dtype": torch.float32, "use_safetensors": True},
            tokenizer_kwargs={"padding_side": "left"},
        )
        runtime = f"{sentence_transformers.__version__}/{transformers.__version__}/{torch.__version__}"
        return EmbeddingPipeline(model, settings, runtime)
    except EmbeddingUnavailable:
        raise
    except Exception as error:
        logger.exception("Could not load embedding model %s", settings.model_name)
        raise EmbeddingUnavailable("Could not load the configured embedding model.") from error


def get_embedding_pipeline() -> EmbeddingPipeline:
    try:
        settings = EmbeddingSettings.from_environment()
    except ValueError as error:
        raise EmbeddingUnavailable(f"Invalid embedding configuration. {error}") from error
    with _load_lock:
        return _load_pipeline(settings)
