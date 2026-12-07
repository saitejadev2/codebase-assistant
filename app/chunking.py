"""Plan source chunks from syntax and enforce the token budget on their final input."""

import hashlib
import json
import logging
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterator, Literal

import tiktoken
from pydantic import BaseModel
from tree_sitter import Node

from app.cst_analysis import parse_python
from app.source import SourceFile
from app.symbols import DEFINITION_TYPES, definition_docstring, definition_name


logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "text-embedding-3-small"
MODEL_INPUT_LIMIT = 8192
Method = Literal["symbol", "syntax", "text"]
ParseStatus = Literal["parsed", "partial", "unsupported", "parse_error"]
SUITE_TYPES = {"block", "elif_clause", "else_clause", "except_clause", "finally_clause", "case_clause"}
LANGUAGES = {
    "py": "python", "js": "javascript", "jsx": "javascript", "ts": "typescript",
    "tsx": "typescript", "rs": "rust", "rb": "ruby", "cs": "csharp", "kt": "kotlin",
    "kts": "kotlin", "md": "markdown", "txt": "text", "yml": "yaml",
    "cpp": "cpp", "hpp": "cpp", "c": "c", "go": "go", "java": "java",
    "sh": "shell", "sql": "sql", "php": "php", "swift": "swift",
    "json": "json", "toml": "toml", "yaml": "yaml", "html": "html",
    "xml": "xml", "css": "css", "scala": "scala", "vue": "vue", "svelte": "svelte",
}


class ChunkBudgetError(ValueError):
    """The configured budget cannot contain the required context and source."""


class TokenizerUnavailable(RuntimeError):
    """The configured model's tokenizer could not be loaded."""


class CodeChunk(BaseModel):
    repository_id: str
    chunk_id: str
    symbol_id: str | None
    file_path: str
    language: str
    symbol_name: str | None
    qualified_name: str | None
    parent_scope: str | None
    parent_class: str | None
    enclosing_function: str | None
    docstring: str | None = None
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    source_code: str
    token_count: int
    content_hash: str
    chunking_method: Method
    embedding_input: str


class ChunkResult(BaseModel):
    repository_id: str
    file_path: str
    language: str
    model: str
    tokenizer: str
    max_tokens: int
    overlap_tokens: int
    parse_status: ParseStatus
    chunks: list[CodeChunk]


def _id(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Scope:
    symbol_id: str | None = None
    name: str | None = None
    qualified_name: str | None = None
    parent: str | None = None
    kind: str | None = None
    parent_class: str | None = None
    enclosing_function: str | None = None
    docstring: str | None = None


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    scope: Scope
    method: Method


class Chunker:
    def __init__(self, file: SourceFile, max_tokens: int, overlap_tokens: int) -> None:
        if not 1 <= max_tokens <= MODEL_INPUT_LIMIT or not 0 <= overlap_tokens < max_tokens:
            raise ChunkBudgetError("Require 1–8192 max tokens and 0 <= overlap tokens < max tokens.")
        self.file = file
        self.source = file.content.encode("utf-8")
        extension = PurePosixPath(file.path).suffix.lower().removeprefix(".")
        self.language = LANGUAGES.get(extension, "text")
        try:
            self.encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)
        except (OSError, ValueError) as error:
            raise TokenizerUnavailable("The embedding model tokenizer could not be loaded.") from error
        self.max_tokens = max_tokens
        self.overlap = overlap_tokens
        self.module = Scope()
        self.symbol_ordinals: Counter[tuple[str | None, str, str]] = Counter()
        self.chunk_ordinals: Counter[str | None] = Counter()
        self.definition_ancestors: set[int] = set()
        self.line_starts = [0, *(i + 1 for i, byte in enumerate(self.source) if byte == 10)]

    def _header(self, scope: Scope) -> str:
        context = f"{self.file.path} ({self.language})"
        if scope.qualified_name:
            context += f"\nScope: {scope.qualified_name}"
        return context + "\n\n"

    def _input(self, scope: Scope, start: int, end: int) -> str:
        return self._header(scope) + self.source[start:end].decode("utf-8")

    def _count(self, text: str) -> int:
        return len(self.encoding.encode_ordinary(text))

    def _fits(self, scope: Scope, start: int, end: int, budget: int) -> bool:
        return self._count(self._input(scope, start, end)) <= budget

    def _budget(self, scope: Scope) -> int:
        # Reserve room for overlap, while giving short budgets a chance to fit source.
        return min(self.max_tokens, max(self.max_tokens - self.overlap, self._count(self._header(scope)) + 1))

    def _new_scope(self, parent: Scope, node: Node, name: str) -> Scope:
        key = (parent.symbol_id, node.type, name)
        ordinal = self.symbol_ordinals[key]
        self.symbol_ordinals[key] += 1
        symbol_id = _id("symbol", self.file.repository_id, self.file.path, *key, ordinal)
        qualified = f"{parent.qualified_name}.{name}" if parent.qualified_name else name
        return Scope(
            symbol_id=symbol_id,
            name=name,
            qualified_name=qualified,
            parent=parent.qualified_name,
            kind=node.type,
            parent_class=parent.qualified_name if parent.kind == "class_definition" else parent.parent_class,
            enclosing_function=(
                parent.qualified_name if parent.kind == "function_definition" else parent.enclosing_function
            ),
            docstring=definition_docstring(node, self.source),
        )

    def _mark_definition_ancestors(self, root: Node) -> None:
        pending = [root]
        while pending:
            node = pending.pop()
            if node.type in DEFINITION_TYPES:
                parent = node.parent
                while parent is not None and parent.id not in self.definition_ancestors:
                    self.definition_ancestors.add(parent.id)
                    parent = parent.parent
            pending.extend(reversed(node.named_children))

    def _start(self, node: Node, floor: int) -> int:
        # Keep the indentation with the statement it belongs to.
        line_start = self.line_starts[node.start_point.row]
        if line_start >= floor and not self.source[line_start:node.start_byte].strip(b" \t"):
            return line_start
        return node.start_byte

    def _syntax_spans(self, node: Node, start: int, end: int, scope: Scope, depth: int = 0) -> Iterator[Span]:
        if start == end:
            return

        enclosing_scope = scope
        definition = node
        if node.type == "decorated_definition":
            definition = node.child_by_field_name("definition") or node
        is_definition = definition.type in DEFINITION_TYPES
        if is_definition:
            name = definition_name(definition, self.source)
            if name is not None:
                scope = self._new_scope(scope, definition, name)
        has_nested_definitions = definition.id in self.definition_ancestors

        if not node.has_error and not has_nested_definitions:
            if is_definition:
                symbol_end = end if self._fits(scope, start, end, self.max_tokens) else node.end_byte
                if self._fits(scope, start, symbol_end, self.max_tokens):
                    yield Span(start, symbol_end, scope, "symbol")
                    if symbol_end < end:
                        yield Span(symbol_end, end, enclosing_scope, "syntax")
                    return
            if not is_definition and self._fits(scope, start, end, self._budget(scope)):
                yield Span(start, end, scope, "syntax")
                return

        if depth >= 100 or (node.is_error and not has_nested_definitions):
            yield Span(start, end, scope, "text")
            return
        damaged_header = node.is_error
        if is_definition:
            body = definition.child_by_field_name("body")
            children = [body] if body is not None else []
            damaged_header = any(child != body and child.has_error for child in definition.children)
        elif node.type in {"module", "block"} or node.is_error:
            children = node.named_children
        else:
            children = [
                child for child in node.named_children
                if child.type in SUITE_TYPES | DEFINITION_TYPES
                or child.type == "decorated_definition"
                or child.id in self.definition_ancestors
            ]
        children = [child for child in children if child.end_byte > child.start_byte]
        if not children:
            yield Span(start, end, scope, "text")
            return

        starts = [self._start(child, start) for child in children]
        if start < starts[0]:
            method: Method = "text" if damaged_header else "syntax"
            yield Span(start, starts[0], scope, method)
        for index, child in enumerate(children):
            child_end = starts[index + 1] if index + 1 < len(starts) else end
            yield from self._syntax_spans(child, starts[index], child_end, scope, depth + 1)

    def _token_boundaries(self, start: int, end: int) -> list[int]:
        tokens = self.encoding.encode_ordinary(self.source[start:end].decode("utf-8"))
        offset = start
        boundaries = [start]
        for token in tokens:
            offset += len(self.encoding.decode_single_token_bytes(token))
            if offset == end or self.source[offset] & 0xC0 != 0x80:
                boundaries.append(offset)
        return boundaries

    def _split_text(self, span: Span) -> Iterator[Span]:
        positions = self._token_boundaries(span.start, span.end)
        budget = self._budget(span.scope)
        start = span.start
        while start < span.end:
            next_boundary = bisect_right(positions, start)
            index = min(next_boundary + budget - 1, len(positions) - 1)
            while index >= next_boundary and not self._fits(span.scope, start, positions[index], budget):
                index -= 1
            if index >= next_boundary:
                end = positions[index]
            else:
                # A token may span several characters or end inside a UTF-8 character.
                end = start + 1
                while end < span.end and self.source[end] & 0xC0 == 0x80:
                    end += 1
                if not self._fits(span.scope, start, end, self.max_tokens):
                    raise ChunkBudgetError("The token budget cannot fit the file and scope header plus source.")
            yield Span(start, end, span.scope, "text")
            start = end

    def _pack(self, spans: Iterator[Span]) -> Iterator[Span]:
        pending = None
        for span in spans:
            if (
                pending is not None and pending.method == span.method == "syntax"
                and pending.scope == span.scope and pending.end == span.start
                and self._fits(span.scope, pending.start, span.end, self._budget(span.scope))
            ):
                pending = Span(pending.start, span.end, span.scope, "syntax")
                continue
            if pending is not None:
                yield pending
                pending = None
            if span.method == "symbol":
                yield span
            elif not self._fits(span.scope, span.start, span.end, self._budget(span.scope)):
                yield from self._split_text(span)
            else:
                pending = span
        if pending is not None:
            yield pending

    def _overlap_start(self, previous: Span | None, span: Span) -> int:
        if (
            not self.overlap or previous is None or previous.end != span.start
            or previous.scope != span.scope or "symbol" in {previous.method, span.method}
        ):
            return span.start
        positions = self._token_boundaries(previous.start, previous.end)
        for start in positions[max(0, len(positions) - 1 - self.overlap):]:
            if (
                self._count(self.source[start:span.start].decode("utf-8")) <= self.overlap
                and self._fits(span.scope, start, span.end, self.max_tokens)
            ):
                return start
        return span.start

    def _chunks(self, spans: Iterator[Span]) -> Iterator[CodeChunk]:
        previous = None
        for span in self._pack(spans):
            start = self._overlap_start(previous, span)
            previous = span
            scope = span.scope
            key = scope.symbol_id
            ordinal = self.chunk_ordinals[key]
            self.chunk_ordinals[key] += 1
            raw = self.source[start:span.end]
            payload = self._input(scope, start, span.end)
            yield CodeChunk(
                repository_id=self.file.repository_id,
                chunk_id=_id("chunk", self.file.repository_id, self.file.path, key, ordinal),
                symbol_id=scope.symbol_id,
                file_path=self.file.path,
                language=self.language,
                symbol_name=scope.name,
                qualified_name=scope.qualified_name,
                parent_scope=scope.parent,
                parent_class=scope.parent_class,
                enclosing_function=scope.enclosing_function,
                docstring=scope.docstring,
                start_line=bisect_right(self.line_starts, start),
                end_line=bisect_right(self.line_starts, span.end - 1),
                start_byte=start,
                end_byte=span.end,
                source_code=raw.decode("utf-8"),
                token_count=self._count(payload),
                content_hash=hashlib.sha256(raw).hexdigest(),
                chunking_method=span.method,
                embedding_input=payload,
            )

    def build(self) -> ChunkResult:
        status: ParseStatus = "unsupported"
        spans = iter([Span(0, len(self.source), self.module, "text")]) if self.source else iter(())
        if self.language == "python":
            try:
                root = parse_python(self.source).root_node
            except Exception:
                logger.exception("Could not parse %s for chunking", self.file.path)
                status = "parse_error"
            else:
                status = "partial" if root.has_error else "parsed"
                self._mark_definition_ancestors(root)
                spans = self._syntax_spans(root, 0, len(self.source), self.module)
        return ChunkResult(
            repository_id=self.file.repository_id,
            file_path=self.file.path,
            language=self.language,
            model=EMBEDDING_MODEL,
            tokenizer=self.encoding.name,
            max_tokens=self.max_tokens,
            overlap_tokens=self.overlap,
            parse_status=status,
            chunks=list(self._chunks(spans)),
        )


def chunk_source(file: SourceFile, max_tokens: int = 512, overlap_tokens: int = 0) -> ChunkResult:
    return Chunker(file, max_tokens, overlap_tokens).build()
