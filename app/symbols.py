"""Extract Python definitions and imports from the Tree-sitter CST."""

from ast import literal_eval
from inspect import cleandoc
from typing import Literal

from pydantic import BaseModel
from tree_sitter import Node

from app.ast_analysis import ImportInfo
from app.cst_analysis import parse_python


DEFINITION_TYPES = {"class_definition", "function_definition"}


class IndexedSymbol(BaseModel):
    kind: Literal["class", "function"]
    name: str
    qualified_name: str
    line_start: int
    line_end: int
    is_async: bool = False
    signature: str | None = None
    bases: list[str] | None = None
    decorators: list[str] | None = None
    docstring: str | None = None


def _text(node: Node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8")


def definition_docstring(definition: Node, source: bytes) -> str | None:
    body = definition.child_by_field_name("body")
    if body is None:
        return None
    node = next((child for child in body.named_children if not child.is_extra), None)
    while node is not None and node.type in {"expression_statement", "parenthesized_expression"}:
        children = [child for child in node.named_children if not child.is_extra]
        node = children[0] if len(children) == 1 else None
    if node is None or node.type not in {"string", "concatenated_string"}:
        return None
    try:
        # Tree-sitter identifies the literal. Python decodes escapes and adjacent strings.
        value = literal_eval(f"({_text(node, source)})")
    except (SyntaxError, ValueError, RecursionError):
        return None
    return cleandoc(value) if isinstance(value, str) else None


def definition_name(node: Node, source: bytes) -> str | None:
    name_node = node.child_by_field_name("name")
    if name_node is None or name_node.is_missing:
        return None
    return _text(name_node, source)


def _extract_definition(node: Node, source: bytes, scope: tuple[str, ...]) -> IndexedSymbol | None:
    name = definition_name(node, source)
    if name is None:
        return None
    is_class = node.type == "class_definition"
    symbol = IndexedSymbol(
        kind="class" if is_class else "function",
        name=name,
        qualified_name=".".join((*scope, name)),
        line_start=node.start_point.row + 1,
        line_end=node.end_point.row + 1,
        is_async=any(child.type == "async" for child in node.children),
    )
    parent = node.parent
    decorated = parent is not None and parent.type == "decorated_definition"
    if node.has_error or (decorated and parent.has_error):
        return symbol

    symbol.decorators = []
    if decorated:
        symbol.decorators = [
            _text(child, source).removeprefix("@").strip()
            for child in parent.named_children
            if child.type == "decorator"
        ]
    symbol.docstring = definition_docstring(node, source)
    if is_class:
        arguments = node.child_by_field_name("superclasses")
        symbol.bases = [] if arguments is None else [
            _text(child, source)
            for child in arguments.named_children
            if not child.is_extra and child.type not in {"keyword_argument", "dictionary_splat"}
        ]
    else:
        parameters = node.child_by_field_name("parameters")
        if parameters is not None:
            name_node = node.child_by_field_name("name")
            symbol.signature = source[name_node.start_byte:parameters.end_byte].decode("utf-8")
            returns = node.child_by_field_name("return_type")
            if returns is not None:
                symbol.signature += f" -> {_text(returns, source)}"
    return symbol


def extract_python_symbols(content: str) -> tuple[list[IndexedSymbol], list[ImportInfo], str | None]:
    source = content.encode("utf-8")
    tree = parse_python(source)

    symbols: list[IndexedSymbol] = []
    imports: list[ImportInfo] = []
    error = None
    pending = [(tree.root_node, ())]
    while pending:
        node, scope = pending.pop()
        if error is None and (node.is_error or node.is_missing):
            error = f"Python syntax error on line {node.start_point.row + 1}"
        if node.type in DEFINITION_TYPES:
            symbol = _extract_definition(node, source, scope)
            if symbol is not None:
                symbols.append(symbol)
                scope = (*scope, symbol.name)
        elif node.type in {"import_statement", "import_from_statement", "future_import_statement"}:
            imports.append(ImportInfo(statement=_text(node, source), line=node.start_point.row + 1))

        # Missing punctuation can be anonymous and is needed for error locations.
        children = node.children if error is None and node.has_error else node.named_children
        pending.extend((child, scope) for child in reversed(children))

    if error is None and tree.root_node.has_error:
        error = "Python syntax error"
    return symbols, imports, error
