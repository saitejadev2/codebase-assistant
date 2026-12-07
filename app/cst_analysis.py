"""Expose a bounded Tree-sitter concrete syntax tree for one Python file."""

from pathlib import Path
from typing import Literal

import tree_sitter_python
from fastapi import HTTPException
from pydantic import BaseModel
from tree_sitter import Language, Parser, Tree

from app.source import read_source_file


PYTHON_LANGUAGE = Language(tree_sitter_python.language())


def parse_python(source: bytes) -> Tree:
    tree = Parser(PYTHON_LANGUAGE).parse(source)
    if tree is None:
        raise RuntimeError("Tree-sitter did not return a tree")
    return tree


class CstNode(BaseModel):
    index: int
    parent_index: int | None
    depth: int
    type: str
    field_name: str | None
    is_named: bool
    is_error: bool
    is_missing: bool
    start_byte: int
    end_byte: int
    start_line: int
    start_column: int
    end_line: int
    end_column: int


class CstResult(BaseModel):
    repository_id: str
    path: str
    language: Literal["python"]
    has_errors: bool
    nodes: list[CstNode]
    truncated: bool


def analyze_python_cst(
    storage_root: Path, repository_id: str, path: str, limit: int
) -> CstResult:
    if Path(path).suffix.lower() != ".py":
        raise HTTPException(status_code=415, detail="CST analysis currently supports .py files only")

    source = read_source_file(storage_root, repository_id, path)
    try:
        tree = parse_python(source.content.encode("utf-8"))
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Tree-sitter could not parse the file") from None

    nodes: list[CstNode] = []
    pending = [(tree.root_node, None, 0, None)]
    while pending and len(nodes) < limit:
        node, parent_index, depth, field_name = pending.pop()
        index = len(nodes)
        nodes.append(
            CstNode(
                index=index,
                parent_index=parent_index,
                depth=depth,
                type=node.type,
                field_name=field_name,
                is_named=node.is_named,
                is_error=node.is_error,
                is_missing=node.is_missing,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                start_line=node.start_point.row + 1,
                start_column=node.start_point.column,
                end_line=node.end_point.row + 1,
                end_column=node.end_point.column,
            )
        )
        children = node.children
        for child_index in range(len(children) - 1, -1, -1):
            pending.append(
                (
                    children[child_index],
                    index,
                    depth + 1,
                    node.field_name_for_child(child_index),
                )
            )

    return CstResult(
        repository_id=repository_id,
        path=path,
        language="python",
        has_errors=tree.root_node.has_error,
        nodes=nodes,
        truncated=bool(pending),
    )
