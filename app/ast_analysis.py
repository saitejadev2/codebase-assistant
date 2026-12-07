"""Summarize the structure of one Python source file using its AST."""

import ast
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel

from app.source import read_source_file


class FunctionInfo(BaseModel):
    name: str
    qualified_name: str
    line_start: int
    line_end: int
    is_async: bool
    signature: str
    decorators: list[str]
    docstring: str | None


class ClassInfo(BaseModel):
    name: str
    qualified_name: str
    line_start: int
    line_end: int
    bases: list[str]
    decorators: list[str]
    docstring: str | None


class ImportInfo(BaseModel):
    statement: str
    line: int


class AstSummary(BaseModel):
    repository_id: str
    path: str
    functions: list[FunctionInfo]
    classes: list[ClassInfo]
    imports: list[ImportInfo]


class StructureVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.functions: list[FunctionInfo] = []
        self.classes: list[ClassInfo] = []
        self.imports: list[ImportInfo] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualified_name = ".".join([*self.scope, node.name])
        self.classes.append(
            ClassInfo(
                name=node.name,
                qualified_name=qualified_name,
                line_start=node.lineno,
                line_end=node.end_lineno or node.lineno,
                bases=[ast.unparse(base) for base in node.bases],
                decorators=[ast.unparse(decorator) for decorator in node.decorator_list],
                docstring=ast.get_docstring(node),
            )
        )
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node, is_async=True)

    def _visit_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool
    ) -> None:
        qualified_name = ".".join([*self.scope, node.name])
        type_parameters = getattr(node, "type_params", [])
        name = node.name
        if type_parameters:
            name += "[" + ", ".join(ast.unparse(param) for param in type_parameters) + "]"
        signature = f"{name}({ast.unparse(node.args)})"
        if node.returns is not None:
            signature += f" -> {ast.unparse(node.returns)}"
        self.functions.append(
            FunctionInfo(
                name=node.name,
                qualified_name=qualified_name,
                line_start=node.lineno,
                line_end=node.end_lineno or node.lineno,
                is_async=is_async,
                signature=signature,
                decorators=[ast.unparse(decorator) for decorator in node.decorator_list],
                docstring=ast.get_docstring(node),
            )
        )
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(ImportInfo(statement=ast.unparse(node), line=node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.imports.append(ImportInfo(statement=ast.unparse(node), line=node.lineno))


def analyze_python_file(storage_root: Path, repository_id: str, path: str) -> AstSummary:
    if Path(path).suffix.lower() != ".py":
        raise HTTPException(status_code=415, detail="AST analysis currently supports .py files only")

    source = read_source_file(storage_root, repository_id, path)
    try:
        tree = ast.parse(source.content, filename=path)
        visitor = StructureVisitor()
        visitor.visit(tree)
    except SyntaxError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Python syntax error",
                "line": error.lineno,
                "column": error.offset,
                "description": error.msg,
            },
        ) from None
    except RecursionError:
        raise HTTPException(status_code=422, detail="Python syntax is too deeply nested") from None

    return AstSummary(
        repository_id=repository_id,
        path=path,
        functions=visitor.functions,
        classes=visitor.classes,
        imports=visitor.imports,
    )
