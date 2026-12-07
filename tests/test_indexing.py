import hashlib
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.ast_analysis import analyze_python_file
from app.indexing import _analyze, get_index, refresh_index
from app.traversal import FileList, SkippedPath


REPOSITORY_ID = "e" * 16


class IndexingTests(unittest.TestCase):
    def test_existing_index_gains_symbol_details_on_regular_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            index_root.mkdir()
            source = (
                b"@register\nclass Service(Base[int]):\n"
                b'    """Handles requests."""\n'
                b"    @logged()\n"
                b"    async def run(self, /, *, retry: bool = False) -> int:\n"
                b'        """Run the service."""\n'
                b"        return 1\n"
            )
            (root / "main.py").write_bytes(source)
            database = index_root / f"{REPOSITORY_ID}.sqlite3"
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(
                    """CREATE TABLE files (
                        path TEXT PRIMARY KEY, content_hash TEXT, status TEXT NOT NULL,
                        error TEXT, symbols_json TEXT NOT NULL, imports_json TEXT NOT NULL,
                        indexed_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "INSERT INTO files VALUES (?, ?, 'parsed', NULL, ?, '[]', 'old')",
                    (
                        "main.py",
                        hashlib.sha256(source).hexdigest(),
                        '[{"kind":"class","name":"Service","qualified_name":"Service",'
                        '"line_start":2,"line_end":7}]',
                    ),
                )
                connection.commit()

            old_class = get_index(storage, index_root, REPOSITORY_ID, 10, 0).files[0].symbols[0]
            self.assertIsNone(old_class.bases)
            self.assertEqual(refresh_index(storage, index_root, REPOSITORY_ID).updated, 1)
            new_class, method = get_index(
                storage, index_root, REPOSITORY_ID, 10, 0
            ).files[0].symbols
            self.assertEqual(new_class.bases, ["Base[int]"])
            self.assertEqual(new_class.decorators, ["register"])
            self.assertEqual(new_class.docstring, "Handles requests.")
            self.assertEqual(method.qualified_name, "Service.run")
            self.assertEqual(method.signature, "run(self, /, *, retry: bool = False) -> int")
            self.assertEqual(method.decorators, ["logged()"])
            self.assertEqual(method.docstring, "Run the service.")
            self.assertTrue(method.is_async)
            summary = analyze_python_file(storage, REPOSITORY_ID, "main.py")
            self.assertEqual(summary.functions[0].qualified_name, method.qualified_name)
            self.assertEqual(refresh_index(storage, index_root, REPOSITORY_ID).unchanged, 1)

    def test_refresh_reparses_only_changed_files_and_removes_deleted_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "a.py").write_bytes(b"def first():\n    return 1\n")
            (root / "b.py").write_bytes(b"import os\n")
            (root / "c.js").write_bytes(b"const x = 1;\n")

            first = refresh_index(storage, index_root, REPOSITORY_ID)
            self.assertEqual((first.added, first.updated, first.total), (3, 0, 3))
            self.assertEqual(first.unsupported, 1)

            with patch("app.indexing._analyze", wraps=_analyze) as analyze:
                second = refresh_index(storage, index_root, REPOSITORY_ID)
                self.assertEqual(second.unchanged, 3)
                analyze.assert_not_called()

                (root / "a.py").write_bytes(b"def changed():\n    return 2\n")
                third = refresh_index(storage, index_root, REPOSITORY_ID)
                self.assertEqual((third.updated, third.unchanged), (1, 2))
                self.assertEqual(analyze.call_count, 1)

            (root / "b.py").unlink()
            fourth = refresh_index(storage, index_root, REPOSITORY_ID)
            self.assertEqual((fourth.removed, fourth.total), (1, 2))
            snapshot = get_index(storage, index_root, REPOSITORY_ID, limit=10, offset=0)
            self.assertEqual([item.path for item in snapshot.files], ["a.py", "c.js"])
            self.assertEqual(snapshot.files[0].symbols[0].name, "changed")

    def test_extracts_cst_fields_with_python_docstring_rules(self) -> None:
        status, error, symbols, imports = _analyze(
            "from __future__ import annotations\n"
            "class Café(Base, metaclass=Meta):\n"
            "    # A comment may precede a docstring.\n"
            "    ('First ' 'second')\n"
            "    def run(self) -> str:\n"
            "        f'not a docstring'\n"
            "        return 'ok'\n",
            "example.py",
        )
        self.assertEqual((status, error), ("parsed", None))
        self.assertEqual(imports[0].statement, "from __future__ import annotations")
        self.assertEqual(symbols[0].bases, ["Base"])
        self.assertEqual(symbols[0].docstring, "First second")
        self.assertEqual(symbols[1].qualified_name, "Café.run")
        self.assertIsNone(symbols[1].docstring)

    def test_syntax_error_keeps_intact_details_and_other_files_continue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "broken.py").write_bytes(
                b"def good():\n    return 1\ndef broken(:\n    pass\n"
            )
            (root / "healthy.py").write_bytes(b"class Healthy:\n    pass\n")

            result = refresh_index(storage, index_root, REPOSITORY_ID)
            snapshot = get_index(storage, index_root, REPOSITORY_ID, limit=10, offset=0)
            by_path = {item.path: item for item in snapshot.files}

            self.assertEqual(result.failed, 1)
            self.assertEqual(by_path["healthy.py"].status, "parsed")
            self.assertEqual(by_path["broken.py"].status, "partial")
            self.assertIn("line 3", by_path["broken.py"].error)
            symbols = {symbol.name: symbol for symbol in by_path["broken.py"].symbols}
            self.assertEqual(symbols["good"].signature, "good()")
            self.assertIsNone(symbols["broken"].signature)
            self.assertIsNone(symbols["broken"].decorators)

    def test_read_error_does_not_stop_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "binary.py").write_bytes(b"\0not text")
            (root / "healthy.py").write_bytes(b"x = 1\n")

            result = refresh_index(storage, index_root, REPOSITORY_ID)
            snapshot = get_index(storage, index_root, REPOSITORY_ID, limit=10, offset=0)
            by_path = {item.path: item for item in snapshot.files}

            self.assertEqual(result.failed, 1)
            self.assertEqual(by_path["binary.py"].status, "read_error")
            self.assertIsNone(by_path["binary.py"].content_hash)
            self.assertEqual(by_path["healthy.py"].status, "parsed")

    def test_incomplete_scan_preserves_unseen_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 2\n")
            refresh_index(storage, index_root, REPOSITORY_ID)

            partial_scan = FileList(
                repository_id=REPOSITORY_ID,
                files=["a.py"],
                ignored_directories=[],
                skipped=[SkippedPath(path="b.py", reason="Access denied")],
                truncated=False,
                incomplete=True,
            )
            with patch("app.indexing.list_repository_files", return_value=partial_scan):
                result = refresh_index(storage, index_root, REPOSITORY_ID)

            self.assertTrue(result.scan_incomplete)
            self.assertEqual(result.removed, 0)
            self.assertEqual(result.total, 2)

    def test_transient_parser_error_is_retried_on_next_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "main.py").write_bytes(b"def run():\n    return 1\n")

            with patch(
                "app.indexing._analyze",
                return_value=("parse_error", "Temporary parser failure", [], []),
            ):
                first = refresh_index(storage, index_root, REPOSITORY_ID)
            self.assertEqual(first.failed, 1)

            with patch("app.indexing._analyze", wraps=_analyze) as analyze:
                second = refresh_index(storage, index_root, REPOSITORY_ID)
                analyze.assert_called_once()
            self.assertEqual(second.failed, 0)
            self.assertEqual(second.updated, 1)

    def test_unexpected_parser_exception_does_not_stop_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "a.py").write_bytes(b"a = 1\n")
            (root / "b.py").write_bytes(b"b = 2\n")

            def sometimes_fail(content: str, path: str):
                if path == "a.py":
                    raise RuntimeError("parser crashed")
                return _analyze(content, path)

            with patch("app.indexing._analyze", side_effect=sometimes_fail):
                result = refresh_index(storage, index_root, REPOSITORY_ID)
            snapshot = get_index(storage, index_root, REPOSITORY_ID, 10, 0)
            by_path = {item.path: item for item in snapshot.files}

            self.assertEqual(result.failed, 1)
            self.assertEqual(by_path["a.py"].status, "parse_error")
            self.assertEqual(by_path["b.py"].status, "parsed")

    def test_concurrent_refreshes_share_a_valid_database(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            index_root = base / "indexes"
            root = storage / REPOSITORY_ID
            root.mkdir(parents=True)
            (root / "main.py").write_bytes(b"def run():\n    return 1\n")

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(
                    lambda _: refresh_index(storage, index_root, REPOSITORY_ID), range(2)
                ))

            self.assertEqual(sorted(result.added for result in results), [0, 1])
            self.assertEqual(get_index(storage, index_root, REPOSITORY_ID, 10, 0).total, 1)

    def test_missing_index_returns_404(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            storage = base / "repositories"
            (storage / REPOSITORY_ID).mkdir(parents=True)
            with self.assertRaises(HTTPException) as raised:
                get_index(storage, base / "indexes", REPOSITORY_ID, 10, 0)
            self.assertEqual(raised.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
