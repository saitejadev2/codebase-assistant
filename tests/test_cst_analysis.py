import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import HTTPException

from app.cst_analysis import analyze_python_cst


REPOSITORY_ID = "d" * 16


class CstAnalysisTests(unittest.TestCase):
    def test_returns_named_and_punctuation_nodes_with_parent_links(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            source = b"def greet(name):\n    return name\n# note\n"
            (root / "module.py").write_bytes(source)

            result = analyze_python_cst(storage, REPOSITORY_ID, "module.py", 100)

            self.assertFalse(result.has_errors)
            self.assertFalse(result.truncated)
            self.assertEqual(result.nodes[0].type, "module")
            self.assertEqual(result.nodes[0].end_byte, len(source))
            self.assertIn("function_definition", [node.type for node in result.nodes])
            self.assertIn("def", [node.type for node in result.nodes if not node.is_named])
            self.assertIn("comment", [node.type for node in result.nodes])
            self.assertTrue(all(
                node.parent_index is None or node.parent_index < node.index
                for node in result.nodes
            ))

    def test_incomplete_code_returns_error_markers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "broken.py").write_bytes(b"def broken(:\n    pass\n")

            result = analyze_python_cst(storage, REPOSITORY_ID, "broken.py", 100)

            self.assertTrue(result.has_errors)
            self.assertTrue(any(node.is_error or node.is_missing for node in result.nodes))

    def test_node_limit_marks_result_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "module.py").write_bytes(b"x = 1\ny = 2\n")

            result = analyze_python_cst(storage, REPOSITORY_ID, "module.py", 3)

            self.assertEqual(len(result.nodes), 3)
            self.assertTrue(result.truncated)

    def test_concurrent_requests_use_independent_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "module.py").write_bytes(b"def run():\n    return 1\n")

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(
                    lambda _: analyze_python_cst(storage, REPOSITORY_ID, "module.py", 100),
                    range(8),
                ))

            self.assertTrue(all(not result.has_errors for result in results))

    def test_other_languages_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            (storage / REPOSITORY_ID).mkdir()
            with self.assertRaises(HTTPException) as raised:
                analyze_python_cst(storage, REPOSITORY_ID, "main.ts", 100)
            self.assertEqual(raised.exception.status_code, 415)


if __name__ == "__main__":
    unittest.main()
