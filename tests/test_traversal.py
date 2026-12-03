import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from app.traversal import list_repository_files


REPOSITORY_ID = "a" * 16


class TraversalTests(unittest.TestCase):
    def test_lists_relative_files_and_ignores_generated_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            (root / "src").mkdir(parents=True)
            (root / "src" / "main.py").write_text("print('hello')")
            (root / "README.md").write_text("Example")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("git metadata")

            result = list_repository_files(storage, REPOSITORY_ID, limit=10)

            self.assertEqual(result.files, ["README.md", "src/main.py"])
            self.assertEqual(result.ignored_directories, [".git"])
            self.assertFalse(result.incomplete)

    def test_limit_marks_result_as_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "a.py").write_text("a")
            (root / "b.py").write_text("b")

            result = list_repository_files(storage, REPOSITORY_ID, limit=1)

            self.assertEqual(result.files, ["a.py"])
            self.assertTrue(result.truncated)
            self.assertTrue(result.incomplete)

    def test_invalid_or_missing_repository_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            with self.assertRaises(HTTPException) as invalid:
                list_repository_files(storage, "../outside", limit=10)
            self.assertEqual(invalid.exception.status_code, 422)

            with self.assertRaises(HTTPException) as missing:
                list_repository_files(storage, REPOSITORY_ID, limit=10)
            self.assertEqual(missing.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
