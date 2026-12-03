import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from app.source import MAX_SOURCE_BYTES, parse_extensions, read_source_file
from app.traversal import list_repository_files


REPOSITORY_ID = "b" * 16


class SourceTests(unittest.TestCase):
    def test_filter_applies_before_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "a.txt").write_text("notes")
            (root / "b.py").write_text("print('hello')")
            (root / "c.py").write_text("print('again')")

            result = list_repository_files(storage, REPOSITORY_ID, 1, parse_extensions("py"))

            self.assertEqual(result.files, ["b.py"])
            self.assertEqual(result.filter_extensions, [".py"])
            self.assertTrue(result.truncated)

    def test_reads_one_text_file_with_relative_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            (root / "src").mkdir(parents=True)
            (root / "src" / "main.py").write_bytes(b"print('hello')\n")

            result = read_source_file(storage, REPOSITORY_ID, "src/main.py")

            self.assertEqual(result.path, "src/main.py")
            self.assertEqual(result.content, "print('hello')\n")
            self.assertEqual(result.size_bytes, len(result.content.encode("utf-8")))

    def test_rejects_paths_outside_the_visible_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            (root / ".git").mkdir(parents=True)
            (root / ".git" / "config").write_text("hidden")

            for path, expected_status in (
                ("../secret.txt", 422),
                ("C:\\secret.txt", 422),
                (".git/config", 404),
                (".GIT/config", 404),
            ):
                with self.subTest(path=path), self.assertRaises(HTTPException) as raised:
                    read_source_file(storage, REPOSITORY_ID, path)
                self.assertEqual(raised.exception.status_code, expected_status)

    def test_rejects_large_and_binary_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "large.py").write_bytes(b"a" * (MAX_SOURCE_BYTES + 1))
            (root / "binary.py").write_bytes(b"\x00binary")

            for path, expected_status in (("large.py", 413), ("binary.py", 415)):
                with self.subTest(path=path), self.assertRaises(HTTPException) as raised:
                    read_source_file(storage, REPOSITORY_ID, path)
                self.assertEqual(raised.exception.status_code, expected_status)


if __name__ == "__main__":
    unittest.main()
