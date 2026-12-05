import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from app.ast_analysis import analyze_python_file


REPOSITORY_ID = "c" * 16


class AstAnalysisTests(unittest.TestCase):
    def test_summarizes_nested_python_structure_without_running_code(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "module.py").write_bytes(
                b"import os\n"
                b"from pathlib import Path\n"
                b"class Worker:\n"
                b"    async def run(self):\n"
                b"        def helper():\n"
                b"            return 1\n"
                b"        return helper()\n"
                b"raise RuntimeError('must not execute')\n"
            )

            result = analyze_python_file(storage, REPOSITORY_ID, "module.py")

            self.assertEqual([item.qualified_name for item in result.classes], ["Worker"])
            self.assertEqual(
                [item.qualified_name for item in result.functions],
                ["Worker.run", "Worker.run.helper"],
            )
            self.assertTrue(result.functions[0].is_async)
            self.assertEqual(result.functions[0].line_start, 4)
            self.assertEqual(result.functions[0].line_end, 7)
            self.assertEqual(
                [item.statement for item in result.imports],
                ["import os", "from pathlib import Path"],
            )

    def test_syntax_error_reports_location(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            root = storage / REPOSITORY_ID
            root.mkdir()
            (root / "broken.py").write_bytes(b"def broken(:\n    pass\n")

            with self.assertRaises(HTTPException) as raised:
                analyze_python_file(storage, REPOSITORY_ID, "broken.py")

            self.assertEqual(raised.exception.status_code, 422)
            self.assertEqual(raised.exception.detail["line"], 1)

    def test_other_languages_are_not_parsed_as_python(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage = Path(temporary)
            (storage / REPOSITORY_ID).mkdir()
            with self.assertRaises(HTTPException) as raised:
                analyze_python_file(storage, REPOSITORY_ID, "main.ts")
            self.assertEqual(raised.exception.status_code, 415)


if __name__ == "__main__":
    unittest.main()
