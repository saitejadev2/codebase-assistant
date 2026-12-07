import hashlib
import unittest
from unittest.mock import patch

import tiktoken

from app.chunking import ChunkBudgetError, chunk_source
from app.source import SourceFile


def source_file(content: str, path: str = "src/demo.py") -> SourceFile:
    return SourceFile(
        repository_id="a" * 16, path=path, content=content,
        size_bytes=len(content.encode("utf-8")),
    )


class ChunkingTests(unittest.TestCase):
    def assert_coverage(self, content, result):
        raw = content.encode("utf-8")
        encoding = tiktoken.get_encoding(result.tokenizer)
        end = 0
        ids = set()
        for chunk in result.chunks:
            self.assertLessEqual(chunk.start_byte, end)
            if result.overlap_tokens == 0:
                self.assertEqual(chunk.start_byte, end)
            self.assertGreater(chunk.end_byte, end)
            self.assertEqual(chunk.source_code.encode("utf-8"), raw[chunk.start_byte:chunk.end_byte])
            self.assertEqual(chunk.content_hash, hashlib.sha256(chunk.source_code.encode()).hexdigest())
            self.assertEqual(chunk.token_count, len(encoding.encode_ordinary(chunk.embedding_input)))
            self.assertLessEqual(chunk.token_count, result.max_tokens)
            self.assertTrue(chunk.embedding_input.endswith(chunk.source_code))
            self.assertEqual(chunk.start_line, raw[:chunk.start_byte].count(b"\n") + 1)
            self.assertEqual(chunk.end_line, raw[:chunk.end_byte - 1].count(b"\n") + 1)
            self.assertNotIn(chunk.chunk_id, ids)
            ids.add(chunk.chunk_id)
            end = chunk.end_byte
        self.assertEqual(end, len(raw))

    def test_small_functions_and_module_context_have_complete_coverage(self):
        content = (
            '"""Module docs."""\r\nimport os\r\nVALUE = 3\r\n\r\n'
            '@cached\r\ndef first():\r\n    return VALUE\r\n'
            'def second():\r\n    return 2\r\n'
        )
        result = chunk_source(source_file(content), 80, 8)
        self.assert_coverage(content, result)
        self.assertEqual([item.symbol_name for item in result.chunks], [None, "first", "second"])
        self.assertEqual([item.chunking_method for item in result.chunks], ["syntax", "symbol", "symbol"])
        self.assertTrue(result.chunks[1].source_code.startswith("@cached"))
        self.assertEqual(result.chunks[0].end_byte, result.chunks[1].start_byte)
        self.assertEqual(result.chunks[1].end_byte, result.chunks[2].start_byte)

    def test_oversized_function_splits_by_suites_and_statements_with_overlap(self):
        content = "def large(values):\n    for item in values:\n        if item:\n" + "".join(
            f"            print('statement number {i}', item)\n" for i in range(30)
        )
        result = chunk_source(source_file(content), 66, 6)
        self.assert_coverage(content, result)
        self.assertGreater(len(result.chunks), 2)
        self.assertTrue(all(chunk.chunking_method == "syntax" for chunk in result.chunks))
        self.assertTrue(all(chunk.qualified_name == "large" for chunk in result.chunks))
        self.assertTrue(any(
            current.start_byte < previous.end_byte
            for previous, current in zip(result.chunks, result.chunks[1:])
        ))

    def test_large_class_and_nested_scopes_do_not_duplicate_methods(self):
        content = 'class Outer:\n    """Outer docs."""\n    CONST = 1\n' + "".join(
            f"    def method_{i}(self):\n        return {i}\n" for i in range(20)
        ) + (
            "    def wrapper(self):\n"
            "        class Inner:\n"
            "            def work(self):\n"
            "                return 1\n"
            "        return Inner()\n"
        )
        result = chunk_source(source_file(content), 90)
        self.assert_coverage(content, result)
        method = next(chunk for chunk in result.chunks if chunk.qualified_name == "Outer.method_18")
        self.assertEqual((method.chunking_method, method.parent_class), ("symbol", "Outer"))
        nested = next(chunk for chunk in result.chunks if chunk.symbol_name == "work")
        self.assertEqual(nested.parent_scope, "Outer.wrapper.Inner")
        self.assertEqual(nested.parent_class, "Outer.wrapper.Inner")
        self.assertEqual(nested.enclosing_function, "Outer.wrapper")
        self.assertTrue(any(chunk.symbol_name == "Outer" and "CONST" in chunk.source_code
                            for chunk in result.chunks))

    def test_duplicate_names_have_distinct_stable_ids_after_unrelated_insertions(self):
        content = "def repeat():\n    return 1\ndef repeat():\n    return 2\n"
        original = chunk_source(source_file(content)).chunks
        new = chunk_source(source_file("# unrelated\nextra = 2\n" + content)).chunks
        old_symbols = [chunk for chunk in original if chunk.symbol_id]
        new_symbols = [chunk for chunk in new if chunk.symbol_id]
        self.assertEqual(len({chunk.symbol_id for chunk in old_symbols}), 2)
        self.assertEqual([chunk.symbol_id for chunk in old_symbols], [chunk.symbol_id for chunk in new_symbols])
        self.assertEqual([chunk.chunk_id for chunk in old_symbols], [chunk.chunk_id for chunk in new_symbols])
        edited = chunk_source(source_file(content.replace("return 1", "return 3"))).chunks[0]
        self.assertEqual(edited.chunk_id, old_symbols[0].chunk_id)
        self.assertNotEqual(edited.content_hash, old_symbols[0].content_hash)

    def test_text_fallback_preserves_unicode_and_enforces_budget(self):
        content = "const message = '" + "漢🙂 <|endoftext|> café " * 60 + "';\n"
        result = chunk_source(source_file(content, "demo.js"), 32, 4)
        self.assertEqual((result.language, result.parse_status), ("javascript", "unsupported"))
        self.assert_coverage(content, result)
        self.assertTrue(all(chunk.chunking_method == "text" for chunk in result.chunks))
        self.assertGreater(len(result.chunks), 2)
        self.assertLess(result.chunks[1].start_byte, result.chunks[0].end_byte)
        with self.assertRaises(ChunkBudgetError):
            chunk_source(source_file(content), 1)
        with self.assertRaises(ChunkBudgetError):
            chunk_source(source_file(content), 8193)

    def test_oversized_python_leaf_uses_text_fallback(self):
        content = "def demo():\n    return '" + "漢🙂 words " * 80 + "'\n"
        result = chunk_source(source_file(content), 46)
        self.assert_coverage(content, result)
        self.assertTrue(any(chunk.chunking_method == "text" for chunk in result.chunks))
        self.assertTrue(all(chunk.symbol_name == "demo" for chunk in result.chunks))

    def test_parse_recovery_keeps_intact_symbols_and_covers_broken_source(self):
        content = "def broken(:\n    pass\n\ndef healthy():\n    return 2\n"
        result = chunk_source(source_file(content), 64)
        self.assertEqual(result.parse_status, "partial")
        self.assert_coverage(content, result)
        healthy = next(chunk for chunk in result.chunks if chunk.symbol_name == "healthy")
        self.assertEqual(healthy.chunking_method, "symbol")
        self.assertTrue(any(chunk.chunking_method == "text" for chunk in result.chunks))

    def test_parser_failure_falls_back_for_one_file(self):
        content = "def valid():\n    return 2\n"
        with self.assertLogs("app.chunking", level="ERROR"):
            with patch("app.chunking.parse_python", side_effect=RuntimeError("parser failed")):
                result = chunk_source(source_file(content), 40)
        self.assertEqual(result.parse_status, "parse_error")
        self.assert_coverage(content, result)
        self.assertEqual(chunk_source(source_file(content)).parse_status, "parsed")
