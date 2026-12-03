import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.repositories import clone_repository, parse_github_url


class RepositoryTests(unittest.TestCase):
    def test_only_github_https_repository_urls_are_accepted(self) -> None:
        self.assertEqual(
            parse_github_url("https://github.com/example/project.git"),
            ("example", "project"),
        )
        for url in (
            "http://github.com/example/project",
            "https://example.com/example/project",
            "https://github.com/example/project/tree/main",
            "https://github.com/example/../project",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                parse_github_url(url)

    def test_concurrent_requests_reuse_one_completed_clone(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage_root = Path(temporary)

            def fake_git(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                time.sleep(0.05)
                (Path(command[-1]) / ".git").mkdir(parents=True)
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("app.repositories.subprocess.run", side_effect=fake_git) as git:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(clone_repository, "https://github.com/example/project", storage_root)
                        for _ in range(2)
                    ]
                    results = [future.result() for future in futures]

            self.assertEqual(git.call_count, 1)
            self.assertEqual({result.status for result in results}, {"cloned", "reused"})
            self.assertEqual(results[0].repository_id, results[1].repository_id)

    def test_second_request_reports_existing_clone_without_running_git(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            storage_root = Path(temporary)

            def fake_git(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
                Path(command[-1]).mkdir(parents=True)
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch("app.repositories.subprocess.run", side_effect=fake_git) as git:
                first = clone_repository("https://github.com/example/project", storage_root)
                second = clone_repository("https://github.com/example/project", storage_root)

            self.assertEqual(git.call_count, 1)
            self.assertEqual(first.status, "cloned")
            self.assertEqual(second.status, "reused")
            self.assertIn("already cloned", second.message)
            self.assertEqual(first.repository_id, second.repository_id)

    def test_git_failure_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            failed = subprocess.CompletedProcess(["git"], 128, "", "repository not found")
            with patch("app.repositories.subprocess.run", return_value=failed):
                with self.assertRaises(HTTPException) as raised:
                    clone_repository("https://github.com/example/project", Path(temporary))
            self.assertEqual(raised.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()
