"""Git 摘要只读、分组和异常处理的离线测试。"""

import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import progress_git


class GitFeedTests(unittest.TestCase):
    def read(self, log="", status=""):
        with patch.object(progress_git, "_git", side_effect=[log, status]):
            return progress_git.snapshot(Path("."))

    def test_preserves_commit_order_and_handles_untagged_subject(self):
        date = "2026-12-19T17:53:38+08:00"
        log = "\0".join(["a" * 40, date, "[DL26-PROJECT-M004] 完成检查",
                         "b" * 40, date, "补充说明", ""])
        result = self.read(log)
        self.assertEqual(result["commits"], [
            {"sha": "a" * 40, "at": date, "title": "完成检查", "label": "M004"},
            {"sha": "b" * 40, "at": date, "title": "补充说明", "label": ""},
        ])
        self.assertEqual(result["groups"], [])
        self.assertEqual(result["pending"], 0)

    def test_counts_rename_once_and_groups_without_filenames(self):
        status = ("R  assignments/HW01/new name\0docs/old name\0"
                  "MM assignments/HW01/note.md\0?? tests/a\nb.py\0"
                  " M RAG/RAG/input\0?? README.md\0 D extra\0")
        result = self.read(status=status)
        self.assertEqual(result["pending"], 6)
        self.assertEqual(result["groups"], [
            {"name": "HW01", "count": 2}, {"name": "工具与测试", "count": 1},
            {"name": "实验工程", "count": 1}, {"name": "项目文档", "count": 1},
            {"name": "其他", "count": 1},
        ])

    def test_omits_sensitive_subjects(self):
        for title in ("修改 user@example.org", "更新 123456789",
                      r"修改 C:\home\report.docx", "修正 report.docx的排版"):
            with self.subTest(title=title):
                log = "\0".join(["a" * 40, "2026-12-19T17:53:38+08:00", title, ""])
                self.assertEqual(self.read(log)["commits"][0]["title"], "更新项目内容")

    def test_omits_unrecognized_label(self):
        log = "\0".join(["a" * 40, "2026-12-19T17:53:38+08:00",
                         "[DL26-123456789] 添加记录", ""])
        self.assertEqual(self.read(log)["commits"][0]["label"], "")

    @patch("tools.progress_git.subprocess.run")
    def test_requests_only_read_only_data(self, run):
        run.return_value.stdout = b""
        self.assertEqual(progress_git.snapshot(Path("."))["pending"], 0)
        log, status = run.call_args_list
        self.assertIn("-5", log.args[0])
        self.assertIn("--untracked-files=all", status.args[0])
        for command in (log, status):
            self.assertEqual(command.kwargs["env"]["GIT_OPTIONAL_LOCKS"], "0")
            self.assertGreater(command.kwargs["timeout"], 0)

    @patch("tools.progress_git.subprocess.run")
    def test_git_unavailable_is_not_a_clean_worktree(self, run):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("git", 5),
                      subprocess.CalledProcessError(128, "git")):
            run.side_effect = error
            with self.subTest(error=error), self.assertRaises(RuntimeError):
                progress_git.snapshot(Path("."))
