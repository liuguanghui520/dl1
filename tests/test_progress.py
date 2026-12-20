"""进度统计、重新读取、降级和只读 HTTP 路由。"""

import json
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from tools import progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        coord = self.root / "docs/coordination"
        coord.mkdir(parents=True)
        plan = ["终稿交付目标为 **12 月 29 日 20:00**"]
        ledger = []
        for i in range(7):
            state = "已完成" if i < 3 else "未启动"
            plan.append(f"| P0{i} | 阶段 | 范围 | {state} |")
        for i in range(1, 7):
            plan.append(f"| 12 月 {20 + i} 日 | HW0{i} | 材料 |")
            ledger.append(f"| [HW0{i}](path) | 回执 | 范围 | A | B | 1 |")
            path = self.root / f"assignments/HW0{i}/STATUS.md"
            path.parent.mkdir(parents=True)
            state = "部分完成" if i == 6 else "未开始"
            path.write_text("**最新进展** 示例\n"
                            f"| DL26-H0{i}-E01-T01 | 输入 | 核对 | 依据 | {state} |\n",
                            encoding="utf-8")
        (coord / "PROGRESS.md").write_text("\n".join(plan), encoding="utf-8")
        (coord / "TASKS.md").write_text("\n".join(ledger), encoding="utf-8")
        self.first = self.root / "assignments/HW01/STATUS.md"

    def test_changes_visible_without_commit_and_partial_not_counted_as_accepted(self):
        data = progress.progress(self.root)
        self.assertEqual(data["counts"], {"未开始": 5, "部分完成": 1})
        self.assertEqual(data["goal"], "12/29 20:00")
        self.assertEqual(data["assignments"][0]["due"], "12/21")
        self.assertEqual(data["assignments"][0]["tasks"][0]["action"], "核对")
        original = self.first.read_text(encoding="utf-8")
        for state in ("进行中", "受阻", "待验收", "已验收"):
            self.first.write_text(original.replace("未开始", state), encoding="utf-8")
            result = progress.progress(self.root)
            self.assertEqual(result["total"], 6)
            self.assertEqual(result["counts"][state], 1)

    def test_direct_start_in_either_homework_updates_only_the_displayed_phase(self):
        path = self.root / "docs/coordination/PROGRESS.md"
        plan = path.read_text(encoding="utf-8").replace("P03 | 阶段 | 范围 | 未启动",
                                                        "P03 | 阶段 | 范围 | 待启动")
        path.write_text(plan, encoding="utf-8")

        def displayed():
            return progress.progress(self.root)["phases"][3]["state"]

        for i in (1, 2):
            target = self.root / f"assignments/HW0{i}/STATUS.md"
            source = target.read_text(encoding="utf-8")
            target.write_text(source.replace("示例", "已就绪"), encoding="utf-8")
            self.assertEqual(displayed(), "待启动")
            active = source.replace("未开始", "进行中")
            target.write_text(active.replace("E01", "E00"), encoding="utf-8")
            self.assertEqual(displayed(), "待启动")
            target.write_text(active, encoding="utf-8")
            self.assertEqual(displayed(), "进行中")
            self.assertEqual(path.read_text(encoding="utf-8"), plan)
            path.write_text(plan.replace("待启动", "受阻"), encoding="utf-8")
            self.assertEqual(displayed(), "受阻")
            path.write_text(plan, encoding="utf-8")
            target.write_text(source, encoding="utf-8")

    def test_incomplete_or_duplicate_tables_never_report_success(self):
        data = self.first.read_text(encoding="utf-8")
        for bad in (data + data, data.replace("H01", "H02"), data.replace("未开始", "未知"),
                    data.replace("**最新进展**", "标题"), "**最新进展** 更新中"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                progress.homework(bad, 1, 1)

    def test_repository_tables_have_consistent_totals(self):
        data = progress.progress(progress.ROOT)
        self.assertEqual(len(data["assignments"]), 6)
        self.assertEqual(len(data["phases"]), 7)
        self.assertEqual(data["total"], sum(len(a["tasks"]) for a in data["assignments"]))


class LocalServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = progress.ThreadingHTTPServer((progress.HOST, 0), progress.Handler)
        thread = Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, method="GET", **headers):
        client = HTTPConnection(progress.HOST, self.server.server_port, timeout=5)
        try:
            client.request(method, path, headers=headers)
            response = client.getresponse()
            return response.status, response.headers, response.read()
        finally:
            client.close()

    def test_only_dashboard_resources_are_served(self):
        for path in progress.ASSETS:
            status, headers, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
            self.assertEqual(headers["Cache-Control"], "no-store")
        for path in ("/.git/config", "/../README.md", "/tools/progress.py", "/.env"):
            self.assertEqual(self.request(path)[0], 404)
        self.assertEqual(self.request("/api/progress", Host="example.org")[0], 403)
        self.assertNotEqual(self.request("/api/progress", "POST")[0], 200)

    @patch("tools.progress.progress_git.snapshot", side_effect=RuntimeError("git missing"))
    def test_git_failure_does_not_hide_homework(self, _git):
        status, _, body = self.request("/api/progress")
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(body)["git"])
        self.assertEqual(len(json.loads(body)["assignments"]), 6)

    @patch("tools.progress.progress", side_effect=ValueError("internal details"))
    def test_incomplete_save_returns_retryable_error(self, _plan):
        status, _, body = self.request("/api/progress")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"error": "progress"})
