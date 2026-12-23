"""DL26-H06-E90-T01-R01：只读复核同一轮 Step 5 与离线 Step 8 的 K=5 产物。"""

import csv
import json
import os
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SERIES = os.environ.get("HW06_SERIES", "R01")
RESULTS = ROOT / "assignments" / "HW06" / "results" / SERIES
SEARCH = RESULTS / "search/output/steps/step5_search"
EVAL = RESULTS / "k5/output/steps/step8_evaluate"
CUTOFFS = (1, 3, 5)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(ranks):
    """未命中计零，分母始终为全体题数。"""
    return {
        **{f"Recall@{k}": sum(0 < r <= k for r in ranks) / len(ranks) for k in CUTOFFS},
        "MRR": sum(1 / r for r in ranks if r) / len(ranks),
    }


class OfflineRetrievalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "RAG/RAG/samples/qa.jsonl").open(encoding="utf-8-sig") as stream:
            cls.qa = [json.loads(line) for line in stream if line.strip()]
        cls.search = read_csv(SEARCH / "search_results.csv")
        cls.evaluation = read_csv(EVAL / "eval_details.csv")
        cls.search_report = (SEARCH / "search_report.md").read_text(encoding="utf-8-sig")
        cls.eval_report = (EVAL / "eval_report.md").read_text(encoding="utf-8-sig")

    def index(self, rows, key):
        by_id = {row[key]: row for row in rows}
        self.assertEqual(len(by_id), len(rows), "重复 ID")
        return by_id

    def check_rows(self, search, evaluation):
        gold = self.index(self.qa, "id")
        self.assertEqual(len(gold), 17)
        left = self.index(search, "ID")
        right = self.index(evaluation, "id")
        self.assertSetEqual(set(left), set(gold), "Step 5 题目集合")
        self.assertSetEqual(set(right), set(gold), "Step 8 题目集合")
        ranks = []
        for qid, item in gold.items():
            a, b = left[qid], right[qid]
            expected = (item["question"], item["source"])
            self.assertEqual((a["问题"], a["正确来源"]), expected, qid)
            self.assertEqual((b["question"], b["gold_source"]), expected, qid)
            self.assertEqual(b["mode"], "offline", qid)
            self.assertEqual(a["Top1来源"], b["top1_source"], qid)
            score = float(a["相似度"])
            self.assertTrue(-1 <= score <= 1, qid)
            self.assertEqual(score, float(b["top_score"]), qid)

            rank = int(a["正确名次"] or 0)
            self.assertIn(rank, range(6), qid)
            self.assertEqual(rank, int(b["first_rank"] or 0), f"{qid} 两侧名次")
            # 同一文档可命中多个块，按第一次出现的位置检查，不对来源去重。
            top3 = [name.strip() for name in a["Top3来源"].split(";")]
            self.assertEqual(len(top3), 3, qid)
            self.assertEqual(top3[0], a["Top1来源"], qid)
            first = top3.index(item["source"]) + 1 if item["source"] in top3 else 0
            self.assertEqual(first, rank if rank <= 3 else 0, f"{qid} Top3 首次命中")
            for k in CUTOFFS:
                self.assertEqual(b[f"hit@{k}"], str(int(0 < rank <= k)), qid)
            self.assertEqual(float(b["rr"]), round(1 / rank, 4) if rank else 0, qid)
            ranks.append(rank)
        return metrics(ranks)

    def check_reports(self, values, search_report, eval_report):
        for report in (search_report, eval_report):
            self.assertRegex(report, r"(?m)^- 题数：17[ \t]+Top-K：5$")
        self.assertRegex(eval_report, r"(?m)^- 生成模式：offline$")
        names = r"(Recall@[135]|MRR)"
        search = re.findall(names + r" = (\d\.\d{3})(?=，|$)", search_report, re.M)
        evaluation = re.findall(r"^\| " + names + r" \| (\d\.\d{3}) \|", eval_report, re.M)
        expected = {name: f"{value:.3f}" for name, value in values.items()}
        for entries in (search, evaluation):
            self.assertEqual(len(entries), len(expected))
            self.assertDictEqual(dict(entries), expected)
        return max(abs(values[name] - float(s)) for name, s in search + evaluation)

    def test_offline_k5(self):
        store = (RESULTS / "build2/output/steps/step4_index/kb_name.txt").read_text().strip()
        self.assertRegex(store, "^kb_[a-f0-9]+$")
        self.assertIn(store, (RESULTS / "search/console.txt").read_text(encoding="utf-8"))
        self.assertIn("- 知识库：" + store, self.eval_report)
        print("同库校验通过", store)
        values = self.check_rows(self.search, self.evaluation)
        error = self.check_reports(values, self.search_report, self.eval_report)
        print(f"{SERIES} Step 5 / Step 8 offline  K=5  n={len(self.qa)}")
        print("  ".join(f"{name}={value:.6f}" for name, value in values.items()))
        print(f"两份报告三位小数一致，最大绝对误差 {error:.8f}", flush=True)

    def test_order_does_not_affect_alignment(self):
        self.assertEqual(self.check_rows(self.search, self.evaluation[::-1]),
                         self.check_rows(self.search, self.evaluation))

    def test_rejects_missing_and_duplicate_ids(self):
        missing = self.search[0]["ID"]
        remaining = [r for r in self.evaluation if r["id"] != missing]
        with self.assertRaisesRegex(AssertionError, "题目集合"):
            self.check_rows(self.search[1:], remaining)
        with self.assertRaisesRegex(AssertionError, "重复 ID"):
            self.check_rows(self.search, self.evaluation + [self.evaluation[0].copy()])
        print("已检出反例：两侧同缺一题、重复 ID", flush=True)

    def test_rejects_single_and_matching_rank_errors(self):
        search = [row.copy() for row in self.search]
        evaluation = [row.copy() for row in self.evaluation]
        a = next(row for row in search if row["正确名次"] == "1")
        b = next(row for row in evaluation if row["id"] == a["ID"])
        a["正确名次"] = "2"
        with self.assertRaisesRegex(AssertionError, "两侧名次"):
            self.check_rows(search, evaluation)
        b.update({"first_rank": "2", "hit@1": "0", "rr": "0.5"})
        with self.assertRaisesRegex(AssertionError, "Top3 首次命中"):
            self.check_rows(search, evaluation)
        print("已检出反例：单侧错名次、两侧同步错名次并篡改命中与倒数", flush=True)


if __name__ == "__main__":
    unittest.main()
