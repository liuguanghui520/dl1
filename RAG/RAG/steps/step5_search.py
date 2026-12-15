"""Step 5：语义检索与召回评估（可单独运行）

运　行： python steps/step5_search.py
做什么： 用评测集 samples/qa.jsonl 中的问题去知识库检索 Top-K，
        只考核“检索有没有把正确文档找回来”，不调用任何大模型。
你会看到：
        ① 每题 Top-3 命中的来源与相似度；
        ② Recall@1 / Recall@3 / Recall@5 与 MRR；
        ③ 失败样例（正确文档没进前 5）单独列出，便于分析原因。
你要做什么： 把 Top-K 从 5 调到 1 和 10，看 Recall 与噪声如何变化；
        挑一个失败样例，用“像文档那样的措辞”重新提问，观察是否命中。
验　收： 末尾打印 SEARCH_OK，Recall@5 ≥ 0.8（BGE 后端、默认切分下）。
"""

from __future__ import annotations

import csv

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table

from ragcore import config, evaluate
from ragcore.pipeline import RagPipeline

KB_NAME = "课程知识库"
TOPK = 5


def main() -> int:
    out = banner("step5_search", "Step 5  语义检索与召回评估",
                 "目标：只考核检索环节，回答“正确文档有没有被找回来、排第几”。")

    ensure_model()
    pipeline = RagPipeline()
    kb = pipeline.store.find_kb(KB_NAME)
    if not kb:
        print(f"!! 知识库「{KB_NAME}」不存在，请先运行： python steps/step4_index.py")
        return 1
    print(f"知识库：{kb['display_name']}（{kb['name']}），块数 {kb['chunk_count']}\n")

    qa = evaluate.load_qa()
    print(f"评测集：{len(qa)} 题，Top-K = {TOPK}\n")

    rows, details = [], []
    for item in qa:
        res = pipeline.search(item["question"], kb["name"], top_k=TOPK)
        hits = res["hits"]
        sources = [h["source"] for h in hits]
        rank = next((i for i, s in enumerate(sources, 1) if s == item["source"]), 0)
        rows.append((item["id"], item["question"][:22], item["source"][:18],
                     hits[0]["source"][:18] if hits else "-",
                     f"{res['top_score']:.3f}", rank or "未命中"))
        details.append((item, hits, rank))

    print(table(["ID", "问题", "正确来源", "Top1 来源", "相似度", "正确名次"], rows,
                [5, 30, 22, 22, 8, 8]))

    n = len(details)
    r1 = sum(1 for _, _, r in details if r == 1) / n
    r3 = sum(1 for _, _, r in details if 0 < r <= 3) / n
    r5 = sum(1 for _, _, r in details if 0 < r <= 5) / n
    mrr = sum((1 / r) if r else 0 for _, _, r in details) / n
    print(f"\nRecall@1 = {r1:.3f}   Recall@3 = {r3:.3f}   Recall@5 = {r5:.3f}   MRR = {mrr:.3f}")

    misses = [(item["id"], item["question"], item["source"],
               [h["source"] for h in hits][:3]) for item, hits, r in details if r == 0]
    if misses:
        print("\n--- 未命中样例（正确文档不在前 5）---")
        for mid, q, gold, top in misses:
            print(f"  {mid} 问题：{q}\n       正确：{gold}  实际 Top3：{top}")
        print("  分析思路：① 问题用词与文档差异过大 → 试查询改写；"
              "\n            ② 正确内容被切碎 → 调小 chunk_size 或加大 overlap；"
              "\n            ③ 语料本身没有该知识点 → 补文档。")

    # 补充对照：K 变化对召回的影响
    print("\n--- Top-K 对照（同一批问题）---")
    krows = []
    for k in (1, 3, 5, 10):
        hit = 0
        for item in qa:
            res = pipeline.search(item["question"], kb["name"], top_k=k)
            if any(h["source"] == item["source"] for h in res["hits"]):
                hit += 1
        krows.append((k, hit, f"{hit / len(qa):.3f}"))
    print(table(["Top-K", "命中题数", "Recall@K"], krows, [8, 10, 10]))

    with (out / "search_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ID", "问题", "正确来源", "Top1来源", "相似度", "正确名次", "Top3来源"])
        for item, hits, r in details:
            w.writerow([item["id"], item["question"], item["source"],
                        hits[0]["source"] if hits else "",
                        round(hits[0]["score"], 4) if hits else 0,
                        r, "; ".join(h["source"] for h in hits[:3])])

    md = ["# Step 5 检索评估报告", "",
          f"- 知识库：{kb['display_name']}（{kb['chunk_count']} 块）",
          f"- 题数：{n}    Top-K：{TOPK}",
          f"- Recall@1 = {r1:.3f}，Recall@3 = {r3:.3f}，Recall@5 = {r5:.3f}，MRR = {mrr:.3f}", "",
          "## 逐题结果", "",
          "| ID | 问题 | 正确来源 | Top1 来源 | 相似度 | 正确名次 |",
          "| --- | --- | --- | --- | --- | --- |"]
    for item, hits, r in details:
        md.append(f"| {item['id']} | {item['question']} | {item['source']} | "
                  f"{hits[0]['source'] if hits else '-'} | "
                  f"{hits[0]['score'] if hits else 0:.3f} | {r or '未命中'} |")
    save_text(out / "search_report.md", "\n".join(md) + "\n")

    print("-" * 74)
    print(f"明细：{out / 'search_results.csv'}")
    print(f"报告：{out / 'search_report.md'}")
    print(f"SEARCH_OK  Recall@5={r5:.3f}，MRR={mrr:.3f}")
    return 0 if r5 >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
