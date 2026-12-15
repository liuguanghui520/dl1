"""Step 8：端到端评测（可单独运行）

运　行： python steps/step8_evaluate.py                 # 离线抽取式（默认）
        python steps/step8_evaluate.py --mode llm       # 用大模型生成（需 Key）
        python steps/step8_evaluate.py --top-k 3
做什么： 在 samples/qa.jsonl 上跑完整评测：检索指标（Recall@K / MRR）
        + 生成指标（要点覆盖率）+ 拒答率，并画一张指标柱状图。
你会看到：
        ① 汇总指标表；
        ② 逐题明细（正确来源、Top1 来源、正确名次、覆盖率）；
        ③ output/steps/step8_evaluate/ 下的 eval_report.md、eval_details.csv、metrics.png。
你要做什么： 分别用 --mode offline 和 --mode llm 各跑一次，把两份 metrics.png 放在一起，
        说明“检索相同、生成方式不同”时哪个指标变了、为什么。
验　收： 末尾打印 EVALUATE_OK，且报告中 Recall@5 ≥ 0.8。
"""

from __future__ import annotations

import argparse

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, table

from ragcore import config, evaluate
from ragcore.pipeline import RagPipeline

KB_NAME = "课程知识库"


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 8 端到端评测")
    parser.add_argument("--mode", default="offline", choices=["offline", "llm", "auto"])
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--template", default="strict",
                        choices=["strict", "brief", "compare"])
    args = parser.parse_args()

    out = banner("step8_evaluate", "Step 8  端到端评测",
                 f"目标：把“感觉不错”变成可比较的数字。生成模式：{args.mode}，Top-K：{args.top_k}")

    ensure_model()
    pipeline = RagPipeline()
    kb = pipeline.store.find_kb(KB_NAME)
    if not kb:
        print(f"!! 知识库「{KB_NAME}」不存在，请先运行： python steps/step4_index.py")
        return 1
    print(f"知识库：{kb['display_name']}（{kb['chunk_count']} 块）")

    qa = evaluate.load_qa()
    print(f"评测集：{len(qa)} 题\n")
    print("正在评测（每题包含一次检索与一次生成）……")
    result = evaluate.evaluate(pipeline, kb["name"], qa, top_k=args.top_k,
                               gen_mode=args.mode, template=args.template,
                               with_answers=True,
                               progress=lambda pct, msg: print(f"  [{pct:3d}%] {msg}"))

    s = result["summary"]
    rows = [("Recall@1", f"{s['recall@1']:.3f}", "首条命中正确文档"),
            ("Recall@3", f"{s['recall@3']:.3f}", "前 3 条命中"),
            ("Recall@5", f"{s['recall@5']:.3f}", "前 5 条命中"),
            ("MRR", f"{s['mrr']:.3f}", "正确文档排名倒数均值"),
            ("要点覆盖率", f"{s['answer_coverage']:.3f}", "答案含参考答案关键术语的比例"),
            ("拒答率", f"{s['refuse_rate']:.3f}", "相似度不达标而拒绝作答"),
            ("平均耗时", f"{s['avg_elapsed']:.2f}s", "单题端到端")]
    print()
    print(table(["指标", "数值", "含义"], rows, [14, 10, 40]))

    detail_rows = [(d["id"], d["question"][:24], d["gold_source"][:20],
                    d["top1_source"][:20] or "-", f"{d['top_score']:.3f}",
                    d["first_rank"] or "-", f"{d.get('coverage', 0):.2f}")
                   for d in result["details"]]
    print("\n--- 逐题明细 ---")
    print(table(["ID", "问题", "正确来源", "Top1来源", "相似度", "名次", "覆盖率"],
                detail_rows, [5, 30, 22, 22, 8, 6, 8]))

    paths = evaluate.save_report(result, out, title="Step 8 RAG 端到端评测报告")
    print("-" * 74)
    print(f"报告：{paths['report']}")
    print(f"明细：{paths['csv']}")
    if paths["chart"]:
        print(f"图表：{paths['chart']}")
    if s["recall@5"] >= 0.8:
        print(f"EVALUATE_OK  Recall@5={s['recall@5']:.3f}，覆盖率={s['answer_coverage']:.3f}，"
              f"拒答率={s['refuse_rate']:.3f}")
        return 0
    print(f"EVALUATE_WARN  Recall@5={s['recall@5']:.3f} 偏低，请回到 Step 2/5 检查切分与检索。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
