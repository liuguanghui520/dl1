# -*- coding: utf-8 -*-
"""RAG 评估：把“感觉还行”变成可比较的数字。

三个层次，对应实验的三个验收维度：
  1. 检索层：Recall@K、MRR —— 正确文档有没有被检索到、排在第几；
  2. 生成层：要点覆盖率 —— 参考答案的关键术语是否出现在生成的答案里；
  3. 拒答层：知识库外问题是否被如实拒绝（refuse），检验幻觉抑制。

数据格式（samples/qa.jsonl，一行一个 JSON）::

    {"id": "q01", "question": "...", "source": "01_RAG基础.md",
     "keywords": ["检索增强生成", "外部知识库"], "reference": "..."}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import config
from .pipeline import RagPipeline


def load_qa(path=None) -> List[Dict]:
    """读取评测问答集（JSONL）。"""
    path = Path(path or config.QA_PATH)
    if not path.exists():
        raise FileNotFoundError(f"评测集不存在：{path}")
    items: List[Dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        items.append(json.loads(line))
    return items


def _keyword_coverage(answer: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return 0.0
    text = (answer or "").lower()
    hit = sum(1 for kw in keywords if kw.lower() in text)
    return round(hit / len(keywords), 4)


def evaluate(pipeline: RagPipeline, kb: str, qa_items: Sequence[Dict],
             top_k: int = config.DEFAULT_TOP_K,
             gen_mode: str = "auto",
             template: str = "strict",
             with_answers: bool = True,
             progress=None) -> Dict:
    """跑一遍评测集，返回逐题明细与汇总指标。"""
    details: List[Dict] = []
    total = max(len(qa_items), 1)
    for i, item in enumerate(qa_items):
        if progress:
            progress(int(i / total * 100), f"评测 {item.get('id', i + 1)}: {item['question'][:20]}")
        gold = item.get("source", "")
        search = pipeline.search(item["question"], kb, top_k=top_k)
        hits = search["hits"]
        sources = [h["source"] for h in hits]

        # 检索指标：正确来源出现在前 K 条里就算命中
        first_rank = next((r for r, s in enumerate(sources, start=1) if s == gold), 0)
        row = {
            "id": item.get("id", f"q{i + 1}"),
            "question": item["question"],
            "gold_source": gold,
            "top1_source": sources[0] if sources else "",
            "top_score": round(search["top_score"], 4),
            "hit@1": int(first_rank == 1),
            "hit@3": int(0 < first_rank <= 3),
            "hit@5": int(0 < first_rank <= 5),
            "first_rank": first_rank,
            "rr": round(1.0 / first_rank, 4) if first_rank else 0.0,
        }

        if with_answers:
            result = pipeline.ask(item["question"], kb, top_k=top_k,
                                  template=template, gen_mode=gen_mode)
            answer = result["answer"]
            row.update({
                "mode": result["mode"],
                "answer": answer,
                "coverage": _keyword_coverage(answer, item.get("keywords", [])),
                "elapsed": result["elapsed"],
            })
        else:
            row["mode"] = "search-only"
        details.append(row)

    n = len(details) or 1
    answered = [d for d in details if d.get("mode") not in ("search-only", "refuse")]
    summary = {
        "kb": kb,
        "questions": len(details),
        "top_k": top_k,
        "recall@1": round(sum(d["hit@1"] for d in details) / n, 4),
        "recall@3": round(sum(d["hit@3"] for d in details) / n, 4),
        "recall@5": round(sum(d["hit@5"] for d in details) / n, 4),
        "mrr": round(sum(d["rr"] for d in details) / n, 4),
        "answer_coverage": round(
            sum(d.get("coverage", 0.0) for d in details) / n, 4),
        "refuse_rate": round(
            sum(1 for d in details if d.get("mode") == "refuse") / n, 4),
        "avg_elapsed": round(
            sum(d.get("elapsed", 0.0) for d in details) / n, 2),
        "answer_mode": sorted({d.get("mode", "") for d in answered}) or ["search-only"],
        "gen_mode_requested": gen_mode,
    }
    return {"summary": summary, "details": details}


def save_report(result: Dict, out_dir=None, title: str = "RAG 评测报告") -> Dict:
    """把评测结果写成 Markdown + CSV + 柱状图，返回产物路径。"""
    out_dir = Path(out_dir or (config.STEPS_OUT_DIR / "evaluate"))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, details = result["summary"], result["details"]

    md = [f"# {title}", "",
          f"- 知识库：{summary['kb']}",
          f"- 题数：{summary['questions']}    Top-K：{summary['top_k']}",
          f"- 生成模式：{', '.join(summary['answer_mode'])}", "",
          "## 汇总指标", "",
          "| 指标 | 数值 | 含义 |", "| --- | --- | --- |",
          f"| Recall@1 | {summary['recall@1']:.3f} | 首条命中正确文档的比例 |",
          f"| Recall@3 | {summary['recall@3']:.3f} | 前 3 条命中正确文档的比例 |",
          f"| Recall@5 | {summary['recall@5']:.3f} | 前 5 条命中正确文档的比例 |",
          f"| MRR | {summary['mrr']:.3f} | 正确文档排名倒数均值 |",
          f"| 要点覆盖率 | {summary['answer_coverage']:.3f} | 答案包含参考答案关键词的比例 |",
          f"| 拒答率 | {summary['refuse_rate']:.3f} | 相似度不达标而拒绝作答的比例 |",
          f"| 平均耗时 | {summary['avg_elapsed']:.2f} s | 单题问答耗时 |", "",
          "## 逐题明细", "",
          "| ID | 问题 | 正确来源 | Top1 来源 | 相似度 | 正确名次 | 覆盖率 | 模式 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for d in details:
        md.append(f"| {d['id']} | {d['question'][:26]} | {d['gold_source']} | "
                  f"{d['top1_source'] or '-'} | {d['top_score']:.3f} | "
                  f"{d['first_rank'] or '-'} | {d.get('coverage', 0):.2f} | {d.get('mode', '')} |")

    md_path = out_dir / "eval_report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    csv_path = out_dir / "eval_details.csv"
    keys = ["id", "question", "gold_source", "top1_source", "top_score",
            "first_rank", "hit@1", "hit@3", "hit@5", "rr", "coverage", "mode", "elapsed"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for d in details:
            writer.writerow(d)

    chart = _draw_chart(summary, out_dir / "metrics.png")
    return {"report": str(md_path), "csv": str(csv_path),
            "chart": str(chart) if chart else ""}


def _draw_chart(summary: Dict, path: Path) -> Optional[Path]:
    """画一张指标柱状图（matplotlib 用中文字体，缺失时不影响主流程）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        for name in ("Microsoft YaHei", "SimHei", "SimSun"):
            if any(f.name == name for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [name]
                break
        plt.rcParams["axes.unicode_minus"] = False

        labels = ["Recall@1", "Recall@3", "Recall@5", "MRR", "要点覆盖率"]
        values = [summary["recall@1"], summary["recall@3"], summary["recall@5"],
                  summary["mrr"], summary["answer_coverage"]]
        fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
        bars = ax.bar(labels, values, color=["#4C8BF5", "#4C8BF5", "#4C8BF5",
                                             "#34A853", "#FBBC05"])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("score")
        ax.set_title("RAG 评测指标")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}",
                    ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path
    except Exception:  # noqa: BLE001 - 画图失败不影响评测结论
        return None
