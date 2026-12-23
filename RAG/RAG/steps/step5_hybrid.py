"""综合任务 B。从仓库根运行 python -B -X utf8 assignments/HW06/code/run_local.py hybrid R01。
先在同一批次做好 Step 4 隔离建库和 Step 5 默认向量检索。只读取已有库和检索基准。
"""
import csv
import re
from statistics import mean

TOP_K = 5
METHODS = {"vector": "向量", "bm25": "BM25", "rrf": "RRF 混合"}
METRICS = ("Recall@1", "Recall@3", "Recall@5", "MRR")


def first_rank(hits, source):
    return next((i for i, hit in enumerate(hits[:TOP_K], 1) if hit["source"] == source), 0)


def metrics(ranks):
    recall = [mean(0 < r <= k for r in ranks) for k in (1, 3, 5)]
    return [*recall, mean(1 / r if r else 0 for r in ranks)]


def group(question):
    if re.search(r"[0-9]", question):
        return "含数字（指标或规格）"
    if re.search(r"[a-zA-Z]", question):
        return "含字母（术语或符号）"
    return "无英文字母和数字"


def compare(retriever, qa):
    rows = []
    for item in qa:
        query, source = item["question"], item["source"]
        row = dict(id=item["id"], question=query, source=source, group=group(query))
        for method in METHODS:
            options = {} if method == "vector" else {"mode": method}
            hits = retriever.retrieve(query, top_k=TOP_K, **options)
            row[method] = first_rank(hits, source)
            row[method + "_sources"] = "; ".join(hit["source"] for hit in hits[:TOP_K])
        rows.append(row)
    return rows


def check_baseline(rows, path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        baseline = list(csv.DictReader(f))
    expected = {r["ID"]: (r["问题"], r["正确来源"], int(r["正确名次"])) for r in baseline}
    actual = {r["id"]: (r["question"], r["source"], r["vector"]) for r in rows}
    if not len(rows) == len(actual) == len(baseline) == len(expected) == 17:
        raise AssertionError("待测和基准必须各有 17 道题，题号不得重复")
    mismatch = [i for i in expected if expected[i] != actual.get(i)]
    if mismatch:
        raise AssertionError(f"问题、标注或默认向量名次与 Step 5 基准不符 {mismatch}")


def findings(rows):
    better, worse = [], []
    for row in rows:
        old, new = (row[key] or TOP_K + 1 for key in ("vector", "rrf"))
        if old != new:
            ranks = " / ".join(str(row[key] or "未命中") for key in METHODS)
            example = f"{row['id']} {row['question']}（{ranks}）"
            (better if new < old else worse).append(example)
    n_same = len(rows) - len(better) - len(worse)
    lines = [f"RRF 相对向量提升 {len(better)} 题，退步 {len(worse)} 题，持平 {n_same} 题。"]
    for label, examples in (("提升", better), ("退步", worse)):
        lines.append(f"{label}样例（向量 / BM25 / RRF）　" + (examples[0] if examples else "无"))

    deltas = {}
    for label in dict.fromkeys(r["group"] for r in rows):
        subset = [r for r in rows if r["group"] == label]
        before, after = (metrics([r[k] for r in subset])[-1] for k in ("vector", "rrf"))
        deltas[label] = round(after - before, 6)
        lines.append(f"{label}，{len(subset)} 题，向量至 RRF 的 MRR 从 {before:.3f} "
                     f"变为 {after:.3f}，变化 {after - before:+.3f}。")
    best = max(deltas.values())
    winners = "、".join(label for label, delta in deltas.items() if delta == best)
    lines.append(f"本批 MRR 增幅最大的组为{winners}。" if best > 0 else "本批各组 MRR 均未提高。")
    return lines


def plot(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with plt.rc_context({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"],
                         "font.size": 12, "text.color": "#12304A", "xtick.color": "#12304A",
                         "ytick.color": "#426079", "axes.titlecolor": "#12304A"}):
        fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2EBF1")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i, (key, color) in enumerate(zip(METHODS, ("#345B8A", "#CE8030", "#00746C"))):
            x = [j + (i - 1) * 0.28 for j in range(len(METRICS))]
            bars = ax.bar(x, scores[key], width=0.25, label=METHODS[key], color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
        ax.set_xticks(range(len(METRICS)), METRICS)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([i / 5 for i in range(6)])
        ax.set_title("17 道库内题的检索表现（前 5 块）", loc="left", pad=10, fontsize=15)
        ax.legend(ncols=3, frameon=False, loc="lower right", bbox_to_anchor=(1.02, 1.0))
        with path.open("xb") as image:
            fig.savefig(image, format="png", dpi=200)
        plt.close(fig)


def main():
    from ragcore import hybrid
    from ragcore.evaluate import load_qa
    from ragcore.pipeline import RagPipeline
    from steps._util import banner, table

    out = banner("step5_hybrid", "Step 5  向量、BM25 与 RRF 检索对照")
    baseline = out.parents[3] / "search/output/steps/step5_search/search_results.csv"
    if not baseline.is_file():
        raise FileNotFoundError(baseline)
    pipe = RagPipeline(backend="bge")
    kb = pipe.store.kb_meta("课程知识库")
    if (kb["chunk_size"], kb["chunk_overlap"], kb["embedding_dim"]) != (500, 80, 512):
        raise ValueError("需要 Step 4 的 500/80、512 维隔离库")
    print(f"{kb['embedding_model']}  512 维  切分 500/80  {kb['chunk_count']} 块  K={TOP_K}")
    print(f"中文二元组 + 英文数字词  RRF 每路最多 {hybrid.CANDIDATES} 块  常量 {hybrid.RRF_K}")
    rows = compare(pipe.retriever(kb["name"]), load_qa())
    check_baseline(rows, baseline)
    print("Step 5 默认向量名次与 search_results.csv 一致 17/17")
    scores = {key: metrics([row[key] for row in rows]) for key in METHODS}
    summary = [[label, *(f"{scores[m][i]:.3f}" for m in METHODS)] for i, label in enumerate(METRICS)]
    print(table(["指标", *METHODS.values()], summary, [10, 10, 10, 12]))
    notes = findings(rows)
    print(*notes[:3], sep="\n")

    md = ["# Step 5 综合任务 B · 三种检索方法对照", "", "## 条件与口径", "",
          f"- 同一课程库共 {kb['chunk_count']} 块，切分 500/80，{kb['embedding_model']}（512 维）。"
          "17 题的题号、问题、标注来源及默认向量名次与 Step 5 基准全部一致。",
          "- BM25Okapi 对块正文和问题取连续中文二元组，单个汉字忽略，字母数字连续串转小写。"
          f"k1={hybrid.K1}，b={hybrid.B}，epsilon={hybrid.EPSILON}。仅保留有共同词的块。",
          f"- RRF 两路各取前 {hybrid.CANDIDATES} 块，不足则全取。每路名次 r 从 1 起计，"
          f"按块累加 1/({hybrid.RRF_K}+r)，缺席计零。按 (doc_id, chunk_index) 去重，"
          "同分按该键升序。BM25 与融合分均不套用余弦阈值。",
          "- 每题取前 5 块中标注文件首次出现的名次，同源不同块分别占位。未命中记 0。"
          "Recall@K 为前 K 命中题数除以 17，MRR 为 17 题的倒数名次均值，未命中贡献 0。",
          "", "## 指标", "", "| 指标 | 向量 | BM25 | RRF 混合 |", "|---|---:|---:|---:|"]
    md.extend("| " + " | ".join(values) + " |" for values in summary)
    md += ["", "![三种检索方法对照](comparison.png)", "", "## 正确来源的首个名次", "",
           "| ID | 问题 | 标注来源 | 向量 | BM25 | RRF 混合 |", "|---|---|---|---:|---:|---:|"]
    for row in rows:
        ranks = " | ".join(str(row[key] or "未命中") for key in METHODS)
        md.append(f"| {row['id']} | {row['question']} | {row['source']} | {ranks} |")
    md += ["", "## 变化与局限", "", *["- " + line for line in notes], "",
           "按题面先判断数字、再判断英文字母，分组只描述词形。7B 属于参数规模，"
           "题集缺少独立的错误码及具体产品型号组，无法据此比较它们与专有名词的收益。"
           "样本较少且只校验来源，命中文件也可能没有找到能回答问题的段落。", ""]
    with (out / "ranks.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, ["id", "question", "source", "group", *METHODS,
                                    *(m + "_sources" for m in METHODS)])
        writer.writeheader()
        writer.writerows(rows)
    plot(scores, out / "comparison.png")
    with (out / "search_report.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("HYBRID_OK  search_report.md  ranks.csv  comparison.png")


if __name__ == "__main__":
    main()
