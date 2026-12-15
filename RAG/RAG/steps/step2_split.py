"""Step 2：文本切分与参数对照（可单独运行）

运　行： python steps/step2_split.py
做什么： 用四组 (chunk_size, chunk_overlap) 参数切分全部语料，统计块数、平均块长、
        最长/最短块；抽取同一篇文档在同一位置的前两块，直观对比切分差异。
你会看到： ① 参数 -> 总块数 / 平均长度 的对照表（块越小，块数越多）；
        ② “重叠是否生效”的证据：相邻块首尾是否有 chunk_overlap 字的重合；
        ③ 输出 output/steps/step2_split/ 下的 split_stats.csv 与 chunk_examples.txt。
你要做什么： 手工验证边界。挑一个块，检查它的第一句是否完整、末尾是否被截断；
        把 chunk_size 调成 100（小于常见段落），观察块数暴涨与语义碎片化。
验　收： 末尾打印 SPLIT_OK；能解释“为什么 chunk_overlap 必须小于 chunk_size”。
"""

from __future__ import annotations

import csv

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, save_text, table

from ragcore import config, loader, splitter

PARAM_GRID = [
    (200, 0),
    (200, 60),
    (500, 80),
    (800, 120),
]


def main() -> int:
    out = banner("step2_split", "Step 2  文本切分与参数对照",
                 "目标：理解切分粒度如何影响块数量与语义完整性。")

    files = loader.iter_docs(config.DOCS_DIR)
    texts = {}
    for path in files:
        try:
            texts[path.name] = loader.load_file(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[跳过] {path.name}: {exc}")
    print(f"语料 {len(texts)} 篇，总计 {sum(len(t) for t in texts.values()):,} 字\n")

    rows, csv_rows = [], []
    for chunk_size, overlap in PARAM_GRID:
        total_chunks, all_lens, processed = 0, [], 0
        for name, text in texts.items():
            chunks = splitter.split_text(text, chunk_size, overlap)
            st = splitter.split_stats(chunks)
            total_chunks += st["count"]
            all_lens.extend(len(c) for c in chunks)
            processed += 1
            csv_rows.append([name, chunk_size, overlap, st["count"],
                             st["avg_len"], st["max_len"], st["min_len"]])
        avg = sum(all_lens) / len(all_lens) if all_lens else 0
        rows.append((f"{chunk_size}/{overlap}", processed, total_chunks,
                     f"{avg:.1f}", max(all_lens) if all_lens else 0,
                     min(all_lens) if all_lens else 0))

    print(table(["chunk_size/overlap", "文档数", "总块数", "平均块长", "最长", "最短"],
                rows, [20, 8, 8, 10, 8, 8]))

    # ---------------- 重叠证据：同一篇文档、同一参数下的相邻块
    sample_name = next(iter(texts))
    sample_text = texts[sample_name]
    demo = splitter.split_text(sample_text, 500, 80)
    print(f"\n--- 重叠证据（{sample_name}，chunk_size=500, overlap=80，共 {len(demo)} 块）")
    for i, chunk in enumerate(demo[:3]):
        print(f"[块 {i}] 长度={len(chunk)}  开头: {chunk[:60]!r}  结尾: {chunk[-40:]!r}")

    if len(demo) >= 2:
        tail = demo[0][-80:]
        overlap_hit = tail.strip() and tail.strip() in demo[1]
        print(f"\n第 0 块末尾 80 字是否出现在第 1 块中：{bool(overlap_hit)}"
              "   （True 说明重叠生效）")

    # ---------------- 极端参数对照
    tiny = splitter.split_text(sample_text, 100, 0)
    print(f"\n极端参数对照：chunk_size=100, overlap=0 → {len(tiny)} 块"
          f"（500/80 时是 {len(demo)} 块），碎片化明显加剧。")

    examples = [f"### 文档：{sample_name}", f"原文长度：{len(sample_text)} 字", ""]
    for i, chunk in enumerate(demo[:3]):
        examples.append(f"--- 块 {i}（{len(chunk)} 字）---\n{chunk}\n")
    examples.append("--- 极端参数 chunk_size=100 的前 3 块 ---")
    for i, chunk in enumerate(tiny[:3]):
        examples.append(f"[{i}] {chunk}\n")

    with (out / "split_stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文档", "chunk_size", "chunk_overlap", "块数", "平均块长", "最长", "最短"])
        w.writerows(csv_rows)
    save_text(out / "chunk_examples.txt", "\n".join(examples))

    print("-" * 74)
    print(f"统计：{out / 'split_stats.csv'}")
    print(f"样例：{out / 'chunk_examples.txt'}")
    print("SPLIT_OK  切分参数对照完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
