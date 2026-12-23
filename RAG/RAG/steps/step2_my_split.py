"""独立实现文本切分，逐文档与教学实现对照。

从仓库根目录运行 .venv/Scripts/python -B -X utf8 assignments/HW06/code/run_local.py my_split R01。
仅 main 加载教学工程。导入 split_text 做单元测试只需 Python 标准库。
"""

import csv
import re
import sys
from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path


def _units(text: str, size: int, stride: int) -> Iterator[str]:
    """短段原样保留。长段先分句，单句仍超长才按字符滑窗。"""
    for part in re.split(r"\n\s*\n", text):
        paragraph = part.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            yield paragraph
            continue
        for part_sentence in re.split(r"(?<=[。！？!?；;….])", paragraph):
            sentence = part_sentence.strip()
            start = 0
            while start < len(sentence):
                yield sentence[start : start + size]
                if start + size >= len(sentence):
                    break
                start += stride


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """按字符数限长，聚合单元时将上一块末尾的上下文带入新块。"""
    size = max(50, size)
    overlap = min(max(0, overlap), size - 1)
    chunks = []
    pending = ""
    for unit in _units(text, size, size - overlap):
        if not pending:
            pending = unit
        elif len(pending) + 1 + len(unit) <= size:
            pending += "\n" + unit
        else:
            chunks.append(pending)
            pending = pending[-overlap:] + "\n" + unit if overlap else unit
            # 尾部与单元各自都不超过上限，最多需要再切一次。
            if len(pending) > size:
                chunks.append(pending[:size])
                pending = pending[size:]
    if pending:
        chunks.append(pending)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def overlap_spans(chunks: list[str], overlap: int) -> list[str]:
    """逐对测量前块后缀和后块前缀的最长相同区间，最多计入指定重叠量。

    字符位置以各块开头为 0，左闭右开。无重叠写作 '-'。
    """
    spans = []
    for left, right in zip(chunks, chunks[1:]):
        for length in range(min(overlap, len(left), len(right)), 0, -1):
            if left[-length:] == right[:length]:
                spans.append(f"[{len(left)-length},{len(left)})->[0,{length})")
                break
        else:
            spans.append("-")
    return spans


def main() -> int:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from steps._util import banner
    from ragcore import config
    from ragcore.loader import iter_docs, load_file
    from ragcore.splitter import split_text as reference_split

    out = banner("step2_my_split", "独立切分与教学切分逐文档对照")
    docs = [(path.name, load_file(path)) for path in iter_docs(config.DOCS_DIR)]
    if len(docs) != 10:
        raise RuntimeError(f"预期 10 份文档，实际 {len(docs)} 份")
    comparison = out / "split_compare.csv"
    differences = out / "split_differences.csv"
    failed = 0
    with (
        comparison.open("w", encoding="utf-8-sig", newline="") as summary,
        differences.open("w", encoding="utf-8-sig", newline="") as details,
    ):
        rows, diff = csv.writer(summary), csv.writer(details)
        rows.writerow([
            "size", "overlap", "document", "my_count", "reference_count",
            "count_equal", "text_equal", "spans_equal", "my_spans", "reference_spans",
        ])
        diff.writerow([
            "size", "overlap", "document", "chunk_no", "my_text", "reference_text",
            "my_span_from_previous", "reference_span_from_previous",
        ])
        print("参数       块数(独立/教学)    文本相同/总块数    位置相同/相邻对数")
        for size, overlap in [(200, 0), (200, 60), (500, 80), (800, 120)]:
            n_my = n_reference = equal_text = total_text = equal_span = total_span = 0
            for name, text in docs:
                actual = split_text(text, size, overlap)
                expected = reference_split(text, size, overlap)
                my_spans = overlap_spans(actual, overlap)
                ref_spans = overlap_spans(expected, overlap)
                n_my += len(actual)
                n_reference += len(expected)
                rows.writerow([
                    size, overlap, name, len(actual), len(expected),
                    len(actual) == len(expected), actual == expected, my_spans == ref_spans,
                    " | ".join(my_spans), " | ".join(ref_spans),
                ])
                # 用空值补齐短列表，漏块或多块也会在差异表中显现。
                pairs = zip_longest(actual, expected, [""] + my_spans, [""] + ref_spans)
                for number, (mine, ref, my_span, ref_span) in enumerate(pairs, 1):
                    total_text += 1
                    equal_text += mine == ref
                    if number > 1:
                        total_span += 1
                        equal_span += my_span == ref_span
                    if mine != ref or my_span != ref_span:
                        failed += 1
                        diff.writerow([size, overlap, name, number, mine, ref, my_span, ref_span])
            print(f"{size:3}/{overlap:<3}    {n_my:4}/{n_reference:<4}          "
                  f"{equal_text:4}/{total_text:<4}          {equal_span:4}/{total_span:<4}")
    print(f"{len(docs)} 份文档，差异 {failed} 处。区间按字符从 0 起算，左闭右开。")
    print(f"对照表 {comparison}\n差异表 {differences}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
