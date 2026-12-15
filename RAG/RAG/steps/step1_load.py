"""Step 1：多格式文档加载（可单独运行）

运　行： python steps/step1_load.py
做什么： 把 samples/docs 下的 Markdown、纯文本、CSV、Word、PDF、PPT 全部解析成
        纯文本，统计字数、行数、解析耗时，并保存每篇文档的前 300 字预览。
你会看到： 一张“文件 → 格式 → 字数 → 耗时 → 状态”的表；
        控制台打印每篇文档的正文开头，便于判断解析是否正常。
你要做什么： 打开 samples/docs 里任意一份 docx/pdf/pptx，和解析出的文本对照，
        确认表格、幻灯片文字是否被正确抽出（Word 表格会被转成“单元格 | 单元格”）。
验　收： 末尾打印 LOAD_OK，且 output/steps/step1_load/load_report.csv 覆盖全部语料。
"""

from __future__ import annotations

import csv
import time

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, save_text, table

from ragcore import config, loader


def main() -> int:
    out = banner("step1_load", "Step 1  多格式文档加载",
                 "目标：把各种格式的文件统一解析成纯文本，看清“入库前到底拿到了什么”。")

    files = loader.iter_docs(config.DOCS_DIR)
    if not files:
        print("!! samples/docs 下没有可解析的文件。")
        return 1
    print(f"发现 {len(files)} 个文件，开始解析……\n")

    rows, previews, failed = [], [], []
    for path in files:
        t0 = time.time()
        try:
            text = loader.load_file(path)
            rows.append((path.name, path.suffix, f"{len(text):,}",
                         len(text.splitlines()), f"{time.time() - t0:.2f}s", "OK"))
            previews.append(f"### {path.name}（{len(text)} 字）\n{text[:300]}\n")
        except Exception as exc:  # noqa: BLE001
            rows.append((path.name, path.suffix, "-", "-", f"{time.time() - t0:.2f}s", f"失败：{exc}"))
            failed.append((path.name, str(exc)))

    print(table(["文件", "格式", "字数", "行数", "耗时", "状态"], rows,
                [34, 8, 10, 8, 8, 26]))

    print("\n--- 正文预览（前 300 字）" + "-" * 44)
    for p in previews:
        print(p)

    csv_path = out / "load_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文件", "格式", "字数", "行数", "耗时", "状态"])
        w.writerows(rows)
    save_text(out / "preview.txt", "\n".join(previews))

    print("-" * 74)
    print(f"报告：{csv_path}")
    print(f"预览：{out / 'preview.txt'}")
    if failed:
        print(f"LOAD_PARTIAL  失败 {len(failed)} 个：{failed}")
        return 1
    print(f"LOAD_OK  共解析 {len(rows)} 个文件，全部成功。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
