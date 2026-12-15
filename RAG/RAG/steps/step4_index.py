"""Step 4：构建本地知识库（入库）（可单独运行）

运　行： python steps/step4_index.py
做什么： 把 samples/docs 全部语料“加载 → 切分 → 向量化 → 写入 Chroma”，
        重建知识库「课程知识库」，并统计文档数、块数、耗时与磁盘占用。
你会看到：
        ① 每个文件的块数、入库耗时；
        ② 知识库元数据（内部名、嵌入模型、维度、切分参数、创建时间）；
        ③ output/steps/step4_index/index_report.md 以及库里的文档清单。
你要做什么： 连跑两次本脚本，观察块数是否翻倍（不应翻倍——同一文件按 doc_id 覆盖）；
        然后手动删掉某个 doc_id 的分块，再跑一次，观察它被重新写入。
验　收： 末尾打印 INDEX_OK，且块总数与 Step 2 中 500/80 参数下的块数一致。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table

from ragcore import config
from ragcore.pipeline import RagPipeline

KB_NAME = "课程知识库"


def main() -> int:
    out = banner("step4_index", "Step 4  构建本地知识库（入库）",
                 "目标：跑通“加载→切分→向量化→写库”这条离线流水线。")

    ensure_model()
    pipeline = RagPipeline()

    print("开始重建知识库（同名库会先删除再重建）……\n")
    report = pipeline.build_demo_index(
        kb_name=KB_NAME, rebuild=True,
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
        progress=lambda pct, msg: print(f"  [{pct:3d}%] {msg}"))

    rows = [(f["source"], f"{f['chars']:,}", f["chunks"], f"{f['seconds']:.2f}s")
            for f in report["files"]]
    print()
    print(table(["文件", "字数", "块数", "耗时"], rows, [36, 10, 8, 8]))

    kb = report["kb_meta"]
    print(f"\n知识库显示名 : {kb['display_name']}")
    print(f"集合内部名   : {kb['name']}   （Chroma 只接受 ASCII 名称）")
    print(f"嵌入模型     : {kb['embedding_model']}   维度 {kb['embedding_dim']}")
    print(f"切分参数     : chunk_size={kb['chunk_size']}, overlap={kb['chunk_overlap']}")
    print(f"创建时间     : {kb['created_at']}")
    print(f"文档数/块数  : {len(report['files'])} / {report['total_chunks']}")
    print(f"总耗时       : {report['elapsed']:.2f}s")
    print(f"磁盘占用     : {pipeline.store.store_size()}")
    if report["failed"]:
        print(f"失败文件     : {report['failed']}")

    docs = pipeline.store.list_docs(report["kb"])
    doc_rows = [(d["source"], d["chunks"], f"{d['chars']:,}", d["doc_id"]) for d in docs]
    print("\n--- 库内文档清单 ---")
    print(table(["文档", "块数", "字数", "doc_id"], doc_rows, [36, 8, 10, 24]))

    md = ["# Step 4 入库报告", "",
          f"- 知识库：{kb['display_name']}（{kb['name']}）",
          f"- 嵌入模型：{kb['embedding_model']}（{kb['embedding_dim']} 维）",
          f"- 切分：chunk_size={kb['chunk_size']}，overlap={kb['chunk_overlap']}",
          f"- 文档 {len(report['files'])} 篇，块 {report['total_chunks']} 个，"
          f"耗时 {report['elapsed']:.2f}s，磁盘 {pipeline.store.store_size()}", "",
          "## 文件明细", "", "| 文件 | 字数 | 块数 | 耗时 |", "| --- | --- | --- | --- |"]
    for f in report["files"]:
        md.append(f"| {f['source']} | {f['chars']} | {f['chunks']} | {f['seconds']}s |")
    md += ["", "## 库内文档", "", "| 文档 | 块数 | 字数 | doc_id |", "| --- | --- | --- | --- |"]
    for d in docs:
        md.append(f"| {d['source']} | {d['chunks']} | {d['chars']} | {d['doc_id']} |")
    save_text(out / "index_report.md", "\n".join(md) + "\n")
    save_text(out / "kb_name.txt", kb["name"] + "\n")

    print("-" * 74)
    print(f"报告：{out / 'index_report.md'}")
    print(f"内部名：{out / 'kb_name.txt'}（后续 Step 5~8 默认按显示名找库）")
    print(f"INDEX_OK  入库 {len(report['files'])} 篇文档，共 {report['total_chunks']} 块。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
