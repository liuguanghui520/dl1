"""Step 3：文本向量化与语义相似度（可单独运行）

运　行： python steps/step3_embed.py
做什么： 加载本地嵌入模型 BGE-small-zh-v1.5，编码一组精心设计的句子，
        计算两两余弦相似度矩阵，验证“语义相近 → 向量相近”。
你会看到：
        ① 模型信息：后端、维度、加载耗时、单条编码耗时；
        ② 相似度矩阵（1.00 是自己和自己）；
        ③ 三组对照：同义不同词 / 主题相关 / 完全无关 的相似度分层。
你要做什么： 从你熟悉的课程里改写两句同一意思的话（用词尽量不同），
        看它们的相似度是否仍在 0.8 以上；再找两句字面相同但含义不同的句子观察。
验　收： 末尾打印 EMBED_OK；“同义改写”的相似度显著高于“完全无关”。
"""

from __future__ import annotations

import time

import numpy as np

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table

from ragcore import config
from ragcore.embedder import get_embedder

SENTENCES = [
    "RAG 先从知识库检索相关片段，再交给大模型生成答案。",
    "检索增强生成会先找资料，再让模型基于资料回答。",   # 与上一句同义改写
    "向量数据库用近似最近邻索引加速相似度检索。",
    "HNSW 是一种分层图结构的最近邻检索算法。",          # 与上一句主题相关
    "切分文本时要给相邻块留出一定的重叠部分。",
    "红烧肉要小火慢炖两个小时才软糯入味。",             # 与前几句完全无关
]


def main() -> int:
    out = banner("step3_embed", "Step 3  文本向量化与语义相似度",
                 "目标：亲眼看到“语义相近 = 向量距离近”，这是向量检索的根基。")

    ensure_model()
    t0 = time.time()
    emb = get_embedder("auto")
    load_s = time.time() - t0
    print(f"后端        : {emb.backend}")
    print(f"模型        : {getattr(emb, 'name', '')}")
    print(f"向量维度    : {emb.dim}")
    print(f"加载耗时    : {load_s:.2f}s")

    t1 = time.time()
    vecs = emb.encode(SENTENCES)
    encode_s = time.time() - t1
    print(f"编码 {len(SENTENCES)} 句耗时 : {encode_s * 1000:.0f} ms "
          f"（单句 {encode_s / len(SENTENCES) * 1000:.1f} ms）")
    print(f"向量形状    : {vecs.shape}   dtype={vecs.dtype}")
    print(f"第一句向量前 8 维 : {np.round(vecs[0][:8], 4).tolist()}")

    sim = emb.similarity_matrix(SENTENCES)
    print("\n--- 两两余弦相似度矩阵 ---")
    print("      " + "  ".join(f"[{i}]  " for i in range(len(SENTENCES))))
    for i, row in enumerate(sim):
        print(f"[{i}]  " + "  ".join(f"{v:5.3f}" for v in row))

    pairs = [
        ("同义改写", 0, 1),
        ("主题相关", 2, 3),
        ("部分相关", 0, 2),
        ("完全无关", 0, 5),
        ("完全无关", 3, 5),
    ]
    rows = [(name, f"[{a}]{SENTENCES[a][:14]}…", f"[{b}]{SENTENCES[b][:14]}…",
             f"{sim[a][b]:.4f}") for name, a, b in pairs]
    print("\n--- 相似度分层 ---")
    print(table(["关系", "句子 A", "句子 B", "相似度"], rows, [10, 34, 34, 8]))

    same = sim[0][1]
    unrelated = max(sim[0][5], sim[3][5], sim[1][5])
    print(f"\n同义改写 {same:.3f}  vs  无关句最大 {unrelated:.3f} "
          f"→ 差值 {same - unrelated:.3f}")
    print("解读：嵌入模型把“说法不同、意思相同”的句子拉近，把无关句子推远。"
          "\n      如果同义改写相似度低于 0.7，说明后端是 hash 兜底（只有字面相似度）。")

    report = [
        "# Step 3 向量化报告", "",
        f"- 后端：{emb.backend}（{getattr(emb, 'name', '')}）",
        f"- 维度：{emb.dim}",
        f"- 加载耗时：{load_s:.2f}s；编码 {len(SENTENCES)} 句：{encode_s * 1000:.0f} ms",
        f"- 同义改写相似度：{same:.4f}",
        f"- 无关句最大相似度：{unrelated:.4f}", "",
        "## 相似度矩阵", "",
        "| | " + " | ".join(str(i) for i in range(len(SENTENCES))) + " |",
        "| --- |" + " --- |" * len(SENTENCES),
    ]
    for i, row in enumerate(sim):
        report.append(f"| [{i}] | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    save_text(out / "embed_report.md", "\n".join(report) + "\n")

    print("-" * 74)
    print(f"报告：{out / 'embed_report.md'}")
    print("EMBED_OK  向量化与相似度计算完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
