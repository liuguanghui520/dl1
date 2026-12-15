# -*- coding: utf-8 -*-
"""实验 4：文本向量化与相似度检索。

运行：python labs/lab4_vector_search.py
"""
from __future__ import annotations

import _common

from textlab.core import corpus, vectorize


def main() -> int:
    path = _common.ensure_corpus()
    data = corpus.load_jsonl(path)

    print("=" * 56)
    vr = vectorize.build_tfidf(data.texts)
    print(f"TF-IDF 矩阵：{vr.matrix.shape}（样本 × 特征）")

    svd, dense = vectorize.lsa_vectors(vr, n_components=50)
    print(f"LSA 稠密向量：{dense.shape}（压缩到 50 维）")

    query = "国产芯片实现突破"
    res = vectorize.search(query, vr, data.texts, topk=5)
    print(f"\n查询：{query}")
    for h in res.hits:
        print(f"  {h.score:.3f}  {h.text}")

    # 对比：同一查询在 LSA 空间里的结果（只演示向量形状，不做排序）
    print(f"\nLSA 向量示例（前 5 维）：{dense[0][:5].round(3)}")
    print("\n观察点：相似度检索只看词面重叠时，换一种说法就搜不到；"
          "LSA/Doc2Vec 试图缓解这个问题。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
