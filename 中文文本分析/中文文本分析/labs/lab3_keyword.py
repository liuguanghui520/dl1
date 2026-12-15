# -*- coding: utf-8 -*-
"""实验 3：关键词提取与主题模型。

运行：python labs/lab3_keyword.py
"""
from __future__ import annotations

import _common

from textlab.core import corpus, keyword


def main() -> int:
    path = _common.ensure_corpus()
    data = corpus.load_jsonl(path)
    text = "新能源汽车销量创新高，产业链加速成熟，多家企业跟进"

    print("=" * 56)
    print(f"文本：{text}\n")

    tr = keyword.textrank_keywords(text, topn=6)
    print("TextRank：")
    for w, s in tr.keywords:
        print(f"  {w:10s} {s}")

    vec, _, _ = keyword.build_tfidf(data.texts)
    tf = keyword.tfidf_keywords(text, vec, topn=6)
    print("\nTF-IDF：")
    for w, s in tf.keywords:
        print(f"  {w:10s} {s}")

    print("\nLDA 主题（n=3）：")
    topics = keyword.lda_topics(data.texts, n_topics=3, n_words=6)
    for i, words in enumerate(topics.topics, 1):
        print(f"  主题 {i}: {' / '.join(words)}")
    print(f"  困惑度: {topics.perplexity:.1f}")

    print("\n观察点：TextRank 偏向句内共现，TF-IDF 偏向全语料稀有词，"
          "两者结果不一致是正常的。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
