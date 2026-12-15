# -*- coding: utf-8 -*-
"""实验 2：分词模式对比、自定义词典与词频。

运行：python labs/lab2_segment.py
"""
from __future__ import annotations

import _common

from textlab.core import corpus, paths, segment, visualize


def main() -> int:
    text = "国产大模型发布新版本，新能源汽车销量创新高"
    print("=" * 56)
    print(f"原句：{text}\n")

    print("【未加自定义词】")
    for mode, tokens in segment.compare_modes(text).items():
        print(f"  {mode:9s}: {' / '.join(tokens)}")

    print("\n【加入自定义词后】")
    segment.register_user_words()
    for mode, tokens in segment.compare_modes(text).items():
        print(f"  {mode:9s}: {' / '.join(tokens)}")

    path = _common.ensure_corpus()
    data = corpus.load_jsonl(path)
    freq = segment.word_freq(segment.tokenize_many(data.texts), topn=15)
    print("\n全语料 Top15 高频词：")
    for w, c in freq.pairs:
        print(f"  {w:8s} {c}")

    visualize.plot_top_words(freq.pairs, paths.figure_path("top_words.png"))
    print(f"\n词频图已保存到 {paths.FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
