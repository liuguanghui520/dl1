# -*- coding: utf-8 -*-
"""实验 1：语料加载、清洗与统计。

运行：python labs/lab1_corpus_stats.py
"""
from __future__ import annotations

import _common

from textlab.core import corpus, paths, visualize


def main() -> int:
    path = _common.ensure_corpus()
    data = corpus.load_jsonl(path)
    train, test = corpus.split_train_test(data)
    st = corpus.stats(data, train, test)

    print("=" * 56)
    print("语料统计")
    print(f"文件      : {path}")
    print(f"总数      : {st.total}")
    print(f"训练/测试 : {st.train} / {st.test}")
    print(f"类别分布  : {st.label_counts}")
    print(f"长度      : min={st.length_min} max={st.length_max} mean={st.length_mean}")

    print("\n清洗示例：")
    raw = "【重磅】大模型发布！！ https://example.com  😀"
    print(f"  原文: {raw}")
    print(f"  清洗: {corpus.clean_text(raw)}")

    visualize.plot_label_distribution(st.label_counts, paths.figure_path("label_dist.png"))
    visualize.plot_length_distribution([len(t) for t in data.texts],
                                       paths.figure_path("length_dist.png"))
    print(f"\n图已保存到 {paths.FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
