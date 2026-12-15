# -*- coding: utf-8 -*-
"""页签 1：语料加载与统计。"""
from __future__ import annotations

from PyQt5.QtWidgets import QPushButton, QVBoxLayout, QWidget

from ...core import corpus, paths, sampledata, visualize
from .. import widgets


class CorpusTab(QWidget):
    def __init__(self):
        super().__init__()
        self.log = widgets.log_box("点击「加载语料」查看统计")
        self.btn = widgets.button("加载语料")
        self.btn.clicked.connect(self.run)

        lay = QVBoxLayout(self)
        lay.addWidget(self.btn)
        lay.addWidget(self.log, 1)

    def run(self):
        paths.ensure_dirs()
        path = sampledata.ensure_corpus()
        data = corpus.load_jsonl(path)
        train, test = corpus.split_train_test(data)
        st = corpus.stats(data, train, test)

        widgets.append(self.log, f"语料：{path}")
        widgets.append(self.log, f"总数 {st.total}（训练 {st.train} / 测试 {st.test}）")
        widgets.append(self.log, f"类别：{st.label_counts}")
        widgets.append(self.log, f"长度：最短 {st.length_min}，最长 {st.length_max}，"
                                  f"平均 {st.length_mean}")

        visualize.plot_label_distribution(st.label_counts,
                                          paths.figure_path("label_dist.png"))
        visualize.plot_length_distribution([len(t) for t in data.texts],
                                           paths.figure_path("length_dist.png"))
        widgets.append(self.log, f"图已保存到 {paths.FIGURES_DIR}")
