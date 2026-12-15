# -*- coding: utf-8 -*-
"""页签 2：分词与词频。"""
from __future__ import annotations

from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from ...core import corpus, paths, sampledata, segment, visualize
from .. import widgets


class SegmentTab(QWidget):
    def __init__(self):
        super().__init__()
        self.text = QLineEdit("国产大模型发布新版本，量子计算取得突破")
        self.mode = QComboBox()
        self.mode.addItems(["accurate", "full", "search"])
        self.btn = widgets.button("分词")
        self.btn.clicked.connect(self.run)
        self.log = widgets.log_box()

        row = QHBoxLayout()
        row.addWidget(self.text, 1)
        row.addWidget(self.mode)
        row.addWidget(self.btn)

        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.log, 1)

    def run(self):
        segment.register_user_words()
        text = self.text.text().strip()
        if not text:
            return
        for mode, tokens in segment.compare_modes(text).items():
            widgets.append(self.log, f"[{mode}] {len(tokens)} 个词：{' / '.join(tokens)}")

        path = sampledata.ensure_corpus()
        data = corpus.load_jsonl(path)
        freq = segment.word_freq(segment.tokenize_many(data.texts[:200]), topn=15)
        widgets.append(self.log, f"Top15：{freq.pairs}")
        visualize.plot_top_words(freq.pairs, paths.figure_path("top_words.png"))
        widgets.append(self.log, "词频图已保存")
