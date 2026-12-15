# -*- coding: utf-8 -*-
"""页签 3：关键词提取。"""
from __future__ import annotations

from PyQt5.QtWidgets import QHBoxLayout, QLineEdit, QSpinBox, QVBoxLayout, QWidget

from ...core import corpus, keyword, sampledata
from .. import widgets


class KeywordTab(QWidget):
    def __init__(self):
        super().__init__()
        self.text = QLineEdit("新能源汽车销量创新高，产业链加速成熟")
        self.topn = QSpinBox()
        self.topn.setRange(3, 15)
        self.topn.setValue(6)
        self.btn = widgets.button("提取")
        self.btn.clicked.connect(self.run)
        self.log = widgets.log_box()

        row = QHBoxLayout()
        row.addWidget(self.text, 1)
        row.addWidget(self.topn)
        row.addWidget(self.btn)

        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.log, 1)

    def run(self):
        text = self.text.text().strip()
        if not text:
            return
        n = self.topn.value()

        tr = keyword.textrank_keywords(text, topn=n)
        widgets.append(self.log, f"[TextRank] {tr.keywords}")

        path = sampledata.ensure_corpus()
        data = corpus.load_jsonl(path)
        vec, _, _ = keyword.build_tfidf(data.texts[:300])
        tf = keyword.tfidf_keywords(text, vec, topn=n)
        widgets.append(self.log, f"[TF-IDF]  {tf.keywords}")

        topics = keyword.lda_topics([t for t in data.texts[:300]], n_topics=3)
        widgets.append(self.log, f"[LDA] 主题数 {topics.n_topics}，困惑度 {topics.perplexity:.1f}")
        for i, words in enumerate(topics.topics, 1):
            widgets.append(self.log, f"    主题 {i}: {' / '.join(words)}")
