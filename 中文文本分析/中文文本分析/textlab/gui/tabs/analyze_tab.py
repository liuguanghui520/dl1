# -*- coding: utf-8 -*-
"""页签 5：单条文本分析。"""
from __future__ import annotations

from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from ...core import analyze, paths, trainer
from .. import widgets


class AnalyzeTab(QWidget):
    def __init__(self):
        super().__init__()
        self.text = QLineEdit("国足逆转取胜，球迷热议")
        self.model = QComboBox()
        self.model.addItems(paths.MODEL_NAMES)
        self.btn = widgets.button("分析")
        self.btn.clicked.connect(self.run)
        self.log = widgets.log_box("输出：分词 / 关键词 / 类别 / Top-3")

        row = QHBoxLayout()
        row.addWidget(self.text, 1)
        row.addWidget(self.model)
        row.addWidget(self.btn)

        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.log, 1)

    def run(self):
        text = self.text.text().strip()
        if not text:
            return
        name = self.model.currentText()
        path = paths.model_path(name)
        if not path.exists():
            cand = path.with_suffix(".pt")
            if cand.exists():
                path = cand
            else:
                widgets.append(self.log, f"模型不存在：{path}，请先到「模型训练」页签训练")
                return

        model = trainer.load_model(path)
        res = analyze.analyze_text(text, model)
        widgets.append(self.log, f"原文：{res.text}")
        widgets.append(self.log, f"分词：{' / '.join(res.tokens)}")
        widgets.append(self.log, f"关键词：{res.keywords}")
        widgets.append(self.log, f"预测：{res.label}（置信度 {res.confidence:.3f}）")
        widgets.append(self.log, f"Top-3：{res.top3}")
