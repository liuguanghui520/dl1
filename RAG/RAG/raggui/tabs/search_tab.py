# -*- coding: utf-8 -*-
"""③ 检索测试页签：只做向量检索，展示相似度、来源与命中块全文。"""
from __future__ import annotations

from typing import Any, Optional

from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)
from PyQt5.QtCore import Qt

from ragcore import config

from .. import services
from ..widgets import DataTable, TextPanel, hint_label
from .base import BaseTab


class SearchTab(BaseTab):
    """检索测试。"""

    title = "检索测试"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hits = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        row = QHBoxLayout()
        self.kb_box = QComboBox()
        self.kb_box.setMinimumWidth(200)
        row.addWidget(QLabel("知识库"))
        row.addWidget(self.kb_box)
        btn_reload = QPushButton("刷新")
        btn_reload.clicked.connect(self.reload_kbs)
        row.addWidget(btn_reload)
        row.addWidget(QLabel("Top-K"))
        self.spin_k = QSpinBox()
        self.spin_k.setRange(1, 20)
        self.spin_k.setValue(config.DEFAULT_TOP_K)
        row.addWidget(self.spin_k)
        self.query = QLineEdit()
        self.query.setPlaceholderText("输入问题，例如：为什么长文本推理时显存会被吃光？")
        row.addWidget(self.query, 1)
        self.btn_search = QPushButton("检索")
        self.btn_search.setFixedWidth(88)
        self.btn_search.setFixedHeight(30)
        row.addWidget(self.btn_search)
        layout.addLayout(row)

        self.summary = QLabel("—")
        self.summary.setStyleSheet("QLabel { color:#2d3748; }")
        layout.addWidget(self.summary)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("检索结果（按相似度降序）"))
        self.table = DataTable(["排名", "相似度", "来源", "块序号", "内容预览"])
        self.table.set_widths([46, 70, 180, 60, None])
        left_layout.addWidget(self.table, 1)
        splitter.addWidget(left)

        self.detail = TextPanel("命中块全文", "点击左侧任意一行查看该块完整内容……")
        splitter.addWidget(self.detail)
        splitter.setSizes([720, 620])
        layout.addWidget(splitter, 1)

        layout.addWidget(hint_label(
            "说明：相似度 = 1 - 余弦距离，越大越相关；它只是“检索相关度”，"
            "不代表答案正确。低于阈值（当前 %.2f）的结果在正式问答中会被拒答。"
            % config.RELEVANCE_THRESHOLD))
        layout.addWidget(QLabel("运行日志"))
        self.console.setFixedHeight(110)
        layout.addWidget(self.console)
        layout.addLayout(self.bottom_bar())

        self.btn_search.clicked.connect(self.do_search)
        self.query.returnPressed.connect(self.do_search)
        self.table.itemSelectionChanged.connect(self._on_select)

    # ------------------------------------------------------------ 数据
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # 每次切到本页都刷新知识库下拉：在「① 知识库」新建/删除了库之后，
        # 这里的列表必须立刻跟上（否则会拿着已删除的旧库名去检索）。
        if not self.busy:
            self.reload_kbs()

    def reload_kbs(self) -> None:
        try:
            rows = services.list_kbs()
        except Exception as exc:  # noqa: BLE001
            self.log(f"读取知识库失败：{exc}")
            return
        prev = self.kb_box.currentData()
        self.kb_box.clear()
        for r in rows:
            self.kb_box.addItem(f"{r['display_name']}（{r['chunk_count']} 块）", r["name"])
        if prev:
            j = self.kb_box.findData(prev)
            if j >= 0:
                self.kb_box.setCurrentIndex(j)

    def do_search(self) -> None:
        query = self.query.text().strip()
        if not query:
            self.log("请先输入问题。")
            return
        if not self.kb_box.count():
            self.log("没有可用知识库，请先入库（② 文档入库）。")
            return
        self.detail.set_text("")
        self.start_job(services.search, kb=self.kb_box.currentData(), query=query,
                       top_k=self.spin_k.value())

    def _on_select(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._hits):
            hit = self._hits[row]
            self.detail.set_text(
                f"来源：{hit['source']}　块序号：{hit['chunk_index']}　"
                f"相似度：{hit['score']:.4f}　doc_id：{hit['doc_id']}\n"
                f"{'-' * 60}\n{hit['content']}")

    # ------------------------------------------------------------ 渲染
    def on_finished(self, result: Any) -> None:
        if not isinstance(result, dict) or "hits" not in result:
            self.log(f"完成：{result}")
            return
        self._hits = result["hits"]
        self.table.fill([(h["rank"], f"{h['score']:.4f}", h["source"], h["chunk_index"],
                          h["content"][:60].replace("\n", " ")) for h in self._hits])
        verdict = "达到作答阈值" if result["confident"] else "低于阈值，正式问答将拒答"
        self.summary.setText(
            f"命中 {len(self._hits)} 块　最高相似度 {result['top_score']:.4f}　"
            f"耗时 {result['elapsed']}s　→ {verdict}")
        if self._hits:
            self.table.selectRow(0)
