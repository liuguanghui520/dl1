# -*- coding: utf-8 -*-
"""④ RAG 问答页签：检索 + 提示词 + 生成，展示答案、来源与完整提示词。"""
from __future__ import annotations

from typing import Any, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
    QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from ragcore import config, prompt as prompt_mod

from .. import services
from ..widgets import DataTable, hint_label
from .base import BaseTab


class AskTab(BaseTab):
    """RAG 问答。"""

    title = "RAG 问答"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hits = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        row = QHBoxLayout()
        self.kb_box = QComboBox()
        self.kb_box.setMinimumWidth(190)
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
        row.addWidget(QLabel("模板"))
        self.cmb_tpl = QComboBox()
        for key, tpl in prompt_mod.TEMPLATES.items():
            self.cmb_tpl.addItem(tpl["label"], key)
        row.addWidget(self.cmb_tpl)
        row.addWidget(QLabel("生成方式"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("自动（有 Key 用大模型）", "auto")
        self.cmb_mode.addItem("离线抽取式", "offline")
        self.cmb_mode.addItem("大模型生成", "llm")
        row.addWidget(self.cmb_mode)
        layout.addLayout(row)

        row2 = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setPlaceholderText("输入问题，例如：RAG 上线前要检查哪些工程项？")
        self.btn_ask = QPushButton("提问")
        self.btn_ask.setFixedWidth(88)
        self.btn_ask.setFixedHeight(30)
        row2.addWidget(self.query, 1)
        row2.addWidget(self.btn_ask)
        layout.addLayout(row2)

        self.status = QLabel("—")
        self.status.setStyleSheet("QLabel { color:#2d3748; }")
        layout.addWidget(self.status)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("答案"))
        self.answer = QTextEdit()
        self.answer.setReadOnly(True)
        self.answer.setPlaceholderText("答案将显示在这里；离线模式会给出抽取式片段。")
        left_layout.addWidget(self.answer, 2)
        left_layout.addWidget(QLabel("参考来源（按相似度降序）"))
        self.table = DataTable(["来源", "块序号", "相似度", "内容预览"])
        self.table.set_widths([180, 60, 70, None])
        left_layout.addWidget(self.table, 1)
        splitter.addWidget(left)

        self.right_tabs = QTabWidget()
        from ..widgets import TextPanel

        self.prompt_panel = TextPanel("完整提示词", "提问后显示实际发给模型的提示词……")
        self.ctx_panel = TextPanel("检索上下文", "提问后显示带编号的上下文……")
        self.right_tabs.addTab(self.prompt_panel, "提示词")
        self.right_tabs.addTab(self.ctx_panel, "上下文")
        splitter.addWidget(self.right_tabs)
        splitter.setSizes([760, 600])
        layout.addWidget(splitter, 1)

        layout.addWidget(hint_label(
            "提示：检索相似度低于 %.2f 时系统会拒答（拒绝编造），"
            "这是抑制幻觉的关键设计；想让它“硬答”可以到 ③ 检索测试页看命中了什么。"
            % config.RELEVANCE_THRESHOLD))
        layout.addWidget(QLabel("运行日志"))
        self.console.setFixedHeight(110)
        layout.addWidget(self.console)
        layout.addLayout(self.bottom_bar())

        self.btn_ask.clicked.connect(self.do_ask)
        self.query.returnPressed.connect(self.do_ask)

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

    def do_ask(self) -> None:
        query = self.query.text().strip()
        if not query:
            self.log("请先输入问题。")
            return
        if not self.kb_box.count():
            self.log("没有可用知识库，请先入库（② 文档入库）。")
            return
        self.answer.clear()
        self.table.fill([])
        self.start_job(services.ask, kb=self.kb_box.currentData(), query=query,
                       top_k=self.spin_k.value(), template=self.cmb_tpl.currentData(),
                       mode=self.cmb_mode.currentData())

    # ------------------------------------------------------------ 渲染
    def on_finished(self, result: Any) -> None:
        if not isinstance(result, dict) or "answer" not in result:
            self.log(f"完成：{result}")
            return
        self._hits = result["hits"]
        self.answer.setPlainText(result["answer"])
        self.table.fill([(h["source"], h["chunk_index"], f"{h['score']:.4f}",
                          h["content"][:70].replace("\n", " ")) for h in self._hits])
        self.prompt_panel.set_text(result["prompt"]["full"])
        from ragcore.prompt import format_context

        self.ctx_panel.set_text(format_context(self._hits) or "（无检索结果）")
        st = result["prompt_stats"]
        self.status.setText(
            f"模式 {result['mode']}（{result['provider']}）　检索 {len(self._hits)} 块　"
            f"最高相似度 {result['top_score']:.4f}（阈值 {result['threshold']:.2f}）　"
            f"提示词 {st['total_chars']} 字 ≈ {st['approx_tokens']} token　"
            f"耗时 {result['elapsed']}s")
