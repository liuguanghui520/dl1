# -*- coding: utf-8 -*-
"""① 知识库页签：新建 / 删除 / 清空知识库，查看库内文档与分块。"""
from __future__ import annotations

from typing import Any, Optional

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSplitter, QVBoxLayout, QWidget,
)

from .. import services
from ..widgets import DataTable, TextPanel
from .base import BaseTab


class KbTab(BaseTab):
    """知识库管理。"""

    title = "知识库"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._kb_rows = []
        self._docs = []
        # 当前这次任务的类型：kbs / docs / chunks / other。
        # 不能靠「结果长什么样」去猜——空文档列表和空知识库列表都是 []，
        # 曾经因此把“该库没有文档”当成“没有知识库”渲染，表格被清空。
        self._pending = "other"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        bar = QHBoxLayout()
        self.btn_refresh = QPushButton("刷新列表")
        self.btn_new = QPushButton("新建知识库")
        self.btn_delete = QPushButton("删除知识库")
        self.btn_clear = QPushButton("清空分块")
        for b in (self.btn_refresh, self.btn_new, self.btn_delete, self.btn_clear):
            b.setFixedHeight(30)
            bar.addWidget(b)
        bar.addStretch(1)
        self.info = QLabel("—")
        self.info.setStyleSheet("QLabel { color:#4a5568; }")
        bar.addWidget(self.info)
        layout.addLayout(bar)

        self.kb_table = DataTable(["显示名", "文档数", "块数", "嵌入模型", "维度", "创建时间", "内部名"])
        self.kb_table.set_widths([100, 50, 42, 100, 38, 112, 138])

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.doc_table = DataTable(["文档", "块数", "字数", "doc_id"])
        self.chunk_panel = TextPanel("分块内容（选中左侧文档）", "点击左侧文档查看它的分块……")
        right_layout.addWidget(QLabel("库内文档"))
        right_layout.addWidget(self.doc_table, 1)
        right_layout.addWidget(self.chunk_panel, 2)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("知识库列表"))
        left_layout.addWidget(self.kb_table, 1)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([620, 740])
        layout.addWidget(splitter, 1)

        layout.addWidget(QLabel("运行日志"))
        self.console.setFixedHeight(120)
        layout.addWidget(self.console)
        layout.addLayout(self.bottom_bar())

        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_new.clicked.connect(self.create_kb)
        self.btn_delete.clicked.connect(self.delete_kb)
        self.btn_clear.clicked.connect(self.clear_kb)
        self.kb_table.itemSelectionChanged.connect(self._on_kb_selected)
        self.doc_table.itemSelectionChanged.connect(self._on_doc_selected)

    # ------------------------------------------------------------ 数据
    def _run(self, kind: str, func, **kwargs) -> bool:
        """带类型标注地跑一次同步任务；没跑起来就把标注复位。"""
        self._pending = kind
        if not self.run_sync(func, **kwargs):
            self._pending = "other"
            return False
        return True

    def refresh(self) -> None:
        self._run("kbs", services.list_kbs)

    def create_kb(self) -> None:
        name, ok = QInputDialog.getText(self, "新建知识库", "知识库名称（中文即可）：")
        if not ok or not name.strip():
            return
        desc, _ = QInputDialog.getText(self, "新建知识库", "描述（可留空）：")
        self._pending = "other"
        self.start_job(services.create_kb, display_name=name.strip(), description=desc.strip())

    def current_kb(self) -> Optional[dict]:
        row = self.kb_table.currentRow()
        if 0 <= row < len(self._kb_rows):
            return self._kb_rows[row]
        return None

    def delete_kb(self) -> None:
        kb = self.current_kb()
        if not kb:
            QMessageBox.information(self, "提示", "请先在左侧选择一个知识库。")
            return
        if QMessageBox.question(self, "确认删除",
                                f"确定删除知识库「{kb['display_name']}」及其全部 {kb['chunk_count']} 个分块？"
                                "\n此操作不可撤销。") != QMessageBox.Yes:
            return
        self._pending = "other"
        self.start_job(services.delete_kb, name=kb["name"])

    def clear_kb(self) -> None:
        kb = self.current_kb()
        if not kb:
            QMessageBox.information(self, "提示", "请先在左侧选择一个知识库。")
            return
        if QMessageBox.question(self, "确认清空",
                                f"清空「{kb['display_name']}」的 {kb['chunk_count']} 个分块？"
                                "\n知识库本身会保留。") != QMessageBox.Yes:
            return
        self._pending = "other"
        self.start_job(services.clear_kb, name=kb["name"])

    def _on_kb_selected(self) -> None:
        # 放到信号处理函数之外再干活（singleShot 0）：在 itemSelectionChanged
        # 里直接调 Chroma 读数据，实测会偶发崩溃，延后一拍最稳。
        QTimer.singleShot(0, self._load_docs)

    def _load_docs(self) -> None:
        """加载当前选中知识库的文档清单（选中动作可能没触发选中变化信号，单独抽出来）。"""
        kb = self.current_kb()
        if not kb or self.busy:
            return
        self.chunk_panel.set_text("")
        self._run("docs", services.list_docs, kb=kb["name"])

    def _on_doc_selected(self) -> None:
        QTimer.singleShot(0, self._load_chunks)

    def _load_chunks(self) -> None:
        kb = self.current_kb()
        row = self.doc_table.currentRow()
        if not kb or not (0 <= row < len(self._docs)) or self.busy:
            return
        self._run("chunks", services.get_chunks, kb=kb["name"],
                  doc_id=self._docs[row]["doc_id"], limit=200)

    # ------------------------------------------------------------ 渲染
    def on_finished(self, result: Any) -> None:
        kind, self._pending = self._pending, "other"
        if kind == "kbs":
            self._render_kbs(result or [])
        elif kind == "docs":
            self._docs = list(result or [])
            self.doc_table.fill([(d["source"], d["chunks"], f"{d['chars']:,}", d["doc_id"])
                                 for d in self._docs])
            self.log(f"文档 {len(self._docs)} 篇")
            if not self._docs:
                self.chunk_panel.set_text("（该知识库还没有文档，去「② 文档入库」添加）")
        elif kind == "chunks":
            self._render_chunks(list(result or []))
        elif isinstance(result, dict) and "display_name" in result:
            self.log(f"知识库就绪：{result['display_name']}（{result['name']}）")
            self.refresh()
        else:
            self.log(f"操作完成：{result}")
            self.refresh()

    def _render_kbs(self, rows) -> None:
        self._kb_rows = rows
        self.kb_table.fill([(r["display_name"], r["doc_count"], r["chunk_count"],
                             r["embedding_model"], r["embedding_dim"],
                             str(r["created_at"])[:10], r["name"]) for r in rows])
        total_chunks = sum(r["chunk_count"] for r in rows)
        self.info.setText(f"知识库 {len(rows)} 个，分块合计 {total_chunks}")
        if rows:
            # 刷新完自动选中第一个知识库并直接加载文档清单；
            # 用 singleShot 延后一拍，等 busy 标记清掉再执行，否则会被忽略
            QTimer.singleShot(0, self._autoload_first)

    def _autoload_first(self, tries: int = 0) -> None:
        """刷新结束后自动选中第一个知识库并加载它的文档清单。

        刷新任务的线程要等 _cleanup 才把 busy 清掉，所以这里带重试。
        """
        if self.busy:
            if tries < 25:
                QTimer.singleShot(200, lambda: self._autoload_first(tries + 1))
            return
        if self.kb_table.rowCount():
            self.kb_table.selectRow(0)
            self._load_docs()

    def _render_chunks(self, rows) -> None:
        if not rows:
            self.chunk_panel.set_text("（该文档没有分块）")
            return
        parts = [f"共 {len(rows)} 块（最多显示 200 块）", ""]
        for r in rows:
            parts.append(f"--- 第 {r['chunk_index']} 块 · {r['char_count']} 字 · id={r['id']} ---")
            parts.append(r["content"])
            parts.append("")
        self.chunk_panel.set_text("\n".join(parts))
