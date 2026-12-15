# -*- coding: utf-8 -*-
"""界面通用控件：日志台、路径选择行、只读表格、片段预览框。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import (
    QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QTableWidget, QVBoxLayout, QWidget,
)


class LogConsole(QPlainTextEdit):
    """只读日志台。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        self.setPlaceholderText("运行日志将显示在这里……")
        self.setFont(QFont("Consolas", 9))
        # 深色日志台：色板与样式表一起设，只设样式表时 viewport 可能仍按系统白底绘制
        pal = self.palette()
        pal.setColor(QPalette.Base, QColor("#1e2126"))
        pal.setColor(QPalette.Text, QColor("#d6dae2"))
        self.setPalette(pal)
        self.setStyleSheet(
            "QPlainTextEdit { background-color:#1e2126; color:#d6dae2;"
            " border:1px solid #3a3f48; }")

    def append_log(self, text: str) -> None:
        self.appendPlainText(str(text))


class BrowseRow(QWidget):
    """一行：标签 + 路径输入框 + 浏览按钮。"""

    def __init__(self, label: str, mode: str = "file", file_filter: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.mode = mode
        self.file_filter = file_filter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))
        self.edit = QLineEdit()
        layout.addWidget(self.edit, 1)
        self.btn = QPushButton("浏览…")
        self.btn.setFixedWidth(72)
        self.btn.clicked.connect(self._on_browse)
        layout.addWidget(self.btn)

    def _on_browse(self) -> None:
        if self.mode == "file":
            path, _ = QFileDialog.getOpenFileName(self, "选择文件", "",
                                                  self.file_filter or "所有文件 (*.*)")
        else:
            path = QFileDialog.getExistingDirectory(self, "选择目录")
        if path:
            self.edit.setText(path)

    def text(self) -> str:
        return self.edit.text().strip()

    def set_text(self, value: str) -> None:
        self.edit.setText(value)


class DataTable(QTableWidget):
    """只读表格，统一列宽策略。"""

    def __init__(self, headers, parent: Optional[QWidget] = None) -> None:
        super().__init__(0, len(headers), parent)
        self.setHorizontalHeaderLabels(list(headers))
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setAlternatingRowColors(True)

    def fill(self, rows) -> None:
        self.setRowCount(0)
        for row in rows:
            r = self.rowCount()
            self.insertRow(r)
            for c, value in enumerate(row):
                self.setItem(r, c, self._item(value))

    @staticmethod
    def _item(value):
        from PyQt5.QtWidgets import QTableWidgetItem

        item = QTableWidgetItem("" if value is None else str(value))
        item.setToolTip("" if value is None else str(value))
        return item

    def set_widths(self, widths) -> None:
        for i, w in enumerate(widths):
            if w is None:
                self.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)
            else:
                self.horizontalHeader().setSectionResizeMode(i, QHeaderView.Fixed)
                self.setColumnWidth(i, int(w))


class TextPanel(QGroupBox):
    """带标题的只读文本面板。"""

    def __init__(self, title: str, placeholder: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(title, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText(placeholder)
        layout.addWidget(self.text)

    def set_text(self, text: str) -> None:
        self.text.setPlainText(text)

    def append_text(self, text: str) -> None:
        self.text.appendPlainText(text)


def open_in_explorer(path) -> None:
    """在资源管理器中打开文件所在目录。"""
    p = Path(path)
    if p.is_file():
        p = p.parent
    if p.exists():
        os.startfile(str(p))  # type: ignore[attr-defined]


def hint_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("QLabel { color:#5b6472; }")
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label
