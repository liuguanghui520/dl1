# -*- coding: utf-8 -*-
"""界面通用控件与小部件。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QWidget,
)


def browse_file(parent: QWidget, caption: str, file_filter: str = "") -> Optional[str]:
    path, _ = QFileDialog.getOpenFileName(parent, caption, "", file_filter)
    return path or None


def browse_dir(parent: QWidget, caption: str) -> Optional[str]:
    path = QFileDialog.getExistingDirectory(parent, caption)
    return path or None


class BrowseRow(QWidget):
    """一行: 标签 + 可编辑路径框 + 浏览按钮。"""

    def __init__(self, label: str, mode: str = "dir",
                 file_filter: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.mode = mode
        self.file_filter = file_filter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(label))
        self.edit = QLineEdit()
        layout.addWidget(self.edit, 1)
        self.btn = QPushButton("浏览...")
        self.btn.clicked.connect(self._on_browse)
        layout.addWidget(self.btn)

    def _on_browse(self) -> None:
        if self.mode == "file":
            path = browse_file(self, "选择文件", self.file_filter)
        else:
            path = browse_dir(self, "选择目录")
        if path:
            self.edit.setText(path)

    def text(self) -> str:
        return self.edit.text().strip()

    def set_text(self, value: str) -> None:
        self.edit.setText(value)

    @property
    def line_edit(self) -> QLineEdit:
        return self.edit


class LogConsole(QPlainTextEdit):
    """只读日志控制台。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        self.setPlaceholderText("运行日志将显示在这里...")

    def append_log(self, text: str) -> None:
        self.appendPlainText(text)

    def clear(self) -> None:
        super().clear()


def open_in_explorer(path: str | Path) -> None:
    """在系统资源管理器中打开目录(若存在)。"""
    import os
    import subprocess
    p = Path(path)
    if p.is_file():
        p = p.parent
    if p.exists():
        os.startfile(str(p))  # type: ignore[attr-defined]  # Windows
