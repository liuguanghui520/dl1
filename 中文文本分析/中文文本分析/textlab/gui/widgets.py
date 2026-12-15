# -*- coding: utf-8 -*-
"""通用控件与辅助函数。"""
from __future__ import annotations

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QTextEdit, QWidget


def log_box(placeholder: str = "运行日志") -> QTextEdit:
    box = QTextEdit()
    box.setReadOnly(True)
    box.setPlaceholderText(placeholder)
    box.setFont(QFont("Consolas", 9))
    box.setMinimumHeight(180)
    return box


def append(box: QTextEdit, text: str) -> None:
    box.append(text)
    box.ensureCursorVisible()


def path_row(default: str = "") -> tuple[QWidget, QLineEdit]:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lab = QLabel("路径")
    edit = QLineEdit(default)
    lay.addWidget(lab)
    lay.addWidget(edit, 1)
    return w, edit


def button(text: str) -> QPushButton:
    b = QPushButton(text)
    b.setMinimumWidth(96)
    return b
