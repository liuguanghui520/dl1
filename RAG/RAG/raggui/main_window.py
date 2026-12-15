# -*- coding: utf-8 -*-
"""RAG 实验平台主窗口：五个功能页签 + 状态栏 + 关于。"""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAction, QApplication, QLabel, QMainWindow, QMessageBox, QTabWidget,
)

from ragcore import ROOT

from . import __version__
from .tabs import AskTab, EvalTab, IngestTab, KbTab, SearchTab


class MainWindow(QMainWindow):
    """主窗口。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"RAG 检索增强生成实验平台 v{__version__}")
        self.resize(1360, 860)

        self.tabs = QTabWidget()
        self.kb_tab = KbTab()
        self.ingest_tab = IngestTab()
        self.search_tab = SearchTab()
        self.ask_tab = AskTab()
        self.eval_tab = EvalTab()
        for widget, title in (
            (self.kb_tab, "① 知识库"),
            (self.ingest_tab, "② 文档入库"),
            (self.search_tab, "③ 检索测试"),
            (self.ask_tab, "④ RAG 问答"),
            (self.eval_tab, "⑤ 评估"),
        ):
            self.tabs.addTab(widget, title)
        self.setCentralWidget(self.tabs)

        self._build_menu()
        self.statusBar().addWidget(QLabel(f"工程根目录：{ROOT}"))
        self.tabs.currentChanged.connect(self._on_tab_changed)

    # ------------------------------------------------------------ 菜单
    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("帮助")
        about = QAction("关于", self)
        about.triggered.connect(self._show_about)
        menu.addAction(about)
        quit_action = QAction("退出", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(QApplication.quit)
        menu.addAction(quit_action)

    def _show_about(self) -> None:
        QMessageBox.information(
            self, "关于",
            f"RAG 检索增强生成实验平台 v{__version__}\n\n"
            "检索：BAAI/bge-small-zh-v1.5 向量 + Chroma 持久化向量库\n"
            "生成：OpenAI 兼容大模型接口 / 离线抽取式（无 Key 也能跑）\n"
            "功能：知识库管理 / 文档入库 / 检索测试 / RAG 问答 / 量化评估\n\n"
            "教学工程：分步脚本见 steps/，原理说明见 实验说明.md")

    def _on_tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        self.statusBar().showMessage(self.tabs.tabText(index), 3000)
        widget.setFocus(Qt.OtherFocusReason)

    def busy_tabs(self) -> list:
        names = []
        for i in range(self.tabs.count()):
            widget = self.tabs.widget(i)
            if getattr(widget, "busy", False):
                names.append(self.tabs.tabText(i))
        return names

    def closeEvent(self, event) -> None:  # noqa: N802
        busy = self.busy_tabs()
        if busy:
            QMessageBox.information(self, "任务进行中",
                                    "以下页签仍有任务在运行，请等待完成或点“停止”后再退出：\n"
                                    + "\n".join(busy))
            event.ignore()
            return
        super().closeEvent(event)
