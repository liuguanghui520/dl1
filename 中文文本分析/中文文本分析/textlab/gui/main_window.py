# -*- coding: utf-8 -*-
"""主窗口：五个页签 + 菜单。"""
from __future__ import annotations

import os
import subprocess
import sys

from PyQt5.QtWidgets import QAction, QMainWindow, QTabWidget

from ..core import paths
from .tabs.analyze_tab import AnalyzeTab
from .tabs.corpus_tab import CorpusTab
from .tabs.keyword_tab import KeywordTab
from .tabs.segment_tab import SegmentTab
from .tabs.train_tab import TrainTab

TAB_TITLES = ["语料与统计", "分词与词频", "关键词与主题", "模型训练与评估", "单条文本分析"]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TextLab · 中文文本分析平台")
        self.resize(1000, 720)

        self.tabs = QTabWidget()
        self.tabs.addTab(CorpusTab(), TAB_TITLES[0])
        self.tabs.addTab(SegmentTab(), TAB_TITLES[1])
        self.tabs.addTab(KeywordTab(), TAB_TITLES[2])
        self.tabs.addTab(TrainTab(), TAB_TITLES[3])
        self.tabs.addTab(AnalyzeTab(), TAB_TITLES[4])
        self.setCentralWidget(self.tabs)

        menu = self.menuBar().addMenu("工具")
        act_out = QAction("打开输出目录", self)
        act_out.triggered.connect(lambda: self._open(paths.OUTPUTS_DIR))
        menu.addAction(act_out)
        act_data = QAction("打开数据目录", self)
        act_data.triggered.connect(lambda: self._open(paths.DATA_DIR))
        menu.addAction(act_data)

        self.statusBar().showMessage("就绪")

    def _open(self, path):
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # noqa: S606
        else:
            subprocess.Popen(["xdg-open", str(path)])  # noqa: S603,S607
