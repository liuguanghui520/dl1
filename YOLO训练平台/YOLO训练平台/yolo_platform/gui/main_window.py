# -*- coding: utf-8 -*-
"""主窗口: 标签页组织 数据准备 / 校验 / 训练 / 评估 / 推理。"""
from __future__ import annotations

from PyQt5.QtWidgets import (
    QMainWindow, QMessageBox, QTabWidget,
)

from .. import __version__
from ..core import paths
from .tabs.dataset_tab import DatasetTab
from .tabs.eval_tab import EvalTab
from .tabs.infer_tab import InferTab
from .tabs.train_tab import TrainTab
from .tabs.validate_tab import ValidateTab
from .widgets import open_in_explorer


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"YOLO 训练平台(重构版) v{__version__}")
        self.resize(1280, 860)
        self._build_menu()
        self._build_tabs()
        self.statusBar().showMessage("就绪")

    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(DatasetTab(), "数据准备")
        self.tabs.addTab(ValidateTab(), "数据校验")
        self.tabs.addTab(TrainTab(), "模型训练")
        self.tabs.addTab(EvalTab(), "模型评估")
        self.tabs.addTab(InferTab(), "模型推理")
        self.setCentralWidget(self.tabs)

    def _build_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        act_raw = file_menu.addAction("打开原始数据目录")
        act_raw.triggered.connect(lambda: open_in_explorer(paths.RAW_DATA_DIR))
        act_proc = file_menu.addAction("打开处理后数据目录")
        act_proc.triggered.connect(lambda: open_in_explorer(paths.PROCESSED_DATA_DIR))
        act_runs = file_menu.addAction("打开运行产物目录")
        act_runs.triggered.connect(lambda: open_in_explorer(paths.RUNS_DIR))

        help_menu = menubar.addMenu("帮助")
        act_about = help_menu.addAction("关于")
        act_about.triggered.connect(self._about)

    def _about(self) -> None:
        QMessageBox.about(
            self, "关于",
            f"<b>YOLO 训练平台(重构版)</b> v{__version__}<br><br>"
            "基于 Ultralytics YOLO 与 PyQt5(Qt5) 的目标检测训练 / 评估 / 推理平台。<br>"
            "功能: 数据集转换与划分、数据质检、模型训练、评估、可视化推理。")
