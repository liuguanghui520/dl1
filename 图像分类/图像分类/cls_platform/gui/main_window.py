# -*- coding: utf-8 -*-
"""主窗口: 标签页组织 数据可视化 / 数据增强 / 训练 / 评估 / 单图预测。"""
from __future__ import annotations

from PyQt5.QtWidgets import QMainWindow, QMessageBox, QTabWidget

from .. import __version__
from ..core import paths
from .tabs.augment_tab import AugmentTab
from .tabs.data_tab import DataTab
from .tabs.eval_tab import EvalTab
from .tabs.predict_tab import PredictTab
from .tabs.train_tab import TrainTab
from .widgets import open_in_explorer


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"CIFAR-10 图像分类实验平台 v{__version__}")
        self.resize(1180, 820)
        self._build_menu()
        self._build_tabs()
        self.statusBar().showMessage("就绪")

    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(DataTab(), "数据可视化")
        self.tabs.addTab(AugmentTab(), "数据增强")
        self.tabs.addTab(TrainTab(), "模型训练")
        self.tabs.addTab(EvalTab(), "模型评估")
        self.tabs.addTab(PredictTab(), "单图预测")
        self.setCentralWidget(self.tabs)

    def _build_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")
        act_data = file_menu.addAction("打开数据集目录")
        act_data.triggered.connect(lambda: open_in_explorer(paths.DATA_DIR))
        act_out = file_menu.addAction("打开输出目录")
        act_out.triggered.connect(lambda: open_in_explorer(paths.OUTPUTS_DIR))

        help_menu = menubar.addMenu("帮助")
        act_about = help_menu.addAction("关于")
        act_about.triggered.connect(self._about)

    def _about(self) -> None:
        QMessageBox.about(
            self, "关于",
            f"<b>CIFAR-10 图像分类实验平台</b> v{__version__}<br><br>"
            "基于 PyTorch / torchvision 与 PyQt5(Qt5) 的教学演示平台。<br>"
            "功能: 数据可视化、数据增强、SmallCNN / ResNet18 训练、"
            "混淆矩阵评估与单图 Top-K 预测。")
