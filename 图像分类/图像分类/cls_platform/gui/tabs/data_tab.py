# -*- coding: utf-8 -*-
"""数据可视化页签: 数据集规模、类别分布与样本网格。"""
from __future__ import annotations

from typing import Any

import numpy as np
from PyQt5.QtCore import QThread, Qt
from PyQt5.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ...core import dataset, paths, visualize
from ..workers import TaskWorker
from ..widgets import LogConsole


class DataTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("数据集概览")
        row = QHBoxLayout(box)
        self.btn_run = QPushButton("加载并可视化 CIFAR-10")
        self.btn_run.clicked.connect(self._on_run)
        self.summary = QLabel("尚未加载")
        row.addWidget(self.btn_run)
        row.addWidget(self.summary, 1)
        root.addWidget(box)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["类别", "训练集数量", "测试集数量"])
        self.table.setMaximumHeight(180)
        root.addWidget(self.table)

        pics = QHBoxLayout()
        self.lbl_dist = QLabel("类别分布图")
        self.lbl_dist.setAlignment(Qt.AlignCenter)
        self.lbl_dist.setMinimumSize(380, 260)
        self.lbl_dist.setStyleSheet("background: #222; color: #aaa;")
        self.lbl_grid = QLabel("样本网格")
        self.lbl_grid.setAlignment(Qt.AlignCenter)
        self.lbl_grid.setMinimumSize(380, 260)
        self.lbl_grid.setStyleSheet("background: #222; color: #aaa;")
        pics.addWidget(self.lbl_dist, 1)
        pics.addWidget(self.lbl_grid, 1)
        root.addLayout(pics, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(110)
        root.addWidget(self.console)

    # ------------------------------------------------------------------ #
    def _on_run(self) -> None:
        self.btn_run.setEnabled(False)
        self.summary.setText("加载中...")
        self.table.setRowCount(0)
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            cb["log"]("加载 CIFAR-10 数据集...")
            train_ds = dataset.load_cifar10(train=True)
            test_ds = dataset.load_cifar10(train=False)
            info = dataset.dataset_summary(train_ds, test_ds)

            dist_path = paths.OUTPUTS_DIR / "数据分布.png"
            visualize.plot_class_distribution(info["train_counts"], dist_path)

            images, titles = [], []
            for i, cls in enumerate(paths.CLASSES):
                idx = train_ds.targets.index(i)
                img, _ = train_ds[idx]
                images.append(np.asarray(img))
                titles.append(cls)
            grid_path = paths.OUTPUTS_DIR / "样本网格.png"
            visualize.plot_sample_grid(images, titles, grid_path, n_cols=5)

            cb["log"](f"训练集 {info['train_size']} 张, 测试集 {info['test_size']} 张, "
                      f"{info['num_classes']} 类")
            return {"info": info, "dist_path": str(dist_path),
                    "grid_path": str(grid_path)}

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, result: Any) -> None:
        info = result["info"]
        self.summary.setText(
            f"训练 {info['train_size']} / 测试 {info['test_size']} / {info['num_classes']} 类")
        for cls, tr, te in zip(info["classes"], info["train_counts"], info["test_counts"]):
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(cls))
            self.table.setItem(r, 1, QTableWidgetItem(str(tr)))
            self.table.setItem(r, 2, QTableWidgetItem(str(te)))
        from PyQt5.QtGui import QPixmap
        self.lbl_dist.setPixmap(QPixmap(result["dist_path"]).scaled(
            380, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.lbl_grid.setPixmap(QPixmap(result["grid_path"]).scaled(
            380, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("加载失败")
        self._cleanup()

    def _cleanup(self) -> None:
        self.btn_run.setEnabled(True)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None

    def closeEvent(self, event: Any) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
        self._cleanup()
        super().closeEvent(event)
