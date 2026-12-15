# -*- coding: utf-8 -*-
"""数据增强页签: 对单张样本对比多种增强算子效果。"""
from __future__ import annotations

from typing import Any

from PyQt5.QtCore import QThread, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ...core import augment, dataset, paths, visualize
from ..workers import TaskWorker
from ..widgets import LogConsole


class AugmentTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("增强演示参数")
        row = QHBoxLayout(box)
        row.addWidget(QLabel("样本下标:"))
        self.spin_idx = QSpinBox()
        self.spin_idx.setRange(0, 49999)
        self.spin_idx.setValue(7)
        row.addWidget(self.spin_idx)
        self.btn_run = QPushButton("生成增强对比")
        self.btn_run.clicked.connect(self._on_run)
        row.addWidget(self.btn_run)
        row.addStretch(1)
        root.addWidget(box)

        self.lbl_img = QLabel("尚未生成增强对比图")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setMinimumSize(720, 260)
        self.lbl_img.setStyleSheet("background: #222; color: #aaa;")
        root.addWidget(self.lbl_img, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(110)
        root.addWidget(self.console)

    def _on_run(self) -> None:
        self.btn_run.setEnabled(False)
        self.console.clear()
        idx = self.spin_idx.value()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            cb["log"](f"取训练集第 {idx} 张样本做增强演示...")
            ds = dataset.load_cifar10(train=True)
            img, label = ds[idx]
            samples = augment.demo_augment(img, index=idx)
            out = paths.OUTPUTS_DIR / "数据增强.png"
            visualize.plot_augment_grid(samples, out)
            cb["log"](f"原始类别: {paths.CLASSES[label]}; 已生成 {len(samples)} 个对比结果")
            return {"path": str(out), "label": paths.CLASSES[label]}

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, result: Any) -> None:
        self.lbl_img.setPixmap(QPixmap(result["path"]).scaled(
            720, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.console.append_log(f"原始类别: {result['label']}")
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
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
