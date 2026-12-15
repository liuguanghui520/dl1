# -*- coding: utf-8 -*-
"""单图预测页签: 选择图片或从测试集抽样, 输出 Top-K 类别与置信度。"""
from __future__ import annotations

import random
from typing import Any

from PyQt5.QtCore import QThread, Qt
from PyQt5.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...core import dataset, paths, predict
from ..workers import TaskWorker
from ..widgets import BrowseRow, LogConsole, pixmap_from_rgb


class PredictTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("预测参数")
        form = QFormLayout(box)
        self.row_image = BrowseRow("图片:", mode="file",
                                   file_filter="图片 (*.jpg *.jpeg *.png *.bmp)")
        form.addRow(self.row_image)
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(["smallcnn", "resnet18"])
        form.addRow("模型:", self.cmb_model)
        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始预测")
        self.btn_run.clicked.connect(self._on_run)
        self.btn_sample = QPushButton("从测试集随机取一张")
        self.btn_sample.clicked.connect(self._on_sample)
        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_sample)
        btn_row.addStretch(1)
        self.summary = QLabel("尚未预测")
        btn_row.addWidget(self.summary)
        root.addLayout(btn_row)

        body = QHBoxLayout()
        self.lbl_img = QLabel("待预测图片")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setMinimumSize(260, 260)
        self.lbl_img.setStyleSheet("background: #222; color: #aaa;")
        body.addWidget(self.lbl_img)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["预测类别", "置信度"])
        self.table.setMaximumWidth(260)
        body.addWidget(self.table)
        root.addLayout(body, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(110)
        root.addWidget(self.console)

    def _on_sample(self) -> None:
        ds = dataset.load_cifar10(train=False)
        idx = random.randrange(len(ds))
        img, label = ds[idx]
        # 暂存到 outputs 供浏览框回显路径
        tmp = paths.OUTPUTS_DIR / f"sample_{idx}.png"
        img.save(tmp)
        self.row_image.set_text(str(tmp))
        self.console.append_log(f"已取测试集第 {idx} 张, 真实类别: {paths.CLASSES[label]}")

    def _on_run(self) -> None:
        self.btn_run.setEnabled(False)
        self.summary.setText("预测中...")
        self.table.setRowCount(0)
        self.console.clear()
        image_path = self.row_image.text() or None

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return predict.run_predict(
                cb=cb, model_name=self.cmb_model.currentText(),
                image_path=image_path, topk=3)

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, result: Any) -> None:
        if not result.success:
            self._on_failed(result.message)
            return
        top = result.predictions[0]
        self.summary.setText(f"Top1: {top['class_name']} ({top['prob']:.3f})")
        if result.image is not None:
            self.lbl_img.setPixmap(pixmap_from_rgb(result.image, (260, 260)))
        for p in result.predictions:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(p["class_name"]))
            self.table.setItem(r, 1, QTableWidgetItem(f"{p['prob']:.3f}"))
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("预测失败")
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
