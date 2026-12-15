# -*- coding: utf-8 -*-
"""评估页签: 加载权重, 输出混淆矩阵、每类召回率与易混淆类别对。"""
from __future__ import annotations

from typing import Any

from PyQt5.QtCore import QThread, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...core import evaluator, paths, visualize
from ..workers import TaskWorker
from ..widgets import LogConsole


class EvalTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("评估参数")
        form = QFormLayout(box)
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(["smallcnn", "resnet18"])
        form.addRow("模型:", self.cmb_model)
        self.spin_test = QSpinBox()
        self.spin_test.setRange(200, 10000)
        self.spin_test.setValue(1000)
        form.addRow("测试子集:", self.spin_test)
        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始评估")
        self.btn_run.clicked.connect(self._on_run)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch(1)
        self.summary = QLabel("尚未评估")
        btn_row.addWidget(self.summary)
        root.addLayout(btn_row)

        body = QHBoxLayout()
        self.lbl_cm = QLabel("混淆矩阵")
        self.lbl_cm.setAlignment(Qt.AlignCenter)
        self.lbl_cm.setMinimumSize(440, 320)
        self.lbl_cm.setStyleSheet("background: #222; color: #aaa;")
        body.addWidget(self.lbl_cm, 1)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["类别", "召回率"])
        self.table.setMaximumWidth(220)
        body.addWidget(self.table)
        root.addLayout(body, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(120)
        root.addWidget(self.console)

    def _on_run(self) -> None:
        self.btn_run.setEnabled(False)
        self.summary.setText("评估中...")
        self.table.setRowCount(0)
        self.console.clear()

        params = dict(model_name=self.cmb_model.currentText(),
                      test_size=self.spin_test.value())

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return evaluator.run_evaluate(cb=cb, cancel=cancel, **params)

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
        self.summary.setText(f"测试准确率 {result.acc:.4f}")
        cm_path = paths.OUTPUTS_DIR / "混淆矩阵.png"
        visualize.plot_confusion(result.confusion, result.acc, result.top_pairs, cm_path)
        self.lbl_cm.setPixmap(QPixmap(str(cm_path)).scaled(
            440, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        for cls, recall in zip(paths.CLASSES, result.per_class_recall):
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(cls))
            self.table.setItem(r, 1, QTableWidgetItem(f"{recall:.3f}"))
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("评估失败")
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
