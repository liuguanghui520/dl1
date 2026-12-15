# -*- coding: utf-8 -*-
"""训练页签: 选择模型与超参, 后台训练并绘制学习曲线。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ...core import paths, trainer, visualize
from ..workers import TaskWorker
from ..widgets import LogConsole


class TrainTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("训练参数")
        form = QFormLayout(box)
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(["smallcnn", "resnet18"])
        form.addRow("模型:", self.cmb_model)

        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 50)
        self.spin_epochs.setValue(3)
        form.addRow("epochs:", self.spin_epochs)

        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(16, 256)
        self.spin_batch.setValue(64)
        form.addRow("batch_size:", self.spin_batch)

        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setRange(1e-4, 1e-1)
        self.spin_lr.setSingleStep(1e-3)
        self.spin_lr.setValue(1e-3)
        self.spin_lr.setDecimals(4)
        form.addRow("学习率 lr:", self.spin_lr)

        self.spin_train = QSpinBox()
        self.spin_train.setRange(500, 50000)
        self.spin_train.setValue(6000)
        form.addRow("训练子集:", self.spin_train)

        self.spin_test = QSpinBox()
        self.spin_test.setRange(200, 10000)
        self.spin_test.setValue(1000)
        form.addRow("测试子集:", self.spin_test)

        self.chk_aug = QCheckBox("启用数据增强")
        self.chk_aug.setChecked(False)
        form.addRow("", self.chk_aug)
        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始训练")
        self.btn_run.clicked.connect(self._on_run)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        btn_row.addWidget(self.btn_run)
        btn_row.addWidget(self.btn_stop)
        btn_row.addStretch(1)
        self.summary = QLabel("尚未训练")
        btn_row.addWidget(self.summary)
        root.addLayout(btn_row)

        self.progress = QProgressBar()
        root.addWidget(self.progress)

        self.lbl_curve = QLabel("学习曲线将显示在这里")
        self.lbl_curve.setAlignment(Qt.AlignCenter)
        self.lbl_curve.setMinimumSize(640, 280)
        self.lbl_curve.setStyleSheet("background: #222; color: #aaa;")
        root.addWidget(self.lbl_curve, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(130)
        root.addWidget(self.console)

    # ------------------------------------------------------------------ #
    def _on_run(self) -> None:
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.summary.setText("训练中...")
        self.progress.setValue(0)
        self.console.clear()

        params = dict(
            model_name=self.cmb_model.currentText(),
            epochs=self.spin_epochs.value(),
            batch_size=self.spin_batch.value(),
            lr=self.spin_lr.value(),
            train_size=self.spin_train.value(),
            test_size=self.spin_test.value(),
            use_augment=self.chk_aug.isChecked(),
        )

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return trainer.train_model(cb=cb, cancel=cancel, **params)

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.progress.connect(self._on_progress)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_progress(self, current: int, total: int) -> None:
        if total > 0:
            self.progress.setMaximum(total)
            self.progress.setValue(current)

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self.console.append_log("已发送停止请求...")

    def _on_done(self, result: Any) -> None:
        if not result.success:
            self._on_failed(result.message)
            return
        self.summary.setText(f"最佳测试准确率 {result.best_acc:.4f}")
        if result.history:
            curve = paths.OUTPUTS_DIR / f"训练曲线_{result.model_name}.png"
            visualize.plot_history(result.history, curve)
            self.lbl_curve.setPixmap(QPixmap(str(curve)).scaled(
                640, 280, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("训练失败")
        self._cleanup()

    def _cleanup(self) -> None:
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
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
