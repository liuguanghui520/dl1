# -*- coding: utf-8 -*-
"""数据准备标签页: 标注转换 + 随机划分 + 物化 + 生成 data.yaml。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QDoubleSpinBox,
    QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ...core import paths
from ...core.dataset_pipeline import prepare_dataset
from ..workers import TaskWorker
from ..widgets import BrowseRow, LogConsole


class DatasetTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        form_box = QGroupBox("数据集参数")
        form = QFormLayout(form_box)

        self.row_raw = BrowseRow("原始目录:", mode="dir")
        rsod = paths.KNOWN_RAW_DATASETS.get("rsod")
        if rsod and rsod.exists():
            self.row_raw.set_text(str(rsod))
        form.addRow(self.row_raw)

        self.combo_fmt = QComboBox()
        self.combo_fmt.addItems(["pascal_voc", "coco", "yolo"])
        form.addRow("标注格式:", self.combo_fmt)

        self.edit_name = QLineEdit("rsod")
        form.addRow("数据集名:", self.edit_name)

        self.spin_train = QDoubleSpinBox()
        self.spin_train.setRange(0.01, 0.99)
        self.spin_train.setSingleStep(0.05)
        self.spin_train.setValue(0.8)
        form.addRow("训练集比例:", self.spin_train)

        self.spin_val = QDoubleSpinBox()
        self.spin_val.setRange(0.0, 0.9)
        self.spin_val.setSingleStep(0.05)
        self.spin_val.setValue(0.1)
        form.addRow("验证集比例:", self.spin_val)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 10_000_000)
        self.spin_seed.setValue(42)
        form.addRow("随机种子:", self.spin_seed)

        root.addWidget(form_box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始处理")
        self.btn_run.clicked.connect(self._on_run)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch(1)
        self.summary = QLabel("尚未处理")
        btn_row.addWidget(self.summary)
        root.addLayout(btn_row)

        self.console = LogConsole()
        root.addWidget(self.console, 1)

    # ------------------------------------------------------------------ #
    def _on_run(self) -> None:
        raw = self.row_raw.text()
        if not raw:
            self.console.append_log("请先选择原始数据集目录。")
            return
        dataset = self.edit_name.text() or "dataset"
        fmt = self.combo_fmt.currentText()
        train_rate = self.spin_train.value()
        val_rate = self.spin_val.value()
        if train_rate + val_rate >= 1.0:
            self.console.append_log("训练 + 验证比例必须小于 1(其余进入测试集)。")
            return

        self.btn_run.setEnabled(False)
        self.summary.setText("处理中...")
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return prepare_dataset(
                raw_dir=raw,
                dataset_name=dataset,
                annotation_format=fmt,
                train_rate=train_rate,
                val_rate=val_rate,
                seed=self.spin_seed.value(),
                log=cb["log"],
            )

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, result: Any) -> None:
        counts = result.counts
        self.summary.setText(
            f"完成: train={counts['train']} val={counts['val']} test={counts['test']}")
        self.console.append_log(f"data.yaml: {result.yaml_path}")
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("处理失败")
        self._cleanup()

    def _cleanup(self) -> None:
        self.btn_run.setEnabled(True)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None

    def closeEvent(self, event: Any) -> None:
        self._cleanup()
        super().closeEvent(event)
