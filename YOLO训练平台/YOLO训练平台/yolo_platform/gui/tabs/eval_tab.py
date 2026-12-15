# -*- coding: utf-8 -*-
"""模型评估标签页: 在验证/测试集上跑 mAP / P / R 指标。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QDoubleSpinBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ...core import paths
from ...core.config_models import ValConfig
from ...core.evaluator import evaluate_model
from ..workers import TaskWorker
from ..widgets import BrowseRow, LogConsole, open_in_explorer


class EvalTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._save_dir: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("评估参数")
        form = QFormLayout(box)

        self.row_weights = BrowseRow("模型权重:", mode="file",
                                     file_filter="权重 (*.pt *.yaml)")
        form.addRow(self.row_weights)

        self.row_data = BrowseRow("数据集 yaml:", mode="file",
                                   file_filter="YAML (*.yaml *.yml)")
        default_yaml = paths.dataset_yaml_path("rsod")
        if default_yaml.exists():
            self.row_data.set_text(str(default_yaml))
        form.addRow(self.row_data)

        self.combo_split = QComboBox()
        self.combo_split.addItems(["val", "test", "train"])
        form.addRow("评估划分:", self.combo_split)

        self.spin_conf = QDoubleSpinBox(); self.spin_conf.setRange(0.0, 1.0)
        self.spin_conf.setSingleStep(0.001); self.spin_conf.setValue(0.001)
        form.addRow("置信度 conf:", self.spin_conf)

        self.spin_iou = QDoubleSpinBox(); self.spin_iou.setRange(0.0, 1.0)
        self.spin_iou.setSingleStep(0.05); self.spin_iou.setValue(0.6)
        form.addRow("NMS IoU:", self.spin_iou)

        self.spin_imgsz = QSpinBox(); self.spin_imgsz.setRange(32, 4096)
        self.spin_imgsz.setValue(640)
        form.addRow("图像尺寸 imgsz:", self.spin_imgsz)

        self.spin_batch = QSpinBox(); self.spin_batch.setRange(-1, 256)
        self.spin_batch.setValue(16)
        form.addRow("批次 batch:", self.spin_batch)

        self.chk_half = QCheckBox("半精度 FP16"); self.chk_half.setChecked(True)
        form.addRow("精度:", self.chk_half)
        self.chk_plots = QCheckBox("生成评估图表"); self.chk_plots.setChecked(True)
        form.addRow("图表:", self.chk_plots)

        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始评估")
        self.btn_run.clicked.connect(self._on_run)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        self.result_label = QLabel("尚未评估")
        root.addWidget(self.result_label)
        self.btn_open_dir = QPushButton("打开评估输出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_dir)
        root.addWidget(self.btn_open_dir)

        self.console = LogConsole()
        root.addWidget(self.console, 1)

    def _on_run(self) -> None:
        weights = self.row_weights.text()
        if not weights:
            self.console.append_log("请先选择模型权重(.pt)。")
            return
        cfg = ValConfig(
            data=self.row_data.text() or None,
            split=self.combo_split.currentText(),
            conf=self.spin_conf.value(),
            iou=self.spin_iou.value(),
            imgsz=self.spin_imgsz.value(),
            batch=self.spin_batch.value(),
            half=self.chk_half.isChecked(),
            plots=self.chk_plots.isChecked(),
        )

        self.btn_run.setEnabled(False)
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return evaluate_model(cfg=cfg, weights=weights, log=cb["log"])

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, result: Any) -> None:
        self._save_dir = result.save_dir
        overall = (result.metrics or {}).get("overall", {})
        def g(k: str) -> str:
            v = overall.get(k)
            return f"{v:.4f}" if v is not None else "-"
        self.result_label.setText(
            f"{'✅ 评估完成' if result.success else '⚠️ ' + result.message}\n"
            f"Precision={g('metrics/precision(B)')}  Recall={g('metrics/recall(B)')}  "
            f"mAP50={g('metrics/mAP50(B)')}  mAP50-95={g('metrics/mAP50-95(B)')}")
        self.btn_open_dir.setEnabled(result.save_dir is not None)
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.result_label.setText(f"评估失败: {message}")
        self._cleanup()

    def _open_dir(self) -> None:
        if self._save_dir is not None:
            open_in_explorer(self._save_dir)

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
