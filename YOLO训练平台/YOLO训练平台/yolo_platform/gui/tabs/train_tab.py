# -*- coding: utf-8 -*-
"""模型训练标签页: 配置训练参数, 后台线程训练, 实时进度与指标。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QDoubleSpinBox, QProgressBar, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

from ...core import paths
from ...core.config_models import TrainConfig
from ...core.trainer import train_model
from ..workers import TaskWorker
from ..widgets import BrowseRow, LogConsole, open_in_explorer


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

        self.row_data = BrowseRow("数据集 yaml:", mode="file",
                                   file_filter="YAML (*.yaml *.yml)")
        default_yaml = paths.dataset_yaml_path("rsod")
        if default_yaml.exists():
            self.row_data.set_text(str(default_yaml))
        form.addRow(self.row_data)

        self.row_model = BrowseRow("初始模型:", mode="file",
                                    file_filter="权重 (*.pt *.yaml)")
        self.row_model.set_text("yolo11n.pt")
        form.addRow(self.row_model)

        self.edit_name = QLineEdit("exp")
        form.addRow("实验名:", self.edit_name)

        self.spin_epochs = QSpinBox(); self.spin_epochs.setRange(1, 10_000)
        self.spin_epochs.setValue(100)
        form.addRow("轮数 epochs:", self.spin_epochs)

        self.spin_imgsz = QSpinBox(); self.spin_imgsz.setRange(32, 4096)
        self.spin_imgsz.setValue(640)
        form.addRow("图像尺寸 imgsz:", self.spin_imgsz)

        self.spin_batch = QSpinBox(); self.spin_batch.setRange(-1, 256)
        self.spin_batch.setValue(16)
        form.addRow("批次 batch(-1 自动):", self.spin_batch)

        self.spin_workers = QSpinBox(); self.spin_workers.setRange(0, 32)
        self.spin_workers.setValue(8)
        form.addRow("加载线程 workers:", self.spin_workers)

        self.edit_device = QLineEdit("")
        self.edit_device.setPlaceholderText("留空=自动; 或 0 / cpu / 0,1")
        form.addRow("设备 device:", self.edit_device)

        self.combo_optimizer = QComboBox()
        self.combo_optimizer.addItems(["auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam"])
        form.addRow("优化器:", self.combo_optimizer)

        self.spin_lr0 = QDoubleSpinBox(); self.spin_lr0.setRange(0.00001, 1.0)
        self.spin_lr0.setSingleStep(0.001); self.spin_lr0.setValue(0.01)
        form.addRow("初始学习率 lr0:", self.spin_lr0)

        self.spin_patience = QSpinBox(); self.spin_patience.setRange(0, 10_000)
        self.spin_patience.setValue(100)
        form.addRow("Early Stopping 耐心:", self.spin_patience)

        self.spin_fraction = QDoubleSpinBox()
        self.spin_fraction.setRange(0.01, 1.0)
        self.spin_fraction.setSingleStep(0.1)
        self.spin_fraction.setValue(1.0)
        form.addRow("数据子集 fraction:", self.spin_fraction)

        self.combo_cache = QComboBox()
        self.combo_cache.addItems(["False", "ram", "disk"])
        form.addRow("数据缓存:", self.combo_cache)

        aug_row = QHBoxLayout()
        self.chk_fliplr = QCheckBox("左右翻转"); self.chk_fliplr.setChecked(True)
        self.chk_mosaic = QCheckBox("Mosaic"); self.chk_mosaic.setChecked(True)
        self.chk_multiscale = QCheckBox("多尺度")
        self.chk_coslr = QCheckBox("余弦学习率")
        aug_row.addWidget(self.chk_fliplr); aug_row.addWidget(self.chk_mosaic)
        aug_row.addWidget(self.chk_multiscale); aug_row.addWidget(self.chk_coslr)
        aug_row.addStretch(1)
        form.addRow("增强 / 调度:", aug_row)

        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("开始训练")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addStretch(1)
        self.metric_label = QLabel("指标: -")
        btn_row.addWidget(self.metric_label)
        root.addLayout(btn_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        root.addWidget(self.progress)

        self.console = LogConsole()
        root.addWidget(self.console, 1)

        self.result_label = QLabel("尚未训练")
        root.addWidget(self.result_label)
        self.btn_open_dir = QPushButton("打开训练输出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_dir)
        root.addWidget(self.btn_open_dir)
        self._save_dir: Path | None = None

    # ------------------------------------------------------------------ #
    def _collect_config(self) -> TrainConfig:
        cache_text = self.combo_cache.currentText()
        cfg = TrainConfig(
            model=self.row_model.text() or "yolo11n.pt",
            data=self.row_data.text(),
            name=self.edit_name.text() or "exp",
            epochs=self.spin_epochs.value(),
            imgsz=self.spin_imgsz.value(),
            batch=self.spin_batch.value(),
            workers=self.spin_workers.value(),
            device=self.edit_device.text().strip() or None,
            optimizer=self.combo_optimizer.currentText(),
            lr0=self.spin_lr0.value(),
            patience=self.spin_patience.value(),
            fraction=self.spin_fraction.value(),
            cache=False if cache_text == "False" else cache_text,
            multi_scale=self.chk_multiscale.isChecked(),
            cos_lr=self.chk_coslr.isChecked(),
            fliplr=0.5 if self.chk_fliplr.isChecked() else 0.0,
            mosaic=1.0 if self.chk_mosaic.isChecked() else 0.0,
        )
        return cfg

    def _on_start(self) -> None:
        if not self.row_data.text():
            self.console.append_log("请先选择数据集 data.yaml。")
            return
        cfg = self._collect_config()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return train_model(
                cfg=cfg, data_yaml=cfg.data,
                log=cb["log"], epoch_cb=cb["epoch"], cancel_event=cancel,
            )

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.epoch.connect(self._on_epoch)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self.console.append_log("已发送停止请求, 将在当前轮次后结束...")

    def _on_epoch(self, epoch: int, total: int, metrics: dict) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(epoch)
        map50 = metrics.get("metrics/mAP50(B)")
        if map50 is not None:
            self.metric_label.setText(f"Epoch {epoch}/{total}  mAP50={map50:.4f}")
        else:
            self.metric_label.setText(f"Epoch {epoch}/{total}")

    def _on_done(self, result: Any) -> None:
        self._save_dir = result.save_dir
        overall = (result.metrics or {}).get("overall", {})
        def g(k: str) -> str:
            v = overall.get(k)
            return f"{v:.4f}" if v is not None else "-"
        self.result_label.setText(
            f"{'✅ 训练完成' if result.success else '⚠️ ' + result.message}\n"
            f"Precision={g('metrics/precision(B)')}  Recall={g('metrics/recall(B)')}  "
            f"mAP50={g('metrics/mAP50(B)')}  mAP50-95={g('metrics/mAP50-95(B)')}\n"
            f"best.pt: {result.best_weight}")
        self.btn_open_dir.setEnabled(result.save_dir is not None)
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.result_label.setText(f"训练失败: {message}")
        self._cleanup()

    def _open_dir(self) -> None:
        if self._save_dir is not None:
            open_in_explorer(self._save_dir)

    def _cleanup(self) -> None:
        self.btn_start.setEnabled(True)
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
