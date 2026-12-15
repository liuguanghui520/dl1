# -*- coding: utf-8 -*-
"""模型推理标签页: 图片 / 目录 / 视频 / 摄像头实时检测与结果展示。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PyQt5.QtCore import QThread, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QDoubleSpinBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ...core.config_models import InferConfig
from ...core.inferencer import run_inference
from ..workers import TaskWorker
from ..widgets import LogConsole, browse_dir, browse_file, open_in_explorer


class InferTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._output_dir: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("推理参数")
        form = QFormLayout(box)

        self.row_weights = BrowseRowWeights(self)
        form.addRow("模型权重:", self.row_weights)

        src_row = QHBoxLayout()
        self.edit_source = QLineEdit()
        self.edit_source.setPlaceholderText("摄像头号(0/1) / 视频 / 图片 / 图片目录 / 流地址")
        src_row.addWidget(self.edit_source, 1)
        self.btn_file = QPushButton("选文件")
        self.btn_file.clicked.connect(self._browse_file)
        self.btn_dir = QPushButton("选目录")
        self.btn_dir.clicked.connect(self._browse_dir)
        src_row.addWidget(self.btn_file)
        src_row.addWidget(self.btn_dir)
        form.addRow("输入源:", src_row)

        self.spin_conf = QDoubleSpinBox(); self.spin_conf.setRange(0.0, 1.0)
        self.spin_conf.setSingleStep(0.05); self.spin_conf.setValue(0.25)
        form.addRow("置信度 conf:", self.spin_conf)

        self.spin_iou = QDoubleSpinBox(); self.spin_iou.setRange(0.0, 1.0)
        self.spin_iou.setSingleStep(0.05); self.spin_iou.setValue(0.7)
        form.addRow("NMS IoU:", self.spin_iou)

        self.spin_imgsz = QSpinBox(); self.spin_imgsz.setRange(32, 4096)
        self.spin_imgsz.setValue(640)
        form.addRow("图像尺寸 imgsz:", self.spin_imgsz)

        self.spin_maxdet = QSpinBox(); self.spin_maxdet.setRange(1, 10_000)
        self.spin_maxdet.setValue(300)
        form.addRow("最大检测数:", self.spin_maxdet)

        self.chk_save = QCheckBox("保存结果到输出目录"); self.chk_save.setChecked(True)
        form.addRow("输出:", self.chk_save)

        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("开始推理")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addStretch(1)
        self.stats_label = QLabel("帧数 0 | 检测 0 | FPS -")
        btn_row.addWidget(self.stats_label)
        root.addLayout(btn_row)

        self.lbl_frame = QLabel("尚未开始推理")
        self.lbl_frame.setAlignment(Qt.AlignCenter)
        self.lbl_frame.setMinimumSize(640, 360)
        self.lbl_frame.setStyleSheet("background: #222; color: #aaa;")
        root.addWidget(self.lbl_frame, 1)

        self.btn_open_dir = QPushButton("打开推理输出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_dir)
        root.addWidget(self.btn_open_dir)

        self.console = LogConsole()
        self.console.setMaximumHeight(120)
        root.addWidget(self.console)

    # ------------------------------------------------------------------ #
    def _browse_file(self) -> None:
        p = browse_file(self, "选择图片/视频",
                        "媒体 (*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv)")
        if p:
            self.edit_source.setText(p)

    def _browse_dir(self) -> None:
        p = browse_dir(self, "选择图片目录")
        if p:
            self.edit_source.setText(p)

    def _on_start(self) -> None:
        weights = self.row_weights.text()
        source = self.edit_source.text().strip()
        if not weights:
            self.console.append_log("请先选择模型权重(.pt)。")
            return
        if not source:
            self.console.append_log("请填写输入源(摄像头号 / 视频 / 图片 / 目录)。")
            return

        cfg = InferConfig(
            source=source,
            conf=self.spin_conf.value(),
            iou=self.spin_iou.value(),
            imgsz=self.spin_imgsz.value(),
            max_det=self.spin_maxdet.value(),
            save=self.chk_save.isChecked(),
        )

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return run_inference(
                cfg=cfg, weights=weights,
                log=cb["log"], frame_cb=cb["frame"],
                progress_cb=cb["progress"], cancel_event=cancel,
            )

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.frame.connect(self._on_frame)
        self._worker.signals.progress.connect(self._on_progress)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self.console.append_log("已发送停止请求...")

    def _on_frame(self, frame: Any) -> None:
        if not isinstance(frame, np.ndarray):
            return
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        h, w, ch = frame.shape
        img = QImage(frame.data, w, h, ch * w, QImage.Format_BGR888)
        self.lbl_frame.setPixmap(QPixmap.fromImage(img).scaled(
            self.lbl_frame.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _on_progress(self, current: int, total: int) -> None:
        if total > 0:
            self.stats_label.setText(f"进度 {current}/{total}")
        else:
            self.stats_label.setText(f"已处理 {current} 帧")

    def _on_done(self, result: Any) -> None:
        self._output_dir = result.output_dir
        s = result.stats or {}
        per_class = ", ".join(f"{k}={v}" for k, v in s.get("per_class", {}).items())
        self.stats_label.setText(
            f"帧数 {s.get('frames', 0)} | 检测 {s.get('detections', 0)} | "
            f"FPS {s.get('avg_fps', 0)}")
        if per_class:
            self.console.append_log("各类别检测数: " + per_class)
        self.btn_open_dir.setEnabled(result.output_dir is not None)
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"推理失败: {message}")
        self._cleanup()

    def _open_dir(self) -> None:
        if self._output_dir is not None:
            open_in_explorer(self._output_dir)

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


class BrowseRowWeights(QWidget):
    """权重路径行: 文本框 + 浏览按钮。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit("yolo11n.pt")
        layout.addWidget(self.edit, 1)
        btn = QPushButton("浏览...")
        btn.clicked.connect(self._browse)
        layout.addWidget(btn)

    def _browse(self) -> None:
        p = browse_file(self, "选择模型权重", "权重 (*.pt *.yaml)")
        if p:
            self.edit.setText(p)

    def text(self) -> str:
        return self.edit.text().strip()
