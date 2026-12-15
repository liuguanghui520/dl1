# -*- coding: utf-8 -*-
"""数据质检标签页: 展示校验报告(级别 / 检查项 / 数量 / 样本)。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QThread, Qt
from PyQt5.QtWidgets import (
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ...core import paths
from ...core.validator import validate_dataset
from ..workers import TaskWorker
from ..widgets import BrowseRow, LogConsole


class ValidateTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: TaskWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        box = QGroupBox("数据集配置")
        form = QFormLayout(box)
        self.row_yaml = BrowseRow("data.yaml:", mode="file",
                                  file_filter="YAML (*.yaml *.yml)")
        default_yaml = paths.dataset_yaml_path("rsod")
        if default_yaml.exists():
            self.row_yaml.set_text(str(default_yaml))
        form.addRow(self.row_yaml)
        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.btn_run = QPushButton("开始校验")
        self.btn_run.clicked.connect(self._on_run)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch(1)
        self.summary = QLabel("尚未校验")
        btn_row.addWidget(self.summary)
        root.addLayout(btn_row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["级别", "检查项", "说明", "数量", "样本"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        root.addWidget(self.table, 1)

        self.console = LogConsole()
        self.console.setMaximumHeight(140)
        root.addWidget(self.console)

    def _on_run(self) -> None:
        yaml_ref = self.row_yaml.text()
        if not yaml_ref:
            self.console.append_log("请先选择 data.yaml。")
            return

        self.btn_run.setEnabled(False)
        self.summary.setText("校验中...")
        self.table.setRowCount(0)
        self.console.clear()

        def job(cb: dict[str, Any], cancel: Any) -> Any:
            return validate_dataset(yaml_ref)

        self._worker = TaskWorker(job)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._worker.signals.log.connect(self.console.append_log)
        self._worker.signals.finished.connect(self._on_done)
        self._worker.signals.failed.connect(self._on_failed)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _on_done(self, report: Any) -> None:
        lc = report.level_counts
        self.summary.setText(
            f"{'通过' if report.ok else '存在问题'} | ERROR={lc['ERROR']} "
            f"WARN={lc['WARN']} INFO={lc['INFO']}")
        for issue in report.issues:
            row = self.table.rowCount()
            self.table.insertRow(row)
            values = [issue.level, issue.check, issue.message,
                      str(issue.count), ", ".join(issue.samples)]
            for col, val in enumerate(values):
                item = QTableWidgetItem(val)
                if col == 0:
                    item.setForeground(
                        Qt.red if issue.level == "ERROR" else Qt.darkYellow)
                self.table.setItem(row, col, item)
        if report.class_counts:
            self.console.append_log("各类别实例数: " +
                                     ", ".join(f"{k}={v}" for k, v in
                                               sorted(report.class_counts.items())))
        self._cleanup()

    def _on_failed(self, message: str) -> None:
        self.console.append_log(f"失败: {message}")
        self.summary.setText("校验失败")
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
