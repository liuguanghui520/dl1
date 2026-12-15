# -*- coding: utf-8 -*-
"""页签基类：日志台 + 进度条 + 后台任务托管（与具体业务无关）。"""
from __future__ import annotations

import traceback
from typing import Any, Callable, Optional

from PyQt5.QtWidgets import (
    QHBoxLayout, QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from ..widgets import LogConsole
from ..workers import TaskWorker


class BaseTab(QWidget):
    """所有功能页签的公共父类。

    子类只需在 ``on_finished`` / ``on_failed`` 里把结果渲染到界面，
    耗时逻辑一律通过 ``start_job(func, **params)`` 投递到后台线程。
    """

    title = "页签"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._thread: Optional[TaskWorker] = None
        self._worker: Optional[TaskWorker] = None
        self.console = LogConsole()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setFixedWidth(72)
        self.stop_btn.clicked.connect(self.stop_job)
        self.stop_btn.setEnabled(False)

    # ------------------------------------------------------------ 日志
    def log(self, text: str) -> None:
        self.console.append_log(str(text))

    # ------------------------------------------------------------ 任务
    @property
    def busy(self) -> bool:
        return self._thread is not None

    def start_job(self, func: Callable[..., Any], **kwargs: Any) -> bool:
        if self.busy:
            self.log("当前任务尚未结束，请稍候或先点“停止”")
            return False
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.stop_btn.setEnabled(True)
        worker = TaskWorker(func, **kwargs)
        worker.signals.log.connect(self.log)
        worker.signals.progress.connect(self.on_progress)
        # 先收尾（清 busy、复位按钮），再交给子类渲染；
        # 这样 on_finished 里想紧接着发新任务不会被“忙”挡住
        worker.signals.finished.connect(self._on_job_finished)
        worker.signals.failed.connect(self._on_job_failed)
        worker.signals.finished.connect(self._dispatch_finished)
        worker.signals.failed.connect(self._dispatch_failed)
        self._thread, self._worker = worker, worker
        self.on_job_started()
        worker.start()
        return True

    def stop_job(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self.log("已请求停止，等待当前步骤结束……")

    def run_sync(self, func: Callable[..., Any], **kwargs: Any) -> bool:
        """在主线程里直接跑的轻量操作（列库、列文档、读分块这类毫秒级动作）。

        这类操作没必要开线程，省掉线程开销，界面也不会闪。
        """
        if self.busy:
            self.log("当前任务尚未结束，请稍候或先点“停止”")
            return False
        cb = {"log": self.log, "progress": self.on_progress}
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        try:
            result = func(cb=cb, cancel=None, **kwargs)
        except Exception as exc:  # noqa: BLE001
            self._dispatch_failed(f"{type(exc).__name__}: {exc}")
            return False
        self.progress.setValue(100)
        self._dispatch_finished(result)
        return True

    # ------------------------------------------------------------ 异常兜底
    # PyQt5 里槽函数抛出未捕获异常会让整个进程直接退出（0xC0000409，连
    # 栈都看不到）。所以渲染/失败处理统一从这里进，出问题只在日志里报错。
    def _dispatch_finished(self, result: Any = None) -> None:
        try:
            self.on_finished(result)
        except Exception:  # noqa: BLE001
            self.log("[界面异常] 渲染结果时出错：\n" + traceback.format_exc())

    def _dispatch_failed(self, message: str = "") -> None:
        try:
            self.on_failed(message)
        except Exception:  # noqa: BLE001
            self.log("[界面异常] 处理失败信息时出错：\n" + traceback.format_exc())

    def _on_job_finished(self, _result: Any = None) -> None:
        self._release_job()

    def _on_job_failed(self, _message: str = "") -> None:
        self._release_job()

    def _release_job(self) -> None:
        self._thread = None
        self._worker = None
        self.stop_btn.setEnabled(False)
        self.on_job_finished()

    # ------------------------------------------------------------ 钩子
    def on_job_started(self) -> None:
        """任务开始。"""

    def on_job_finished(self) -> None:
        """任务结束（无论成功失败）。"""

    def on_progress(self, current: int, total: int) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(current)

    def on_finished(self, result: Any) -> None:
        """任务成功，子类覆盖。"""

    def on_failed(self, message: str) -> None:
        self.log(f"[失败] {message}")
        QMessageBox.warning(self, "运行失败", message)

    # ------------------------------------------------------------ 布局辅助
    def bottom_bar(self) -> QHBoxLayout:
        """进度条 + 停止按钮的横向条。"""
        bar = QHBoxLayout()
        bar.addWidget(self.progress, 1)
        bar.addWidget(self.stop_btn)
        return bar

    def side_console(self) -> QVBoxLayout:
        """把日志台包进竖向布局（占用余量）。"""
        box = QVBoxLayout()
        box.addWidget(self.console)
        return box
