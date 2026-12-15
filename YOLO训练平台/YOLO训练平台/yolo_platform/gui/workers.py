# -*- coding: utf-8 -*-
"""后台任务工作线程。

业务服务在独立 ``QThread`` 中执行, 通过 Qt 信号把日志 / 进度 / 帧 / 结果回传主线程,
避免界面卡顿; 取消通过共享的 ``threading.Event`` 传递。
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from PyQt5.QtCore import QObject, pyqtSignal as Signal, pyqtSlot as Slot


class WorkerSignals(QObject):
    log = Signal(str)
    progress = Signal(int, int)                 # current, total(-1 表示未知)
    epoch = Signal(int, int, dict)               # epoch, total, metrics
    frame = Signal(object)                       # 标注帧(BGR ndarray)
    finished = Signal(object)
    failed = Signal(str)


class TaskWorker(QObject):
    """通用任务工作对象。

    ``func`` 签名: ``func(cb: dict[str, Callable], cancel: threading.Event, **kw) -> Any``。
    """

    def __init__(self, func: Callable[..., Any], **kwargs: Any) -> None:
        super().__init__()
        self._func = func
        self._kwargs = kwargs
        self.signals = WorkerSignals()
        self.cancel_event = threading.Event()

    @Slot()
    def run(self) -> None:
        cb = {
            "log": self.signals.log.emit,
            "progress": self.signals.progress.emit,
            "epoch": self.signals.epoch.emit,
            "frame": self.signals.frame.emit,
        }
        try:
            result = self._func(cb=cb, cancel=self.cancel_event, **self._kwargs)
            self.signals.finished.emit(result)
        except Exception as e:  # noqa: BLE001
            self.signals.failed.emit(str(e))

    def request_cancel(self) -> None:
        self.cancel_event.set()
