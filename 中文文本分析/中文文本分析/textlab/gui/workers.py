# -*- coding: utf-8 -*-
"""后台线程 Worker 与信号。"""
from __future__ import annotations

import threading
import traceback
from typing import Callable

from PyQt5.QtCore import QObject, pyqtSignal


class WorkerSignals(QObject):
    log = pyqtSignal(str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)


class TaskWorker(QObject):
    """把业务函数放到子线程跑，回调通过信号回主线程。"""

    def __init__(self, func: Callable, **kwargs):
        super().__init__()
        self.func = func
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.cancel_event = threading.Event()

    def run(self) -> None:
        try:
            cb = {
                "log": self.signals.log.emit,
                "cancel": self.cancel_event,
            }
            result = self.func(cb=cb, cancel=self.cancel_event, **self.kwargs)
            self.signals.finished.emit(result)
        except Exception:
            self.signals.failed.emit(traceback.format_exc(limit=3))

    def request_cancel(self) -> None:
        self.cancel_event.set()
