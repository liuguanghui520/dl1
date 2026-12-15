# -*- coding: utf-8 -*-
"""后台任务：耗时操作放到普通子线程，执行结果通过 Qt 信号回到界面线程。

为什么不用 QThread：
  本工程用了 Chroma（Rust 扩展 + sqlite）和 PyTorch，在 Windows 上把二者放进
  QThread 再配合对象 moveToThread，实测偶发 0xC0000409 崩溃（进程直接消失、
  没有 Python 栈）。改用 ``threading.Thread``：worker 对象始终住在界面线程，
  子线程只负责算，算完 emit 一下信号，Qt 自动用队列连接把结果送回界面线程。
  这是 PyQt 里最稳、也最容易讲清楚的一种分工方式。
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from PyQt5.QtCore import QObject, pyqtSignal as Signal


class WorkerSignals(QObject):
    log = Signal(str)
    progress = Signal(int, int)      # current, total
    finished = Signal(object)
    failed = Signal(str)


class TaskWorker(QObject):
    """通用任务对象。

    ``func`` 签名：``func(cb: dict, cancel: threading.Event, **kw) -> Any``

    worker 本身住在界面线程（不要 moveToThread），只有 ``_thread`` 是子线程。
    """

    def __init__(self, func: Callable[..., Any], **kwargs: Any) -> None:
        super().__init__()
        self._func = func
        self._kwargs = kwargs
        self.signals = WorkerSignals()
        self.cancel_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ 生命周期
    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="rag-task", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        cb = {
            "log": self.signals.log.emit,
            "progress": self.signals.progress.emit,
        }
        try:
            result = self._func(cb=cb, cancel=self.cancel_event, **self._kwargs)
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.finished.emit(result)

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def join(self, timeout: float = 0.0) -> None:
        if self.thread is not None:
            self.thread.join(timeout)

    # ------------------------------------------------------------ 取消
    def request_cancel(self) -> None:
        self.cancel_event.set()
