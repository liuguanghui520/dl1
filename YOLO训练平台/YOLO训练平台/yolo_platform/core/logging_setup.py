# -*- coding: utf-8 -*-
"""日志工具: 同时支持控制台、文件与回调转发(供 Qt 界面接收日志)。"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from . import paths


class CallbackHandler(logging.Handler):
    """把日志记录转发给一个可调用对象 ``callback(str)``。"""

    def __init__(self, callback: Callable[[str], None]) -> None:
        super().__init__()
        self._callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._callback(self.format(record))
        except Exception:
            pass


def setup_logger(
    name: str,
    *,
    log_file: Optional[Path] = None,
    callback: Optional[Callable[[str], None]] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """构造一个配置好的 logger。

    Args:
        name: logger 名称。
        log_file: 日志文件路径; 为 None 则不写文件。
        callback: 额外的日志回调(用于 Qt 界面实时显示)。
        level: 日志级别。
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # 清理旧 handler, 避免重复挂载
    for h in list(logger.handlers):
        logger.removeHandler(h)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if callback is not None:
        ch = CallbackHandler(callback)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    return logger


def new_run_log_path(stage: str, run_name: str) -> Path:
    """生成一次运行的日志文件路径。"""
    paths.ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return paths.LOGS_DIR / f"{stage}_{run_name}_{stamp}.log"
