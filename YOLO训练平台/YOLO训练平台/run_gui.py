# -*- coding: utf-8 -*-
"""平台 GUI 启动入口。

用法(在已安装 torch / ultralytics / opencv 的 Python 3.11 环境下):
    python run_gui.py

本脚本先执行 ``bootstrap.setup()`` 加载工程内 ``pylibs``(PyQt5),
并在导入 Qt 之前预加载 torch, 避免原生 DLL 初始化冲突。
"""
from __future__ import annotations

import sys

import bootstrap

bootstrap.setup()

from PyQt5.QtWidgets import QApplication  # noqa: E402

from yolo_platform.gui.main_window import MainWindow  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("YOLO 训练平台")
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
