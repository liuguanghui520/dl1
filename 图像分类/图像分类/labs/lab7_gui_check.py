# -*- coding: utf-8 -*-
"""实验 7: Qt5 界面离线构建自检(不弹窗)。

实例化主窗口与全部页签, 检查接线正常; 完整界面用 ``run_gui.py`` 启动。

运行:
    .venv\\Scripts\\python.exe labs\\lab7_gui_check.py
"""
from __future__ import annotations

import os
import sys

import _common

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main() -> int:
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)
    from cls_platform.gui.main_window import MainWindow

    window = MainWindow()
    count = window.tabs.count()
    print(f"主窗口构建成功, 页签数: {count}")
    for i in range(count):
        print(f"  - {window.tabs.tabText(i)}")
    assert count == 5, "应为 5 个页签"
    print("GUI_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
