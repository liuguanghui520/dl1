# -*- coding: utf-8 -*-
"""实验 7：Qt5 界面自检（不弹窗）。

运行：python labs/lab7_gui_check.py
"""
from __future__ import annotations

import _common

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main() -> int:
    from PyQt5.QtWidgets import QApplication
    from textlab.gui.main_window import MainWindow, TAB_TITLES

    app = QApplication([])
    win = MainWindow()

    print("=" * 56)
    print("界面自检")
    count = win.tabs.count()
    print(f"页签数：{count}")
    for i in range(count):
        print(f"  {i + 1}. {win.tabs.tabText(i)}")

    assert count == len(TAB_TITLES), "页签数量与预期不符"
    win.close()
    print("-" * 56)
    print("GUI_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
