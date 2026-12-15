# -*- coding: utf-8 -*-
"""RAG 实验平台图形界面入口。

运行：
    .\\.venv\\Scripts\\python.exe run_gui.py
或双击  启动界面.bat
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap  # noqa: E402

bootstrap.setup()

from PyQt5.QtGui import QFont  # noqa: E402
from PyQt5.QtWidgets import QApplication, QMessageBox  # noqa: E402

from raggui.main_window import MainWindow  # noqa: E402


def main() -> int:
    if not bootstrap.qt_ready():
        print("PyQt5 不可用。请先运行 setup_env.ps1，或把 PyQt5 装到 ASCII 目录后重试。")
        return 1
    app = QApplication(sys.argv)
    app.setApplicationName("RAG 实验平台")
    app.setFont(QFont("Microsoft YaHei", 9))
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
