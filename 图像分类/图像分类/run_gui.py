# -*- coding: utf-8 -*-
"""图像分类实验平台 GUI 入口。

运行:
    .venv\\Scripts\\python.exe run_gui.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap  # noqa: E402

bootstrap.setup()

from PyQt5.QtWidgets import QApplication  # noqa: E402
from cls_platform.gui.main_window import MainWindow  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
