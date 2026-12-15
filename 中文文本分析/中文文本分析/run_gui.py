# -*- coding: utf-8 -*-
"""GUI 入口：python run_gui.py"""
from __future__ import annotations

import bootstrap

bootstrap.setup()


def main() -> int:
    from PyQt5.QtWidgets import QApplication
    from textlab.gui.main_window import MainWindow

    app = QApplication([])
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
