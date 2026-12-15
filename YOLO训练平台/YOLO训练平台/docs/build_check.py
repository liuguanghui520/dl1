# -*- coding: utf-8 -*-
import sys
from pathlib import Path
proj = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(proj))
import bootstrap
bootstrap.setup()

from PyQt5.QtWidgets import QApplication
from yolo_platform.gui.main_window import MainWindow

app = QApplication([])
w = MainWindow()
print("TABS", w.tabs.count())
for i in range(w.tabs.count()):
    print(" -", w.tabs.tabText(i))
print("BUILD_OK")
