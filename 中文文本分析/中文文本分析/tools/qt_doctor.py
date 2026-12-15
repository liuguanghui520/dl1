# -*- coding: utf-8 -*-
"""Qt 环境诊断：定位 PyQt5、检查插件、尝试创建 QApplication。

运行：
    python tools/qt_doctor.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

print("=" * 60)
print("Qt 环境诊断")
print(bootstrap.report())
print(f"工程路径     : {PROJECT_ROOT}")
print(f"路径含中文   : {not str(PROJECT_ROOT).isascii()}")
print(f"QT_QPA_PLATFORM = {os.environ.get('QT_QPA_PLATFORM', '(未设置)')}")

plugins = Path(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "."))
qwindows = plugins / "qwindows.dll"
print(f"qwindows.dll : {'存在' if qwindows.exists() else '缺失'}")
print("-" * 60)

try:
    from PyQt5.QtWidgets import QApplication, QLabel
    app = QApplication([])
    label = QLabel("ok")
    print("QApplication : 创建成功")
    print("GUI_OK")
    sys.exit(0)
except Exception as e:
    print("QApplication : 创建失败")
    print(f"  {type(e).__name__}: {e}")
    print("\n建议：")
    print("  1) pip install --force-reinstall PyQt5 PyQt5-Qt5")
    print("  2) 仍失败时设置 TEXT_LAB_QT_LIBS 指向纯 ASCII 目录后重试")
    sys.exit(1)
