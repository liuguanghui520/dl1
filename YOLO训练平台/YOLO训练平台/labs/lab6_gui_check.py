# -*- coding: utf-8 -*-
"""实验 6: Qt5 界面构建自检(可单独运行, 不弹窗)。

对应指导书: 实验 6 可视化界面集成。

用途:
  在 offscreen 模式下实例化主窗口, 校验五个功能页签能否正常创建、界面层与
  核心服务的接线是否就绪。本脚本不进入事件循环、不弹窗, 仅做离线构建检查。

前置:
  实验 0 中 PyQt5 平台插件自检通过。

运行:
  .venv\\Scripts\\python.exe labs\\lab6_gui_check.py

验收:
  - 退出码 0, 打印 5 个页签名称与 `GUI_OK`。
"""
from __future__ import annotations

import os
import sys

import _common  # noqa: F401

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402
from yolo_platform.gui.main_window import MainWindow  # noqa: E402


def main() -> int:
    app = QApplication([])
    try:
        window = MainWindow()
    except Exception as e:  # noqa: BLE001
        print(f"[界面构建失败] {type(e).__name__}: {e}", flush=True)
        return 1

    tabs = window.tabs
    print(f"页签数量: {tabs.count()}")
    for i in range(tabs.count()):
        print(f"  - {tabs.tabText(i)}")

    expected = {"数据准备", "数据校验", "模型训练", "模型评估", "模型推理"}
    actual = {tabs.tabText(i) for i in range(tabs.count())}
    if expected != actual:
        print(f"[警告] 页签与预期不一致: 缺少 {expected - actual}, 多余 {actual - expected}")
        return 1

    print("\n[结论] GUI_OK: 主窗口与五个页签构建成功。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
