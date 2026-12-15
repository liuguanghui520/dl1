# -*- coding: utf-8 -*-
"""实验 0: 环境自检(可单独运行)。

对应指导书: 实验 0 环境与工程骨架。

用途:
  检查 Python 版本、重依赖(torch / ultralytics / opencv / numpy / PyYAML)、
  PyQt5(Qt5) 平台插件能否初始化, 以及本机 rsod 原始数据集、处理后数据集、
  权重是否就位。本步骤不训练、不推理, 仅做环境与资料核查。

运行:
  .venv\\Scripts\\python.exe labs\\lab0_env_check.py

验收:
  - 末尾打印 `ENV_OK`, 退出码 0;
  - 若有红色/失败项, 按下方提示修复后再进入后续实验。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import _common  # noqa: F401  (引导: 路径 + bootstrap.setup)


def _check_import(module: str, package: str | None = None) -> tuple[bool, str]:
    try:
        mod = __import__(module, fromlist=[package] if package else None)
        version = getattr(mod, "__version__", "已导入")
        return True, str(version)
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    failures: list[str] = []

    print("== 1. Python 版本 ==")
    print(f"  {sys.version.split()[0]}  解释器: {sys.executable}")
    if sys.version_info[:2] != (3, 11):
        failures.append("Python 版本建议为 3.11(当前 %d.%d)" % sys.version_info[:2])

    print("\n== 2. 重依赖导入 ==")
    for mod, pkg, label in [
        ("torch", None, "torch"),
        ("ultralytics", None, "ultralytics"),
        ("cv2", None, "opencv-python"),
        ("numpy", None, "numpy"),
        ("yaml", None, "PyYAML"),
    ]:
        ok, info = _check_import(mod, pkg)
        mark = "OK  " if ok else "FAIL"
        print(f"  [{mark}] {label:<16} {info}")
        if not ok:
            failures.append(f"{label} 未安装或导入失败")

    print("\n== 3. PyQt5(Qt5) 平台插件 ==")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt5.QtCore import QT_VERSION_STR  # noqa: E402
        from PyQt5.QtWidgets import QApplication  # noqa: E402
        app = QApplication([])  # 初始化平台插件; offscreen 不弹窗
        platform = app.platformName()
        print(f"  [OK  ] PyQt5 / Qt {QT_VERSION_STR}  平台插件={platform}")
        app.quit()
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] PyQt5 平台插件初始化失败: {type(e).__name__}: {e}")
        failures.append("PyQt5(Qt5) 平台插件未初始化(详见 README FAQ Q1)")

    print("\n== 4. 本机数据集与权重 ==")
    items: list[tuple[str, Path | None]] = [
        ("原始 rsod 目录", _common.RAW_RSOD),
        ("处理后 data.yaml", _common.DATA_YAML),
        ("已训练权重 rsod_best.pt", _common.WEIGHTS_BEST),
        ("预训练权重 yolo11n.pt", _common.WEIGHTS_PRETRAIN),
    ]
    for label, p in items:
        if p is None:
            print(f"  [-- ] {label:<22} 未配置")
            continue
        mark = "OK  " if p.exists() else "MISS"
        print(f"  [{mark}] {label:<22} {p}")
        if label == "原始 rsod 目录" and not p.exists():
            failures.append("原始 rsod 目录不存在, 无法开展数据实验")

    print("\n== 5. 工程目录 ==")
    for name, d in [
        ("data/processed", _common.paths.PROCESSED_DATA_DIR),
        ("runs", _common.paths.RUNS_DIR),
        ("weights", _common.paths.WEIGHTS_DIR),
    ]:
        print(f"  {name:<16} {d}  exists={d.exists()}")

    if failures:
        print("\n[结论] 存在问题:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\n[结论] ENV_OK: 环境与资料基本就位, 可进入实验 1。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
