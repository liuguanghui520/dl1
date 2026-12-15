# -*- coding: utf-8 -*-
"""运行环境引导。

职责:
  1. 把工程根目录加入 ``sys.path``, 保证可导入 ``yolo_platform`` 包;
  2. 先加载 torch 等原生重依赖, 再登记 PyQt5(Qt5) 运行库目录;
  3. 把 PyQt5 所在目录加入 ``sys.path``, Qt5 bin 加入 DLL 目录搜索。

重要说明(Windows / Qt5 兼容性):
  Qt5 5.15.x 在**含非 ASCII(中文)字符的目录**下无法正确加载平台插件,
  会导致 ``QApplication`` 初始化时静默挂起。因此 PyQt5 运行库必须安装在
  纯 ASCII 路径下(默认 ``%LOCALAPPDATA%\\YOLOPlatform\\pylibs``),
  工程业务代码仍可放在中文路径的工程目录中。可用环境变量
  ``YOLO_PLATFORM_QT_LIBS`` 覆盖 Qt 库目录位置。

DLL 顺序注意:
  必须在登记 Qt5 bin **之前**完成 torch 等重依赖加载; Qt5 bin 仅通过
  ``os.add_dll_directory`` 加入搜索, 不前置到 ``PATH``, 避免其捆绑的
  VC/OpenMP 运行库抢占 torch 原生依赖导致 ``c10.dll`` 初始化失败。

本工程复用既有 Python 环境中已安装的 torch / ultralytics / opencv / numpy 等
重依赖(只读使用, 不向原工程目录写入任何内容)。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# 默认 Qt5(PyQt5) 运行库位置: 用户本地应用数据目录(纯 ASCII 路径)
_DEFAULT_QT_LIBS = Path(os.environ.get("LOCALAPPDATA", "")) / "YOLOPlatform" / "pylibs"


def _qt_lib_dir() -> Path:
    env = os.environ.get("YOLO_PLATFORM_QT_LIBS")
    return Path(env) if env else _DEFAULT_QT_LIBS


def setup() -> None:
    """完成路径引导, 并按正确顺序预加载原生重依赖。"""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    # 1) 先加载 torch(原生 DLL 先初始化), 避免与 Qt5 运行库冲突。
    try:
        import torch  # noqa: F401
    except Exception:
        pass

    # 2) 再登记 Qt5 库目录(优先于 site-packages, 避免中文路径下的损坏副本被优先导入)。
    qt_libs = _qt_lib_dir()
    if qt_libs.is_dir():
        if str(qt_libs) not in sys.path:
            sys.path.insert(0, str(qt_libs))
        qt_root = qt_libs / "PyQt5" / "Qt5"
        qt_bin = qt_root / "bin"
        qt_plugins = qt_root / "plugins"
        if qt_bin.is_dir():
            try:
                os.add_dll_directory(str(qt_bin))
            except AttributeError:
                pass
        # 显式指定 Qt5 插件目录: PyQt5 以 --target 方式装在非标准目录时,
        # Qt 无法自动探测到 platforms 插件, 会报 "no Qt platform plugin
        # could be initialized"。必须在导入 QtWidgets 之前设置环境变量。
        if qt_plugins.is_dir():
            plugin_path = str(qt_plugins)
            os.environ["QT_QPA_PLUGIN_PATH"] = plugin_path
            os.environ["QT_PLUGIN_PATH"] = plugin_path
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(qt_plugins / "platforms")


if __name__ == "__main__":
    setup()
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("QT_LIBS      =", _qt_lib_dir())
