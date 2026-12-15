# -*- coding: utf-8 -*-
"""运行环境引导(图像分类平台)。

职责:
  1. 把工程根目录加入 ``sys.path``, 保证可导入 ``cls_platform`` 包;
  2. 先加载 torch / numpy 等原生依赖, 再登记 PyQt5(Qt5) 运行库目录;
  3. 把 PyQt5 所在目录加入 ``sys.path``, Qt5 bin 加入 DLL 搜索, 并显式指定插件目录。

Windows / Qt5 兼容性:
  Qt5 5.15.x 在含中文等非 ASCII 字符的目录下无法正确加载平台插件, 因此 PyQt5
  运行库放在纯 ASCII 路径(默认 ``%LOCALAPPDATA%\\YOLOPlatform\\pylibs``),
  工程业务代码仍可放在中文路径目录。可用环境变量 ``CLS_PLATFORM_QT_LIBS`` 覆盖。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

_DEFAULT_QT_LIBS = Path(os.environ.get("LOCALAPPDATA", "")) / "YOLOPlatform" / "pylibs"


def _qt_lib_dir() -> Path:
    env = os.environ.get("CLS_PLATFORM_QT_LIBS")
    return Path(env) if env else _DEFAULT_QT_LIBS


def setup() -> None:
    """完成路径引导, 并按正确顺序预加载原生依赖。"""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    # 1) 先加载 torch / numpy(原生 DLL 先初始化), 再登记 Qt5 运行库。
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        pass

    # 2) 登记 ASCII Qt5 库目录(优先于 site-packages, 避免中文路径损坏副本被优先导入)。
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
        if qt_plugins.is_dir():
            os.environ["QT_QPA_PLUGIN_PATH"] = str(qt_plugins)
            os.environ["QT_PLUGIN_PATH"] = str(qt_plugins)
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(qt_plugins / "platforms")


if __name__ == "__main__":
    setup()
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("QT_LIBS      =", _qt_lib_dir())
