# -*- coding: utf-8 -*-
"""运行环境引导（RAG 实验平台 GUI）。

职责：
  1. 把工程根目录加入 ``sys.path``，保证可导入 ``ragcore`` / ``raggui``；
  2. 在导入 PyQt5 之前登记 ASCII 目录下的 Qt5 运行库。

为什么 PyQt5 不装在项目 ``.venv/`` 里：工程路径含中文，Qt 5.15 在非 ASCII 目录下
加载不到平台插件（报 ``could not find or load the Qt platform plugin windows``）。
因此把 PyQt5 装到纯 ASCII 目录（默认 ``%LOCALAPPDATA%\\YOLOPlatform\\pylibs``），
由本模块在启动时登记；可用环境变量 ``RAG_QT_LIBS`` 覆盖。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
_DEFAULT_QT_LIBS = Path(os.environ.get("LOCALAPPDATA", "")) / "YOLOPlatform" / "pylibs"


def qt_lib_dir() -> Path:
    env = os.environ.get("RAG_QT_LIBS")
    return Path(env) if env else _DEFAULT_QT_LIBS


def setup() -> None:
    """登记工程根与 Qt5 运行库路径。"""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    # 先把数值计算的原生 DLL 初始化好，再登记 Qt5，顺序反了偶发崩溃
    try:
        import numpy  # noqa: F401
    except Exception:  # noqa: BLE001
        pass

    qt_libs = qt_lib_dir()
    if qt_libs.is_dir() and str(qt_libs) not in sys.path:
        sys.path.insert(0, str(qt_libs))

    qt_root = qt_libs / "PyQt5" / "Qt5"
    qt_bin, qt_plugins = qt_root / "bin", qt_root / "plugins"
    if qt_bin.is_dir():
        # 注意：这里用 PATH 前置而不是 os.add_dll_directory()。
        # Qt5\bin 里带着 Qt 自带的 vcruntime140.dll / msvcp140.dll，一旦用
        # add_dll_directory 把它提到搜索路径最前，Chroma 的 Rust 扩展会加载到
        # 旧版运行库，进程直接 0xC0000005 崩溃（表现为刷新知识库时闪退）。
        # 改走 PATH 则已经加载的运行库不会被替换，两套依赖可以共存。
        os.environ["PATH"] = str(qt_bin) + os.pathsep + os.environ.get("PATH", "")
    if qt_plugins.is_dir():
        os.environ["QT_QPA_PLUGIN_PATH"] = str(qt_plugins)
        os.environ["QT_PLUGIN_PATH"] = str(qt_plugins)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(qt_plugins / "platforms")

    # 预热向量库：Chroma 必须先于 PyQt5 完成 Rust 扩展与 sqlite 的加载。
    # 顺序反了（先 import PyQt5，再在后台线程里读向量库）会在刷新知识库时
    # 直接 0xC0000005 崩溃——Qt 运行时把旧版 msvcp140/vcruntime140 带进了进程。
    if not os.environ.get("RAG_SKIP_CHROMA_WARMUP"):
        try:
            from ragcore.store import VectorStore
            VectorStore()          # 建一次客户端即可，设置与后续界面用的完全一致
        except Exception:  # noqa: BLE001
            pass


def qt_ready() -> bool:
    try:
        import PyQt5  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    setup()
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("QT_LIBS      =", qt_lib_dir(), "(存在)" if qt_lib_dir().is_dir() else "(缺失)")
    print("PyQt5 可用   =", qt_ready())
