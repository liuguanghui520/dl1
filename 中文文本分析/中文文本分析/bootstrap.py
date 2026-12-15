# -*- coding: utf-8 -*-
"""运行环境引导（TextLab）。

职责：
  1. 把工程根目录加入 ``sys.path``；
  2. 先加载 torch / numpy 等原生依赖，再处理 Qt5 运行库；
  3. 解决「中文路径下 Qt5 找不到平台插件」的问题。

背景
----
Qt 5.15 在含非 ASCII 字符（如中文）的目录下加载不到平台插件，典型报错：

    qt.qpa.plugin: Could not find the Qt platform plugin "windows" in ""

优先使用课程共用的 PyQt5 目录。单独安装在项目里的版本仍按以下方式处理：

  * 若 PyQt5 位于纯 ASCII 路径 → 直接登记插件目录；
  * 若位于中文路径 → 自动镜像到 ``%LOCALAPPDATA%\\TextLabQt\\pylibs``（ASCII），
    并把镜像目录插到 ``sys.path`` 前面，保证导入的是镜像副本；
  * 同时清掉可能存在的空 ``QT_*_PLUGIN_PATH`` 环境变量。

可用环境变量覆盖镜像位置：``TEXT_LAB_QT_LIBS``。
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_DEFAULT_QT_LIBS = (Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
                    / "TextLabQt" / "pylibs")

_QT_STATUS = {"ok": False, "message": "未初始化"}


def qt_libs_dir() -> Path:
    env = os.environ.get("TEXT_LAB_QT_LIBS")
    return Path(env) if env else _DEFAULT_QT_LIBS


def _mirror_if_needed(pkg_dir: Path) -> Path:
    """PyQt5 包目录含中文时，复制一份到 ASCII 目录并返回副本路径。"""
    if str(pkg_dir).isascii():
        return pkg_dir

    libs = qt_libs_dir()
    mirror = libs / "PyQt5"
    marker = libs / "source.txt"
    stale = (not (mirror / "__init__.py").exists()
             or not marker.exists()
             or marker.read_text(encoding="utf-8").strip() != str(pkg_dir))

    if stale:
        print(f"[bootstrap] PyQt5 位于中文路径，首次运行正在复制到 {libs} …",
              file=sys.stderr, flush=True)
        libs.mkdir(parents=True, exist_ok=True)
        shutil.copytree(pkg_dir, mirror, dirs_exist_ok=True)
        marker.write_text(str(pkg_dir), encoding="utf-8")

    if str(libs) not in sys.path:
        sys.path.insert(0, str(libs))
    return mirror


def setup_qt() -> dict:
    """登记 Qt5 插件与 DLL 目录，返回状态字典。"""
    # 四个工程共用同一份 Qt。显式设置的 TextLab 路径仍具有最高优先级。
    shared = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "YOLOPlatform" / "pylibs"
    libs = Path(os.environ.get("TEXT_LAB_QT_LIBS") or shared)
    if (libs / "PyQt5" / "__init__.py").is_file() and str(libs) not in sys.path:
        sys.path.insert(0, str(libs))
    spec = importlib.util.find_spec("PyQt5")
    if spec is None or not spec.origin:
        _QT_STATUS.update(ok=False, message="未安装 PyQt5（pip install PyQt5）")
        return _QT_STATUS

    pkg_dir = Path(spec.origin).parent
    mirror = pkg_dir if pkg_dir == libs / "PyQt5" else _mirror_if_needed(pkg_dir)

    qt_root = mirror / "Qt5"
    plugins = qt_root / "plugins"
    platforms = plugins / "platforms"
    qt_bin = qt_root / "bin"

    if not platforms.is_dir():
        _QT_STATUS.update(
            ok=False,
            message=(f"找不到 Qt 平台插件目录：{platforms}。\n"
                     "请重新安装：pip install --force-reinstall PyQt5 PyQt5-Qt5"))
        return _QT_STATUS

    # 清掉空的插件路径环境变量（这是 "in \"\"" 的常见原因）
    for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        if os.environ.get(key) == "":
            os.environ.pop(key, None)

    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
    os.environ["QT_PLUGIN_PATH"] = str(plugins)

    if qt_bin.is_dir():
        os.environ["PATH"] = str(qt_bin) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(qt_bin))  # Python 3.8+
        except (AttributeError, OSError):
            pass

    _QT_STATUS.update(ok=True, message=str(mirror), package=str(pkg_dir))
    return _QT_STATUS


def setup(headless: bool | None = None) -> None:
    """在导入 torch / Qt 之前调用。"""
    # 1) 先加载 torch / numpy（原生 DLL 先初始化）
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
    except Exception:
        pass

    # 2) Qt5 运行库登记
    try:
        setup_qt()
    except Exception as e:  # 不让引导本身把程序带崩
        _QT_STATUS.update(ok=False, message=f"Qt 引导异常：{e}")

    # 3) matplotlib：默认不弹窗
    import matplotlib
    if os.environ.get("TEXT_LAB_SHOW_PLOTS") == "1":
        matplotlib.use("TkAgg")
    else:
        matplotlib.use("Agg")

    # 4) 无显示器环境
    if headless is None:
        headless = os.environ.get("TEXT_LAB_HEADLESS") == "1"
    if headless:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def report() -> str:
    return (f"PyQt5 包路径 : {_QT_STATUS.get('package', '-')}\n"
            f"实际使用     : {_QT_STATUS.get('message', '-')}\n"
            f"插件目录     : {os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH', '-')}")


if __name__ == "__main__":
    setup()
    print(report())
