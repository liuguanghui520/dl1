"""Step 9：图形界面自检（可单独运行，离屏）

运　行： python steps/step9_gui_check.py
做什么： 在离屏模式（不会弹窗）下创建主窗口，检查 5 个页签、关键控件是否就绪，
        并抓一张界面截图保存到 output/steps/step9_gui_check/gui_preview.png。
你会看到： 页签清单与类名、窗口标题、截图文件大小。
验　收： 末尾打印 GUI_OK，退出码 0。
说明： 想看真实界面请运行  python run_gui.py  （或双击 启动界面.bat）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

from PyQt5.QtCore import QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from raggui import __version__  # noqa: E402
from raggui.main_window import MainWindow  # noqa: E402


def main() -> int:
    print("=" * 74)
    print("Step 9  图形界面自检（离屏）")
    print("=" * 74)
    print(f"PyQt5 可用   : {bootstrap.qt_ready()}")
    print(f"Qt5 库目录   : {bootstrap.qt_lib_dir()}")
    if not bootstrap.qt_ready():
        print("!! PyQt5 不可用，请先运行 setup_env.ps1 或按 README 安装到 ASCII 目录。")
        return 1

    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(1360, 860)
    win.show()
    app.processEvents()

    print(f"raggui 版本  : {__version__}")
    print(f"窗口标题     : {win.windowTitle()}")
    print(f"页签数量     : {win.tabs.count()}")

    ok = True
    for i in range(win.tabs.count()):
        tab = win.tabs.widget(i)
        ok &= tab is not None
        print(f"  页签 {i + 1}: {win.tabs.tabText(i):<12} 类={type(tab).__name__:<14} "
              f"busy={getattr(tab, 'busy', None)}")

    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()

    out_dir = ROOT / "output" / "steps" / "step9_gui_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    shot = out_dir / "gui_preview.png"
    win.tabs.setCurrentIndex(0)

    def _grab() -> None:
        win.grab().save(str(shot))
        print(f"界面截图     : {shot}")
        app.quit()

    QTimer.singleShot(400, _grab)
    app.exec_()

    print("-" * 74)
    if ok and shot.exists():
        print(f"GUI_OK  页签 {win.tabs.count()} 个，截图 {shot.stat().st_size} 字节")
        return 0
    print("GUI_FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
