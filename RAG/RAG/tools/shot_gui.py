# -*- coding: utf-8 -*-
"""抓取真实窗口界面截图（用于文档配图）。

运　行： python tools/shot_gui.py
产　物： output/gui_shot/01_知识库.png … 05_评估.png

和 steps/step9_gui_check.py 的区别：那个用离屏模式做“能不能起来”的自检，
离屏渲染部分字体可能丢失；本脚本开真实窗口，逐个页签 grab() 后保存。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

from PyQt5.QtWidgets import QApplication  # noqa: E402

from raggui.main_window import MainWindow  # noqa: E402

OUT = ROOT / "output" / "gui_shot"


def pump(app: QApplication, seconds: float = 0.6) -> None:
    """让界面刷新若干次（真实窗口必须有事件循环在跑才会重绘）。"""
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.03)


def wait_job(app: QApplication, tab, timeout: float = 300.0) -> bool:
    """等待页签上的后台任务结束。"""
    t0 = time.time()
    while getattr(tab, "busy", False) and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.05)
    pump(app, 0.4)
    return not getattr(tab, "busy", False)


def shot(app: QApplication, win: MainWindow, index: int, name: str) -> Path:
    win.tabs.setCurrentIndex(index)
    app.processEvents()
    pump(app, 1.2)
    path = OUT / f"{index + 1:02d}_{name}.png"
    win.grab().save(str(path))
    print(f"  截图 {path.name:<18} {path.stat().st_size // 1024} KB", flush=True)
    return path


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(1360, 860)
    win.show()
    pump(app, 1.0)

    print("== ① 知识库：列出已有知识库 ==", flush=True)
    print("  refresh...", flush=True)
    win.kb_tab.refresh()
    print("  refresh done, docs=", win.kb_tab.doc_table.rowCount(), flush=True)
    wait_job(app, win.kb_tab, 180)     # 刷新后界面会自动加载文档清单
    print("  waited, docs=", win.kb_tab.doc_table.rowCount(), flush=True)
    if win.kb_tab.doc_table.rowCount():
        win.kb_tab.doc_table.selectRow(0)   # 选中文档才会显示分块内容
        wait_job(app, win.kb_tab, 180)
    print("  selecting done", flush=True)
    shot(app, win, 0, "知识库")

    print("== ② 文档入库：载入 samples 语料清单 ==", flush=True)
    win.ingest_tab.reload_kbs()
    app.processEvents()
    win.ingest_tab.add_samples()
    pump(app, 0.6)
    shot(app, win, 1, "文档入库")

    print("== ③ 检索测试：跑一个真实检索 ==", flush=True)
    win.search_tab.reload_kbs()
    win.search_tab.query.setText("为什么长文本推理时显存会被吃光？")
    win.search_tab.spin_k.setValue(5)
    win.search_tab.do_search()
    wait_job(app, win.search_tab, 240)
    if win.search_tab.table.rowCount():
        win.search_tab.table.selectRow(0)
        pump(app, 0.5)
    shot(app, win, 2, "检索测试")

    print("== ④ RAG 问答：离线抽取式回答 ==", flush=True)
    win.ask_tab.reload_kbs()
    idx = win.ask_tab.cmb_mode.findData("offline")
    if idx >= 0:
        win.ask_tab.cmb_mode.setCurrentIndex(idx)
    win.ask_tab.query.setText("RAG 上线前要检查哪些工程项？")
    win.ask_tab.do_ask()
    wait_job(app, win.ask_tab, 240)
    shot(app, win, 3, "RAG问答")

    print("== ⑤ 评估：17 题评测集 ==", flush=True)
    win.eval_tab.reload_kbs()
    app.processEvents()
    win.eval_tab.run_eval()
    wait_job(app, win.eval_tab, 420)
    shot(app, win, 4, "评估")

    print("-" * 60)
    print(f"GUI_SHOT_OK  截图目录 {OUT}", flush=True)
    win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
