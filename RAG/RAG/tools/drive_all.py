# -*- coding: utf-8 -*-
"""把界面五个页签的主要操作都真跑一遍，用来复现/排查运行期异常。

涉及确认对话框的操作（新建/删除/清空）改由 services 直接调用，
其余全部走界面按钮背后的真实方法。

用法：.venv\\Scripts\\python.exe tools\\drive_all.py
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bootstrap  # noqa: E402

bootstrap.setup()

from PyQt5.QtCore import Qt, QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from raggui.main_window import MainWindow  # noqa: E402
from raggui import services  # noqa: E402

ERRORS: list[str] = []
TEMP_KB = "临时测试库"


def log(msg: str) -> None:
    print(msg, flush=True)


def wait_busy(win, timeout: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not win.busy_tabs():
            return
        QApplication.processEvents()
        time.sleep(0.1)
    raise TimeoutError("页签任务超时")


def select_row(table, row: int) -> None:
    table.selectRow(row)
    QApplication.processEvents()
    QApplication.processEvents()


def internal_name(display: str) -> str:
    return next(k["name"] for k in services.list_kbs() if k["display_name"] == display)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()

    from raggui.tabs.base import BaseTab

    orig_fail = BaseTab._dispatch_failed

    def spy(self, message, detail=""):
        ERRORS.append(f"[{self.__class__.__name__}] {message}\n{detail}")
        log(f"!!! FAIL {self.__class__.__name__}: {message}")
        return orig_fail(self, message, detail)

    BaseTab._dispatch_failed = spy

    def run() -> None:
        try:
            log("== 1 知识库页：刷新 ==")
            win.kb_tab.refresh()
            wait_busy(win)

            log("== 2 新建知识库（对话框由 services 代劳）==")
            if any(k["display_name"] == TEMP_KB for k in services.list_kbs()):
                services.delete_kb(name=internal_name(TEMP_KB))
            services.create_kb(display_name=TEMP_KB, description="驱动脚本用")
            win.kb_tab.refresh()
            wait_busy(win)

            log("== 3 文档入库页：挑选 samples 并入库 ==")
            ing = win.ingest_tab
            ing.reload_kbs()          # 等价于用户切到本页（showEvent 也会刷新）
            ing.add_samples()
            idx = ing.kb_box.findText(TEMP_KB, Qt.MatchStartsWith)
            if idx >= 0:
                ing.kb_box.setCurrentIndex(idx)
            ing.start_ingest()
            wait_busy(win)

            log("== 4 知识库页：刷新 → 选临时库 → 选文档看分块 ==")
            win.kb_tab.refresh()
            wait_busy(win)
            kb = win.kb_tab
            row = next(i for i, k in enumerate(kb._kb_rows) if k["display_name"] == TEMP_KB)
            select_row(kb.kb_table, row)
            for _ in range(25):
                if kb._docs:
                    break
                QApplication.processEvents()
                time.sleep(0.2)
            if kb._docs:
                select_row(kb.doc_table, 0)
                QApplication.processEvents()
            log(f"   文档 {len(kb._docs)} 篇")

            log("== 5 检索页：临时库 + 查询 ==")
            sr = win.search_tab
            i = sr.kb_box.findText(TEMP_KB, Qt.MatchStartsWith)
            if i >= 0:
                sr.kb_box.setCurrentIndex(i)
            sr.query.setText("RAG 的检索流程是什么")
            sr.do_search()
            wait_busy(win)

            log("== 6 问答页：离线提问 ==")
            ask = win.ask_tab
            i = ask.kb_box.findText(TEMP_KB, Qt.MatchStartsWith)
            if i >= 0:
                ask.kb_box.setCurrentIndex(i)
            ask.query.setText("RAG 的检索流程是什么")
            ask.do_ask()
            wait_busy(win)

            log("== 7 评估页：课程知识库跑评测 ==")
            ev = win.eval_tab
            i = ev.kb_box.findText("课程知识库", Qt.MatchStartsWith)
            if i >= 0:
                ev.kb_box.setCurrentIndex(i)
            ev.run_eval()
            wait_busy(win)

            log("== 8 清空临时库分块 → 删除临时库 ==")
            services.clear_kb(name=internal_name(TEMP_KB))
            win.kb_tab.refresh()
            wait_busy(win)
            services.delete_kb(name=internal_name(TEMP_KB))
            win.kb_tab.refresh()
            wait_busy(win)
            log(f"   剩余知识库 {len(win.kb_tab._kb_rows)} 个")
        except Exception as exc:  # noqa: BLE001
            ERRORS.append(f"驱动异常: {exc}\n{traceback.format_exc()}")
            log(f"!!! 驱动异常 {exc}")
            traceback.print_exc()
        finally:
            log(f"ERRORS={len(ERRORS)}")
            for item in ERRORS:
                log("---")
                log(item)
            log("DRIVE_DONE")
            app.quit()

    QTimer.singleShot(500, run)
    app.exec_()
    return 0 if not ERRORS else 1


if __name__ == "__main__":
    sys.exit(main())




