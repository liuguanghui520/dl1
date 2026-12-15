# -*- coding: utf-8 -*-
"""⑤ 评估页签：在评测集上跑 Recall@K / MRR / 要点覆盖率 / 拒答率，并展示图表。"""
from __future__ import annotations

from typing import Any, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from ragcore import config

from .. import services
from ..widgets import DataTable, open_in_explorer
from .base import BaseTab


class EvalTab(BaseTab):
    """评测。"""

    title = "评估"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._last_paths = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        row = QHBoxLayout()
        self.kb_box = QComboBox()
        self.kb_box.setMinimumWidth(190)
        row.addWidget(QLabel("知识库"))
        row.addWidget(self.kb_box)
        btn_reload = QPushButton("刷新")
        btn_reload.clicked.connect(self.reload_kbs)
        row.addWidget(btn_reload)
        row.addWidget(QLabel("Top-K"))
        self.spin_k = QSpinBox()
        self.spin_k.setRange(1, 20)
        self.spin_k.setValue(config.DEFAULT_TOP_K)
        row.addWidget(self.spin_k)
        row.addWidget(QLabel("生成方式"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItem("离线抽取式（快）", "offline")
        self.cmb_mode.addItem("大模型（慢，需 Key）", "llm")
        row.addWidget(self.cmb_mode)
        self.btn_run = QPushButton("开始评测")
        self.btn_run.setFixedHeight(30)
        row.addWidget(self.btn_run)
        self.btn_open = QPushButton("打开产物目录")
        self.btn_open.setFixedHeight(30)
        row.addWidget(self.btn_open)
        row.addStretch(1)
        layout.addLayout(row)

        self.status = QLabel("—")
        self.status.setStyleSheet("QLabel { color:#2d3748; }")
        layout.addWidget(self.status)

        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("汇总指标"))
        self.metric_table = DataTable(["指标", "数值", "含义"])
        self.metric_table.set_widths([130, 90, None])
        self.metric_table.setMaximumHeight(230)
        left_layout.addWidget(self.metric_table)
        left_layout.addWidget(QLabel("逐题明细"))
        self.detail_table = DataTable(["ID", "问题", "正确来源", "Top1来源", "相似度", "名次", "覆盖率"])
        self.detail_table.set_widths([46, None, 150, 150, 70, 50, 70])
        left_layout.addWidget(self.detail_table, 1)
        splitter.addWidget(left)

        right = QVBoxLayout()
        right.addWidget(QLabel("指标图"))
        self.chart = QLabel("评测完成后显示 metrics.png")
        self.chart.setAlignment(Qt.AlignCenter)
        self.chart.setMinimumSize(360, 260)
        self.chart.setStyleSheet("QLabel { background:#f6f7f9; border:1px solid #d8dde6; color:#8a94a6; }")
        right.addWidget(self.chart, 1)
        right_box = QWidget()
        right_box.setLayout(right)
        splitter.addWidget(right_box)
        splitter.setSizes([880, 460])
        layout.addWidget(splitter, 1)

        layout.addWidget(QLabel("运行日志"))
        self.console.setFixedHeight(130)
        layout.addWidget(self.console)
        layout.addLayout(self.bottom_bar())

        self.btn_run.clicked.connect(self.run_eval)
        self.btn_open.clicked.connect(lambda: open_in_explorer(config.OUTPUT_DIR / "gui_eval"))

    # ------------------------------------------------------------ 数据
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        # 每次切到本页都刷新知识库下拉：在「① 知识库」新建/删除了库之后，
        # 这里的列表必须立刻跟上（否则会拿着已删除的旧库名去检索）。
        if not self.busy:
            self.reload_kbs()

    def reload_kbs(self) -> None:
        try:
            rows = services.list_kbs()
        except Exception as exc:  # noqa: BLE001
            self.log(f"读取知识库失败：{exc}")
            return
        prev = self.kb_box.currentData()
        self.kb_box.clear()
        for r in rows:
            self.kb_box.addItem(f"{r['display_name']}（{r['chunk_count']} 块）", r["name"])
        if prev:
            j = self.kb_box.findData(prev)
            if j >= 0:
                self.kb_box.setCurrentIndex(j)

    def run_eval(self) -> None:
        if not self.kb_box.count():
            self.log("没有可用知识库，请先入库。")
            return
        self.metric_table.fill([])
        self.detail_table.fill([])
        self.chart.setText("评测中……")
        self.start_job(services.run_eval, kb=self.kb_box.currentData(),
                       top_k=self.spin_k.value(), mode=self.cmb_mode.currentData(),
                       template="strict")

    # ------------------------------------------------------------ 渲染
    def on_finished(self, result: Any) -> None:
        if not isinstance(result, dict) or "summary" not in result:
            self.log(f"完成：{result}")
            return
        s = result["summary"]
        self.metric_table.fill([
            ("Recall@1", f"{s['recall@1']:.3f}", "首条命中正确文档"),
            ("Recall@3", f"{s['recall@3']:.3f}", "前 3 条命中"),
            ("Recall@5", f"{s['recall@5']:.3f}", "前 5 条命中"),
            ("MRR", f"{s['mrr']:.3f}", "正确文档排名倒数均值"),
            ("要点覆盖率", f"{s['answer_coverage']:.3f}", "答案含参考答案关键术语的比例"),
            ("拒答率", f"{s['refuse_rate']:.3f}", "相似度不达标而拒答的比例"),
            ("平均耗时", f"{s['avg_elapsed']:.2f}s", "单题端到端耗时"),
        ])
        self.detail_table.fill([(d["id"], d["question"], d["gold_source"],
                                 d["top1_source"] or "-", f"{d['top_score']:.3f}",
                                 d["first_rank"] or "-", f"{d.get('coverage', 0):.2f}")
                                for d in result["details"]])
        self._last_paths = result.get("paths", {})
        chart = self._last_paths.get("chart")
        if chart:
            pix = QPixmap(chart)
            if not pix.isNull():
                self.chart.setPixmap(pix.scaled(self.chart.width() - 12, self.chart.height() - 12,
                                                Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.status.setText(
            f"题数 {s['questions']}　Top-{s['top_k']}　Recall@5={s['recall@5']:.3f}　"
            f"MRR={s['mrr']:.3f}　覆盖率={s['answer_coverage']:.3f}　"
            f"拒答率={s['refuse_rate']:.3f}　生成 {', '.join(s['answer_mode'])}")
