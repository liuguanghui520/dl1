# -*- coding: utf-8 -*-
"""② 文档入库页签：选文件 → 设切分参数 → 向量化入库，实时进度与结果表。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QListWidget, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ragcore import config, loader

from .. import services
from ..widgets import DataTable, hint_label
from .base import BaseTab


class IngestTab(BaseTab):
    """文档入库。"""

    title = "文档入库"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._files: List[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        top = QHBoxLayout()
        self.kb_box = QComboBox()
        self.kb_box.setMinimumWidth(220)
        top.addWidget(QLabel("目标知识库"))
        top.addWidget(self.kb_box)
        btn_reload = QPushButton("刷新库列表")
        btn_reload.clicked.connect(self.reload_kbs)
        top.addWidget(btn_reload)
        top.addSpacing(16)
        top.addWidget(QLabel("chunk_size"))
        self.spin_size = QSpinBox()
        self.spin_size.setRange(100, 2000)
        self.spin_size.setSingleStep(50)
        self.spin_size.setValue(config.CHUNK_SIZE)
        top.addWidget(self.spin_size)
        top.addWidget(QLabel("overlap"))
        self.spin_overlap = QSpinBox()
        self.spin_overlap.setRange(0, 500)
        self.spin_overlap.setSingleStep(10)
        self.spin_overlap.setValue(config.CHUNK_OVERLAP)
        top.addWidget(self.spin_overlap)
        self.chk_rebuild = QCheckBox("先清空该库")
        top.addWidget(self.chk_rebuild)
        top.addStretch(1)
        layout.addLayout(top)

        body = QHBoxLayout()
        left = QVBoxLayout()
        btn_row = QHBoxLayout()
        self.btn_add_files = QPushButton("添加文件…")
        self.btn_add_dir = QPushButton("添加文件夹…")
        self.btn_add_samples = QPushButton("载入示例语料")
        self.btn_clear_list = QPushButton("清空列表")
        for b in (self.btn_add_files, self.btn_add_dir, self.btn_add_samples, self.btn_clear_list):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        left.addLayout(btn_row)
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.file_list.setMinimumWidth(430)
        left.addWidget(self.file_list, 1)
        left.addWidget(hint_label("支持：txt / md / csv / json / py / pdf / docx / xlsx / pptx / html。"
                                  "同一文件重复入库会按 doc_id 覆盖，不会重复堆积。"))
        body.addLayout(left, 1)

        right = QVBoxLayout()
        self.btn_start = QPushButton("开始入库")
        self.btn_start.setFixedHeight(36)
        right.addWidget(self.btn_start)
        self.result_table = DataTable(["文件", "字数", "块数", "耗时"])
        right.addWidget(QLabel("本次入库明细"))
        right.addWidget(self.result_table, 1)
        self.fail_table = DataTable(["失败文件", "原因"])
        right.addWidget(QLabel("失败列表"))
        right.addWidget(self.fail_table, 1)
        body.addLayout(right, 1)
        layout.addLayout(body, 1)

        layout.addWidget(QLabel("运行日志"))
        self.console.setFixedHeight(140)
        layout.addWidget(self.console)
        layout.addLayout(self.bottom_bar())

        self.btn_add_files.clicked.connect(self.add_files)
        self.btn_add_dir.clicked.connect(self.add_dir)
        self.btn_add_samples.clicked.connect(self.add_samples)
        self.btn_clear_list.clicked.connect(self.clear_list)
        self.btn_start.clicked.connect(self.start_ingest)

    # ------------------------------------------------------------ 库列表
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
        if not rows:
            self.log("当前没有任何知识库，请到「① 知识库」页新建，或直接点开始入库自动创建。")

    # ------------------------------------------------------------ 文件
    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "选择文档", str(config.DOCS_DIR),
                                                loader.supported_filter())
        self._add_paths(paths)

    def add_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择目录", str(config.SAMPLES_DIR))
        if not folder:
            return
        files = [str(p) for p in sorted(Path(folder).rglob("*"))
                 if p.is_file() and p.suffix.lower() in loader.SUPPORTED_EXTENSIONS]
        self._add_paths(files)

    def add_samples(self) -> None:
        self._add_paths([str(p) for p in loader.iter_docs(config.DOCS_DIR)])

    def _add_paths(self, paths) -> None:
        added = 0
        for p in paths:
            if p and p not in self._files:
                self._files.append(p)
                self.file_list.addItem(p)
                added += 1
        self.log(f"新增 {added} 个文件，列表共 {len(self._files)} 个")

    def clear_list(self) -> None:
        self._files.clear()
        self.file_list.clear()

    # ------------------------------------------------------------ 入库
    def start_ingest(self) -> None:
        if not self._files:
            self.log("请先添加要入库的文件。")
            return
        kb_name = self.kb_box.currentData() if self.kb_box.count() else ""
        if not kb_name:
            kb_name = "课程知识库"
            self.log(f"未选择知识库，将自动使用「{kb_name}」")
        if self.spin_overlap.value() >= self.spin_size.value():
            self.log("overlap 必须小于 chunk_size，请调整参数。")
            return
        self.result_table.fill([])
        self.fail_table.fill([])
        self.start_job(services.ingest, kb=kb_name, files=list(self._files),
                       chunk_size=self.spin_size.value(),
                       chunk_overlap=self.spin_overlap.value(),
                       rebuild=self.chk_rebuild.isChecked())

    def on_finished(self, result: Any) -> None:
        if not isinstance(result, dict) or "files" not in result:
            self.log(f"完成：{result}")
            self.reload_kbs()
            return
        self.result_table.fill([(f["source"], f"{f['chars']:,}", f["chunks"], f"{f['seconds']}s")
                                for f in result["files"]])
        self.fail_table.fill([(f["source"], f["error"]) for f in result["failed"]])
        meta = result.get("kb_meta") or {}
        self.log(f"库内共 {meta.get('chunk_count', '?')} 块")
        self.reload_kbs()
