# -*- coding: utf-8 -*-
"""数据集质检: 基于 YOLO 格式的处理后数据集(data.yaml)做一致性与几何检查。

检查项:
  - 划分完整性: train/val/test 是否为空;
  - 图-标签配对: 缺标签图像、孤儿标签;
  - 标签格式: 列数、类别 id 范围、坐标可解析;
  - 框几何: 坐标越界、退化框、极端宽高比;
  - 重复标注: 同一张图内完全重复的框;
  - 类别覆盖: 未知类别 id、零样本类别;
  - 类别平衡: 各类实例数失衡;
  - 划分唯一性: 同一 stem 落入多个划分。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from collections import defaultdict

import yaml

from . import paths

DEGENERATE_MIN_SIZE = 1e-3
MAX_ASPECT_RATIO = 20.0
MAX_DETAIL = 20


@dataclass
class Issue:
    check: str
    level: str          # ERROR / WARN / INFO
    message: str
    count: int = 0
    samples: list[str] = field(default_factory=list)


@dataclass
class ValidatorReport:
    issues: list[Issue] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)
    dataset_root: Optional[Path] = None

    @property
    def level_counts(self) -> dict[str, int]:
        out = {"ERROR": 0, "WARN": 0, "INFO": 0}
        for it in self.issues:
            out[it.level] = out.get(it.level, 0) + 1
        return out

    @property
    def ok(self) -> bool:
        return self.level_counts["ERROR"] == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "level_counts": self.level_counts,
            "split_counts": self.split_counts,
            "class_counts": self.class_counts,
            "names": self.names,
            "issues": [vars(i) for i in self.issues],
        }


def _load_yaml(yaml_ref: str | Path) -> tuple[Path, dict[str, Any]]:
    p = paths.resolve_data_yaml(yaml_ref)
    if not p.exists():
        raise FileNotFoundError(f"数据集配置不存在: {p}")
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    root = Path(doc.get("path") or p.parent)
    if not root.is_absolute():
        root = (p.parent / root).resolve()
    return root, doc


def _read_label_file(txt: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in txt.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw:
            rows.append(raw.split())
    return rows


def validate_dataset(yaml_ref: str | Path) -> ValidatorReport:
    """对数据集执行质检, 返回结构化报告。"""
    root, doc = _load_yaml(yaml_ref)
    report = ValidatorReport(dataset_root=root)

    names_map = doc.get("names") or {}
    if isinstance(names_map, dict):
        report.names = [names_map[k] for k in sorted(names_map, key=lambda x: int(x))]
    elif isinstance(names_map, list):
        report.names = list(names_map)
    num_classes = len(report.names)

    split_image_dirs = {s: root / doc.get(s, f"images/{s}") for s in ("train", "val", "test")}
    split_label_dirs = {s: root / "labels" / s for s in split_image_dirs}

    # 收集每个划分的 stem
    split_stems: dict[str, set[str]] = {}
    for split, img_dir in split_image_dirs.items():
        stems = {p.stem for p in img_dir.rglob("*")
                 if p.suffix.lower() in paths.IMAGE_EXTENSIONS} if img_dir.exists() else set()
        split_stems[split] = stems
        report.split_counts[split] = len(stems)

    # 1) 划分完整性
    for split, stems in split_stems.items():
        if len(stems) == 0:
            report.issues.append(Issue(
                "split_presence", "WARN", f"划分 {split} 为空", count=0))

    # 8) 划分唯一性
    seen: dict[str, str] = {}
    dup_stems: list[str] = []
    for split, stems in split_stems.items():
        for stem in stems:
            if stem in seen:
                dup_stems.append(stem)
            else:
                seen[stem] = split
    if dup_stems:
        report.issues.append(Issue(
            "split_uniqueness", "ERROR", "同一图像出现在多个划分中",
            count=len(dup_stems), samples=dup_stems[:MAX_DETAIL]))

    # 逐标签检查
    missing_label: list[str] = []
    orphan_label: list[str] = []
    format_bad: list[str] = []
    geometry_bad: list[str] = []
    duplicate: list[str] = []
    unknown_class: list[str] = []
    class_instance: dict[str, int] = defaultdict(int)

    for split, img_dir in split_image_dirs.items():
        lbl_dir = split_label_dirs[split]
        label_stems = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else set()
        stems = split_stems[split]

        for stem in sorted(stems - label_stems):
            missing_label.append(f"{split}/{stem}")
        for stem in sorted(label_stems - stems):
            orphan_label.append(f"{split}/{stem}")

        for stem in sorted(label_stems & stems):
            txt = lbl_dir / f"{stem}.txt"
            rows = _read_label_file(txt)
            seen_rows: set[tuple[str, ...]] = set()
            for line_no, parts in enumerate(rows, 1):
                loc = f"{split}/{stem}:{line_no}"
                if len(parts) != 5:
                    format_bad.append(f"{loc}(列数={len(parts)})")
                    continue
                try:
                    cls_id = int(parts[0])
                    cx, cy, w, h = (float(parts[1]), float(parts[2]),
                                    float(parts[3]), float(parts[4]))
                except ValueError:
                    format_bad.append(f"{loc}(数值无法解析)")
                    continue

                if num_classes and (cls_id < 0 or cls_id >= num_classes):
                    unknown_class.append(f"{loc}(id={cls_id})")
                else:
                    cname = report.names[cls_id] if cls_id < num_classes else str(cls_id)
                    class_instance[cname] += 1

                bad_geo = False
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    geometry_bad.append(f"{loc}(坐标越界)")
                    bad_geo = True
                elif w < DEGENERATE_MIN_SIZE or h < DEGENERATE_MIN_SIZE:
                    geometry_bad.append(f"{loc}(退化框)")
                    bad_geo = True
                else:
                    aspect = max(w, h) / min(w, h)
                    if aspect > MAX_ASPECT_RATIO:
                        geometry_bad.append(f"{loc}(极端宽高比 {aspect:.1f})")

                row_tuple = tuple(parts)
                if row_tuple in seen_rows:
                    duplicate.append(loc)
                seen_rows.add(row_tuple)

    # 汇总成 Issue
    def add(name: str, level: str, msg: str, samples: list[str]) -> None:
        if samples:
            report.issues.append(Issue(name, level, msg, count=len(samples),
                                       samples=samples[:MAX_DETAIL]))

    add("pair_existence", "WARN", "存在缺少标签的图像", missing_label)
    add("orphan_labels", "WARN", "存在无对应图像的孤儿标签", orphan_label)
    add("label_format", "ERROR", "标签格式不合法(列数/数值)", format_bad)
    add("box_geometry", "WARN", "框几何异常(越界/退化/极端)", geometry_bad)
    add("duplicate_annotations", "INFO", "存在重复标注框", duplicate)
    add("unknown_class", "ERROR", "出现未知类别 id", unknown_class)

    report.class_counts = dict(class_instance)

    # 类别覆盖与平衡
    present = set(class_instance)
    missing_classes = [n for n in report.names if n not in present]
    add("class_presence", "WARN", "类别在数据集中零样本",
        [f"{n}" for n in missing_classes])

    if class_instance:
        counts = [v for v in class_instance.values() if v > 0]
        if counts:
            lo, hi = min(counts), max(counts)
            ratio = hi / lo if lo > 0 else float("inf")
            if ratio >= 10.0:
                report.issues.append(Issue(
                    "class_balance", "WARN",
                    f"类别实例失衡比 {ratio:.1f}:1", count=len(class_instance),
                    samples=[f"{k}={v}" for k, v in
                             sorted(class_instance.items(), key=lambda kv: -kv[1])][:MAX_DETAIL]))

    return report
