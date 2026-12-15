# -*- coding: utf-8 -*-
"""数据集准备流水线: 标注转换 -> 样本扫描 -> 随机划分 -> 物化拷贝 -> 生成 data.yaml。

支持的输入标注格式:
  - ``pascal_voc``: 每张图一个 ``.xml``, 绝对坐标框;
  - ``coco``:       单份 ``.json``, ``images / annotations / categories`` 三表;
  - ``yolo``:       已是 YOLO 归一化 txt(需显式提供类别顺序)。

输出结构(落在工程 ``data/processed/<dataset>/``):
  images/{train,val,test}/  labels/{train,val,test}/  data.yaml
"""
from __future__ import annotations

import json
import random
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import yaml

from . import paths

LogFn = Callable[[str], None]

ANNOTATION_FORMATS = ("pascal_voc", "coco", "yolo")
SPLITS = ("train", "val", "test")


def _log(log: Optional[LogFn], msg: str) -> None:
    (log or (lambda _m: None))(msg)


def _image_index(images_dir: Path) -> dict[str, Path]:
    """按文件名 stem 建立图像索引; 同 stem 多扩展名时取第一个并告警。"""
    index: dict[str, Path] = {}
    for p in sorted(images_dir.rglob("*")):
        if p.suffix.lower() in paths.IMAGE_EXTENSIONS:
            index.setdefault(p.stem, p)
    return index


# --------------------------------------------------------------------------- #
# 标注转换
# --------------------------------------------------------------------------- #
def _normalize_box(x1: float, y1: float, x2: float, y2: float,
                   W: float, H: float) -> tuple[float, float, float, float]:
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return cx, cy, w, h


def convert_pascal_voc(ann_dir: Path, staging: Path,
                       classes: Optional[list[str]]) -> list[str]:
    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"在 {ann_dir} 下未找到 .xml 标注文件")

    if classes is None:
        names = sorted({
            obj.findtext("name", "").strip()
            for xf in xml_files
            for obj in ET.parse(xf).getroot().iter("object")
        })
        classes = [n for n in names if n]
    class_to_idx = {n: i for i, n in enumerate(classes)}

    for xf in xml_files:
        root = ET.parse(xf).getroot()
        size = root.find("size")
        W = float(size.findtext("width"))
        H = float(size.findtext("height"))
        lines: list[str] = []
        for obj in root.iter("object"):
            name = obj.findtext("name", "").strip()
            if name not in class_to_idx:
                continue
            bb = obj.find("bndbox")
            xmin = float(bb.findtext("xmin"))
            ymin = float(bb.findtext("ymin"))
            xmax = float(bb.findtext("xmax"))
            ymax = float(bb.findtext("ymax"))
            cx, cy, w, h = _normalize_box(xmin, ymin, xmax, ymax, W, H)
            lines.append(f"{class_to_idx[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (staging / f"{xf.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return list(classes)


def convert_coco(ann_dir: Path, staging: Path,
                 classes: Optional[list[str]]) -> list[str]:
    json_files = sorted(ann_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"在 {ann_dir} 下未找到 .json 标注文件")
    data = json.loads(json_files[0].read_text(encoding="utf-8"))

    cat = {c["id"]: c["name"] for c in data["categories"]}
    if classes is None:
        classes = [cat[cid] for cid in sorted(cat)]
    class_to_idx = {n: i for i, n in enumerate(classes)}

    img_info = {im["id"]: im for im in data["images"]}
    per_image: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        per_image[ann["image_id"]].append(ann)

    for img_id, im in img_info.items():
        W, H = float(im["width"]), float(im["height"])
        lines: list[str] = []
        for ann in per_image.get(img_id, []):
            name = cat[ann["category_id"]]
            if name not in class_to_idx:
                continue
            x, y, w, h = ann["bbox"]
            cx, cy, bw, bh = _normalize_box(x, y, x + w, y + h, W, H)
            lines.append(f"{class_to_idx[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        stem = Path(im["file_name"]).stem
        (staging / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return list(classes)


def convert_yolo(label_dir: Path, staging: Path,
                 classes: Optional[list[str]]) -> list[str]:
    if not classes:
        raise ValueError("yolo 格式不含类名, 必须显式提供类别顺序。")
    txt_files = sorted(label_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"在 {label_dir} 下未找到 .txt 标签文件")
    for tf in txt_files:
        out_lines: list[str] = []
        for ln, raw in enumerate(tf.read_text(encoding="utf-8").splitlines(), 1):
            raw = raw.strip()
            if not raw:
                continue
            parts = raw.split()
            if len(parts) != 5:
                raise ValueError(f"{tf.name}:{ln} 检测标签应为 5 列, 实际 {len(parts)} 列")
            out_lines.append(raw)
        (staging / tf.name).write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return list(classes)


_CONVERTERS = {
    "pascal_voc": convert_pascal_voc,
    "coco": convert_coco,
    "yolo": convert_yolo,
}


# --------------------------------------------------------------------------- #
# 划分 + 物化
# --------------------------------------------------------------------------- #
@dataclass
class PipelineResult:
    dataset: str
    classes: list[str]
    counts: dict[str, int]
    yaml_path: Path
    total: int

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "classes": self.classes,
            "counts": self.counts,
            "yaml_path": str(self.yaml_path),
            "total": self.total,
        }


def _random_split(stems: list[str], train_rate: float, val_rate: float,
                  seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    shuffled = list(stems)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_rate))
    n_val = int(round(n * val_rate))
    n_train = max(0, min(n_train, n))
    n_val = max(0, min(n_val, n - n_train))
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def _clear_leaf(leaf: Path) -> None:
    if leaf.is_symlink():
        raise ValueError(f"拒绝清空符号链接: {leaf}")
    if leaf.exists():
        shutil.rmtree(leaf)
    leaf.mkdir(parents=True, exist_ok=True)


def prepare_dataset(
    raw_dir: str | Path,
    dataset_name: str,
    annotation_format: str = "pascal_voc",
    *,
    train_rate: float = 0.8,
    val_rate: float = 0.1,
    seed: int = 42,
    classes: Optional[list[str]] = None,
    output_root: Optional[Path] = None,
    log: Optional[LogFn] = None,
) -> PipelineResult:
    """执行完整数据准备流程。

    Args:
        raw_dir: 原始数据集目录, 下含 ``images/``; VOC/COCO 标注在 ``annotations/``,
            YOLO 标签在 ``labels/``。
        dataset_name: 数据集名(用于输出子目录命名)。
        annotation_format: ``pascal_voc / coco / yolo``。
        train_rate / val_rate: 训练、验证比例, 其余进入测试集。
        seed: 随机划分种子。
        classes: 类别白名单; None 时由标注自动提取(yolo 格式必须显式提供)。
        output_root: 处理后数据根目录, 默认工程 ``data/processed``。
    """
    if annotation_format not in _CONVERTERS:
        raise ValueError(f"不支持的标注格式: {annotation_format}")
    if not (0 < train_rate < 1 and 0 <= val_rate < 1 and train_rate + val_rate < 1):
        raise ValueError("划分比例非法: 需满足 0<train<1, 0<=val<1, 且 train+val<1")

    raw = Path(raw_dir)
    images_dir = raw / "images"
    if not raw.exists():
        raise FileNotFoundError(f"数据集目录不存在: {raw}")
    if not images_dir.exists():
        raise FileNotFoundError(f"缺少图像目录: {images_dir}")

    ann_dir = raw / ("labels" if annotation_format == "yolo" else "annotations")
    if not ann_dir.exists():
        raise FileNotFoundError(f"缺少标注目录: {ann_dir}")

    output_root = Path(output_root) if output_root else paths.PROCESSED_DATA_DIR
    out_root = output_root / dataset_name

    _log(log, f"开始准备数据集: {dataset_name} | 格式={annotation_format}")
    _log(log, f"原始图像目录: {images_dir}")
    _log(log, f"原始标注目录: {ann_dir}")

    image_index = _image_index(images_dir)
    _log(log, f"扫描到图像 {len(image_index)} 张")
    if not image_index:
        raise FileNotFoundError(f"图像目录为空: {images_dir}")

    with tempfile.TemporaryDirectory(prefix="yolo_pipe_") as staging_raw:
        staging = Path(staging_raw)
        converter = _CONVERTERS[annotation_format]
        class_list = converter(ann_dir, staging, classes)

        label_bytes: dict[str, bytes] = {}
        for txt in sorted(staging.glob("*.txt")):
            label_bytes[txt.stem] = txt.read_bytes()

        stems = sorted(set(image_index) & set(label_bytes))
        missing = sorted(set(image_index) - set(label_bytes))
        if missing:
            _log(log, f"警告: {len(missing)} 张图像缺少标注, 已排除(前 10: {missing[:10]})")
        if not stems:
            raise ValueError("没有任何图像同时具备图像与标注, 无法划分。")

        splits = _random_split(stems, train_rate, val_rate, seed)
        counts = {s: len(splits[s]) for s in SPLITS}
        _log(log, f"随机划分(seed={seed}): {counts}")

        # 物化拷贝
        for split in SPLITS:
            _clear_leaf(out_root / "images" / split)
            _clear_leaf(out_root / "labels" / split)

        for split in SPLITS:
            for stem in splits[split]:
                img = image_index[stem]
                lbl = label_bytes[stem]
                (out_root / "images" / split / img.name).write_bytes(
                    img.read_bytes())
                (out_root / "labels" / split / f"{stem}.txt").write_bytes(lbl)

    # 省略 path 时，Ultralytics 和本项目的质检器都从 YAML 所在目录查找划分。
    # 写入本机绝对路径会导致复制或重新解压后的数据集失效。
    yaml_path = out_root / "data.yaml"
    doc = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(class_list)},
        "nc": len(class_list),
        "meta": {
            "dataset_name": dataset_name,
            "source_format": annotation_format,
            "seed": seed,
            "rates": {"train": train_rate, "val": val_rate,
                      "test": round(1 - train_rate - val_rate, 6)},
            "counts": counts,
        },
    }
    yaml_path.write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")

    _log(log, f"数据集处理完成: {counts}")
    _log(log, f"配置文件: {yaml_path}")

    return PipelineResult(
        dataset=dataset_name, classes=class_list, counts=counts,
        yaml_path=yaml_path, total=len(stems),
    )
