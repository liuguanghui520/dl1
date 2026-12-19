"""P02 只读输入核验。只检查数据文件和权重是否就位，不加载模型。"""

import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

_MNIST = {"train": 60_000, "t10k": 10_000}
# torchvision.datasets.CIFAR10 的 train_list、test_list 和 meta 校验值。
_CIFAR_MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
    "batches.meta": "5ff9c542aee3614f3951f8cda6e48888",
}
_YOLO = Path("YOLO训练平台/YOLO训练平台")
_IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def check_mnist(root: Path) -> dict:
    raw = root / "assignments/HW01/data/MNIST/raw"
    for split, count in _MNIST.items():
        for suffix, header, size in (
            ("images-idx3-ubyte", struct.pack(">4I", 2051, count, 28, 28), 784),
            ("labels-idx1-ubyte", struct.pack(">2I", 2049, count), 1),
        ):
            path = raw / f"{split}-{suffix}"
            if not path.is_file():
                raise ValueError(f"MNIST 缺少 {path.name}")
            expected_size = len(header) + count * size
            with path.open("rb") as f:
                if f.read(len(header)) != header or path.stat().st_size != expected_size:
                    raise ValueError(f"MNIST 文件头或长度异常 {path.name}")
    return {"train": _MNIST["train"], "test": _MNIST["t10k"], "files": 4}


def check_cifar(root: Path) -> dict:
    folder = root / "图像分类/图像分类/data/cifar-10-batches-py"
    for name, expected in _CIFAR_MD5.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"CIFAR-10 缺少 {name}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != expected:
                raise ValueError(f"CIFAR-10 校验失败 {name}")
    # 由匹配的标准批次确定规模，无需反序列化 pickle。
    return {"train": 50_000, "test": 10_000, "files": len(_CIFAR_MD5),
            "md5_files": len(_CIFAR_MD5)}


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def check_rsod(root: Path) -> dict:
    raw = root / _YOLO / "data/raw/rsod"
    if not raw.is_dir():
        raise ValueError("缺少 RSOD 原始目录 data/raw/rsod")
    # 与教学转换器一致，图像可分层存放，标注须在 annotations 直属目录。
    images = [p for p in (raw / "images").rglob("*") if p.suffix.lower() in _IMAGES]
    xml = list((raw / "annotations").glob("*.xml"))
    if not images or not xml:
        raise ValueError(f"RSOD 缺少原始图像或 VOC 标注（images {len(images)}，XML {len(xml)}）")
    stems = {p.stem for p in images}
    if len(stems) != len(images):
        raise ValueError("RSOD 存在同名图像")
    # 只检查常用图像格式的文件头，不解码图像。
    signatures = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"BM", b"II*\0", b"MM\0*")
    for path in sorted(images):
        try:
            with path.open("rb") as f:
                header = f.read(12)
        except OSError:
            raise ValueError(f"RSOD 图像不可读 {path.name}") from None
        if not header.startswith(signatures) and header[8:] != b"WEBP":
            raise ValueError(f"RSOD 图像文件头异常 {path.name}")
    has_object = False
    for path in sorted(xml):
        if path.stem not in stems:
            raise ValueError(f"RSOD 标注找不到同名图像 {path.name}")
        try:
            ann = ET.parse(path).getroot()
            dims = (float(ann.findtext(f"size/{k}", "")) for k in ("width", "height"))
            if ann.tag != "annotation" or not all(0 < d < math.inf for d in dims):
                raise ValueError
            for obj in ann.iter("object"):
                if not obj.findtext("name", "").strip():
                    raise ValueError
                for k in ("xmin", "ymin", "xmax", "ymax"):
                    if not math.isfinite(float(obj.findtext(f"bndbox/{k}", ""))):
                        raise ValueError
                has_object = True
        except (ET.ParseError, ValueError, LookupError, OSError):
            raise ValueError(f"RSOD 的 VOC 标注无效 {path.name}") from None
    if not has_object:
        raise ValueError("RSOD 标注中没有目标")
    return {"images": len(images), "xml": len(xml), "matched": len(xml),
            "unlabeled": len(images) - len(xml)}


def check_yolo_assets(root: Path) -> dict:
    """单列可选的现有划分和权重，不能替代 RSOD 原始输入。"""
    base = root / _YOLO
    data = base / "data/processed/rsod"
    result = {
        "data_yaml": _nonempty(data / "data.yaml"),
        "yolo11n": _nonempty(base / "weights/yolo11n.pt"),
        "rsod_best": _nonempty(base / "weights/rsod_best.pt"),
    }
    for split in ("train", "val", "test"):
        images = [p.stem for p in (data / "images" / split).glob("*")
                  if p.suffix.lower() in _IMAGES and _nonempty(p)]
        labels = {p.stem for p in (data / "labels" / split).glob("*.txt") if p.is_file()}
        result[split] = {"images": len(images), "labels": len(labels),
                         "matched": len(set(images) & labels)}
    return result


def _rows(path: Path, *fields: str) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        raise ValueError(f"缺少或无法读取 {path.name}") from None
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"{path.name} 第 {number} 行 JSON 格式错误") from None
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in fields
        ):
            raise ValueError(f"{path.name} 第 {number} 行字段缺失或无效")
        rows.append(row)
    return rows


def check_news(root: Path) -> dict:
    rows = _rows(root / "中文文本分析/中文文本分析/data/processed/news.jsonl", "text", "label")
    labels = {row["label"] for row in rows}
    if len(rows) != 600 or labels != {"科技", "财经", "体育", "娱乐", "社会"}:
        raise ValueError(f"新闻语料应为 600 条、指定五类，实际 {len(rows)} 条、{len(labels)} 类")
    return {"records": len(rows), "classes": len(labels),
            "unique_texts": len({row["text"] for row in rows}),
            "counts": dict(Counter(row["label"] for row in rows))}


def check_rag_samples(root: Path) -> dict:
    samples = root / "RAG/RAG/samples"
    docs = {p.name for p in (samples / "docs").glob("*") if _nonempty(p)
            and p.suffix.lower() in {".md", ".txt", ".csv", ".docx", ".pdf", ".pptx"}}
    qa = _rows(samples / "qa.jsonl", "id", "question", "source")
    outside = _rows(samples / "qa_out_of_scope.jsonl", "id", "question", "expect")
    if len(docs) != 10 or any(row["source"] not in docs for row in qa):
        raise ValueError(f"RAG 语料应为 10 份且覆盖所有题目来源，实际 {len(docs)} 份")
    if any(len({r["id"] for r in rows}) != len(rows) for rows in (qa, outside)):
        raise ValueError("RAG 评测题号重复")
    expected = Counter(row["expect"] for row in outside)
    if len(qa) != 17 or expected != {"refuse": 5, "tolerate": 1}:
        raise ValueError(f"RAG 评测集不符，库内 {len(qa)} 题，库外 {len(outside)} 题")
    return {"documents": len(docs), "questions": len(qa), "out_of_scope": len(outside),
            "refuse": expected["refuse"], "tolerate": expected["tolerate"]}
