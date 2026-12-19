"""复核六次作业的非 Qt 环境和输入。默认离线，不训练，不调用大模型。"""

from __future__ import annotations

import argparse
import hashlib
import io
import importlib
import importlib.metadata as metadata
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import p02_inputs as inputs

ROOT = Path(__file__).resolve().parents[1]
BGE_SHA256 = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
PACKAGES = {
    "HW01": "numpy torch torchvision matplotlib",
    "HW02": "numpy threadpoolctl",
    "HW03": "torch torchvision numpy matplotlib scikit-learn Pillow PyYAML",
    "HW04": "torch ultralytics opencv-python numpy PyYAML",
    "HW05": "torch jieba numpy scikit-learn matplotlib gensim",
    "HW06": ("torch numpy requests python-dotenv tqdm chromadb sentence-transformers "
             "pypdf python-docx openpyxl python-pptx beautifulsoup4 lxml chardet "
             "matplotlib reportlab rank-bm25"),
}
MODULES = {
    "scikit-learn": "sklearn", "Pillow": "PIL", "PyYAML": "yaml",
    "opencv-python": "cv2", "python-dotenv": "dotenv", "python-docx": "docx",
    "python-pptx": "pptx", "beautifulsoup4": "bs4",
}


def configure():
    cache = ROOT / ".coordination-local/P02"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        MPLBACKEND="Agg", MPLCONFIGDIR=str(cache / "mpl"),
        YOLO_CONFIG_DIR=str(cache / "yolo"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
        HF_HOME=str(cache / "hf"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", ANONYMIZED_TELEMETRY="False",
        TOKENIZERS_PARALLELISM="false", PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    for name in ("图像分类", "YOLO训练平台", "中文文本分析", "RAG"):
        sys.path.insert(0, str(ROOT / name / name))


def show(label, value):
    print(f"  {label}: {json.dumps(value, ensure_ascii=False)}", flush=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dependencies(hw):
    versions = {}
    for package in PACKAGES[hw].split():
        importlib.import_module(MODULES.get(package, package.replace("-", "_")))
        versions[package] = metadata.version(package)
    show("依赖", versions)


def device_check(require_cuda):
    import torch
    from torchvision.ops import nms

    cuda = torch.cuda.is_available()
    require(cuda or not require_cuda, "本次要求实际 CUDA 运算，GPU 不可用")
    device = "cuda" if cuda else "cpu"
    x = torch.tensor([[1.0, 2.0]], device=device)
    require((x @ x.T).item() == 5.0, "矩阵乘法失败")
    boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device=device)
    keep = nms(boxes, torch.tensor([0.9, 0.8], device=device), 0.5)
    require(keep.tolist() == [0], "torchvision NMS 自检失败")
    show("设备", dict(device=device, name=torch.cuda.get_device_name(0) if cuda else "CPU",
                    cuda=torch.version.cuda, matmul=True, nms=True))


def hw01():
    from torchvision.datasets import MNIST

    info = inputs.check_mnist(ROOT)
    for split in ("train", "test"):
        data = MNIST(str(ROOT / "assignments/HW01/data"), train=split == "train",
                     download=False)
        require(len(data) == info[split] and data[0][0].size == (28, 28),
                "MNIST 加载尺寸或样本数不匹配")
        require(set(data.targets.tolist()) == set(range(10)), "MNIST 标签异常")
    show("MNIST", info)


def hw02():
    import numpy as np
    import time

    x = np.eye(3, dtype=np.float64)
    require(np.array_equal(x @ x, x) and callable(time.time), "NumPy 或计时接口异常")
    show("基础计算", "float64 矩阵运算和 time.time 可用；本项不运行作业计时")


def hw03():
    import torch
    from cls_platform.core import dataset, models

    info = inputs.check_cifar(ROOT)
    show("CIFAR-10", info)
    for split in ("train", "test"):
        data = dataset.load_cifar10(train=split == "train", transform=dataset.build_transform())
        require(len(data) == info[split], "CIFAR 样本数异常")
        require(tuple(data[0][0].shape) == (3, 32, 32), "CIFAR 图像形状异常")
    with torch.inference_mode():
        x = torch.stack([data[i][0] for i in range(2)])
        for name in ("smallcnn", "resnet18"):
            net = models.build_model(name).eval()
            y = net(x)
            require(tuple(y.shape) == (2, 10) and torch.isfinite(y).all(),
                    f"{name} 前向异常")
            show(name, dict(parameters=models.count_parameters(net), output=list(y.shape)))


def hw04():
    from yolo_platform.core import paths

    assets = inputs.check_yolo_assets(ROOT)
    show("已有划分及权重", assets)
    require(assets["yolo11n"] and assets["rsod_best"], "缺少预期权重文件")
    raw = inputs.check_rsod(ROOT)
    show("RSOD 原档", raw)
    require(raw["matched"] == 936 and not raw["unlabeled"], "课程原档应完整匹配 936 对图像和 XML")
    paths.ensure_dirs()
    directories = {p.name: p.is_dir() for p in (paths.RAW_DATA_DIR, paths.PROCESSED_DATA_DIR,
                                               paths.RUNS_DIR, paths.WEIGHTS_DIR)}
    require(all(directories.values()), "YOLO 工程目录不完整")
    show("工程目录", directories)


def hw05():
    import torch
    from gensim.models import Word2Vec
    from textlab.core.trainer import _make_textcnn

    info = inputs.check_news(ROOT)
    show("新闻语料", info)
    with torch.inference_mode():
        net = _make_textcnn(vocab_size=8, num_classes=info["classes"]).eval()
        y = net(torch.ones((2, 8), dtype=torch.long))
        require(tuple(y.shape) == (2, 5) and torch.isfinite(y).all(), "TextCNN 前向异常")
        show("TextCNN", list(y.shape))
    show("词向量接口", Word2Vec.__name__)


def check_embedding(value):
    import numpy as np

    require(value.shape == (1, 512) and np.isfinite(value).all(), "BGE 形状或数值异常")
    require(np.isclose(np.linalg.norm(value), 1.0, atol=1e-4), "BGE 输出未归一化")


def hw06():
    import chromadb
    from chromadb.config import Settings
    from ragcore import config, embedder, generator

    show("评测资源", inputs.check_rag_samples(ROOT))
    show("生成配置", dict(any_key=any(config.llm_keys_status().values()),
                         mode=generator.generator_description("auto")["mode"], requests=0))
    require(config.model_ready(), "BGE 文件不完整，禁止用 hash 替代")
    weights = config.EMBED_MODEL_DIR / "model.safetensors"
    with weights.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == BGE_SHA256,
                "BGE 权重与固定版本不匹配")
    backend = embedder.get_embedder("bge")
    require(backend.backend == "bge" and backend.dim == 512, "BGE 后端或维度异常")
    value = backend.encode(["离线环境检查"])
    check_embedding(value)
    show("真实编码", dict(backend=backend.backend, shape=list(value.shape), normalized=True))

    # 在隔离副本检验缺配置时的降级，不改原模型，也不连接已有知识库。
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "model"
        shutil.copytree(config.EMBED_MODEL_DIR, copy, ignore=shutil.ignore_patterns(".cache"))
        with patch.object(config, "EMBED_MODEL_DIR", copy):
            cfg = copy / "config.json"
            backup = cfg.rename(copy / "config.json.disabled")
            # 每次自动选择使用新的缓存。原工程的降级提示含临时绝对路径。
            with patch.object(embedder, "_INSTANCES", {}), redirect_stdout(io.StringIO()):
                fallback = embedder.get_embedder("auto")
            require(fallback.backend == "hash", "缺失配置时未降级")
            check_embedding(fallback.encode(["离线环境检查"]))
            backup.rename(cfg)
            with patch.object(embedder, "_INSTANCES", {}):
                restored = embedder.get_embedder("auto")
            require(restored.backend == "bge", "还原配置后未选回 BGE")
            check_embedding(restored.encode(["离线环境检查"]))
            show("隔离副本", dict(missing_config=fallback.backend,
                                restored=restored.backend, both_encoded=True))

    config.CHROMA_DIR.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=config.CHROMA_DIR) as probe:
        probe.write(b"p02")
        probe.flush()
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = client.create_collection("p02-check", embedding_function=None)
    try:
        collection.add(ids=["test"], embeddings=value.tolist())
        found = collection.query(query_embeddings=value.tolist(), n_results=1)
        require(found["ids"] == [["test"]], "Chroma 向量回读失败")
    finally:
        client.delete_collection(collection.name)
    show("Chroma", "目录可写，隔离内存库单向量读写通过")


CHECKS = {"HW01": hw01, "HW02": hw02, "HW03": hw03, "HW04": hw04, "HW05": hw05, "HW06": hw06}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw", choices=CHECKS, help="只检查一份作业")
    parser.add_argument("--require-cuda", action="store_true", help="必须通过 GPU 实算")
    args = parser.parse_args()
    configure()
    print(f"P02 · 非 Qt 环境检查 · Python {sys.version.split()[0]}", flush=True)
    if sys.version_info[:2] != (3, 11):
        print("需要项目的 Python 3.11 解释器")
        return 2
    jobs = {"device": lambda: device_check(args.require_cuda)}
    for key in ([args.hw] if args.hw else CHECKS):
        jobs[key] = lambda hw=key: (dependencies(hw), CHECKS[hw]())
    failed = []
    for name, action in jobs.items():
        print(f"[{name}]", flush=True)
        try:
            action()
        except Exception as exc:
            failed.append(name)
            print(f"FAIL {name} | {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
    if any(name.startswith(("PyQt", "PySide")) for name in sys.modules):
        failed.append("Qt")
        print("FAIL Qt | 意外加载 Qt 绑定")
    print("P02_FAIL " + ", ".join(failed) if failed else "P02_PASS (non-Qt)")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
