"""用固定版本补齐 P02 的本地输入。仅显式选中的资源会被处理。"""

import argparse
import gzip
import hashlib
import os
import re
import stat
import tempfile
import urllib.request
import uuid
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MNIST_DIR = Path("assignments/HW01/data/MNIST/raw")
BGE_DIR = Path("RAG/RAG/models/bge-small-zh-v1.5")
RSOD_DIR = Path("YOLO训练平台/YOLO训练平台/data/raw/rsod")

# torchvision MNIST 的 OSSCI 镜像。每项为字节数和 SHA-256，包含解压后的 IDX。
MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST = {
    "train-images-idx3-ubyte.gz": (9912422, "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"),
    "train-images-idx3-ubyte": (47040016, "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db"),
    "train-labels-idx1-ubyte.gz": (28881, "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    "train-labels-idx1-ubyte": (60008, "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5"),
    "t10k-images-idx3-ubyte.gz": (1648877, "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "t10k-images-idx3-ubyte": (7840016, "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7"),
    "t10k-labels-idx1-ubyte.gz": (4542, "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
    "t10k-labels-idx1-ubyte": (10008, "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2"),
}

# 仅使用 BAAI 固定修订的配置、词表和 safetensors，不加载远程代码。
BGE_URL = "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620/"
BGE = {
    "1_Pooling/config.json": (190, "aaa8861589f80c961a03cc86c7eeaef7605c1676b9ab55329d33a304738769c6"),
    "config.json": (776, "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a"),
    "config_sentence_transformers.json": (124, "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56"),
    "model.safetensors": (95827648, "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"),
    "modules.json": (349, "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf"),
    "sentence_bert_config.json": (52, "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf"),
    "special_tokens_map.json": (125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
    "tokenizer.json": (439125, "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
    "tokenizer_config.json": (367, "e6f3b96db926a37d4039995fbf5ad17de158dfb8f6343d607e4dbaad18d75f5a"),
    "vocab.txt": (109540, "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"),
}
RSOD_SHA256 = "0ebe935826d77cba153e14c8bd975972417ed8a6e2ce2e64ba65e88a451abce3"
RSOD_COUNTS = {"aircraft": 446, "oiltank": 165, "overpass": 176, "playground": 149}


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("拒绝非 HTTPS 重定向")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def checked_path(folder: Path, name: str) -> Path:
    path = folder / name
    if path.resolve() != path.absolute() or not path.is_relative_to(folder):
        raise ValueError(f"拒绝路径跳转 {name}")
    return path


def verify(path: Path, expected: tuple[int, str]) -> None:
    size, digest = expected
    with path.open("rb") as src:
        if path.stat().st_size != size or hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError(f"{path.name} 长度或 SHA-256 不符，未覆盖已有文件")


def _install_new(staged: Path, target: Path) -> None:
    # Windows 的 rename 拒绝覆盖现有文件，POSIX 上用链接保证同样的行为。
    if os.name == "nt":
        staged.rename(target)
    else:
        target.hardlink_to(staged)


def prepare_files(folder: Path, base_url: str, files: dict) -> None:
    # 先检查所有已有文件。有冲突时不下载，也不覆盖。
    missing = []
    for name, expected in files.items():
        path = checked_path(folder, name)
        if path.exists():
            verify(path, expected)
        else:
            missing.append(name)

    # 压缩包先于对应的 IDX 就绪。下载失败时只清理临时文件。
    for name in sorted(missing, key=lambda n: n + ".gz" in files):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            if name + ".gz" in files:
                stream = gzip.open(folder / (name + ".gz"), "rb")
            else:
                stream = urllib.request.build_opener(HTTPSRedirect).open(base_url + name, timeout=120)
            with stream, staged.open("xb") as out:
                remaining = files[name][0] + 1
                while remaining and (block := stream.read(min(remaining, 1024 * 1024))):
                    out.write(block)
                    remaining -= len(block)
            verify(staged, files[name])
            _install_new(staged, path)
    label = folder.parent.name if folder.name == "raw" else folder.name
    print(f"{label} 校验通过，共 {len(files)} 个文件，新增 {len(missing)} 个")


def rsod_members(archive: zipfile.ZipFile) -> dict:
    """只接受原档的路径格式，按类别和编号配对，拒绝重名或链接。"""
    layout = {"jpg": "JPEGImages", "xml": "Annotation/xml", "txt": "Annotation/labels"}
    members = {ext: {} for ext in layout}
    counts = Counter()
    for item in archive.infolist():
        match = re.fullmatch(r"([a-z]+)/([A-Za-z/]+)/(\1_[0-9]+)\.(jpg|xml|txt)", item.orig_filename)
        if not match or stat.S_ISLNK(item.external_attr >> 16):
            raise ValueError(f"RSOD 归档条目异常 {item.filename}")
        label, subdir, stem, ext = match.groups()
        if label not in RSOD_COUNTS or subdir != layout[ext] or stem in members[ext]:
            raise ValueError(f"RSOD 路径或名称冲突 {item.filename}")
        members[ext][stem] = item
        if ext == "jpg":
            counts[label] += 1

    if counts != RSOD_COUNTS or members["jpg"].keys() != members["xml"].keys():
        raise ValueError("RSOD 图像数量或 XML 配对不符")
    return {
        f"{folder}/{stem}.{ext}": item
        for ext, folder in (("jpg", "images"), ("xml", "annotations"))
        for stem, item in members[ext].items()
    }


def prepare_rsod(folder: Path, source: Path) -> None:
    with source.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != RSOD_SHA256:
            raise ValueError("RSOD 归档 SHA-256 不符，请使用原始 rsod-original.zip")
        src.seek(0)
        with zipfile.ZipFile(src) as archive:
            members = rsod_members(archive)
            missing = {}
            for name, item in members.items():
                target = checked_path(folder, name)
                if not target.exists():
                    missing[target] = item
                elif target.read_bytes() != archive.read(item):
                    raise ValueError(f"RSOD 已有文件与原档不同，未覆盖 {name}")
            for target, item in missing.items():
                data = archive.read(item)
                target.parent.mkdir(parents=True, exist_ok=True)
                staged = target.with_name(f".{uuid.uuid4().hex}.part")
                out = staged.open("xb")
                try:
                    with out:
                        out.write(data)
                    _install_new(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
    print(f"RSOD 校验通过，共 {len(members) // 2} 对图像与标注，新增 {len(missing)} 个文件")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="按需补齐 P02 资源，可组合选择。已有文件仅做校验，不覆盖。"
    )
    parser.add_argument("--mnist", action="store_true", help="下载缺失的 MNIST 压缩包并解压 IDX")
    parser.add_argument("--bge", action="store_true", help="从 Hugging Face 补齐固定版本 BGE 中文模型")
    parser.add_argument("--rsod-zip", type=Path, metavar="PATH",
                        help="从本地 rsod-original.zip 复制 936 对 JPG 和 XML")
    args = parser.parse_args(argv)
    if not any(vars(args).values()):
        parser.print_help()
        return
    try:
        if args.mnist:
            prepare_files(ROOT / MNIST_DIR, MNIST_URL, MNIST)
        if args.bge:
            prepare_files(ROOT / BGE_DIR, BGE_URL, BGE)
        if args.rsod_zip:
            prepare_rsod(ROOT / RSOD_DIR, args.rsod_zip)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
