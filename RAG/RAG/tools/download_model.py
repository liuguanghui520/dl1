# -*- coding: utf-8 -*-
"""下载本地嵌入模型 BAAI/bge-small-zh-v1.5（约 92 MB，一次性）。

为什么单独准备模型而不是运行时自动下载：
  RAG 的每一步都要用同一个嵌入模型，如果模型版本或镜像中途变化，
  索引与查询的向量空间就不一致，检索会悄悄变差。工程上应当把模型
  当作“固定资产”固化在项目里，并记录版本。

运行：
    .\\.venv\\Scripts\\python.exe tools\\download_model.py
    .\\.venv\\Scripts\\python.exe tools\\download_model.py --endpoint https://hf-mirror.com

若机器完全离线：把其它机器上已下载好的 models/bge-small-zh-v1.5 目录整个复制过来即可。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragcore import config  # noqa: E402

REQUIRED = ("config.json", "tokenizer_config.json", "model.safetensors")


def ready() -> bool:
    return all((config.EMBED_MODEL_DIR / n).exists() for n in REQUIRED)


def main() -> int:
    parser = argparse.ArgumentParser(description="下载本地嵌入模型")
    parser.add_argument("--endpoint", default="https://hf-mirror.com",
                        help="HuggingFace 镜像地址（国内默认 hf-mirror.com）")
    args = parser.parse_args()

    target = config.EMBED_MODEL_DIR
    target.mkdir(parents=True, exist_ok=True)
    print(f"目标目录：{target}")
    if ready():
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1024 / 1024
        print(f"模型已就绪（{size:.1f} MB），无需下载。")
        return 0

    # 下载阶段必须允许联网（ragcore.embedder 里默认是离线模式）
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少 huggingface_hub，请先安装 sentence-transformers。")
        return 1

    print(f"开始下载 {config.EMBED_MODEL_NAME}（来源 {args.endpoint}）……")
    try:
        snapshot_download(
            repo_id=config.EMBED_MODEL_NAME,
            local_dir=str(target),
            max_workers=2,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "1_Pooling/*"],
        )
    except Exception as exc:  # noqa: BLE001
        print(f"下载失败：{exc}")
        print("可改用离线方式：把其它机器上的 models/bge-small-zh-v1.5 整个目录复制过来。")
        return 1

    if ready():
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) / 1024 / 1024
        print(f"完成，模型 {size:.1f} MB，可以开始实验了。")
        return 0
    print("下载结束但关键文件缺失，请检查网络或改用离线复制。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
