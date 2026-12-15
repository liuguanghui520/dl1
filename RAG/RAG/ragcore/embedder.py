# -*- coding: utf-8 -*-
"""文本向量化（embedding）。

RAG 的“语义”全靠这一层：把文本映射成定长向量，语义相近的句子在向量空间里距离也近。

本工程提供两个后端：
  * ``bge``  —— 首选。本地 BAAI/bge-small-zh-v1.5（512 维，约 92 MB，CPU 可跑）。
                加载前强制 HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1，避免联网检查。
  * ``hash`` —— 兜底。字符 2-3 gram 哈希到 512 维（类似 TF-IDF 的轻量替代），
                不需要模型文件、不联网，用来在“模型没下载好”时仍能跑通全流程。
                它只有字面相似度，没有语义泛化能力，实验报告中必须如实标注。
"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Callable, List, Optional, Sequence

import numpy as np

from . import config

# 关掉联网检查：必须在 import huggingface_hub / transformers 之前设置
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ProgressCb = Optional[Callable[[int, int, str], None]]

_INSTANCES: dict = {}


class EmbedderBase:
    """向量化后端统一接口。"""

    backend = "base"
    dim = config.EMBED_DIM

    def encode(self, texts: Sequence[str], batch_size: int = 32,
               progress: ProgressCb = None) -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    # --------------------------------------------------------- 便利方法
    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度（向量已归一化时等价于点积）。"""
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def similarity_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """给一组句子算两两相似度矩阵（Step 3 用来观察语义分布）。"""
        vecs = self.encode(texts)
        vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8, None)
        return vecs @ vecs.T


class BgeEmbedder(EmbedderBase):
    """本地 sentence-transformers 模型（BAAI/bge-small-zh-v1.5）。"""

    backend = "bge"

    def __init__(self, model_dir=None, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer  # 延迟导入，加快无关脚本启动

        self.model_dir = str(model_dir or config.EMBED_MODEL_DIR)
        t0 = time.time()
        self.model = SentenceTransformer(self.model_dir, device=device)
        self.load_seconds = round(time.time() - t0, 2)
        # sentence-transformers 3.x 叫 get_sentence_embedding_dimension，
        # 5.x 起改名为 get_embedding_dimension，这里两个都兼容。
        get_dim = getattr(self.model, "get_embedding_dimension", None) \
            or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.name = config.EMBED_MODEL_NAME

    def encode(self, texts: Sequence[str], batch_size: int = 32,
               progress: ProgressCb = None) -> np.ndarray:
        texts = [t if isinstance(t, str) else str(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")

        # 分批编码，便于界面显示进度、也避免一次性占用过多内存
        chunks: List[np.ndarray] = []
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = texts[start:start + batch_size]
            vecs = self.model.encode(
                batch, batch_size=batch_size, convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )
            chunks.append(np.asarray(vecs, dtype="float32"))
            if progress:
                progress(min(start + batch_size, total), total, "向量化")
        return np.vstack(chunks).astype("float32")


class HashEmbedder(EmbedderBase):
    """字符 n-gram 哈希向量（无模型兜底，只有字面相似度）。"""

    backend = "hash"
    name = "hash-ngram-512"

    def __init__(self, dim: int = config.EMBED_DIM, ngrams=(2, 3)) -> None:
        self.dim = dim
        self.ngrams = ngrams

    def _features(self, text: str) -> dict:
        text = "".join(text.split())
        feats: dict = {}
        for n in self.ngrams:
            for i in range(max(len(text) - n + 1, 1)):
                gram = text[i:i + n]
                feats[gram] = feats.get(gram, 0) + 1
        return feats

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype="float32")
        for gram, count in self._features(text).items():
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 + np.log(count))   # sublinear tf
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def encode(self, texts: Sequence[str], batch_size: int = 32,
               progress: ProgressCb = None) -> np.ndarray:
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            out[i] = self._one(text if isinstance(text, str) else str(text))
            if progress and (i + 1) % 32 == 0:
                progress(i + 1, len(texts), "哈希向量化")
        return out


def get_embedder(backend: str = "auto", progress: ProgressCb = None) -> EmbedderBase:
    """获取（缓存的）向量化后端。

    Args:
        backend: "auto" 优先 bge、模型缺失时回退 hash；也可强制 "bge" / "hash"
    """
    key = backend
    if key in _INSTANCES:
        return _INSTANCES[key]

    if backend == "hash":
        inst: EmbedderBase = HashEmbedder()
    elif backend == "bge":
        if not config.model_ready():
            raise RuntimeError(
                f"本地嵌入模型不完整：{config.EMBED_MODEL_DIR}\n"
                "请先运行： python tools/download_model.py")
        inst = BgeEmbedder()
    else:  # auto
        if config.model_ready():
            inst = BgeEmbedder()
        else:
            print(f"[提示] 未找到本地模型 {config.EMBED_MODEL_DIR}，回退到 hash 后端"
                  "（只有字面相似度，无法体现语义检索能力）")
            inst = HashEmbedder()

    _INSTANCES[key] = inst
    return inst


def embedder_info(backend: str = "auto") -> dict:
    """不加载模型，只报告配置状态（Step 0 自检用）。"""
    ready = config.model_ready()
    return {
        "configured": config.EMBED_MODEL_NAME,
        "local_dir": str(config.EMBED_MODEL_DIR),
        "ready": ready,
        "backend": "bge" if (backend != "hash" and ready) else "hash",
        "dim": config.EMBED_DIM,
    }
