# -*- coding: utf-8 -*-
"""本地向量库（Chroma PersistentClient）封装。

设计要点：
  * 一个「知识库」= Chroma 的一个 collection。集合内部名必须是 ASCII
    （``kb_`` + 12 位十六进制），中文名放在 metadata 的 ``display_name`` 里，
    这样既满足 Chroma 的命名约束，界面上又能显示中文；
  * 向量由上层 ``embedder`` 算好后显式传入（``embeddings=``），
    不在 Chroma 内部再挂 embedding function——索引与查询用的是同一套向量，
    避免“入库用 A 模型、查询用 B 模型”这类最隐蔽的错配；
  * 打分统一换算成相似度 ``score = 1 - cosine_distance``（Chroma 的 cosine
    距离取值范围 0~2，负值截断为 0），越大越相关；
  * 所有写操作串行化（RLock），避免 GUI 线程与后台线程同时写库。
"""
from __future__ import annotations

import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import config

DEFAULT_KB_NAME = "课程知识库"


def new_kb_id() -> str:
    """生成 Chroma 合法的集合内部名：kb_ + 12 位十六进制。"""
    return f"kb_{uuid.uuid4().hex[:12]}"


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


_CLIENTS: Dict[str, object] = {}
_CLIENTS_LOCK = threading.Lock()


class VectorStore:
    """Chroma 持久化向量库的薄封装。"""

    def __init__(self, persist_dir: Optional[Path] = None) -> None:
        import chromadb
        from chromadb.config import Settings

        config.ensure_dirs()
        self.persist_dir = Path(persist_dir or config.CHROMA_DIR)
        # 同一个进程里复用同一个 PersistentClient：
        # 界面上每个任务都在独立线程里 new 一个 VectorStore，重复创建客户端
        # 会让 Chroma 的 Rust 侧状态打架，实测直接 0xC0000409 崩溃。
        key = str(self.persist_dir.resolve())
        with _CLIENTS_LOCK:
            client = _CLIENTS.get(key)
            if client is None:
                try:
                    client = chromadb.PersistentClient(
                        path=str(self.persist_dir),
                        settings=Settings(anonymized_telemetry=False, allow_reset=False),
                    )
                except ValueError as exc:
                    # 同一进程里已经有人（旧脚本、别的库、遗留代码）用**不同的
                    # Settings** 打开过同一个目录，Chroma 会拒绝再建一个实例：
                    #   ValueError: An instance of Chroma already exists for ... with
                    #   different settings
                    # 这时不要报错退出，直接用默认 settings 复用已有实例即可——
                    # 本工程只用到集合读写，settings 差异（遥测开关、allow_reset）
                    # 对功能没有影响。
                    if "different settings" not in str(exc):
                        raise
                    client = chromadb.PersistentClient(path=str(self.persist_dir))
                _CLIENTS[key] = client
        self.client = client
        self._lock = threading.RLock()

    # ------------------------------------------------------------ 知识库管理
    def list_kbs(self) -> List[Dict]:
        """列出所有知识库（按创建时间倒序）。"""
        rows: List[Dict] = []
        with self._lock:
            for col in self.client.list_collections():
                meta = dict(col.metadata or {})
                try:
                    count = col.count()
                except Exception:  # noqa: BLE001
                    count = 0
                rows.append({
                    "name": col.name,
                    "display_name": meta.get("display_name", col.name),
                    "description": meta.get("description", ""),
                    "created_at": meta.get("created_at", ""),
                    "embedding_model": meta.get("embedding_model", ""),
                    "embedding_dim": meta.get("embedding_dim", 0),
                    "chunk_size": meta.get("chunk_size", config.CHUNK_SIZE),
                    "chunk_overlap": meta.get("chunk_overlap", config.CHUNK_OVERLAP),
                    "chunk_count": count,
                })
        rows.sort(key=lambda r: str(r["created_at"]), reverse=True)
        return rows

    def find_kb(self, name_or_display: str) -> Optional[Dict]:
        """按内部名或显示名查找知识库。"""
        target = (name_or_display or "").strip()
        for row in self.list_kbs():
            if target in (row["name"], row["display_name"]):
                return row
        return None

    def create_kb(self, display_name: str, description: str = "",
                  embedding_model: str = config.EMBED_MODEL_NAME,
                  embedding_dim: int = config.EMBED_DIM,
                  chunk_size: int = config.CHUNK_SIZE,
                  chunk_overlap: int = config.CHUNK_OVERLAP) -> str:
        """新建知识库，返回内部名；显示名重复时报错。"""
        display_name = (display_name or "").strip()
        if not display_name:
            raise ValueError("知识库名称不能为空。")
        if any(row["display_name"] == display_name for row in self.list_kbs()):
            raise ValueError(f"知识库「{display_name}」已存在，请换个名字。")

        name = new_kb_id()
        meta = {
            "hnsw:space": "cosine",                   # 必须在建库时指定距离度量
            "display_name": display_name,
            "description": description or "",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "embedding_model": embedding_model,
            "embedding_dim": int(embedding_dim),
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
        }
        with self._lock:
            self.client.create_collection(name=name, metadata=meta)
        return name

    def ensure_kb(self, display_name: str = DEFAULT_KB_NAME, **kwargs) -> str:
        """存在就复用，不存在就创建（实验脚本常用）。"""
        row = self.find_kb(display_name)
        return row["name"] if row else self.create_kb(display_name, **kwargs)

    def delete_kb(self, name_or_display: str) -> str:
        """删除整个知识库（连同分块）。"""
        row = self.find_kb(name_or_display)
        if not row:
            raise ValueError(f"知识库不存在：{name_or_display}")
        with self._lock:
            self.client.delete_collection(row["name"])
        return row["display_name"]

    def clear_kb(self, name_or_display: str) -> int:
        """清空知识库里的所有分块（保留库本身），返回删除条数。"""
        row = self.find_kb(name_or_display)
        if not row:
            raise ValueError(f"知识库不存在：{name_or_display}")
        col = self.client.get_collection(row["name"])
        ids = col.get(include=[])["ids"]
        if ids:
            with self._lock:
                col.delete(ids=ids)
        return len(ids)

    def kb_meta(self, name_or_display: str) -> Dict:
        row = self.find_kb(name_or_display)
        if not row:
            raise ValueError(f"知识库不存在：{name_or_display}")
        return row

    # ------------------------------------------------------------ 写入
    def _collection(self, name_or_display: str):
        row = self.find_kb(name_or_display)
        if not row:
            raise ValueError(f"知识库不存在：{name_or_display}")
        return self.client.get_collection(row["name"])

    def add_chunks(self, kb: str, doc_id: str, source: str, chunks: Sequence[str],
                   embeddings: np.ndarray, source_path: str = "") -> int:
        """写入一篇文档的所有分块（先删同 doc_id 的旧分块，实现“重入覆盖”）。"""
        if len(chunks) != len(embeddings):
            raise ValueError("分块数与向量数不一致。")
        col = self._collection(kb)
        added_at = time.strftime("%Y-%m-%d %H:%M:%S")
        ids = [f"{doc_id}__{i:05d}" for i in range(len(chunks))]
        metadatas = [{
            "doc_id": doc_id,
            "source": source,
            "source_path": source_path,
            "chunk_index": i,
            "chunk_total": len(chunks),
            "char_count": len(text),
            "added_at": added_at,
        } for i, text in enumerate(chunks)]

        with self._lock:
            col.delete(where={"doc_id": doc_id})     # 同文档重入时先清旧数据
            for start in range(0, len(ids), 32):     # 分批写入，避免单次请求过大
                end = start + 32
                col.add(
                    ids=ids[start:end],
                    embeddings=np.asarray(embeddings[start:end], dtype="float32").tolist(),
                    documents=list(chunks[start:end]),
                    metadatas=metadatas[start:end],
                )
        return len(ids)

    def delete_doc(self, kb: str, doc_id: str) -> int:
        col = self._collection(kb)
        rows = col.get(where={"doc_id": doc_id}, include=[])["ids"]
        if rows:
            with self._lock:
                col.delete(ids=rows)
        return len(rows)

    # ------------------------------------------------------------ 读取
    def list_docs(self, kb: str) -> List[Dict]:
        """按 doc_id 聚合出文档清单（文档名、块数、字数、入库时间）。"""
        col = self._collection(kb)
        data = col.get(include=["metadatas"])
        agg: Dict[str, Dict] = {}
        for meta in data.get("metadatas") or []:
            meta = dict(meta or {})
            doc_id = meta.get("doc_id") or ""
            if not doc_id:
                continue
            item = agg.setdefault(doc_id, {
                "doc_id": doc_id,
                "source": meta.get("source", ""),
                "source_path": meta.get("source_path", ""),
                "chunks": 0,
                "chars": 0,
                "added_at": meta.get("added_at", ""),
            })
            item["chunks"] += 1
            item["chars"] += int(meta.get("char_count", 0) or 0)
        return sorted(agg.values(), key=lambda r: (r["source"], r["doc_id"]))

    def get_chunks(self, kb: str, doc_id: Optional[str] = None,
                   limit: int = 50, offset: int = 0) -> List[Dict]:
        """按文档取分块（分页），用于界面查看“库里到底存了什么”。"""
        col = self._collection(kb)
        where = {"doc_id": doc_id} if doc_id else None
        data = col.get(where=where, include=["documents", "metadatas"],
                       limit=int(limit), offset=int(offset))
        rows = []
        for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            meta = dict(meta or {})
            rows.append({
                "id": cid,
                "doc_id": meta.get("doc_id", ""),
                "source": meta.get("source", ""),
                "chunk_index": int(meta.get("chunk_index", 0) or 0),
                "char_count": len(text or ""),
                "content": text or "",
            })
        rows.sort(key=lambda r: (r["source"], r["chunk_index"]))
        return rows

    # ------------------------------------------------------------ 检索
    def search(self, kb: str, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        """向量检索，返回按相似度降序的命中列表。"""
        col = self._collection(kb)
        total = col.count()
        if total == 0:
            return []
        n = max(1, min(int(top_k), total))
        with self._lock:
            res = col.query(
                query_embeddings=[np.asarray(query_vector, dtype="float32").tolist()],
                n_results=n,
                include=["documents", "metadatas", "distances"],
            )
        hits: List[Dict] = []
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            meta = dict(meta or {})
            hits.append({
                "id": cid,
                "doc_id": meta.get("doc_id", ""),
                "source": meta.get("source", ""),
                "chunk_index": int(meta.get("chunk_index", 0) or 0),
                "distance": round(float(dist), 4),
                "score": round(max(0.0, 1.0 - float(dist)), 4),
                "content": text or "",
            })
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits

    # ------------------------------------------------------------ 统计
    def store_size(self) -> str:
        total = sum(p.stat().st_size for p in self.persist_dir.rglob("*") if p.is_file())
        return _human_size(total)

    def stats(self) -> Dict:
        kbs = self.list_kbs()
        return {
            "kb_count": len(kbs),
            "chunk_total": sum(k["chunk_count"] for k in kbs),
            "persist_dir": str(self.persist_dir),
            "disk_size": self.store_size(),
        }

    def reset_all(self) -> int:
        """删除全部知识库并重建空目录（仅供实验脚本重置环境）。"""
        n = 0
        with self._lock:
            for col in self.client.list_collections():
                self.client.delete_collection(col.name)
                n += 1
        return n
