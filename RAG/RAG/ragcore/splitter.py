# -*- coding: utf-8 -*-
"""文本切分（chunking）。

为什么要切分：
  1. 嵌入模型有输入长度上限（BGE-small 约 512 token），整篇文档塞进去会被截断；
  2. 检索需要“小块命中”，块太大则语义被稀释，命中后也无法精准引用；
  3. 块太小则上下文不完整，模型答不出完整结论。

因此采用“三段式”切分：
  ① 先按空行切成自然段；
  ② 单段超过 chunk_size 时，按句末标点二次切；
  ③ 单句仍超长（例如没有标点的表格/日志）则硬切。
拼接时保留 chunk_overlap 个字符的重叠，避免关键句正好被切在边界上。
"""
from __future__ import annotations

import re
from typing import List

# 句末标点（中英文）
_SENT_END = re.compile(r"(?<=[。！？!?；;…\.])\s*")


def _hard_split(text: str, size: int, step: int) -> List[str]:
    """无标点长文本按固定步长硬切。"""
    return [text[i:i + size] for i in range(0, len(text), max(step, 1))]


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
    """把一段长文本切成若干块。

    Args:
        text: 原始文本
        chunk_size: 每块目标字符数
        chunk_overlap: 相邻块重叠字符数（必须小于 chunk_size）

    Returns:
        非空文本块列表（保持原文顺序）
    """
    if not text or not text.strip():
        return []
    chunk_size = max(int(chunk_size), 50)
    chunk_overlap = max(min(int(chunk_overlap), chunk_size - 1), 0)
    step = chunk_size - chunk_overlap

    # ① 按空行分自然段
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # ② 超长段落按句子再切
    units: List[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
            continue
        sentences = [s for s in _SENT_END.split(para) if s and s.strip()]
        for sent in sentences:
            if len(sent) <= chunk_size:
                units.append(sent.strip())
            else:
                units.extend(_hard_split(sent.strip(), chunk_size, step))

    # ③ 逐单元聚合，保留重叠尾巴
    chunks: List[str] = []
    buf = ""
    for unit in units:
        candidate = f"{buf}\n{unit}".strip() if buf else unit
        if len(candidate) <= chunk_size:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
        # 新块的起点：上一块尾部 overlap 个字符（只在有上一块时）
        tail = buf[-chunk_overlap:] if (buf and chunk_overlap > 0) else ""
        buf = f"{tail}\n{unit}".strip() if tail else unit
        if len(buf) > chunk_size:      # 加上尾巴后又超长，单独成块
            chunks.append(buf[:chunk_size])
            buf = buf[chunk_size:]

    if buf.strip():
        chunks.append(buf.strip())

    # ④ 兜底：任何仍然超长的块再硬切一次
    final: List[str] = []
    for c in chunks:
        if len(c) <= chunk_size:
            final.append(c)
        else:
            final.extend(_hard_split(c, chunk_size, step))

    return [c.strip() for c in final if c.strip()]


def split_stats(chunks: List[str]) -> dict:
    """统计块数量、平均长度、最长/最短块，供实验报告使用。"""
    if not chunks:
        return {"count": 0, "avg_len": 0, "max_len": 0, "min_len": 0, "total_chars": 0}
    lens = [len(c) for c in chunks]
    return {
        "count": len(chunks),
        "avg_len": round(sum(lens) / len(lens), 1),
        "max_len": max(lens),
        "min_len": min(lens),
        "total_chars": sum(lens),
    }
