# -*- coding: utf-8 -*-
"""RAG 检索增强生成实验平台 —— 核心库。

模块地图：
    config     全局配置（路径、切分参数、阈值、.env）
    loader     多格式文档解析 → 纯文本
    splitter   文本切分（段落 → 句子 → 硬切，带重叠）
    embedder   向量化（本地 BGE / 哈希兜底）
    store      本地向量库（Chroma 持久化封装）
    retriever  检索（问题向量 → Top-K 命中）
    prompt     提示词模板与上下文拼装
    generator  答案生成（离线抽取式 / 大模型）
    pipeline   入库与问答两条流水线的编排
    evaluate   检索与生成的量化评估
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
__version__ = "1.0.0"

__all__ = ["ROOT", "__version__"]
