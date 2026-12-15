# -*- coding: utf-8 -*-
"""提示词工程：把「检索结果 + 用户问题」拼成发给大模型的提示词。

RAG 的效果 = 检索质量 × 提示词质量。检索再好，提示词没约束住模型，
模型照样会用自己的先验知识“脑补”。本模块内置三套模板，方便做对照实验：

  strict  —— 严格依据资料 + 强制标注来源编号 + 资料不足必须承认（默认）
  brief   —— 简明版：三句话以内直接回答
  compare —— 要点对照版：先列资料要点再给结论，便于人工核查幻觉

模板占位符：``{context}`` 检索上下文、``{question}`` 用户问题。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

TEMPLATES: Dict[str, Dict[str, str]] = {
    "strict": {
        "label": "严格引用版（推荐）",
        "system": (
            "你是一个严谨的知识库问答助手。你只能依据【参考资料】作答。\n"
            "规则：\n"
            "1. 每个结论后面用 [来源1]、[来源2] 标注依据，不得标注不存在的编号；\n"
            "2. 参考资料没有覆盖的内容，必须明确说明“知识库中未包含相关信息”，禁止编造；\n"
            "3. 回答使用中文，条理清晰，可用分点，总长度控制在 300 字以内；\n"
            "4. 不要复述参考资料原文的大段内容，要做归纳。"
        ),
        "user": (
            "【参考资料】\n{context}\n\n"
            "【用户问题】\n{question}\n\n"
            "请依据参考资料作答。"
        ),
    },
    "brief": {
        "label": "简明版",
        "system": (
            "你是知识库问答助手。用 3 句话以内直接回答问题，"
            "只使用给定资料，资料不足就直说“资料不足”，不要编造。"
        ),
        "user": "资料：\n{context}\n\n问题：{question}",
    },
    "compare": {
        "label": "要点对照版",
        "system": (
            "你是技术文档审校助手。请先用不超过 5 条要点概括参考资料与问题相关的信息"
            "（每条后标注 [来源x]），再用一句话给出结论，并指出资料中是否存在相互矛盾之处。"
        ),
        "user": "参考资料：\n{context}\n\n问题：{question}",
    },
}

DEFAULT_TEMPLATE = "strict"

NO_HIT_ANSWER = (
    "知识库中没有检索到与该问题足够相关的内容（最高相似度低于阈值 {threshold:.2f}）。\n"
    "可能原因：① 该主题未入库；② 换一种问法（用文档里的术语）；③ 切分粒度不合适。"
)

MAX_CHARS_PER_HIT = 700   # 单条命中的最大字符数，控制提示词总长度


def format_context(hits: Sequence[Dict], max_chars: int = MAX_CHARS_PER_HIT) -> str:
    """把命中列表格式化为带编号的上下文。"""
    parts: List[str] = []
    for i, hit in enumerate(hits, start=1):
        content = (hit.get("content") or "").strip().replace("\n\n", "\n")
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + "…"
        score = float(hit.get("score", 0.0) or 0.0)
        parts.append(
            f"[来源{i}] 《{hit.get('source', '未知')}》第 {hit.get('chunk_index', 0)} 块"
            f"（相似度 {score:.3f}）\n{content}")
    return "\n\n".join(parts)


def build_prompt(question: str, hits: Sequence[Dict],
                 template: str = DEFAULT_TEMPLATE) -> Dict[str, str]:
    """组装提示词。"""
    tpl = TEMPLATES.get(template) or TEMPLATES[DEFAULT_TEMPLATE]
    context = format_context(hits) or "（无检索结果）"
    system = tpl["system"]
    user = tpl["user"].format(context=context, question=question.strip())
    full = f"### 系统提示\n{system}\n\n### 用户输入\n{user}"
    return {"system": system, "user": user, "full": full, "template": template}


def prompt_stats(prompt: Dict[str, str]) -> Dict:
    """统计提示词长度，用于观察“上下文预算”。"""
    total = len(prompt["full"])
    return {
        "system_chars": len(prompt["system"]),
        "user_chars": len(prompt["user"]),
        "total_chars": total,
        "approx_tokens": int(total * 1.5),   # 中文粗估：1 字 ≈ 1.5 token
    }
