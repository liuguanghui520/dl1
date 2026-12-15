# -*- coding: utf-8 -*-
"""答案生成：把提示词变成答案。

两种生成器，实验里可以自由切换、对比：

  * ``ExtractiveGenerator``（离线抽取式）——不调用任何大模型，按“问题与句子的
    字面重合度”从命中分块里挑出最相关的几句话拼成答案，并标注来源。
    它的意义：① 没有 API Key 也能把整条 RAG 链路跑通；② 作为 baseline，
    说明“有检索但没有生成模型”时答案质量的天花板在哪里。
  * ``LLMGenerator``（大模型生成）——走 OpenAI 兼容的 /chat/completions 接口，
    支持通义千问、DeepSeek 等。Key 从项目根目录 .env 读取，代码里不留密钥。

两者接口一致：``answer(prompt, question, hits) -> {"text","mode","provider","elapsed"}``。
"""
from __future__ import annotations

import re
import time
from typing import Dict, List, Optional

import requests

from . import config


class LLMError(RuntimeError):
    """大模型调用失败（网络、Key、配额等），消息可直接展示给学生看。"""


# ------------------------------------------------------------------ 离线抽取式
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")


def _ngrams(text: str, n: int = 2) -> set:
    text = re.sub(r"\s+", "", text)
    return {text[i:i + n] for i in range(max(len(text) - n + 1, 1))}


class ExtractiveGenerator:
    """离线抽取式答案（baseline）。"""

    mode = "offline"
    provider = "抽取式（未调用大模型）"

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max_sentences

    def answer(self, prompt: Dict[str, str], question: str,
               hits: List[Dict]) -> Dict:
        t0 = time.time()
        if not hits:
            return {"text": "知识库中没有相关内容，无法回答。", "mode": self.mode,
                    "provider": self.provider, "elapsed": 0.0}

        # 句子级打分：与问题的字符二元组重合度 + 检索得分加权
        q_grams = _ngrams(question)
        scored = []
        for idx, hit in enumerate(hits, start=1):
            for sent in _SENT_SPLIT.split(hit.get("content", "")):
                sent = sent.strip()
                if len(sent) < 8:
                    continue
                overlap = len(q_grams & _ngrams(sent)) / (len(q_grams) or 1)
                weight = overlap + 0.15 * float(hit.get("score", 0.0) or 0.0)
                scored.append((weight, idx, sent))

        scored.sort(key=lambda x: x[0], reverse=True)
        picked, used_sources = [], []
        for _w, idx, sent in scored:
            if len(picked) >= self.max_sentences:
                break
            if sent in picked:
                continue
            picked.append(sent)
            used_sources.append(idx)

        if not picked:   # 极端情况：命中内容太碎
            picked = [hits[0]["content"][:200]]
            used_sources = [1]

        srcs = "、".join(f"[来源{i}]" for i in sorted(set(used_sources)))
        body = "\n".join(f"- {s}（{srcs}）" for s in picked)
        text = ("以下内容由离线抽取式生成（未调用大模型），仅从检索到的资料中摘取最相关句子：\n\n"
                f"{body}\n\n说明：这种答案缺少归纳与推理能力，只证明检索链路可用。")
        return {"text": text, "mode": self.mode, "provider": self.provider,
                "elapsed": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ 大模型
class LLMGenerator:
    """OpenAI 兼容接口的大模型生成器。"""

    mode = "llm"

    def __init__(self, provider: Optional[str] = None, temperature: float = None,
                 timeout: int = None) -> None:
        name = config.pick_provider(provider)
        if not name:
            raise LLMError(
                "未配置任何大模型 API Key。请在项目根目录创建 .env，填写 "
                "QWEN_API_KEY 或 DEEPSEEK_API_KEY（模板见 .env.example）。")
        cfg = config.LLM_PROVIDERS[name]
        self.provider_key = name
        self.label = cfg["label"]
        self.api_key = cfg["api_key"]
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        self.timeout = timeout or config.LLM_TIMEOUT
        self.provider = cfg["label"]

    def answer(self, prompt: Dict[str, str], question: str,
               hits: List[Dict]) -> Dict:
        t0 = time.time()
        messages = [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": config.LLM_MAX_TOKENS,
        }
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}

        last_err = ""
        for attempt in range(2):          # 简单重试：网络抖动时给一次机会
            try:
                resp = requests.post(url, headers=headers, json=payload,
                                     timeout=(10, self.timeout))
            except requests.RequestException as exc:
                last_err = f"网络请求失败：{exc}"
                time.sleep(1.0)
                continue
            if resp.status_code >= 400:
                last_err = f"接口返回 {resp.status_code}：{resp.text[:200]}"
                if resp.status_code in (401, 403):   # Key 无效，重试没意义
                    break
                continue
            try:
                text = resp.json()["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError, ValueError) as exc:
                last_err = f"响应解析失败：{exc}；原文 {resp.text[:200]}"
                continue
            return {"text": text, "mode": self.mode, "provider": self.provider,
                    "elapsed": round(time.time() - t0, 2)}

        raise LLMError(f"大模型调用失败（{self.label}）：{last_err}")


def make_generator(mode: str = "auto") -> object:
    """按模式创建生成器。

    Args:
        mode: "auto"（有 Key 用大模型，否则离线）/"offline"/"llm"
    """
    mode = (mode or "auto").lower()
    if mode == "offline":
        return ExtractiveGenerator()
    if mode == "llm":
        return LLMGenerator()
    # auto
    if config.pick_provider():
        try:
            return LLMGenerator()
        except LLMError:
            return ExtractiveGenerator()
    return ExtractiveGenerator()


def generator_description(mode: str = "auto") -> Dict:
    """报告当前会用哪种生成器（界面状态栏、自检脚本用）。"""
    gen = None
    try:
        gen = make_generator(mode)
    except Exception as exc:  # noqa: BLE001
        return {"mode": mode, "available": False, "detail": str(exc)}
    return {"mode": gen.mode, "provider": getattr(gen, "provider", ""),
            "available": True,
            "detail": "离线抽取式（未配置 Key 或强制离线）" if gen.mode == "offline"
            else f"大模型：{gen.provider}"}
