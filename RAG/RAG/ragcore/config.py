# -*- coding: utf-8 -*-
"""RAG 实验平台全局配置。

约定：
  * 所有路径都基于本文件位置推导，脚本从任何工作目录运行都能找到工程根；
  * 需要密钥的配置只从项目根目录的 ``.env`` 读取，代码里不写死任何 Key；
  * 嵌入模型默认用本地目录 ``models/bge-small-zh-v1.5``，加载时强制离线，
    避免每次启动联网检查版本。
"""
from __future__ import annotations

import os
from pathlib import Path

# ------------------------------------------------------------------ 路径
ROOT = Path(__file__).resolve().parents[1]

SAMPLES_DIR = ROOT / "samples"
DOCS_DIR = SAMPLES_DIR / "docs"
QA_PATH = SAMPLES_DIR / "qa.jsonl"

DATA_DIR = ROOT / "data"                 # 运行期中间数据
CHROMA_DIR = ROOT / "chroma_data"        # 向量库持久化目录
OUTPUT_DIR = ROOT / "output"             # 实验产物
STEPS_OUT_DIR = OUTPUT_DIR / "steps"     # 每个 step 的产物目录
MODELS_DIR = ROOT / "models"

EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_MODEL_DIR = MODELS_DIR / "bge-small-zh-v1.5"
EMBED_DIM = 512

# ------------------------------------------------------------------ 切分与检索
CHUNK_SIZE = 500            # 每块目标字符数
CHUNK_OVERLAP = 80          # 相邻块重叠字符数
DEFAULT_TOP_K = 5           # 默认返回条数
# 低于该相似度视为“知识库里没有”，回答时如实说明。
# 0.42 是对 bge-small-zh 实测出来的：本语料库内问题最高相似度 0.52~0.75，
# 与课程无关的问题多在 0.25~0.36，取 0.42 能分开两类；同领域但未覆盖的问题
# （如“Python 的 GIL”）仍可能越过阈值，这是单一阈值的固有局限，见实验说明 Step 7。
RELEVANCE_THRESHOLD = 0.42

# ------------------------------------------------------------------ 环境变量
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001 - 没装 python-dotenv 也不影响离线实验
    pass


def _env(key: str, default: str = "") -> str:
    return (os.environ.get(key) or default).strip()


# 大模型：全部走 OpenAI 兼容的 /chat/completions 接口
LLM_PROVIDERS = {
    "qwen": {
        "label": "通义千问 Qwen-Plus",
        "api_key": _env("QWEN_API_KEY"),
        "base_url": _env("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "model": _env("QWEN_MODEL", "qwen-plus"),
    },
    "deepseek": {
        "label": "DeepSeek-Chat",
        "api_key": _env("DEEPSEEK_API_KEY"),
        "base_url": _env("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        "model": _env("DEEPSEEK_MODEL", "deepseek-chat"),
    },
}

# 默认使用的大模型（.env 中 DEFAULT_LLM 可改）
DEFAULT_LLM = _env("DEFAULT_LLM", "qwen") or "qwen"
LLM_TIMEOUT = int(_env("LLM_TIMEOUT", "60") or 60)
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "800") or 800)
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.3") or 0.3)


def ensure_dirs() -> None:
    """创建运行期目录（幂等）。"""
    for path in (DATA_DIR, CHROMA_DIR, OUTPUT_DIR, STEPS_OUT_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def model_ready() -> bool:
    """本地嵌入模型是否完整（缺文件时给出明确提示，而不是静默下载）。"""
    required = ("config.json", "tokenizer_config.json", "model.safetensors")
    return all((EMBED_MODEL_DIR / name).exists() for name in required)


def llm_keys_status() -> dict:
    """返回各提供方是否已配置 Key（只报告状态，不输出 Key 内容）。"""
    return {name: bool(cfg["api_key"]) for name, cfg in LLM_PROVIDERS.items()}


def pick_provider(preferred: str | None = None) -> str | None:
    """选一个已配置 Key 的提供方；都没配置时返回 None。"""
    if preferred and LLM_PROVIDERS.get(preferred, {}).get("api_key"):
        return preferred
    if LLM_PROVIDERS.get(DEFAULT_LLM, {}).get("api_key"):
        return DEFAULT_LLM
    for name, cfg in LLM_PROVIDERS.items():
        if cfg["api_key"]:
            return name
    return None
