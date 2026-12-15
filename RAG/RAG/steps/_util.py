# -*- coding: utf-8 -*-
"""分步实验脚本的公共小工具（路径引导、标题、产物目录、表格打印）。

每个 step 脚本都可以单独运行，所以这里只做四件与实验内容无关的小事：
  1. 把工程根加入 sys.path，脚本从任何工作目录运行都能 import ragcore；
  2. 统一打印实验标题与运行环境；
  3. 为每个 step 建独立的产物目录 output/steps/<step名>/；
  4. 用等宽字符画表格，便于控制台阅读。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ragcore import config  # noqa: E402


def banner(step_no: str, title: str, purpose: str = "") -> Path:
    """打印实验标题，返回本步产物目录。"""
    out_dir = config.STEPS_OUT_DIR / step_no
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 74)
    print(f"{step_no}  {title}")
    print("=" * 74)
    if purpose:
        print(purpose)
        print("-" * 74)
    print(f"工程根目录 : {ROOT}")
    print(f"本次产物   : {out_dir}")
    print("-" * 74)
    return out_dir


def table(headers: Sequence[str], rows: Iterable[Sequence], widths: Sequence[int] = None) -> str:
    """把二维数据渲染成对齐的文本表格。"""
    rows = [[("" if c is None else str(c)) for c in row] for row in rows]
    widths = list(widths or [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h))
                             for i, h in enumerate(headers)])

    def _fit(text: str, width: int) -> str:
        """按显示宽度截断/补齐（中文按 2 个字符宽度计）。"""
        def dw(s: str) -> int:
            return sum(2 if ord(ch) > 127 else 1 for ch in s)

        out, cur = "", 0
        for ch in text:
            w = 2 if ord(ch) > 127 else 1
            if cur + w > width - (1 if dw(text) > width else 0):
                out += "…"
                break
            out += ch
            cur += w
        return out + " " * max(width - dw(out), 0)

    lines = [" | ".join(_fit(h, w) for h, w in zip(headers, widths)),
             "-+-".join("-" * w for w in widths)]
    for row in rows:
        lines.append(" | ".join(_fit(c, w) for c, w in zip(row, widths)))
    return "\n".join(lines)


def save_text(path: Path, text: str) -> Path:
    """写文本产物（UTF-8）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def ensure_model() -> bool:
    """检查本地嵌入模型，缺失时打印可操作的提示。"""
    if config.model_ready():
        return True
    print("!! 未找到本地嵌入模型：", config.EMBED_MODEL_DIR)
    print("   请运行： python tools/download_model.py   （或从其它机器复制 models 目录）")
    print("   本次将回退到 hash 后端，只能演示字面相似度。")
    return False
