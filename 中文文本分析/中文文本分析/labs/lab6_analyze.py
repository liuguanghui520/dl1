# -*- coding: utf-8 -*-
"""实验 6：单条文本分析（分词 → 关键词 → 分类）。

运行：
    python labs/lab6_analyze.py
    python labs/lab6_analyze.py --text "国足逆转取胜" --model nb
"""
from __future__ import annotations

import _common

from textlab.core import analyze, paths, trainer


def main() -> int:
    ap = _common.parser("单条文本分析")
    ap.add_argument("--text", default="国足逆转取胜，球迷热议")
    ap.add_argument("--model", default="nb", choices=paths.MODEL_NAMES)
    args = ap.parse_args()

    path = paths.model_path(args.model)
    if not path.exists() and path.with_suffix(".pt").exists():
        path = path.with_suffix(".pt")
    if not path.exists():
        print(f"模型不存在：{path}\n请先运行 lab5 训练")
        return 1

    model = trainer.load_model(path)
    res = analyze.analyze_text(args.text, model)

    print("=" * 56)
    print(f"原文  : {res.text}")
    print(f"分词  : {' / '.join(res.tokens)}")
    print(f"关键词: {res.keywords}")
    print(f"预测  : {res.label}（置信度 {res.confidence:.3f}）")
    print(f"Top-3 : {res.top3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
