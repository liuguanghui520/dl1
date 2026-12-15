"""Step 6：提示词组装（可单独运行）

运　行： python steps/step6_prompt.py
做什么： 对两个问题分别检索，然后把命中结果按三套模板（strict / brief / compare）
        拼成完整提示词，打印长度与结构，并落盘保存。
你会看到：
        ① 带 [来源1][来源2] 编号的上下文；
        ② 三套模板的字符数对比（同一次检索，提示词长度差多少）；
        ③ 完整提示词原文，可直接复制到别的模型里做对照。
你要做什么： 观察 strict 模板的约束条款，思考“如果删掉‘资料没有就直说’这句”，
        模型会怎么表现；再把 Top-K 从 5 改成 10，看提示词膨胀了多少。
验　收： 末尾打印 PROMPT_OK，且能说清 system / user 两段各自的作用。
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table

from ragcore import config, prompt as prompt_mod
from ragcore.pipeline import RagPipeline

KB_NAME = "课程知识库"
QUESTIONS = [
    "知识库里明明有答案，为什么检索回来的块都不相关？",
    "RAG 上线前要检查哪些工程项？",
]


def main() -> int:
    out = banner("step6_prompt", "Step 6  提示词组装",
                 "目标：看清“检索结果如何变成模型输入”，以及模板差异带来的成本差别。")

    ensure_model()
    pipeline = RagPipeline()
    kb = pipeline.store.find_kb(KB_NAME)
    if not kb:
        print(f"!! 知识库「{KB_NAME}」不存在，请先运行： python steps/step4_index.py")
        return 1

    blocks, rows = [], []
    for q in QUESTIONS:
        res = pipeline.search(q, kb["name"], top_k=config.DEFAULT_TOP_K)
        hits = res["hits"]
        print("=" * 74)
        print(f"问题：{q}")
        print(f"命中 {len(hits)} 块，最高相似度 {res['top_score']:.3f}")
        ctx = prompt_mod.format_context(hits)
        print("--- 上下文片段（截断显示）---")
        print(ctx[:600] + ("\n…" if len(ctx) > 600 else ""))

        for tpl_name in ("strict", "brief", "compare"):
            p = prompt_mod.build_prompt(q, hits, tpl_name)
            st = prompt_mod.prompt_stats(p)
            rows.append((q[:16], prompt_mod.TEMPLATES[tpl_name]["label"],
                         st["system_chars"], st["user_chars"], st["total_chars"],
                         st["approx_tokens"]))
            blocks.append(f"### 问题：{q}\n### 模板：{tpl_name}（{prompt_mod.TEMPLATES[tpl_name]['label']}）\n"
                          f"#### 系统提示\n{p['system']}\n\n#### 用户输入\n{p['user']}\n")

        strict = prompt_mod.build_prompt(q, hits, "strict")
        blocks.append(f"### 完整提示词原文（strict）\n{strict['full']}\n")

    print("\n--- 三套模板的长度对照 ---")
    print(table(["问题", "模板", "system字数", "user字数", "合计", "约token"],
                rows, [18, 18, 10, 10, 8, 8]))

    print("\n提示词结构说明：")
    print("  system : 角色 + 硬约束（只依据资料、标注来源、不足则说明），每轮都一样，可缓存")
    print("  user   : 本次变化的「检索上下文 + 问题」，上下文带编号便于模型引用")
    print("  顺序上把问题放在上下文之后，模型更容易针对问题作答而不是复述资料")

    save_text(out / "prompt_samples.txt", "\n\n".join(blocks))
    print("-" * 74)
    print(f"提示词样例：{out / 'prompt_samples.txt'}")
    print("PROMPT_OK  提示词组装完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
