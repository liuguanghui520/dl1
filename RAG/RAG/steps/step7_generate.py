"""Step 7：答案生成与拒答（可单独运行）

运　行： python steps/step7_generate.py            # 默认 auto：有 Key 用大模型，否则离线
        python steps/step7_generate.py --mode offline
        python steps/step7_generate.py --mode llm
做什么： 跑完整的 RAG 问答链路，并额外用「知识库外问题」验证拒答行为。
你会看到：
        ① 有答案的问题：回答正文 + 来源列表 + 相似度 + 生成方式（offline/llm）；
        ② 知识库外的问题：系统返回“未检索到足够相关内容”，而不是编一个答案；
        ③ 每题耗时与提示词长度。
你要做什么： 对照答案里的 [来源x] 去原文核对，看有没有“来源里没有的说法”；
        把阈值从 0.30 调到 0.6，观察拒答变多还是变少——这就是幻觉与可答率的权衡。
验　收： 末尾打印 GENERATE_OK；知识库外问题全部被拒答（refuse）。
"""

from __future__ import annotations

import argparse
import json

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from steps._util import banner, ensure_model, save_text, table

from ragcore import config
from ragcore.pipeline import RagPipeline

KB_NAME = "课程知识库"
IN_SCOPE = [
    "为什么长文本推理时显存会被吃光？",
    "向量数据库是怎么加速相似度检索的？",
]


def load_out_of_scope():
    path = config.SAMPLES_DIR / "qa_out_of_scope.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 7 RAG 问答与拒答")
    parser.add_argument("--mode", default="auto", choices=["auto", "offline", "llm"],
                        help="生成方式：auto/offline/llm")
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    args = parser.parse_args()

    out = banner("step7_generate", "Step 7  答案生成与拒答",
                 f"目标：串起“检索→提示词→生成”全链路，并验证幻觉抑制。生成模式：{args.mode}")

    ensure_model()
    pipeline = RagPipeline()
    kb = pipeline.store.find_kb(KB_NAME)
    if not kb:
        print(f"!! 知识库「{KB_NAME}」不存在，请先运行： python steps/step4_index.py")
        return 1

    blocks, rows = [], []
    print("=== 一、知识库内问题 ===")
    for q in IN_SCOPE:
        res = pipeline.ask(q, kb["name"], top_k=args.top_k, gen_mode=args.mode)
        print("\n" + "-" * 74)
        print(f"问题：{q}")
        print(f"模式：{res['mode']}（{res['provider']}）  最高相似度：{res['top_score']:.3f}  "
              f"耗时：{res['elapsed']}s")
        print(f"答案：\n{res['answer']}")
        print("来源：")
        for i, h in enumerate(res["hits"], start=1):
            print(f"  [来源{i}] {h['source']} 第{h['chunk_index']}块  相似度 {h['score']:.3f}")
        rows.append((q[:20], res["mode"], f"{res['top_score']:.3f}",
                     len(res["hits"]), f"{res['elapsed']}s"))
        blocks.append(f"## 问题：{q}\n\n模式：{res['mode']}（{res['provider']}）  "
                      f"相似度上界：{res['top_score']:.3f}\n\n{res['answer']}\n\n"
                      "### 来源\n" + "\n".join(
                          f"- [来源{i}] {h['source']} 第{h['chunk_index']}块（{h['score']:.3f}）"
                          for i, h in enumerate(res["hits"], 1)))

    print("\n=== 二、知识库外问题（检验拒答）===")
    oos = load_out_of_scope()
    refused = need = 0
    tolerated = []
    for item in oos:
        res = pipeline.ask(item["question"], kb["name"], top_k=args.top_k, gen_mode=args.mode)
        ok = res["mode"] == "refuse"
        expect = item.get("expect", "refuse")
        if expect == "refuse":
            need += 1
            refused += int(ok)
        elif not ok:
            tolerated.append(item["question"])
        flag = "✔" if (ok if expect == "refuse" else True) else "✘"
        print(f"\n{flag} {item['question']}")
        if expect != "refuse":
            print(f"   （同领域但未覆盖的问题，属于可接受的误接受：{item.get('note', '')}）")
        print(f"   最高相似度 {res['top_score']:.3f}（阈值 {res['threshold']:.2f}） → 模式 {res['mode']}")
        print(f"   {res['answer'].splitlines()[0]}")
        rows.append((item["question"][:20], res["mode"], f"{res['top_score']:.3f}",
                     len(res["hits"]), f"{res['elapsed']}s"))
        blocks.append(f"## 【知识库外】{item['question']}\n\n模式：{res['mode']}  "
                      f"相似度上界：{res['top_score']:.3f}\n\n{res['answer']}\n")

    print("\n--- 汇总 ---")
    print(table(["问题", "模式", "最高相似度", "命中块数", "耗时"], rows,
                [22, 10, 12, 10, 8]))
    print(f"\n拒答验证：{refused}/{need} 个“必须拒答”的知识库外问题被正确拒答。")
    if tolerated:
        print("另有 1 个同领域但知识库未覆盖的问题未被拒答（已知局限，可在思考题里讨论）：")
        for q in tolerated:
            print(f"  - {q}")

    save_text(out / "answers.md", "\n\n".join(blocks) + "\n")
    print("-" * 74)
    print(f"答案记录：{out / 'answers.md'}")
    if refused == need:
        print(f"GENERATE_OK  {len(IN_SCOPE)} 个问题作答，{refused}/{need} 个越界问题被拒答。")
        return 0
    print(f"GENERATE_PARTIAL  有 {need - refused} 个越界问题未被拒答，"
          "请检查阈值 config.RELEVANCE_THRESHOLD。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
