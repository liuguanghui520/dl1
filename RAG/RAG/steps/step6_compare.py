"""Keep question and template fixed while increasing the candidate limit."""
import csv
from ragcore import prompt
from ragcore.pipeline import RagPipeline
from steps._util import banner
from steps.step6_prompt import QUESTIONS


def main():
    out = banner("step6_compare", "Step 6  K=5 与 K=10 的提示词预算")
    pipe = RagPipeline(backend="bge")
    kb = pipe.store.find_kb("课程知识库")["name"]
    with (out / "costs.csv").open("x", encoding="utf-8-sig", newline="") as table, (
        out / "contexts.txt").open("x", encoding="utf-8") as contexts:
        writer = csv.writer(table)
        writer.writerow(["question", "template", "k", "system", "user", "total", "tokens"])
        for i, q in enumerate(QUESTIONS, 1):
            base = {}
            for k in (5, 10):
                hits = pipe.search(q, kb, top_k=k)["hits"]
                assert len(hits) == k and max(len(h["content"]) for h in hits) <= 500
                context = prompt.format_context(hits)
                contexts.write(f"Q{i} K={k} {q}\n{context}\n\n")
                if k == 5:
                    print(f"Q{i} {q}")
                    for line in context.splitlines():
                        if line.startswith("[来源"):
                            print(line)
                for name in ("strict", "brief", "compare"):
                    stats = prompt.prompt_stats(prompt.build_prompt(q, hits, name))
                    total = stats["total_chars"]
                    writer.writerow([q, name, k, stats["system_chars"], stats["user_chars"],
                                     total, stats["approx_tokens"]])
                    if k == 5:
                        base[name] = total
                    else:
                        print(f"Q{i} {name:7} {base[name]} → {total}  增加 {total-base[name]} 字")
    print("COST_OK")


if __name__ == "__main__":
    main()
