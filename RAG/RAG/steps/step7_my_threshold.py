"""Independent decision rule, evaluated on frozen top-5 lists from the HW06 store."""
import csv
import re


def accepts(scores, threshold):
    """One sufficiently relevant passage suffices. No passage means refusal."""
    return any(score >= threshold for score in scores)


def audit_sources(out, pipe, kb, questions, answers_path):
    """Locate each extracted sentence within its actual top-five passages."""
    answers = answers_path.read_text(encoding="utf-8")
    with (out / "citations.csv").open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["question", "sentence", "printed_ids", "support_ids", "extra_ids"])
        for q in questions:
            result = pipe.ask(q, kb, gen_mode="offline", top_k=5)
            assert result["mode"] == "offline" and result["answer"] in answers
            total = supported = extra = 0
            for line in result["answer"].splitlines():
                if not line.startswith("- "):
                    continue
                text, labels = line[2:].rsplit("（", 1)
                ids = set(map(int, re.findall(r"来源(\d+)", labels)))
                found = {i for i, h in enumerate(result["hits"], 1) if text in h["content"]}
                writer.writerow([q, text, sorted(ids), sorted(found), sorted(ids-found)])
                total += 1
                supported += bool(ids & found)
                extra += bool(ids-found)
            assert total and total == supported
            print(q, f"原文可定位 {supported}/{total}  含多余编号 {extra}/{total}")


def main():
    from steps._util import banner
    from steps.step7_generate import IN_SCOPE, load_out_of_scope
    from ragcore.evaluate import load_qa
    from ragcore.pipeline import RagPipeline

    out = banner("step7_my_threshold", "Step 7  独立阈值与逐句引用核对")
    pipe = RagPipeline(backend="bge")
    kb = pipe.store.find_kb("课程知识库")["name"]
    retriever = pipe.retriever(kb)
    items = load_qa() + load_out_of_scope()
    fixed = [(item, retriever.retrieve(item["question"], top_k=5)) for item in items]
    assert len({item["id"] for item in items}) == 23
    print("集合", kb, "K=5  每题只取一次候选，三组阈值共用")
    with (out / "decisions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "id", "question", "group", "score", "accept", "reference"])
        for threshold in (0.20, 0.42, 0.60):
            rejected = {"positive": [], "refuse": [], "tolerate": []}
            for item, hits in fixed:
                scores = [h["score"] for h in hits]
                decision = accepts(scores, threshold)
                reference = retriever.is_confident(hits, threshold)
                group = item.get("expect", "positive")
                writer.writerow([threshold, item["id"], item["question"], group,
                                 max(scores, default=0), decision, reference])
                assert decision == reference
                if not decision:
                    rejected[group].append(item["id"])
            print(f"阈值 {threshold:.2f}  远域拒答 {len(rejected['refuse'])}/5  "
                  f"库内误拒 {len(rejected['positive'])}/17  GIL "
                  f"{'拒答' if rejected['tolerate'] else '接受'}")
            if rejected["positive"]:
                print("误拒 ID", *rejected["positive"])
    print("THRESHOLD_OK  69/69 与参考判定一致")
    audit_sources(out, pipe, kb, IN_SCOPE,
                  out.parents[3] / "answer/output/steps/step7_generate/answers.md")


if __name__ == "__main__":
    main()
