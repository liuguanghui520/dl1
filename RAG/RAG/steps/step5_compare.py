"""Count off-source chunks, audit gold-source ranks and test fixed paraphrases."""
import csv

from ragcore.evaluate import load_qa
from ragcore.pipeline import RagPipeline
from steps._util import banner

QUERIES = {
    "q01": "RAG 如何利用可更新的外部知识库解决训练数据时间截止和答案出处无法追溯的问题？",
    "q03": "RAG 检索失败有哪些原因？切分不合理或问法与原文措辞不同该怎么改进？",
    "q10": "模型评估指标中的 mAP@0.5 与 mAP@0.5:0.95 对 IoU 阈值的取法有什么区别？",
    "q17": "知识卡片中 Chunk（文本块）的大小有哪些常见误区？块越大越好吗？",
}


def rank(rows, target):
    return next((pos for pos, row in enumerate(rows, 1) if row["source"] == target), 0)


def main():
    out = banner("step5_compare", "Step 5  非标注来源块数与查询改写")
    pipe = RagPipeline(backend="bge")
    key = pipe.store.find_kb("课程知识库")["name"]
    qa = load_qa()
    print(key, "正题数", len(qa))
    with (out / "candidates.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "k", "position", "source", "chunk", "score", "gold_match"])
        for k in [1, 3, 5, 10]:
            correct = off_source = 0
            for item in qa:
                rows = pipe.search(item["question"], key, top_k=k)["hits"]
                assert len(rows) == k
                correct += bool(rank(rows, item["source"]))
                for pos, row in enumerate(rows, 1):
                    match = row["source"] == item["source"]
                    off_source += not match
                    writer.writerow([item["id"], k, pos, row["source"], row["chunk_index"], row["score"], match])
            print(f"K={k:2d}  命中 {correct}/17  非标注来源 {off_source}/{len(qa)*k} 块")
    with (out / "paraphrases.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "gold", "first_rank_at_5", "top1", "score"])
        for item in qa:
            if item["id"] not in QUERIES:
                continue
            positions = []
            for query in (item["question"], QUERIES[item["id"]]):
                rows = pipe.search(query, key, top_k=5)["hits"]
                pos = rank(rows, item["source"])
                positions.append(pos or "未命中")
                writer.writerow([item["id"], query, item["source"], pos, rows[0]["source"], rows[0]["score"]])
            print(item["id"], "K=5 改写前后", *positions)
    print("COMPARE_OK")


if __name__ == "__main__":
    main()
