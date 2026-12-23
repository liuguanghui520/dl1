"""Explain rank changes by tracing each chunk's votes, without changing the index."""
import csv
from ragcore.evaluate import load_qa
from ragcore.pipeline import RagPipeline
from ragcore.hybrid import RRF_K, CANDIDATES
from steps._util import banner


def main():
    out = banner("step5_trace", "Step 5  融合名次复核")
    pipe = RagPipeline(backend="bge")
    r = pipe.retriever(pipe.store.find_kb("课程知识库")["name"])
    with (out / "trace.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "source", "chunk", "vector", "bm25", "rrf", "score"])
        for item in load_qa():
            if item["id"] not in {"q01", "q03", "q17"}:
                continue
            def order(mode):
                hits = r.retrieve(item["question"], CANDIDATES, mode=mode)
                return {(h["source"], h["chunk_index"]): h["rank"] for h in hits}
            vector, lexical = order("vector"), order("bm25")
            fused = r.retrieve(item["question"], 2*CANDIDATES, mode="rrf")
            assert {(h["source"], h["chunk_index"]) for h in fused} == vector.keys() | lexical.keys()
            print(item["id"], "目标文件中的块，名次依次为向量、BM25、融合")
            for h in fused:
                key = h["source"], h["chunk_index"]
                ranks = [vector.get(key, 0), lexical.get(key, 0)]
                score = sum(1 / (RRF_K + rank) for rank in ranks if rank)
                assert abs(h["score"] - score) < 1e-12
                writer.writerow([item["id"], *key, *ranks, h["rank"], score])
                if key[0] == item["source"]:
                    print(f"  块 {key[1]}   {ranks[0] or '-'}   {ranks[1] or '-'}   {h['rank']}   {score:.5f}")
    print("TRACE_OK")


if __name__ == "__main__":
    main()
