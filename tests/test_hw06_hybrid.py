"""仓库根运行 python -B -m unittest discover -s tests -p test_hw06_hybrid.py。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from RAG.RAG.ragcore.hybrid import alternative, tokenize
from RAG.RAG.steps.step5_hybrid import compare, first_rank, metrics


def block(doc, index, content):
    return dict(doc_id=doc, source=doc + ".md", chunk_index=index, content=content)


def fixture(chunks, vector=()):
    store = Mock()
    store.kb_meta.return_value = {"chunk_count": len(chunks)}
    store.get_chunks.return_value = chunks
    return SimpleNamespace(kb="tiny", store=store, retrieve=Mock(return_value=vector))


class HybridTests(unittest.TestCase):
    def test_bigrams_stop_at_punctuation_and_alphanumeric_words(self):
        self.assertEqual(tokenize("向量库，检索 LoRA-7B 的 RAG"), ["向量", "量库", "检索", "lora", "7b", "rag"])

    def test_bm25_returns_distinct_matching_blocks_even_with_one_source(self):
        a, b = block("doc", 1, "向量"), block("doc", 0, "向量")
        others = [block("else", i, "切分") for i in range(3)]
        retriever = fixture([a, a, b, *others])
        hits = alternative(retriever, "向量", 5, "bm25")
        self.assertEqual([(h["rank"], h["chunk_index"]) for h in hits], [(1, 0), (2, 1)])
        self.assertGreater(hits[0]["score"], 0)
        self.assertEqual(alternative(retriever, "数据库", 5, "bm25"), [])
        retriever.retrieve.assert_not_called()
        self.assertNotIn("rank", a)

    def test_rrf_adds_one_vote_per_route_and_breaks_ties_by_key(self):
        a, b = block("a", 0, "LoRA LoRA"), block("b", 0, "LoRA 微调")
        others = [block("else", i, "切分") for i in range(3)]
        vector = [dict(b, score=.9), dict(b, score=.9), dict(a, score=.6)]
        retriever = fixture([b, a, *others], vector)
        hits = alternative(retriever, "lora", 5, "rrf")
        retriever.retrieve.assert_called_once_with("lora", top_k=10)
        self.assertEqual([h["doc_id"] for h in hits], ["a", "b"])
        for hit in hits:
            self.assertAlmostEqual(hit["score"], 1 / 61 + 1 / 62)
        self.assertEqual(len(alternative(retriever, "lora", 1, "rrf")), 1)
        self.assertNotIn("rank", vector[0])

    def test_rrf_handles_missing_terms_and_limits_candidates(self):
        vector = [dict(block("doc", i, "无关"), score=.9) for i in reversed(range(11))]
        hits = alternative(fixture(vector, vector), "RAG", 20, "rrf")
        self.assertEqual([h["chunk_index"] for h in hits], list(range(10)))
        self.assertAlmostEqual(hits[-1]["score"], 1 / 70)

    def test_empty_inputs_return_no_blocks(self):
        for mode in ("bm25", "rrf"):
            self.assertEqual(alternative(fixture([]), "test", 5, mode), [])
            self.assertEqual(alternative(fixture([]), " ", 5, mode), [])
            self.assertEqual(alternative(fixture([]), "test", 0, mode), [])
        self.assertEqual(alternative(fixture([block("a", 0, "？！")]), "test", 5, "bm25"), [])

    def test_vector_baseline_uses_default_route(self):
        qa = [dict(id="q", question="RAG", source="a.md")]
        retriever = fixture([], [block("a", 0, "RAG")])
        result = compare(retriever, qa)[0]
        self.assertEqual(retriever.retrieve.call_args_list[0].kwargs, {"top_k": 5})
        self.assertEqual([result[k] for k in ("vector", "bm25", "rrf")], [1, 1, 1])

    def test_first_matching_source_inside_five_and_zero_credit_on_miss(self):
        gold, other = {"source": "gold"}, {"source": "other"}
        self.assertEqual(first_rank([other, other, gold, gold], "gold"), 3)
        self.assertEqual(first_rank([other] * 5 + [gold], "gold"), 0)
        r1, r3, r5, mrr = metrics([1, 3, 5, 0])
        self.assertEqual((r1, r3, r5), (0.25, 0.5, 0.75))
        self.assertAlmostEqual(mrr, (1 + 1 / 3 + 1 / 5) / 4)


if __name__ == "__main__":
    unittest.main()
