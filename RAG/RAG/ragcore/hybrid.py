"""Step 5 的两种可选检索模式。仅对名次做融合，不混用三种分数。"""
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

CANDIDATES = 10
RRF_K = 60
K1, B, EPSILON = 1.5, 0.75, 0.25
_TERMS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文取连续二元组，英文数字合成小写词，不跨标点。"""
    tokens = []
    for word in _TERMS.findall(text.lower()):
        if word.isascii():
            tokens.append(word)
        else:
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


def _key(row):
    return row["doc_id"], row["chunk_index"]


def _rank(rows, top_k):
    """同分按块键升序。输出剔除原向量距离，以免误读为余弦分。"""
    result = []
    seen = set()
    for row in sorted(rows, key=lambda h: (-h["score"], _key(h))):
        key = _key(row)
        if key not in seen:
            seen.add(key)
            hit = {k: row[k] for k in ("source", "chunk_index", "doc_id", "content", "score")}
            result.append(dict(hit, rank=len(result) + 1))
            if len(result) == top_k:
                break
    return result


def _bm25(store, kb, query, top_k):
    terms = tokenize(query)
    count = store.kb_meta(kb)["chunk_count"]
    if not terms or not count:
        return []
    # 课程库很小，按当次库内容建索引，避免增量更新后复用旧分块。
    chunks = store.get_chunks(kb, limit=count)
    unique = {_key(chunk): chunk for chunk in chunks}
    rows = [unique[key] for key in sorted(unique)]
    corpus = [tokenize(row["content"]) for row in rows]
    if not any(corpus):
        return []
    model = BM25Okapi(corpus, k1=K1, b=B, epsilon=EPSILON)
    wanted = set(terms)
    # 无共同词的块不能凭同分顺序获得融合票。
    candidates = (
        dict(row, score=float(score))
        for row, words, score in zip(rows, corpus, model.get_scores(terms))
        if not wanted.isdisjoint(words)
    )
    return _rank(candidates, top_k)


def alternative(retriever, query: str, top_k: int, mode: str) -> list[dict]:
    """供 Retriever.retrieve 的 bm25 / rrf 分支调用，默认向量分支保持原样。"""
    if mode not in ("bm25", "rrf"):
        raise ValueError(f"未知检索模式 {mode}")
    query = (query or "").strip()
    if not query or top_k <= 0:
        return []
    if mode == "bm25":
        return _bm25(retriever.store, retriever.kb, query, top_k)

    lexical = _bm25(retriever.store, retriever.kb, query, CANDIDATES)
    vector = _rank(retriever.retrieve(query, top_k=CANDIDATES), CANDIDATES)
    scores = defaultdict(float)
    blocks = {}
    for hit in vector + lexical:
        key = _key(hit)
        scores[key] += 1.0 / (RRF_K + hit["rank"])
        blocks[key] = hit
    return _rank((dict(hit, score=scores[k]) for k, hit in blocks.items()), top_k)
