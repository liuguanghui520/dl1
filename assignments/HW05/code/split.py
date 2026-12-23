"""Freeze row IDs after moving straddling groups to train, preserving class counts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from lab import HW, corpus, paths

FILE = HW / "results" / "split.json"
SEED = 42
ORIGINAL = corpus.split_train_test


def source_id(data):
    payload = json.dumps([data.texts, data.labels], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def take(data, ids):
    return corpus.CorpusData([data.texts[i] for i in ids], [data.labels[i] for i in ids])


def build(data):
    indexed = corpus.CorpusData(list(range(len(data))), data.labels)
    train, test = ORIGINAL(indexed, seed=SEED)
    a, b = train.texts.copy(), test.texts.copy()
    freqs = Counter(data.texts)
    overlap = {data.texts[i] for i in a} & {data.texts[j] for j in b}
    rng = random.Random(SEED)
    exchanges = []
    for pos, j in enumerate(b):
        if data.texts[j] not in overlap:
            continue
        candidates = [k for k, i in enumerate(a)
                      if data.labels[i] == data.labels[j] and freqs[data.texts[i]] == 1]
        k = rng.choice(candidates)
        exchanges.append([j, a[k]])
        a[k], b[pos] = j, a[k]
    assert sorted(a + b) == list(range(len(data)))
    assert not {data.texts[i] for i in a} & {data.texts[i] for i in b}
    assert Counter(data.labels[i] for i in b) == Counter(test.labels)
    return dict(seed=SEED, cleaned_sha256=source_id(data), index_base=0,
                original_train=train.texts, original_test=test.texts,
                overlap=sorted(overlap), test_train_swaps=exchanges, train=a, test=b)


def frozen_split(data):
    spec = json.loads(FILE.read_text(encoding="utf-8"))
    if spec != build(data):
        raise ValueError("语料或划分清单已改变，请核查")
    return take(data, spec["train"]), take(data, spec["test"])


def main():
    data = corpus.load_jsonl(paths.CORPUS_FILE)
    spec = build(data)
    assert (len(data), len(set(data.texts))) == (600, 574)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("x", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False)
    a, b = frozen_split(data)
    conflicts = sum(len({y for t, y in zip(data.texts, data.labels) if t == item}) > 1
                    for item in set(data.texts))
    print("seed=42 记录 / 不同标题 / 多标签标题", len(data), len(set(data.texts)), conflicts)
    print("原分层跨集标题", len(spec["overlap"]), "  同类交换", len(spec["test_train_swaps"]))
    print("调整后跨集标题", len(set(a.texts) & set(b.texts)), "  训练 / 测试", len(a), len(b))
    for c in paths.CLASSES:
        print(c, " 总计", data.labels.count(c), "  训练", a.labels.count(c), "  测试", b.labels.count(c))
    print("已保存 assignments/HW05/results/split.json")


if __name__ == "__main__":
    main()
