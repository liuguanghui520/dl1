"""Compare the original TF-IDF SVM with mean vectors fitted on training data only."""
import json
import os
from itertools import chain

from lab import HW, corpus, paths, setup
from split import FILE, frozen_split, SEED

CONFIG = dict(vector_size=64, window=5, sg=1, epochs=30, negative=5,
              min_count=1, workers=1, seed=SEED)


def means(sequences, keyed_vectors):
    import numpy as np

    matrix = np.zeros((len(sequences), keyed_vectors.vector_size), dtype=np.float64)
    seen = total = empty = 0
    for i, sequence in enumerate(sequences):
        kept = [word for word in sequence if word in keyed_vectors]
        total += len(sequence)
        seen += len(kept)
        if kept:
            matrix[i] = keyed_vectors[kept].mean(axis=0)
        else:
            empty += 1
    return matrix, dict(known=seen, tokens=total, all_oov=empty)


def main():
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise SystemExit("请先设置 PYTHONHASHSEED=42")
    setup()
    import numpy as np
    import gensim
    import sklearn
    from gensim.models import Word2Vec
    from sklearn.base import clone
    from sklearn.metrics import f1_score
    from textlab.core import trainer, segment

    train, test = frozen_split(corpus.load_jsonl(paths.CORPUS_FILE))
    spec = json.loads(FILE.read_text(encoding="utf-8"))
    baseline = trainer.load_model(paths.model_path("svm"))
    # Match the original vectorizer's token pattern and built-in lowercase transform.
    def tokenize(texts):
        return [[s.lower() for s in segment.tokenize(t).tokens] for t in texts]

    tokens_train = tokenize(train.texts)
    original = baseline.vectorizer
    check = clone(original).fit([" ".join(t) for t in tokens_train])
    assert check.vocabulary_ == original.vocabulary_
    np.testing.assert_allclose(check.idf_, original.idf_)
    embedding = Word2Vec(sentences=tokens_train, **CONFIG)
    train_words = set(chain.from_iterable(tokens_train))
    assert set(embedding.wv.key_to_index) == train_words
    x_train, train_stats = means(tokens_train, embedding.wv)
    model = clone(baseline.clf)
    assert model.get_params() == baseline.clf.get_params()
    np.random.seed(SEED)
    model.fit(x_train, [paths.CLASSES.index(y) for y in train.labels])

    tokens_test = tokenize(test.texts)
    x_test, test_stats = means(tokens_test, embedding.wv)
    unseen = sorted(set(chain.from_iterable(tokens_test)) - train_words)
    pred = [paths.CLASSES[i] for i in model.predict(x_test)]
    ref = baseline.predict(test.texts)
    metrics = json.loads((HW / "results" / "metrics.json").read_text(encoding="utf-8"))
    assert ref == next(s["predictions"] for s in metrics["scores"] if s["model"] == "svm")
    tfidf, mean = (float(f1_score(test.labels, guesses, average="macro"))
                   for guesses in (ref, pred))
    errors = [dict(row=i+1, text=text, gold=y, tfidf=a, word2vec=b)
              for i, text, y, a, b in zip(spec["test"], test.texts, test.labels, ref, pred)
              if a != y or b != y]
    print(f"训练 {len(train)}，测试 {len(test)}，分组 seed=42，LinearSVC 参数一致")
    print("Skip-gram   64 维   窗口 5   min_count=1   30 轮   workers=1")
    print("训练词表", len(train_words), "  训练集重建 TF-IDF 词表及 IDF 一致")
    for name, stats in (("训练", train_stats), ("测试", test_stats)):
        print(name, f"命中 {stats['known']}/{stats['tokens']}  空向量 {stats['all_oov']}")
    print(f"宏 F1   TF-IDF {tfidf:.6f}    Word2Vec {mean:.6f}")
    print(f"差值（Word2Vec 减 TF-IDF）  {mean - tfidf:+.6f}")
    print("错误条数", sum(a != y for a, y in zip(ref, test.labels)), "/",
          sum(b != y for b, y in zip(pred, test.labels)))
    print("行号  原标签  TF-IDF / Word2Vec    标题节选")
    for e in [e for e in errors if e["tfidf"] != e["word2vec"]][:4]:
        print(e["row"], e["gold"], " ", e["tfidf"], "/", e["word2vec"], " ", e["text"])
    out = dict(word2vec=CONFIG, parameters=model.get_params(), gensim=gensim.__version__,
               sklearn=sklearn.__version__, vocabulary_size=len(train_words),
               train=train_stats, test=test_stats, unseen=unseen, rows=spec["test"],
               predictions=pred, tfidf_macro_f1=tfidf, w2v_macro_f1=mean,
               delta=mean - tfidf, errors=errors)
    (HW / "results" / "features.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
