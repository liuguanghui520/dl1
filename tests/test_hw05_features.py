"""Audit the frozen HW05 feature comparison without fitting either model."""

from collections import Counter
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


HW = Path(__file__).resolve().parents[1] / "assignments" / "HW05"


def read_result(name):
    return json.loads((HW / "results" / f"{name}.json").read_text(encoding="utf-8"))


def macro_f1(gold, predicted):
    """Recompute each class F1 directly from its true and predicted counts."""
    true = Counter(gold)
    guesses = Counter(predicted)
    hits = Counter(y for y, p in zip(gold, predicted, strict=True) if y == p)
    return sum(2 * hits[y] / (true[y] + guesses[y]) for y in true) / len(true)


class TinyVectors:
    vector_size = 2
    vectors = {"甲": [3, 0], "乙": [0, 6]}

    def __contains__(self, word):
        return word in self.vectors

    def __getitem__(self, words):
        return np.array([self.vectors[w] for w in words])


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch.dict(os.environ),
            patch.object(sys, "path", [str(HW / "code"), *sys.path]),
            patch.dict(sys.modules),
        ):
            for name in ("lab", "split", "features"):
                sys.modules.pop(name, None)
            import features
            from textlab.core import segment

        cls.features, cls.segment = features, segment
        cls.result = read_result("features")
        cls.split = read_result("split")
        cls.metrics = read_result("metrics")
        cls.svm = next(s for s in cls.metrics["scores"] if s["model"] == "svm")
        cls.corpus = features.corpus.load_jsonl(features.paths.CORPUS_FILE)
        cls.gold = [cls.corpus.labels[i] for i in cls.split["test"]]

    def test_mean_skips_unknown_tokens_and_counts_repeated_known_words(self):
        matrix, stats = self.features.means([["甲", "未知", "乙", "甲"]], TinyVectors())
        np.testing.assert_array_equal(matrix, [[2, 2]])
        self.assertEqual(stats, {"known": 3, "tokens": 4, "all_oov": 0})

    def test_empty_and_unknown_only_sentences_return_zero_vectors(self):
        matrix, stats = self.features.means([[], ["丙", "丁"], ["乙"]], TinyVectors())
        np.testing.assert_array_equal(matrix, [[0, 0], [0, 0], [0, 6]])
        self.assertEqual(stats, {"known": 1, "tokens": 3, "all_oov": 2})

    def test_scores_use_the_same_test_rows_and_match_independent_counts(self):
        self.assertEqual(self.result["rows"], self.split["test"])
        self.assertEqual(self.metrics["rows"], self.split["test"])
        self.assertEqual(self.metrics["labels"], self.gold)
        self.assertEqual(len(self.gold), 120)
        self.assertEqual(set(self.gold), set(self.metrics["classes"]))
        tfidf = macro_f1(self.gold, self.svm["predictions"])
        w2v = macro_f1(self.gold, self.result["predictions"])
        self.assertAlmostEqual(tfidf, self.svm["macro_f1"], places=12)
        self.assertAlmostEqual(tfidf, self.result["tfidf_macro_f1"], places=12)
        self.assertAlmostEqual(w2v, self.result["w2v_macro_f1"], places=12)
        self.assertAlmostEqual(w2v - tfidf, self.result["delta"], places=12)

    def test_error_rows_preserve_both_wrong_labels_even_when_scores_tie(self):
        errors = []
        for i, y, a, b in zip(
            self.split["test"], self.gold, self.svm["predictions"],
            self.result["predictions"], strict=True,
        ):
            if y != a or y != b:
                errors.append(dict(row=i + 1, text=self.corpus.texts[i], gold=y,
                                   tfidf=a, word2vec=b))
        self.assertEqual(errors, self.result["errors"])
        for key in ("tfidf", "word2vec"):
            self.assertEqual({e["row"] for e in errors if e[key] != e["gold"]}, {77, 347, 514})
        differences = {e["row"] for e in errors if e["tfidf"] != e["word2vec"]}
        self.assertEqual(differences, {77, 514})

    def test_training_vocabulary_explains_recorded_token_coverage(self):
        # A fresh in-memory dictionary excludes prior user words and avoids cache writes.
        tok = self.segment.jieba.Tokenizer()
        tok.FREQ, tok.total = tok.gen_pfdict(tok.get_dict_file())
        tok.initialized = True
        with patch.object(self.segment.jieba, "cut", tok.cut):
            tokens = self.segment.tokenize_many(self.corpus.texts)
        tokens = [[word.lower() for word in words] for words in tokens]
        vocab = {w for i in self.split["train"] for w in tokens[i]}
        test_words = {w for i in self.split["test"] for w in tokens[i]}
        self.assertEqual(self.result["vocabulary_size"], len(vocab))
        self.assertEqual(self.result["unseen"], sorted(test_words - vocab))
        for name in ("train", "test"):
            sentences = [tokens[i] for i in self.split[name]]
            counts = Counter(w for words in sentences for w in words)
            stats = dict(known=sum(counts[w] for w in vocab), tokens=counts.total(),
                         all_oov=sum(vocab.isdisjoint(words) for words in sentences))
            self.assertEqual(stats, self.result[name])


if __name__ == "__main__":
    unittest.main()
