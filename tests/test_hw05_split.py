"""Check the TextLab split and its row-level audit trail without running training."""

from collections import Counter
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


HW = Path(__file__).resolve().parents[1] / "assignments" / "HW05"
TRAIN = {"科技": 96, "财经": 92, "体育": 96, "娱乐": 97, "社会": 99}
TEST = {"科技": 24, "财经": 23, "体育": 24, "娱乐": 24, "社会": 25}


class TextLabSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the script's import path and thread limits local to these tests.
        with patch.dict(os.environ), patch.object(sys, "path", [str(HW / "code"), *sys.path]), \
                patch.dict(sys.modules):
            sys.modules.pop("lab", None)
            sys.modules.pop("split", None)
            import split

        cls.split = split
        cls.data = split.corpus.load_jsonl(split.paths.CORPUS_FILE)
        cls.spec = json.loads((HW / "results" / "split.json").read_text(encoding="utf-8"))

    def test_both_partitions_preserve_all_rows_and_class_counts(self):
        self.assertEqual(len(self.data), 600)
        self.assertEqual(len(set(self.data.texts)), 574)
        self.assertEqual(self.spec["index_base"], 0)
        for prefix in ("original_", ""):
            with self.subTest(prefix=prefix):
                train, test = self.spec[prefix + "train"], self.spec[prefix + "test"]
                self.assertEqual((len(train), len(test)), (480, 120))
                self.assertEqual(sorted(train + test), list(range(600)))
                self.assertEqual(Counter(self.data.labels[i] for i in train), TRAIN)
                self.assertEqual(Counter(self.data.labels[i] for i in test), TEST)

    def test_original_indices_and_overlap_match_teaching_split(self):
        self.assertEqual(self.spec["seed"], 42)
        indexed = self.split.corpus.CorpusData(list(range(600)), self.data.labels)
        train, test = self.split.corpus.split_train_test(indexed, seed=42)
        self.assertEqual(train.texts, self.spec["original_train"])
        self.assertEqual(test.texts, self.spec["original_test"])
        shared = {self.data.texts[i] for i in train.texts} & {
            self.data.texts[i] for i in test.texts
        }
        self.assertEqual(len(shared), 11)
        self.assertEqual(sorted(shared), self.spec["overlap"])
        self.assertEqual(sum(self.data.texts[i] in shared for i in test.texts), 12)

    def test_same_class_swaps_reconstruct_the_frozen_indices(self):
        train = self.spec["original_train"].copy()
        test = self.spec["original_test"].copy()
        counts = Counter(self.data.texts)
        swaps = self.spec["test_train_swaps"]
        self.assertEqual(len(swaps), 12)
        for old_test, old_train in swaps:
            self.assertIn(self.data.texts[old_test], self.spec["overlap"])
            self.assertEqual(counts[self.data.texts[old_train]], 1)
            self.assertEqual(self.data.labels[old_train], self.data.labels[old_test])
            train[train.index(old_train)] = old_test
            test[test.index(old_test)] = old_train
        self.assertEqual(train, self.spec["train"])
        self.assertEqual(test, self.spec["test"])

    def test_frozen_split_returns_disjoint_titles_in_recorded_order(self):
        train, test = self.split.frozen_split(self.data)
        self.assertTrue(set(train.texts).isdisjoint(test.texts))
        self.assertEqual((len(set(train.texts)), len(set(test.texts))), (454, 120))
        for part, key in ((train, "train"), (test, "test")):
            indices = self.spec[key]
            self.assertEqual(part.texts, [self.data.texts[i] for i in indices])
            self.assertEqual(part.labels, [self.data.labels[i] for i in indices])

    def test_changed_corpus_or_manifest_is_rejected(self):
        changed = self.split.corpus.CorpusData(self.data.texts.copy(), self.data.labels.copy())
        changed.texts[0] += "（变更）"
        with self.assertRaises(ValueError):
            self.split.frozen_split(changed)
        edited = dict(self.spec, test=list(reversed(self.spec["test"])))
        with patch.object(self.split, "FILE") as manifest:
            manifest.read_text.return_value = json.dumps(edited)
            with self.assertRaises(ValueError):
                self.split.frozen_split(self.data)


if __name__ == "__main__":
    unittest.main()
