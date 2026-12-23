"""Validate the SmallCNN comparison before plotting."""
import unittest
from copy import deepcopy

from assignments.HW03.code.compare_runs import matched_rows


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(initial_sha256="abc", train_sha256="def", test_sha256="ijk",
                         order_sha256=["lmn"], seed=1, device="cpu", threads=1,
                         torch="a", torchvision="b", exit_code=0,
                         config=dict(use_augment=False, epochs=1, lr=0.01),
                         history=[dict(epoch=1, train_acc=0.6, test_acc=0.5)])
        self.aug = deepcopy(self.base)
        self.aug["config"]["use_augment"] = True
        self.aug["history"][0]["test_acc"] = 0.44

    def test_delta_is_augmented_minus_baseline_in_percentage_points(self):
        self.assertEqual(list(matched_rows(self.base, self.aug)),
                         [[1, 60, 50, 60, 44, -6]])

    def test_rejects_changed_order_and_initial_weights(self):
        for key in ("order_sha256", "initial_sha256", "test_sha256", "train_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(matched_rows(self.base, dict(self.aug, **{key: "other"})))

    def test_rejects_another_learning_rate(self):
        self.aug["config"]["lr"] = 0.1
        with self.assertRaises(ValueError):
            list(matched_rows(self.base, self.aug))

    def test_rejects_missing_epoch(self):
        self.aug["history"] = []
        with self.assertRaises(ValueError):
            list(matched_rows(self.base, self.aug))
