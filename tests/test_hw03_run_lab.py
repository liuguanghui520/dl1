"""HW03 的对照试验检查。只迭代小样本，不训练模型或读取课程数据。"""
import hashlib
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import torch

from assignments.HW03.code import run_lab as lab


class TinyDataset:
    def __init__(self, draws):
        self.transform = lambda i: (i, torch.rand(draws))

    def __len__(self):
        return 17

    def __getitem__(self, index):
        return self.transform(index)


class RunLabTests(unittest.TestCase):
    def test_transform_advances_private_stream_without_changing_global_rng(self):
        tf = lab.SeparateTransform(lambda _: torch.rand(3))
        before = torch.get_rng_state()
        reference = torch.Generator().manual_seed(lab.SEED + 2)
        for _ in range(2):
            torch.testing.assert_close(tf(None), torch.rand(3, generator=reference))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_logged_order_matches_batches_with_and_without_augmentation(self):
        def read_batches(_, loader):
            return [int(i) for indices, _ in loader for i in indices]

        def observe(draws):
            result = {}
            with torch.random.fork_rng(devices=[]), ExitStack() as stack:
                stack.enter_context(patch.object(lab.trainer, "train_one_epoch", read_batches))
                lab.observe_training(stack, result)
                loader, _, train, test = lab.dataset.build_loaders(
                    TinyDataset(draws), TinyDataset(0), train_size=11, test_size=7, batch_size=4)
                self.assertEqual(result["train_sha256"], lab.digest(train.indices))
                self.assertEqual(result["test_sha256"], lab.digest(test.indices))
                for _ in range(2):
                    seen = lab.trainer.train_one_epoch(None, loader)
                    self.assertCountEqual(seen, train.indices)
                    positions = [train.indices.index(i) for i in seen]
                    self.assertEqual(result["order_sha256"][-1], lab.digest(positions))
            return result

        base, augmented = observe(0), observe(5)
        self.assertEqual(base, augmented)
        self.assertNotEqual(*base["order_sha256"])

    def test_keeps_metrics_and_weight_digest_but_omits_callbacks(self):
        weights = Mock()
        weights.read_bytes.return_value = b"example weights"
        history = [{"epoch": 1, "test_acc": 0.25}]
        run = lab.trainer.TrainResult(True, history=history, num_params=3, model_path=weights)
        result = {}
        with ExitStack() as stack:
            stack.enter_context(patch.object(lab.trainer, "train_model", return_value=run))
            stack.enter_context(patch("builtins.print"))
            lab.observe_training(stack, result)
            returned = lab.trainer.train_model(cb={"log": print}, epochs=1, use_augment=True)
        self.assertIs(returned, run)
        self.assertEqual(result["history"], history)
        self.assertEqual(result["parameter_count"], 3)
        self.assertEqual(result["config"], {"epochs": 1, "use_augment": True})
        self.assertEqual(result["weight_sha256"], hashlib.sha256(b"example weights").hexdigest())


if __name__ == "__main__":
    unittest.main()
