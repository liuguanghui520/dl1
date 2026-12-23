"""第三题离线测试。只用合成样本和测试种子。"""

import io
import unittest
from unittest.mock import patch

import torch
from torch import nn

from assignments.HW01.code import train_activations as experiment


class ActivationTests(unittest.TestCase):
    def test_seed_input_accepts_leading_zero_and_rejects_invalid_values(self):
        with patch('sys.stdin', io.StringIO('03\n')):
            self.assertEqual(experiment.read_seed(), 3)
        for value in ('', '\n', '1', '-1', '001', '2x'):
            with self.subTest(value=value), patch('sys.stdin', io.StringIO(value)):
                with self.assertRaises(SystemExit):
                    experiment.read_seed()

    def test_same_initial_parameters_are_independent_and_reproducible(self):
        sigmoid, relu = experiment.make_models(1234)
        repeat, _ = experiment.make_models(1234)
        self.assertIsInstance(sigmoid[1], nn.Sigmoid)
        self.assertIsInstance(relu[1], nn.ReLU)
        self.assertEqual([tuple(p.shape) for p in sigmoid.parameters()],
                         [(128, 784), (128,), (10, 128), (10,)])
        for a, b, c in zip(sigmoid.parameters(), relu.parameters(), repeat.parameters(),
                           strict=True):
            self.assertTrue(torch.equal(a, b) and torch.equal(a, c))
            self.assertNotEqual(a.data_ptr(), b.data_ptr())

    def test_shared_shuffle_and_sample_weighted_pre_update_loss(self):
        # 129 行独热向量可还原样本编号，最后一批只有一行。
        n = 129
        images = torch.eye(n, 784)
        labels = torch.arange(n) % 10
        models = experiment.make_models(1234)
        optimizers = [torch.optim.Adam(m.parameters(), lr=0.001) for m in models]
        calls = []

        def record(model, inputs, output):
            ids = inputs[0].argmax(dim=1)
            calls.append((model, ids, output.detach()))

        for model in models:
            model.register_forward_hook(record)
        generator = torch.Generator().manual_seed(5678)
        losses = experiment.train_epoch(images, labels, models, optimizers, generator)
        self.assertEqual(losses[2], n)
        self.assertEqual([call[0] for call in calls], list(models) * 2)
        expected_order = torch.randperm(n, generator=torch.Generator().manual_seed(5678))
        for i in range(2):
            batches = calls[i::2]
            self.assertEqual([len(ids) for _, ids, _ in batches], [128, 1])
            ids = torch.cat([b[1] for b in batches])
            self.assertTrue(torch.equal(ids, expected_order))
            # 独立地合并所有更新前的输出，逐样本求负对数似然后取均值。
            logits = torch.cat([b[2] for b in batches]).double()
            expected = -logits.log_softmax(dim=1)[torch.arange(n), labels[ids]].mean()
            self.assertAlmostEqual(losses[i], expected.item(), delta=1e-6)


if __name__ == '__main__':
    unittest.main()
