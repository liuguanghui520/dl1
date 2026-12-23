"""Grad-CAM 离线验证，不读模型文件或数据集。"""
import unittest

import numpy as np
import torch
from torch import nn

from assignments.HW03.code.gradcam import gradcam, select_examples


class GradCamTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(nn.Identity(), nn.AdaptiveAvgPool2d(1),
                                   nn.Flatten(), nn.Linear(2, 2, bias=False))
        with torch.no_grad():
            self.model[-1].weight.copy_(torch.tensor([[0., 0.], [2., -1.]]))
        self.x = torch.tensor([[[[2., 1.], [0., 3.]],
                                [[0., 3.], [2., 0.]]]], requires_grad=True)

    def test_uses_logit_gradients_then_zeros_negative_responses(self):
        grid, heat, score, prob = gradcam(self.model, self.model[0], self.x, 1)
        # 全局平均池化后两个通道的权重为 2/4 和 -1/4。
        np.testing.assert_allclose(grid, [[1, 0], [0, 1.5]])
        np.testing.assert_allclose(heat, [[2 / 3, 0], [0, 1]])
        self.assertAlmostEqual(score, 1.75)
        self.assertAlmostEqual(prob, 1 / (1 + np.exp(-score)), places=6)
        self.assertFalse(self.model[0]._forward_hooks)
        self.assertIsNone(self.model[-1].weight.grad)

    def test_zero_gradient_does_not_invent_a_hotspot(self):
        grid, heat, *_ = gradcam(self.model, self.model[0], self.x * 0, 0)
        np.testing.assert_array_equal(grid, np.zeros((2, 2)))
        np.testing.assert_array_equal(heat, np.zeros((2, 2)))

    def test_rejects_a_changed_prediction_and_releases_hook(self):
        with self.assertRaisesRegex(ValueError, "E05"):
            gradcam(self.model, self.model[0], self.x, 0)
        self.assertFalse(self.model[0]._forward_hooks)

    def test_upsamples_a_coarse_grid_to_input_size(self):
        model = nn.Sequential(nn.AvgPool2d(2), *self.model)
        grid, heat, *_ = gradcam(model, model[0], self.x, 1)
        self.assertEqual(grid.shape, (1, 1))
        np.testing.assert_array_equal(heat, np.ones((2, 2)))

    def test_selects_first_pair_for_most_frequent_confusion_with_control(self):
        rows = [(0, 1, 2), (1, 1, 1), (2, 2, 2), (3, 2, 3), (4, 2, 3),
                (5, 4, 3), (6, 4, 3), (7, 4, 3)]
        self.assertEqual(select_examples(rows), [rows[2], rows[3]])

    def test_reports_only_available_outcomes(self):
        self.assertEqual(select_examples([(4, 2, 2), (5, 3, 3)]), [(4, 2, 2)])
        self.assertEqual(select_examples([(2, 8, 1)]), [(2, 8, 1)])
        with self.assertRaises(ValueError):
            select_examples([])


if __name__ == "__main__":
    unittest.main()
