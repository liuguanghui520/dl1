"""HW02 第五题。测试仅使用小型网络，计时边界通过模拟时钟检查。"""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from assignments.HW02.code import gradient_timing as timing


class GradientTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        self.net = timing.TwoLayerNet(3, 4, 2, rng)
        self.x = rng.standard_normal((5, 3))
        self.t = np.array([0, 1, 0, 0, 1])
        self.initial = {k: v.copy() for k, v in self.net.params.items()}

    def assert_parameters_unchanged(self):
        for key, value in self.initial.items():
            np.testing.assert_array_equal(self.net.params[key], value)

    def test_gradients_match_for_every_weight_and_bias(self):
        with patch.object(self.net, "loss", wraps=self.net.loss) as loss:
            numerical = self.net.numerical_gradient(self.x, self.t)
        self.assertEqual(loss.call_count, 2 * (3 * 4 + 4 + 4 * 2 + 2))
        self.assert_parameters_unchanged()
        with patch.object(self.net, "_forward", wraps=self.net._forward) as forward:
            analytical = self.net.gradient(self.x, self.t)
        forward.assert_called_once_with(self.x)
        self.assert_parameters_unchanged()
        self.assertEqual(numerical.keys(), self.initial.keys())
        self.assertEqual(analytical.keys(), self.initial.keys())
        for key, value in self.initial.items():
            for grad in (numerical[key], analytical[key]):
                self.assertEqual(grad.shape, value.shape)
                self.assertEqual(grad.dtype, np.float64)
                self.assertTrue(np.isfinite(grad).all())
            np.testing.assert_allclose(numerical[key], analytical[key], atol=1e-8, rtol=0)

    def test_loss_uses_stable_mean_cross_entropy(self):
        self.net.params["W2"].fill(0)
        self.net.params["b2"][:] = [1000, -1000]
        self.assertAlmostEqual(self.net.loss(self.x, self.t), 800.0)

    def test_restores_parameter_if_loss_raises(self):
        with patch.object(self.net, "loss", side_effect=[1.0, ArithmeticError]):
            with self.assertRaises(ArithmeticError):
                self.net.numerical_gradient(self.x, self.t)
        self.assert_parameters_unchanged()

    def test_each_method_runs_once_on_same_batch_and_reports_ratio(self):
        out = StringIO()
        with (
            patch.object(timing.time, "time", side_effect=[1.0, 3.0, 4.0, 4.5]) as clock,
            patch.object(self.net, "numerical_gradient", wraps=self.net.numerical_gradient) as num,
            patch.object(self.net, "gradient", wraps=self.net.gradient) as bp,
            redirect_stdout(out),
        ):
            timing.compare_gradients(self.net, self.x, self.t)
        self.assertEqual(clock.call_count, 4)
        num.assert_called_once()
        bp.assert_called_once()
        for a, b in zip(num.call_args.args, bp.call_args.args):
            self.assertIs(a, b)
            self.assertFalse(a.flags.writeable)
        self.assertIn("Time ratio (numerical / backprop) = 4.000000x", out.getvalue())
        self.assertIn("PASS", out.getvalue())

    def test_nonpositive_duration_produces_no_ratio(self):
        out = StringIO()
        with (
            patch.object(timing.time, "time", side_effect=[1.0, 2.0, 3.0, 3.0]),
            redirect_stdout(out),
            self.assertRaisesRegex(RuntimeError, "Nonpositive"),
        ):
            timing.compare_gradients(self.net, self.x, self.t)
        self.assertIn("elapsed=0.000000000000 s", out.getvalue())
        self.assertNotIn("Time ratio", out.getvalue())


if __name__ == "__main__":
    unittest.main()
