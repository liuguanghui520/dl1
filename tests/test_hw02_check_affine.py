"""Check that the HW02 demonstration exposes faults and verifies every entry."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np

from assignments.HW02.code import check_affine as check


class AffineCheckTests(unittest.TestCase):
    def test_distinct_dimensions_expose_all_three_faults(self):
        x, W, b, dout = check.rectangular_case()
        dx, dW, db = check.original_gradients(x, W, dout)
        self.assertIsInstance(dx, ValueError)
        self.assertIsInstance(dW, ValueError)
        self.assertEqual(db.shape, (2,))
        self.assertEqual(b.shape, (4,))

    def test_square_inputs_hide_wrong_values_behind_correct_shapes(self):
        x, W, b, dout = check.square_case()
        original = check.original_gradients(x, W, dout)
        for grad, param, first in zip(original, (x, W, b), (-3, 7, 3), strict=True):
            self.assertEqual(grad.shape, param.shape)
            self.assertEqual(grad.flat[0], first)

    def test_central_differences_recover_hand_calculated_gradients(self):
        case = check.square_case()
        before = [a.copy() for a in case]
        expected = ([[7, 6], [0, -10]], [[10, -1], [14, 0]], [4, 1])
        for grad, exact in zip(check.numerical_gradients(*case), expected, strict=True):
            np.testing.assert_allclose(grad, exact, atol=1e-8, rtol=0)
        for actual, saved in zip(case, before, strict=True):
            np.testing.assert_array_equal(actual, saved)

    def test_one_wrong_last_entry_in_any_gradient_fails_validation(self):
        x, W, b, dout = check.rectangular_case()
        layer = check.Affine(W, b)
        layer.forward(x)
        for i in range(3):
            with self.subTest(gradient=i):
                bad = layer.backward(dout)
                bad[i].flat[-1] += 1
                with patch.object(check.Affine, "backward", return_value=bad):
                    with redirect_stdout(StringIO()), self.assertRaises(AssertionError):
                        check.check_corrected(x, W, b, dout)

    def test_both_cases_pass_the_full_check(self):
        output = StringIO()
        with redirect_stdout(output):
            check.main()
        self.assertEqual(output.getvalue().count("max_abs_error"), 6)
        self.assertIn("All assertions passed", output.getvalue())


if __name__ == "__main__":
    unittest.main()
