"""Fixed hand-calculated regression examples for HW02, question 4."""

import unittest

import numpy as np

from assignments.HW02.code.affine import Affine


class AffineTests(unittest.TestCase):
    def test_square_matrices_return_correct_values(self):
        # All three original expressions have valid shapes on this input.
        x = np.array([[1, 2], [3, 4]], dtype=float)
        W = np.array([[1, 3], [-2, 4]], dtype=float)
        b = np.array([5, -1], dtype=float)
        dout = np.array([[1, 2], [3, -1]], dtype=float)
        layer = Affine(W, b)
        np.testing.assert_array_equal(layer.forward(x), [[2, 10], [0, 24]])

        dx, dW, db = layer.backward(dout)
        with self.subTest(gradient="dx"):
            np.testing.assert_array_equal(dx, [[7, 6], [0, -10]])
        with self.subTest(gradient="dW"):
            np.testing.assert_array_equal(dW, [[10, -1], [14, 0]])
        with self.subTest(gradient="db"):
            np.testing.assert_array_equal(db, [4, 1])

    def test_distinct_dimensions_preserve_single_output_axis(self):
        x = np.array([[1, 2, -1], [0, 1, 3]], dtype=float)
        W = np.array([[1], [2], [-1]], dtype=float)
        b = np.array([0.5])
        dout = np.array([[2], [-1]], dtype=float)
        layer = Affine(W, b)
        np.testing.assert_array_equal(layer.forward(x), [[6.5], [-0.5]])

        dx, dW, db = layer.backward(dout)
        np.testing.assert_array_equal(dx, [[2, 4, -2], [-1, -2, 1]])
        np.testing.assert_array_equal(dW, [[2], [3], [-5]])
        np.testing.assert_array_equal(db, [1])


if __name__ == "__main__":
    unittest.main()
