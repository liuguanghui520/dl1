"""第 2 题回归测试。期望值来自手算，不依赖被测函数。"""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from assignments.HW01.code import forward as model


LOG3 = np.log(3.0)
LOGITS = np.array([[0, LOG3], [0, 0]])
ROWS = [[1/4, 3/4], [1/2, 1/2]]


class ForwardTests(unittest.TestCase):
    def test_square_weights_use_input_on_left(self):
        params = {
            'W1': np.array([[1, 2], [3, 4]]), 'b1': np.zeros(2),
            'W2': np.eye(2), 'b2': np.zeros(2),
        }
        # 直接检查 sigmoid 收到的 a1，避免后续 softmax 掩盖错误。
        with patch.object(model, 'sigmoid', wraps=model.sigmoid) as sigmoid:
            model.forward(np.array([1, 2]), params)
        assert_allclose(sigmoid.call_args.args[0], [7, 10])

    def test_rectangular_weights_accept_two_features(self):
        params = {
            'W1': np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]]),
            'b1': np.array([0.1, 0.2, 0.3]),
            'W2': np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]]),
            'b2': np.array([0.1, 0.2]),
        }
        with patch.object(model, 'sigmoid', wraps=model.sigmoid) as sigmoid:
            model.forward(np.array([1.0, 0.5]), params)
        assert_allclose(sigmoid.call_args.args[0], [0.3, 0.7, 1.1])

    def test_softmax_columns(self):
        columns = model.softmax(LOGITS, axis=0)
        assert_allclose(columns, [[1/2, 3/4], [1/2, 1/4]])
        assert_allclose(columns.sum(axis=0), [1, 1])

    def test_softmax_rows(self):
        rows = model.softmax(LOGITS, axis=-1)
        assert_allclose(rows, ROWS)
        assert_allclose(rows.sum(axis=1), [1, 1])

    def test_softmax_single_preserves_shape(self):
        for scores in (LOGITS[0], LOGITS[:1]):
            result = model.softmax(scores)
            self.assertEqual(result.shape, scores.shape)
            assert_allclose(result.ravel(), [1/4, 3/4])

    def test_large_logits_stay_finite(self):
        with np.errstate(over='ignore', invalid='ignore'):
            actual = model.softmax(np.array([1000., 1001.]))
        assert_allclose(actual, [1 / (1 + np.e), np.e / (1 + np.e)])

    def test_non_square_logits_normalize_each_row(self):
        scores = np.array([[1000, 1000, 1000], [-1000, -1000, -1000]])
        with np.errstate(over='ignore', invalid='ignore'):
            actual = model.softmax(scores)
        assert_allclose(actual, np.full((2, 3), 1/3))

    # 隐藏层第二列为 [3/4, 1/2]，乘 4 ln(3) 再减 2 ln(3)
    # 得到 [ln(3), 0]，故 a2 正好是 LOGITS。
    x = np.array([[1, 0], [0, 0]])
    params = {
        'W1': np.array([[0, LOG3], [0, 0]]), 'b1': np.zeros(2),
        'W2': np.array([[0, 0], [0, 4 * LOG3]]),
        'b2': np.array([0, -2 * LOG3]),
    }

    def test_forward_single(self):
        for sample, expected in zip(self.x, ROWS):
            assert_allclose(model.forward(sample, self.params), expected)

    def test_forward_batch(self):
        batch = model.forward(self.x, self.params)
        assert_allclose(batch, ROWS)
        assert_allclose(batch.sum(axis=1), [1, 1])
        singles = np.stack([model.forward(x, self.params) for x in self.x])
        assert_allclose(batch, singles)


if __name__ == '__main__':
    unittest.main()
