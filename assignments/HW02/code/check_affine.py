"""HW02 Q4. Run from the repository root with python -m assignments.HW02.code.check_affine."""

import numpy as np

from assignments.HW02.code.affine import Affine


STEP = 1e-5
ATOL = 1e-8
NAMES = ("dx", "dW", "db")


def rectangular_case():
    x = np.array([[1, 2, -1], [0, 1, 3]], dtype=np.float64)
    W = np.array([[1, 2, -1, 0], [2, 0, 3, 1], [-1, 1, 2, -2]], dtype=np.float64)
    b = np.array([0.5, -1, 2, 1], dtype=np.float64)
    dout = np.array([[2, -1, 1, 3], [-1, 2, 3, -2]], dtype=np.float64)
    return x, W, b, dout


def square_case():
    x = np.array([[1, 2], [3, 4]], dtype=np.float64)
    W = np.array([[1, 3], [-2, 4]], dtype=np.float64)
    b = np.array([5, -1], dtype=np.float64)
    dout = np.array([[1, 2], [3, -1]], dtype=np.float64)
    return x, W, b, dout


def original_gradients(x, W, dout):
    """Keep each outcome so a failed dot product cannot mask the next fault."""
    expressions = (
        lambda: np.dot(dout, W),
        lambda: np.dot(x, dout),
        lambda: np.sum(dout, axis=1),
    )
    results = []
    for expression in expressions:
        try:
            results.append(expression())
        except ValueError as error:
            results.append(error)
    return results


def check_original():
    x, W, b, dout = rectangular_case()
    print("Original expressions, isolated   (N,D,H) = (2,3,4)")
    dx, dW, db = original_gradients(x, W, dout)
    for name, result, a, c in (("dx", dx, dout, W), ("dW", dW, x, dout)):
        if not isinstance(result, ValueError):
            raise AssertionError(f"Expected a dimension error in {name}")
        print(f"  {name}  ValueError   dot{a.shape} x {c.shape}")
    np.testing.assert_equal(db.shape, (2,))
    np.testing.assert_equal(b.shape, (4,))
    print(f"  db  wrong shape  got {db.shape}, expected {b.shape}")

    x, W, b, dout = square_case()
    print("Original expressions, isolated   (N,D,H) = (2,2,2)")
    # Independent hand calculations from the square example in section 4.4.
    original = original_gradients(x, W, dout)
    for name, grad, param, wrong, exact in zip(
        NAMES, original, (x, W, b), (-3, 7, 3), (7, 10, 4), strict=True
    ):
        np.testing.assert_equal(grad.shape, param.shape)
        np.testing.assert_equal(grad.flat[0], wrong)
        print(f"  {name}  shape {grad.shape} OK   first {grad.flat[0]:g} -> {exact} expected")


def numerical_gradients(x, W, b, dout):
    """Perturb one entry at a time, using only the scalar forward objective."""
    x, W, b = x.copy(), W.copy(), b.copy()

    def objective():
        return np.sum((x @ W + b) * dout)

    gradients = []
    for param in (x, W, b):
        grad = np.empty_like(param)
        for index in np.ndindex(param.shape):
            value = param[index]
            param[index] = value + STEP
            plus = objective()
            param[index] = value - STEP
            minus = objective()
            param[index] = value
            grad[index] = (plus - minus) / (2 * STEP)
        gradients.append(grad)
    return gradients


def check_corrected(x, W, b, dout):
    layer = Affine(W, b)
    np.testing.assert_array_equal(layer.forward(x), x @ W + b)
    actual = layer.backward(dout)
    reference = numerical_gradients(x, W, b, dout)
    print(f"Corrected Affine   (N,D,H) = ({len(x)},{len(W)},{len(b)})")
    for name, grad, param, ref in zip(NAMES, actual, (x, W, b), reference, strict=True):
        np.testing.assert_equal(grad.shape, param.shape)
        np.testing.assert_allclose(grad, ref, atol=ATOL, rtol=0, equal_nan=False)
        error = np.max(np.abs(grad - ref))
        print(f"  {name}  shape {grad.shape!s:6}  max_abs_error = {error:.6e}  PASS")


def main():
    check_original()
    print("Central differences   L = sum(Y * dout)   float64")
    print(f"  step = {STEP:g}   atol = {ATOL:g}   rtol = 0")
    check_corrected(*rectangular_case())
    check_corrected(*square_case())
    print("All assertions passed.")


if __name__ == "__main__":
    main()
