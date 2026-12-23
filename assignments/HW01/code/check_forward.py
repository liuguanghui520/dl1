"""在仓库根目录运行 python -m assignments.HW01.code.check_forward。"""

import numpy as np
from numpy.testing import assert_allclose

if __package__:
    from . import forward as fixed
else:
    import forward as fixed


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


# 原题代码，保留三个错误。
def forward(x, params):
    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    a1 = np.dot(W1, x) + b1          # ①
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    y = softmax(a2, axis=0)          # ②
    return y

def softmax(a, axis=-1):
    e = np.exp(a)
    return e / e.sum()               # ③


L = np.log(3.0)
LOGITS = np.array([[0, L], [0, 0]])
ROWS = [[1/4, 3/4], [1/2, 1/2]]


def show_batch(label, y):
    print(label, y.round(6).tolist())
    print("  行和", y.sum(axis=1))


def check_first_layer():
    print("① 只算第一层，比较乘数顺序")
    x = np.array([1, 2])
    W1 = np.array([[1, 2], [3, 4]])
    b1 = np.zeros(2)
    print("x =", x, " W1 =", W1.tolist(), " b1 =", b1)
    old = np.dot(W1, x) + b1
    new = np.dot(x, W1) + b1
    print("原版 a1 =", old, " 修正 a1 =", new)
    assert_allclose(old, [5, 11])
    assert_allclose(new, [7, 10])

    x = np.array([1., 0.5])
    W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    b1 = np.array([0.1, 0.2, 0.3])
    print("第一题 x =", x, " b1 =", b1)
    print("W1 =", W1.tolist(), " 形状", W1.shape)
    try:
        np.dot(W1, x) + b1
    except ValueError as error:
        print("原版 ValueError:", error)
    else:
        raise AssertionError("原版非方阵应触发维度错误")
    new = np.dot(x, W1) + b1
    print("修正 a1 =", new, " 形状", new.shape)
    assert_allclose(new, [0.3, 0.7, 1.1])


def check_axes():
    print("\n③ 原版 softmax 是否使用 axis 参数")
    print("得分 =", LOGITS.round(6).tolist(), " 其中 L = ln(3)")
    for axis in (0, -1):
        y = softmax(LOGITS, axis=axis)
        show_batch(f"原版 axis={axis}", y)
        assert_allclose(y, [[1/6, 3/6], [1/6, 1/6]])

    print("\n② 修正③后，用相同得分比较按列与按行归一化")
    columns = fixed.softmax(LOGITS, axis=0)
    rows = fixed.softmax(LOGITS, axis=-1)
    show_batch("按列 axis=0 ", columns)
    print("  列和", columns.sum(axis=0))
    show_batch("按行 axis=-1", rows)
    assert_allclose(columns, [[1/2, 3/4], [1/2, 1/4]])
    assert_allclose(rows, ROWS)


def check_shapes_and_stability():
    print("\n单样本形状与轴的选择")
    for x in (LOGITS[0], LOGITS[:1]):
        y = fixed.softmax(x)
        print("输入", x, " 形状", x.shape, "→", y.shape)
        print("  原版", softmax(x), " 修③后轴 0", fixed.softmax(x, axis=0),
              " 修正", y)
        assert_allclose(y, np.reshape(ROWS[0], x.shape))

    print("\n大数与非方阵测试")
    for x, expected in [
        (np.array([1000, 1001]), [1 / (1 + np.e), np.e / (1 + np.e)]),
        (np.array([[1000] * 3, [-1000] * 3]), np.full((2, 3), 1/3)),
    ]:
        with np.errstate(over='ignore', invalid='ignore'):
            old = softmax(x)
        new = fixed.softmax(x)
        print("输入", x.tolist(), " 形状", x.shape)
        print("原版", old.tolist())
        print("修正", new.round(6).tolist())
        print("修正后沿最后一轴求和", new.sum(axis=-1))
        assert_allclose(new, expected)


def check_network():
    print("\n完整 forward 联测，L = ln(3)")
    x = np.array([[1, 0], [0, 0]])
    params = {
        'W1': np.array([[0, L], [0, 0]]), 'b1': np.zeros(2),
        'W2': np.array([[0, 0], [0, 4 * L]]), 'b2': np.array([0, -2 * L]),
    }
    print("x =", x.tolist())
    for name, value in params.items():
        print(name, "=", value.round(6).tolist())
    for label, predict in (("原版", forward), ("修正", fixed.forward)):
        single = np.stack([predict(row, params) for row in x])
        batch = predict(x, params)
        print(label, "单独计算", single.round(6).tolist())
        show_batch(label + " 批量计算", batch)
        if predict is forward:
            assert_allclose(single, np.full((2, 2), 1/2))
            assert_allclose(batch, np.full((2, 2), 1/4))
        else:
            assert_allclose(batch, ROWS)
            assert_allclose(batch, single)
            assert_allclose(batch.sum(axis=1), [1, 1])


if __name__ == '__main__':
    np.set_printoptions(precision=6)
    check_first_layer()
    check_axes()
    check_shapes_and_stability()
    check_network()
    print("\n验证通过。三处问题均已复现，修正后的单样本和批量结果与手算一致。")
