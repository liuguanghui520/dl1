# 第二题　找 Bug

**① 乘法顺序写反。** 取 `x=[1,2]`、非对称方阵 `W1=[[1,2],[3,4]]`，偏置为零。`np.dot(W1, x)` 按行取权重，得到 `[5,11]`。每个隐藏单元的权重占一列，改用 `np.dot(x, W1)` 得到 `[7,10]`。

**② softmax 选错了轴。** 取两行得分 `[[0,ln(3)],[0,0]]`，每行一个样本。修正③后，`axis=0` 跨样本按列归一化，两行概率和分别为 1.25 和 0.75。改用 `axis=-1` 按行归一化，每行概率和都为 1。

**③ 分母混入其他样本。** 上例取指数后，两行分别为 `[1,3]` 和 `[1,1]`。`e.sum()` 让两行都除以 6，行和分别为 2/3 和 1/3。它忽略了 `axis`，掩盖了②。按指定轴求和并保留维度后，两行分别除以 4 和 2。

## 修正后的代码

```python
import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0, -x))


def softmax(a, axis=-1):
    a = np.asarray(a, dtype=float)
    shifted = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)  # ③


def forward(x, params):
    W1, b1 = params['W1'], params['b1']
    W2, b2 = params['W2'], params['b2']
    a1 = np.dot(x, W1) + b1  # ①
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    y = softmax(a2, axis=-1)  # ②
    return y
```

## 运行验证

先对比乘法顺序，再切换 `axis`，修正③后才看出按列与按行归一化的差别。

![第一层乘法和 softmax 归一化的实测结果](../evidence/02-run-2.png)

[完整验证记录](02-verification.md)
