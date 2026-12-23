# 四、Affine 层反向传播纠错

## 4.1 从一个输出元素推导三项梯度

一批有 $N$ 个样本，每个样本有 $D$ 个输入特征和 $H$ 个输出。设 $G=\mathrm{dout}=\partial L/\partial Y$，形状为 $(N,H)$。偏置 $b$ 是长度为 $H$ 的一维向量，同一输出的所有样本共享一个偏置。第 $n$ 个样本的第 $h$ 个输出为

$$
Y_{nh}=\sum_{d=1}^{D} X_{nd}W_{dh}+b_h.
$$

输入 $X_{nd}$ 影响这个样本的全部输出，求导时沿输出维度 $h$ 累加。权重 $W_{dh}$ 和偏置 $b_h$ 在批内共享，求导时沿样本维度 $n$ 累加。

| 梯度 | 按链式法则计算 | 正确运算与形状 |
| --- | --- | --- |
| ① $dx$ | $\displaystyle\frac{\partial L}{\partial X_{nd}}=\sum_{h=1}^{H}G_{nh}W_{dh}$ | $GW^\mathsf{T}$，$(N,H)\cdot(H,D)\to(N,D)$ |
| ② $dW$ | $\displaystyle\frac{\partial L}{\partial W_{dh}}=\sum_{n=1}^{N}X_{nd}G_{nh}$ | $X^\mathsf{T}G$，$(D,N)\cdot(N,H)\to(D,H)$ |
| ③ $db$ | $\displaystyle\frac{\partial L}{\partial b_h}=\sum_{n=1}^{N}G_{nh}$ | 沿轴 0 求和，$(N,H)\to(H,)$ |

三项梯度分别与 $X$、$W$、$b$ 同形。若损失已经对样本取平均，平均系数已包含在 $G$ 中，这一层无需再除以 $N$。

## 4.2 三处错误在什么条件下暴露

**① 求输入梯度时遗漏了权重转置。** 原式 `np.dot(dout, self.W)` 计算 $(N,H)\cdot(D,H)$。当 $H\ne D$ 时，内维不等，NumPy 直接抛出 `ValueError`。当 $H=D$ 时，输出形状恰好为 $(N,D)$，但原式用的是 $W$ 的列，正确做法要取 $W$ 的行。只有 $G(W-W^\mathsf{T})=0$ 时两者才相等，例如 $W$ 对称时。其余情况下，上一层会收到错误的梯度。

**② 求权重梯度时遗漏了输入转置。** 原式 `np.dot(self.x, dout)` 计算 $(N,D)\cdot(N,H)$。当 $D\ne N$ 时，内维不等，矩阵乘法会抛出 `ValueError`。当 $D=N$ 时，结果 $(N,H)$ 与权重同形，但原式把特征下标当作样本下标。只有 $(X-X^\mathsf{T})G=0$ 时两者才相等，例如 $X$ 恰好对称时。否则更新权重时会用错梯度。

**③ 偏置梯度沿错误的轴求和。** 原式 `np.sum(dout, axis=1)` 横向求每个样本的行和，得到 $(N,)$。正确做法是纵向求每个输出的列和，得到 $(H,)$。求和本身可以执行，错误何时暴露取决于 $N$、$H$ 及后续更新方式。

- 当 $N\ne H$ 时，检查梯度形状即可发现问题。若两者均大于 1，用 `b -= lr * db` 更新时无法广播。若 $N=1<H$，唯一的行和会被广播给全部偏置，可能无异常地更新出错。若 $H=1<N$，原地更新无法把长度 $N$ 的结果写回长度 1 的偏置，改用非原地减法又会得到长度 $N$ 的结果。
- 当 $N=H$ 时，行和与列和长度相同。只有各行的和分别等于对应列的和，结果才碰巧正确，例如 $G$ 为对称矩阵时。其余情况下，偏置更新会把不同输出的贡献混在一起。

原代码按 ①、②、③ 顺序执行。第一行报错时，后两行不会运行。两次矩阵乘法都能执行的条件是 $N=D=H$，此时三项形状都能通过检查，仍需核对数值。仅凭程序能运行，无法判断梯度正确与否或断言训练一定不收敛。

## 4.3 修正后的代码

```python
import numpy as np


class Affine:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def forward(self, x):
        self.x = x
        return np.dot(x, self.W) + self.b

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        dW = np.dot(self.x.T, dout)
        db = np.sum(dout, axis=0)
        return dx, dW, db
```

## 4.4 固定输入回归测试

先用题给类运行[回归测试](../../../tests/test_hw02_affine.py)，再将三行替换为[修正代码](../code/affine.py)，保持输入和手算预期值不变。两组数据均能用双精度浮点数精确表示，测试逐项比较数组的形状和值。

当 $(N,D,H)=(2,3,1)$ 时，原程序在 ① 尝试计算 $(2,1)\cdot(3,1)$，因 $1\ne3$ 报错。修正后三项形状依次为 $(2,3)$、$(3,1)$ 和 $(1,)$，数值全部通过检查。

当 $N=D=H=2$ 时，取

$$
X=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
W=\begin{bmatrix}1&3\\-2&4\end{bmatrix},\quad
G=\begin{bmatrix}1&2\\3&-1\end{bmatrix}.
$$

只看每项的第一个元素，就能发现三处差异。

| 梯度元素 | 原式 | 修正后 |
| --- | --- | --- |
| $dx_{11}$ | $1\times1+2\times(-2)=-3$ | $1\times1+2\times3=7$ |
| $dW_{11}$ | $1\times1+2\times3=7$ | $1\times1+3\times3=10$ |
| $db_1$ | $1+2=3$ | $1+3=4$ |

在仓库根目录运行以下命令。原版出现 1 个异常和 3 个子测试失败，修正后 2 个测试全部通过，详见[修正前后运行记录](../evidence/04-regression.txt)。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_hw02_affine.py' -v
```

## 4.5 分别执行原式，再独立验证修正后的梯度

在项目根目录使用 Python 3.11.18、NumPy 2.4.6，运行[隔离与联测脚本](../code/check_affine.py)。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m assignments.HW02.code.check_affine
```

1. 单独执行每条原式，避免第一个异常遮住后两处错误。当 $(N,D,H)=(2,3,4)$ 时，两处矩阵乘法都报维度错误，偏置梯度得到长度 2 而非 4。
2. 改用上一节的方阵输入复算，三个梯度的形状都能通过检查，但首元素分别为 $-3,7,3$，对应正确值为 $7,10,4$。
3. 令 $G$ 为固定的上游梯度，以 $L=\sum_{n,h}Y_{nh}G_{nh}$ 为标量目标。这样 $\partial L/\partial Y=G$。对 $X,W,b$ 每个元素分别加减 $10^{-5}$，用两次前向计算的中心差分独立核验反向传播。

| 形状 $(N,D,H)$ | 核对元素数 | $dx$ 最大绝对误差 | $dW$ 最大绝对误差 | $db$ 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| (2,3,4) | 22 | 6.202763e-10 | 1.269655e-9 | 3.174137e-10 |
| (2,2,2) | 10 | 3.552714e-10 | 3.174137e-10 | 1.514313e-10 |

全部 32 个元素的绝对误差均小于 $10^{-8}$，相对容差为 0。下图是[原始运行日志](../evidence/04-affine.txt)的排版截图，包含隔离执行与修正后检查的完整输出。

![原式隔离与修正后梯度验证日志](../evidence/04-affine.png)
