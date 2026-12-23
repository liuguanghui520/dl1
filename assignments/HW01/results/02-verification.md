# 第二题　复现错误和验证修正

先看[三处推导和完整修正版](02-debug.md)。我把同一组输入交给原代码和修正代码，先单独检查每处，再把整段网络连起来计算。测试在工程根目录的 PowerShell 中运行，使用 Python 3.11.18、NumPy 2.4.6 和 CPU。

## 1. 用同一套测试检查原版

[对照脚本](../code/check_forward.py)保留原题的 `forward` 和 `softmax`，补齐 NumPy 导入和 sigmoid。先让[测试文件](../../../tests/test_hw01_forward.py)调用原版，再切换到[修正版](../code/forward.py)。下面的命令只在当前 Python 进程中把被测对象切回原版，便于重现失败。

```powershell
@'
import unittest
from assignments.HW01.code import check_forward
suite = unittest.defaultTestLoader.discover('tests', 'test_hw01_forward.py')
import test_hw01_forward
test_hw01_forward.model = check_forward
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
'@ | .\.venv\Scripts\python.exe -B -X utf8 -
```

共运行 9 个用例，7 个断言失败、1 个维度错误、1 个通过，退出码为 1。唯一通过的是单样本 softmax 测试。每次只有一个样本时，全部元素恰好包含该样本的所有类别，无法检出全局求和的问题。

下图是[原版复测摘要](../evidence/02-before.txt)的本地报告截图。摘要保留真实测试行、异常类型、计数和退出码，省略含本机路径的调用栈。其余截图按顺序展示[对照脚本和修正版测试的输出](../evidence/02-run.txt)。

![原版的测试命令与失败摘要](../evidence/02-run-1.png)

## 2. 分别验证乘法顺序和归一化方向

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m assignments.HW01.code.check_forward
```

1. 先停在激活前。非对称方阵的原式得到 `[5,11]`，修正后为 `[7,10]`。换成第一题的非方阵，原式在内维 3 与 2 处报错，修正后返回 `[0.3,0.7,1.1]`。
2. 绕过第一层，把两行得分直接交给原版 softmax。把轴从 0 改成 −1 仍得到相同结果，两行的概率和分别约为 0.666667、0.333333。由此可见③会掩盖②。
3. 让函数按指定轴求和后，固定输入只改轴。按列时每列之和为 1，但两行之和分别为 1.25、0.75。按行时得到 `[[0.25,0.75],[0.5,0.5]]`，每行之和均为 1，与手算结果相符。

![用相同输入隔离三处错误](../evidence/02-run-2.png)

## 3. 检查单样本形状和大数输入

将同一条得分分别写成 `(2,)` 和 `(1,2)`。对一维向量，轴 0 与 −1 相同。保留批量维后，若只修好③并保留轴 0，就会输出 `[[1,1]]`。全部修正后，两种形状都得到 0.25、0.75，形状与各自输入一致。

对 `[1000,1001]` 直接取指数会溢出，原版返回两个 `nan`。减去最大值得到 `[-1,0]`，归一化后是 `[1/(1+e), e/(1+e)]`，实测约为 `[0.268941,0.731059]`。再输入两行各三个相同的大数，首行全为 1000，次行全为 −1000。修正后各行减最大值都得到三项 0，最终每个类别的概率都是 1/3。

![一维向量、单行矩阵、大数与非方阵输入](../evidence/02-run-3.png)

## 4. 联测整个前向传播

取 $L=\ln 3$。用[分析稿末尾的参数](02-debug.md#复验用例与理论预期)分别计算两条样本，再把它们放在同一批中重算。计算过程如下。

$$
XW_1+b_1=\begin{bmatrix}0&L\\0&0\end{bmatrix},
\quad Z_1=\begin{bmatrix}1/2&3/4\\1/2&1/2\end{bmatrix},
\quad Z_1W_2+b_2=\begin{bmatrix}0&L\\0&0\end{bmatrix}.
$$

第一行的指数比为 1∶3，第二行为 1∶1。原版单独计算时每项为 0.5，放进同一批后每项变成 0.25。修正版两种计算方式均得到第一行 `[0.25,0.75]`、第二行 `[0.5,0.5]`。这同时验证了预测值和样本之间的独立性。

![原版和修正版对同一批输入的完整输出](../evidence/02-run-4.png)

## 5. 对修正版重跑回归测试

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p test_hw01_forward.py -v
```

本次 9 个用例全部通过，退出码为 0。用例直接检查隐藏层输入、每个类别的概率、轴和形状，避免仅检查概率和而漏掉分量错误。

![修正后的九项测试全部通过](../evidence/02-run-5.png)
