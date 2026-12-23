# 实验 1 · CIFAR-10 逐类计数复核

`DL26-H03-E01-T01-R01` · 2026-12-20 15:53:44 北京时间 · Python 3.11.18 · NumPy 2.4.6

输入版本为 `13fc1e7eee3d33f978f782fef289c5624ee5106b`。直接读取本地已校验的原始批次和 `batches.meta`，独立于教学脚本和抽样流程。全量统计不涉及随机种子。

| 标签 | 类别 | 训练集（张） | 测试集（张） |
| ---: | --- | ---: | ---: |
| 0 | airplane | 5,000 | 1,000 |
| 1 | automobile | 5,000 | 1,000 |
| 2 | bird | 5,000 | 1,000 |
| 3 | cat | 5,000 | 1,000 |
| 4 | deer | 5,000 | 1,000 |
| 5 | dog | 5,000 | 1,000 |
| 6 | frog | 5,000 | 1,000 |
| 7 | horse | 5,000 | 1,000 |
| 8 | ship | 5,000 | 1,000 |
| 9 | truck | 5,000 | 1,000 |
| | **合计** | **50,000** | **10,000** |

每类在训练集和测试集中均占 10%。五个训练批次合并后各类等量，单个训练批次内的分布有差异。见[逐批计数](counts.csv)。

六个批次的数据矩阵形状均为 `(10000, 3072)`，像素类型为 `uint8`。每张图按 RGB 三个通道存储，共 3 × 32 × 32 个像素分量。各批标签向量均长 10,000，整数标签恰好覆盖 0 至 9。

## 复算

在仓库根目录的 PowerShell 中执行以下命令，输出批次形状、标签范围与 CSV 内容。仅加载本项目已校验的 CIFAR-10 文件。

```powershell
@'
import csv
import pickle
import sys
from pathlib import Path
import numpy as np

root = Path("图像分类/图像分类/data/cifar-10-batches-py")

def read(name):
    with (root / name).open("rb") as f:
        return pickle.load(f, encoding="bytes")

meta = read("batches.meta")
classes = [s.decode("ascii") for s in meta[b"label_names"]]
assert len(set(classes)) == len(classes) == 10
assert meta[b"num_vis"] == 3 * 32 * 32
batches = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
counts = []
for name in batches:
    batch = read(name)
    x, y = batch[b"data"], np.asarray(batch[b"labels"])
    assert x.shape == (10000, 3072) and x.dtype == np.uint8
    assert y.shape == (10000,) and np.issubdtype(y.dtype, np.integer)
    assert np.array_equal(np.unique(y), np.arange(10))
    counts.append(np.bincount(y, minlength=10))
    print(name, x.shape, x.dtype, y.shape, int(y.min()), int(y.max()))
tr = np.sum(counts[:5], axis=0)
te = counts[5]
assert tr.sum() == 50000 and te.sum() == 10000
rows = [["label", "class", *batches[:5], "train", "test"]]
for i, name in enumerate(classes):
    rows.append([i, name, *(c[i] for c in counts[:5]), tr[i], te[i]])
csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
'@ | .\.venv\Scripts\python.exe -B -X utf8 -
```
