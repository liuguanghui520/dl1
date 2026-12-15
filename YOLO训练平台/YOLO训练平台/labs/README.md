# 实验脚本速查（labs/）

本目录下每个脚本对应一个可**单独运行**的实验步骤，默认使用本机 rsod 数据集与 `weights/` 下权重。
详细任务要求、接口契约、验收标准与思考题见根目录 [`docs/实验指导书.md`](../docs/实验指导书.md)。

## 运行环境

- 解释器：工程 `.venv\Scripts\python.exe`（PyCharm 中确认解释器选择工程 `.venv`）。
- 所有脚本已通过 `_common.py` 完成路径引导与 `bootstrap.setup()`，无需手动设置 Qt 环境变量。

## 脚本清单（建议按顺序，各步亦可独立运行）

| 实验 | 脚本 | 作用 | 前置依赖 |
| --- | --- | --- | --- |
| 0 | `lab0_env_check.py` | 环境与资料自检：重依赖、Qt5 插件、数据集/权重就位情况 | 无 |
| 1 | `lab1_dataset_prepare.py` | 标注转换 + 随机划分 + 物化 + 生成 `data.yaml` | 实验 0、原始 rsod |
| 2 | `lab2_dataset_validate.py` | 数据集质检：配对、格式、几何、类别平衡等 | 实验 1 |
| 3 | `lab3_train.py` | 模型训练（默认 1 轮子集冒烟） | 实验 1、初始权重 |
| 4 | `lab4_eval.py` | 在 val/test/train 上评估 P/R/mAP | 实验 1、权重 |
| 5 | `lab5_infer.py` | 图片/目录/视频/摄像头/流推理与统计 | 权重 |
| 6 | `lab6_gui_check.py` | offscreen 构建主窗口与 5 个页签（不弹窗） | 实验 0 |

## 常用命令

```bash
# 环境自检
.venv\Scripts\python.exe labs\lab0_env_check.py

# 数据准备（默认 rsod, 0.8/0.1, seed=42）
.venv\Scripts\python.exe labs\lab1_dataset_prepare.py

# 数据校验
.venv\Scripts\python.exe labs\lab2_dataset_validate.py

# 训练冒烟（CPU, 1 轮, 10% 数据）
.venv\Scripts\python.exe labs\lab3_train.py

# 评估（默认 rsod_best.pt, val 划分）
.venv\Scripts\python.exe labs\lab4_eval.py

# 推理（默认 test 目录）
.venv\Scripts\python.exe labs\lab5_infer.py

# 界面构建自检（offscreen）
.venv\Scripts\python.exe labs\lab6_gui_check.py
```

## 退出码约定

- `0`：本步骤通过（GUI/训练/评估/推理按各自 `*_OK` 结论判断）；
- `1`：运行失败或存在 ERROR 级问题；
- `2`：前置路径缺失（数据集/权重/`data.yaml` 不存在），需先完成前置步骤或用命令行参数指定有效路径。

## 命令行参数

各脚本均提供 `--help`，例如：

```bash
.venv\Scripts\python.exe labs\lab3_train.py --help
.venv\Scripts\python.exe labs\lab5_infer.py --help
```

常用覆盖项：`--data`、`--weights`、`--model`、`--source`、`--split`、`--epochs`、`--imgsz`、`--fraction`、`--name`。
