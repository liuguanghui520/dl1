# CIFAR-10 图像分类 · 教学实验平台

对应课件《图像识别 - CIFAR / ResNet / 数据增强》。基于 PyTorch / torchvision 与 PyQt5（Qt5），
从数据可视化、数据增强、模型训练（SmallCNN / ResNet18）、混淆矩阵评估到单图预测，走完一个完整的图像分类教学链路。

## 一、环境准备

换电脑或重新解压后，在作业总目录运行 `python setup_env.py`，再选择项目内的 `.venv\Scripts\python.exe`。

- 解释器：`.venv\Scripts\python.exe`
- 数据集：已解压到 `data/cifar-10-batches-py/`（无需联网下载）
- PyQt5 运行库位于纯 ASCII 目录，由 `bootstrap.py` 自动引导，无需手动配置

## 二、目录结构

```
图像分类/
├── run_gui.py          # GUI 入口
├── bootstrap.py        # 环境引导(路径 / 原生依赖预加载 / Qt5 库定位)
├── requirements.txt
├── data/               # CIFAR-10 解压数据
├── outputs/            # 结果图与 models/ 权重
├── labs/               # 分步实验脚本(每步可单独运行)
├── docs/实验指导书.md   # 实验目标 / 接口契约 / 验收 / 思考题 / 评分
└── cls_platform/
    ├── core/           # 核心层(不依赖 Qt): 数据/增强/模型/训练/评估/预测/绘图
    └── gui/            # Qt5 界面层: 主窗口 / 线程 / 控件 / 五个页签
```

## 三、原始示例脚本（保留对照）

| 文件 | 对应主题 | 要点 |
|---|---|---|
| 数据加载与可视化.py | CIFAR-10 数据集 | 训练/测试规模、类别分布、样本网格 |
| 数据增强.py | 数据增强 | 翻转、裁剪、颜色抖动、旋转、随机擦除对比 |
| 训练小型CNN.py | 训练循环 | 2 卷积块 + 全连接，子集训练，保存权重 |
| 评估与混淆矩阵.py | 准确率与混淆矩阵 | 混淆矩阵、每类召回率、易混淆类别对 |

## 四、实验平台运行

启动图形界面（五个页签：数据可视化 / 数据增强 / 模型训练 / 模型评估 / 单图预测）：

```bash
.venv\Scripts\python.exe run_gui.py
```

分步实验脚本在 `labs/`，按顺序可单独运行、单独验收：

| 顺序 | 脚本 | 功能 |
|---|---|---|
| 0 | `labs\lab0_env_check.py` | 环境自检 |
| 1 | `labs\lab1_dataset_vis.py` | 数据加载与可视化 |
| 2 | `labs\lab2_augment.py` | 数据增强演示 |
| 3 | `labs\lab3_train_smallcnn.py` | 训练 SmallCNN |
| 4 | `labs\lab4_train_resnet18.py` | 训练 ResNet18 |
| 5 | `labs\lab5_evaluate.py` | 评估与混淆矩阵 |
| 6 | `labs\lab6_predict.py` | 单图 Top-K 预测 |
| 7 | `labs\lab7_gui_check.py` | 界面离线自检 |

> 评估（实验 5）与预测（实验 6）需先训练出权重（实验 3 或 4）。
> 详细要求、接口契约与评分标准见 `docs/实验指导书.md`，脚本速查见 `labs/README.md`。

## 五、说明

- 默认 CPU 训练；SmallCNN 子集 6000 张 3 轮约 20 秒，ResNet18 参数量约 1117 万，建议先用小子集冒烟。
- 结果图与权重输出到 `outputs/`，权重在 `outputs/models/`。
