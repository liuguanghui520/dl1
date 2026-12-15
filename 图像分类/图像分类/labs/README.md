# labs 分步实验脚本

每个脚本都可以**单独运行、单独验收**；默认使用工程 `.venv` 解释器。

## 运行方式

```bash
.venv\Scripts\python.exe labs\lab0_env_check.py
```

> 命令行参数可加 `--help` 查看；所有结果图 / 权重输出到工程 `outputs/`。

## 脚本对照

| 顺序 | 脚本 | 对应实验 | 要点 | 验收产物 |
| --- | --- | --- | --- | --- |
| 0 | `lab0_env_check.py` | 环境自检 | torch/torchvision/numpy/matplotlib/sklearn/PyQt5 导入、数据集就位、两模型前向 | 末尾 `ENV_OK` |
| 1 | `lab1_dataset_vis.py` | 数据加载与可视化 | 规模、类别分布、样本网格 | `outputs/数据分布.png`、`outputs/样本网格.png` |
| 2 | `lab2_augment.py` | 数据增强 | 翻转/裁剪/颜色抖动/旋转/随机擦除对比 | `outputs/数据增强.png` |
| 3 | `lab3_train_smallcnn.py` | 训练 SmallCNN | 两层卷积小网络，学习曲线，保存权重 | `outputs/models/small_cnn.pt`、`outputs/训练曲线_smallcnn.png` |
| 4 | `lab4_train_resnet18.py` | 训练 ResNet18 | BasicBlock 残差块，小子集冒烟训练 | `outputs/models/resnet18.pt`、`outputs/训练曲线_resnet18.png` |
| 5 | `lab5_evaluate.py` | 评估与混淆矩阵 | 总体准确率、每类召回、易混淆类别对 | `outputs/混淆矩阵.png` |
| 6 | `lab6_predict.py` | 单图预测 | Top-3 类别与置信度 | 控制台预测结果 |
| 7 | `lab7_gui_check.py` | 界面集成自检 | 离线构建主窗口与 5 个页签 | 末尾 `GUI_OK` |

## 依赖顺序

- 实验 5、6 依赖实验 3 或实验 4 先训练出权重；
- 实验 4（ResNet18）CPU 上较慢，默认小子集 2000 张、2 轮做冒烟；
- 完整图形界面：`.venv\Scripts\python.exe run_gui.py`。

详细要求、接口契约与评分标准见 `docs/实验指导书.md`。
