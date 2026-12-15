# YOLO 训练平台（重构版）使用说明

> 基于 **Ultralytics YOLO** 与 **PyQt5（Qt5）** 的目标检测训练 / 评估 / 推理可视化平台。
> 本工程在原有训练系统的功能基础上**重新编写**，保留主要业务流程，代码为全新实现；原始工程目录保持只读，未做任何修改。

---

## 1. 功能概览

平台通过一个 Qt5 桌面程序串联目标检测项目的完整流水线，共 5 个功能页签：

| 页签 | 功能 | 对应核心模块 |
| --- | --- | --- |
| 数据准备 | 标注格式转换（Pascal VOC / COCO / YOLO）、随机划分、物化拷贝、生成 `data.yaml` | `core/dataset_pipeline.py` |
| 数据校验 | 图-标签配对、标签格式、框几何、重复标注、类别覆盖与平衡等质检 | `core/validator.py` |
| 模型训练 | 配置训练超参，后台线程训练，实时轮次进度与指标回传，归档 `best.pt` | `core/trainer.py` |
| 模型评估 | 在 val / test / train 划分上计算 P / R / mAP50 / mAP50-95 及分类别指标 | `core/evaluator.py` |
| 模型推理 | 图片 / 图片目录 / 视频 / 摄像头 / 流地址逐帧检测，实时画面与统计 | `core/inferencer.py` |

所有耗时任务均在独立 `QThread` 中执行，界面不卡顿；训练 / 推理支持中途停止。

---

## 2. 目录结构

```
YOLO训练平台/
├── 启动平台.bat              # Windows 一键启动脚本（可修改其中 Python 路径）
├── run_gui.py                # 程序入口
├── bootstrap.py              # 环境引导：路径、Qt5 库定位、torch 预加载顺序
├── requirements.txt          # 依赖版本参考
├── config/                   # 预留：配置文件目录
├── data/
│   ├── raw/                  # （可选）本地原始数据集
│   └── processed/            # 转换 + 划分后的 YOLO 数据集（运行产物）
├── weights/                  # 预训练 / 归档权重
├── runs/                     # 训练、评估、推理产物
│   ├── train/  val/  infer/  logs/
├── labs/                     # 教学实验分步脚本（每步可单独运行、单独验收）
│   ├── README.md             # 脚本速查与退出码约定
│   ├── _common.py            # 实验脚本公共引导
│   ├── lab0_env_check.py ~ lab6_gui_check.py
│   └── ...
├── docs/
│   ├── 实验指导书.md          # 教学任务书：目标 / 接口契约 / 验收 / 思考题 / 评分
│   ├── func_test.py          # 端到端功能测试脚本（infer / eval / train / all）
│   └── build_check.py        # GUI 离线构建自检脚本
└── yolo_platform/
    ├── core/                 # 业务服务层（不依赖 Qt）
    │   ├── paths.py              # 工程目录与路径管理
    │   ├── config_models.py      # 训练 / 评估 / 推理配置数据模型
    │   ├── dataset_pipeline.py   # 数据转换、划分、物化、写 yaml
    │   ├── validator.py          # 数据质检
    │   ├── trainer.py            # 训练服务
    │   ├── evaluator.py          # 评估服务
    │   ├── inferencer.py         # 推理服务
    │   └── logging_setup.py      # 日志（控制台 / 文件 / 回调）
    └── gui/                  # Qt5 界面层
        ├── main_window.py        # 主窗口
        ├── workers.py            # 后台线程 Worker 与信号
        ├── widgets.py            # 通用控件
        └── tabs/                 # 五个功能页签
```

---

## 3. 环境准备

### 3.1 Python 解释器与重依赖

- 推荐 **Python 3.11**。在工程根目录创建 `.venv\` 后，使用 `.venv\Scripts\python.exe` 安装和运行依赖。下表是原开发环境的版本：

  | 依赖 | 本机版本 | 说明 |
  | --- | --- | --- |
  | `torch` | 2.15.0+cpu | 推理 / 训练后端（CPU 版） |
  | `ultralytics` | 8.4.220 | YOLO 模型与训练 / 验证 / 推理封装 |
  | `opencv-python` | 5.1.0 | 图像 / 视频读写与画框 |
  | `numpy` | 2.4.6 | 数组处理 |
  | `PyYAML` | 6.0.4 | 数据集配置读写 |

  **PyCharm 配置**：`File → Settings → Project: YOLO训练平台 → Python Interpreter`，选择工程内 `.venv` 解释器（名称类似 `Python 3.11 (YOLO训练平台)`）。

  全新机器可参考 `requirements.txt` 安装重依赖：

  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\python.exe -m pip install torch ultralytics opencv-python numpy PyYAML
  ```

### 3.2 Qt5 绑定（PyQt5）—— 重要：必须放在纯 ASCII 路径

> **已知兼容性问题（Windows + Qt5 5.15）**：Qt5 在**含中文等非 ASCII 字符的目录**下无法正确加载平台插件，启动时弹出
> *“This application failed to start because no Qt platform plugin could be initialized.”*
> 因此 **PyQt5 运行库绝不能装进工程 `.venv`（中文路径）**，必须安装到**纯英文（ASCII）路径**下；工程业务代码仍可放在中文路径目录。

默认 Qt5 库目录为：

```
%LOCALAPPDATA%\YOLOPlatform\pylibs
即 C:\Users\<用户名>\AppData\Local\YOLOPlatform\pylibs
```

安装命令（在任意可用 pip 的 Python 3.11 环境执行，`--target` 指向 ASCII 目录）：

```bash
python -m pip install --target "%LOCALAPPDATA%\YOLOPlatform\pylibs" PyQt5==5.15.11
```

如需使用其它 ASCII 目录，设置环境变量后再启动：

```bat
set YOLO_PLATFORM_QT_LIBS=D:\QtLibs\pylibs
```

> 说明：
> - `bootstrap.py` 会先加载 torch 等原生重依赖，再把 ASCII Qt5 目录**优先**加入 `sys.path`，并显式设置 `QT_QPA_PLUGIN_PATH` / `QT_QPA_PLATFORM_PLUGIN_PATH` 指向 Qt5 插件目录；
> - Qt5 的 `bin` 仅通过 DLL 目录机制加入搜索、不前置到 `PATH`，避免其捆绑运行库抢占 torch 原生依赖导致 `c10.dll` 初始化失败；
> - **切勿**在工程 `.venv` 里执行 `pip install PyQt5`，否则中文路径下的损坏副本会覆盖 ASCII 副本，再次触发平台插件错误。

### 3.3 启动方式

**方式一：双击 `启动平台.bat`**

换电脑或重新解压后，在作业总目录运行 `python setup_env.py`，再选择项目内的 `.venv\Scripts\python.exe`。

**方式二：PyCharm 中运行**

确认解释器为工程 `.venv` 后，右键 `run_gui.py → Run`。

**方式三：命令行启动**

```bash
# 使用工程 .venv 解释器
.venv\Scripts\python.exe run_gui.py
```

启动后看到主窗口（顶部 5 个页签）即表示环境就绪。

---

## 4. 快速上手（以本机 rsod 数据集为例）

原始数据集默认从工程根目录下的 `data/raw/rsod` 读取，也可在数据准备页签中选择已有数据集目录。

```
data\raw\rsod
├── images\      # 976 张 JPG
└── annotations\ # 936 个 Pascal VOC XML
```

共 4 个类别：`aircraft`、`oiltank`、`overpass`、`playground`。

### 4.1 数据准备（数据准备页签）

1. **原始目录**：选择上述 `rsod` 目录（已默认填入）。
2. **标注格式**：`pascal_voc`（另支持 `coco`、`yolo`）。
3. **数据集名**：`rsod`（处理结果写入 `data/processed/rsod/`）。
4. **训练集比例 / 验证集比例**：默认 `0.8 / 0.1`，其余进入测试集。
5. **随机种子**：默认 `42`，保证划分可复现。
6. 点击 **开始处理**。

处理完成后：

- 输出 `data/processed/rsod/data.yaml`；
- 目录结构：

  ```
  data/processed/rsod/
  ├── images/{train,val,test}/
  ├── labels/{train,val,test}/
  └── data.yaml
  ```

本机实测结果（seed=42）：

| 划分 | 图像数 |
| --- | --- |
| train | 749 |
| val | 94 |
| test | 93 |

> 缺少标注的图像会被自动排除（本机 976 张图像中 40 张无标注，未纳入划分）。

### 4.2 数据校验（数据校验页签）

1. **data.yaml**：选择上一步生成的 `data/processed/rsod/data.yaml`（已默认填入）。
2. 点击 **开始校验**。

报告以表格列出每条问题的 **级别（ERROR / WARN / INFO）、检查项、说明、数量、样本**，顶部汇总各级别数量。检查项包括：

- 划分是否为空；样本是否重复出现在多个划分；
- 图像缺少标签、孤儿标签（标签无对应图像）；
- 标签列数 / 数值合法性、类别 id 是否越界；
- 框坐标越界、退化框、极端宽高比；
- 同图重复标注框；未知类别；零样本类别；类别实例失衡。

本机 rsod 校验结果：无 ERROR；仅 1 条 **类别失衡** 警告（`aircraft` 实例远多于 `playground`）。

### 4.3 模型训练（模型训练页签）

1. **数据集 yaml**：选择 `data/processed/rsod/data.yaml`。
2. **初始模型**：本地 `weights/yolo11n.pt`（也可浏览选择其它 `.pt` 或官方模型名，如 `yolov8n.pt`，首次使用会自动下载）。
3. 关键参数（常用项，界面可直接修改）：

   | 参数 | 含义 | 默认 |
   | --- | --- | --- |
   | 轮数 epochs | 训练轮次 | 100 |
   | 图像尺寸 imgsz | 训练 / 推理缩放尺寸 | 640 |
   | 批次 batch | 批大小，`-1` 自动 | 16 |
   | 加载线程 workers | 数据加载线程数（Windows 建议 0~4） | 8 |
   | 设备 device | `0` / `cpu` / `0,1`，留空自动 | 自动 |
   | 优化器 optimizer | `auto / SGD / Adam / AdamW ...` | auto |
   | 初始学习率 lr0 | 初始学习率 | 0.01 |
   | Early Stopping 耐心 patience | 多少轮无提升后提前停止 | 100 |
   | 数据子集 fraction | 仅使用训练集的比例（<1 用于快速冒烟） | 1.0 |
   | 数据缓存 cache | `False / ram / disk` | False |
   | 增强开关 | 左右翻转、Mosaic、多尺度、余弦学习率 | 开 / 开 / 关 / 关 |

4. 点击 **开始训练**；进度条按轮次推进，日志区实时输出。需要中止时点击 **停止**（当前轮次结束后退出）。
5. 训练完成后显示 `Precision / Recall / mAP50 / mAP50-95` 与 `best.pt` 路径，可点击 **打开训练输出目录**。

训练产物位于 `runs/train/<实验名>/`，权重在其 `weights/best.pt`、`last.pt`。

> 本机为 CPU 环境，完整 100 轮耗时较长；冒烟测试可将 `epochs=1`、`imgsz=320`、`batch=8`、`workers=0`、`fraction`（数据子集）调小，先跑通链路。

### 4.4 模型评估（模型评估页签）

1. **模型权重**：选择 `weights/rsod_best.pt`（或训练产出的 `best.pt`）。
2. **数据集 yaml**：选择处理后的 `data.yaml`。
3. **评估划分**：`val / test / train`；`conf`（置信度阈值）、`iou`（NMS 阈值）、`imgsz`、`batch`、半精度、是否生成图表按需设置。
4. 点击 **开始评估**，完成后显示 P / R / mAP50 / mAP50-95 与分类别 mAP。

本机实测（`rsod_best.pt`，val，imgsz=320，ultralytics 8.4.220）：

| 指标 | 数值 |
| --- | --- |
| Precision | 0.852 |
| Recall | 0.717 |
| mAP50 | 0.773 |
| mAP50-95 | 0.435 |

分类别 mAP50：`aircraft 0.354`、`oiltank 0.603`、`overpass 0.209`、`playground 0.574`。

> 指标随 ultralytics 版本、`conf / iou / imgsz` 配置与划分略有差异，以上仅作参考量级。

### 4.5 模型推理（模型推理页签）

1. **模型权重**：选择 `.pt` 权重。
2. **输入源**：支持
   - 单张图片；
   - 图片目录；
   - 视频文件（`.mp4/.avi/.mov/.mkv...`）；
   - 摄像头编号（`0`、`1`…）；
   - 视频流地址（RTSP/URL）。
3. 设置 `conf`、`iou`、`imgsz`、最大检测数、是否保存结果。
4. 点击 **开始推理**，界面实时显示标注画面，底部统计 **帧数 / 检测数 / 平均 FPS / 各类别检测数**；点击 **停止** 中止。
5. 保存的结果图片 / 视频位于 `runs/infer/<实验名>/`，可点击 **打开推理输出目录**。

---

## 5. 数据集格式规范

### 5.1 原始目录（转换前）

```
<raw_dir>/
├── images/                  # 所有图像
└── annotations/             # VOC(.xml) 或 COCO(.json)；YOLO 格式则用 labels/
```

- **Pascal VOC**：每张图一个 `<stem>.xml`，内含 `<size>` 与若干 `<object><bndbox>`。
- **COCO**：目录下一个 `annotations.json`，含 `images / annotations / categories`。
- **YOLO**：`labels/<stem>.txt`，每行 `class_id cx cy w h`（归一化）；此格式必须在后续流程中提供类别顺序。

### 5.2 输出（YOLO 格式）

标签每行：`class_id cx cy w h`，坐标均为相对图像宽高的归一化值（0~1）。`data.yaml` 关键字段：

```yaml
path: <数据集根目录绝对路径>
train: images/train
val: images/val
test: images/test
names:
  0: aircraft
  1: oiltank
  2: overpass
  3: playground
nc: 4
```

---

## 6. 命令行 / 脚本测试

除图形界面外，核心服务也可直接通过脚本调用：

```bash
# 端到端冒烟测试（infer / eval / train / all）
python docs/func_test.py infer
python docs/func_test.py eval
python docs/func_test.py train
python docs/func_test.py all

# GUI 离线构建自检（不弹窗，校验 5 个页签可正常创建）
python docs/build_check.py
```

`func_test.py` 默认使用：

- 数据集：`data/processed/rsod/data.yaml`
- 已训练权重：`weights/rsod_best.pt`
- 预训练权重：`weights/yolo11n.pt`

### 6.1 教学实验脚本（labs/）

本工程同时作为教学实验平台：`labs/` 目录下每个脚本对应一个可**单独运行、单独验收**的实验步骤，默认使用本机 rsod 数据集与 `weights/` 下权重。

| 实验 | 脚本 | 作用 |
| --- | --- | --- |
| 0 | `labs/lab0_env_check.py` | 环境与资料自检 |
| 1 | `labs/lab1_dataset_prepare.py` | 标注转换 + 划分 + 生成 `data.yaml` |
| 2 | `labs/lab2_dataset_validate.py` | 数据集质检 |
| 3 | `labs/lab3_train.py` | 模型训练（CPU 冒烟配置） |
| 4 | `labs/lab4_eval.py` | 模型评估 |
| 5 | `labs/lab5_infer.py` | 模型推理 |
| 6 | `labs/lab6_gui_check.py` | Qt5 界面离线构建自检（不弹窗） |

```bash
.venv\Scripts\python.exe labs\lab0_env_check.py
.venv\Scripts\python.exe labs\lab1_dataset_prepare.py
.venv\Scripts\python.exe labs\lab2_dataset_validate.py
.venv\Scripts\python.exe labs\lab3_train.py
.venv\Scripts\python.exe labs\lab4_eval.py
.venv\Scripts\python.exe labs\lab5_infer.py
.venv\Scripts\python.exe labs\lab6_gui_check.py
```

完整实验目标、接口契约、实现要点、验收标准、思考题与评分标准见 [`docs/实验指导书.md`](docs/实验指导书.md)；脚本参数与退出码约定见 [`labs/README.md`](labs/README.md)。

---

## 7. 常见问题（FAQ）

**Q1：弹窗 “This application failed to start because no Qt platform plugin could be initialized.”？**

这是 Qt5 平台插件未能初始化。最常见原因是 **PyQt5 被装进了工程 `.venv`（中文路径）**。处理步骤：

1. 从工程 `.venv` 卸载中文路径下的 PyQt5：

   ```bash
   .venv\Scripts\python.exe -m pip uninstall -y PyQt5 PyQt5-Qt5 PyQt5-sip pyqt5_sip
   ```

2. 确认 ASCII 目录 `%LOCALAPPDATA%\YOLOPlatform\pylibs` 下已有 PyQt5（缺失则按 3.2 节 `--target` 安装）；`bootstrap.py` 会自动优先加载它并指定插件目录。
3. 重启 `run_gui.py`。

> 切勿在工程 `.venv` 中执行 `pip install PyQt5`；PyQt5 只应存在于 ASCII 目录。

**Q2：报错 `c10.dll` 初始化失败（WinError 1114）？**
通常是 Qt5 的 bin 目录被前置到 `PATH`，其捆绑的 VC / OpenMP 运行库抢占了 torch 依赖。本工程 `bootstrap.py` 已按“先 torch 后 Qt、不前置 Qt bin 到 PATH”的顺序处理；请勿自行把 Qt5 `bin` 加到系统 `PATH` 最前面。

**Q3：找不到 `torch / ultralytics / cv2`？**
当前解释器未安装重依赖。请在 PyCharm 中把解释器切换为工程 `.venv`（见 3.1），或确认启动脚本使用的 `python.exe` 已安装 torch / ultralytics / opencv；可参考 `requirements.txt` 安装。

**Q4：训练 / 评估时提示数据集找不到？**
确认 `data.yaml` 路径正确，且 `path` 指向处理后数据集根目录；训练前请先在“数据准备”页完成转换与划分。

**Q5：CPU 下训练很慢？**
CPU 环境建议先减小 `epochs / imgsz / batch`、使用 `fraction` 子集跑通流程；正式训练建议使用带 NVIDIA GPU 的环境，并在 `device` 中填写显卡编号。

**Q6：原始数据集会被修改吗？**
不会。平台只**读取**原始目录的图像与标注；所有转换结果、缓存、训练 / 评估 / 推理产物都写入本工程目录（`data/processed`、`runs`、`weights`）。

---

## 8. 重构说明（对照原系统保留的主要功能）

| 原系统功能 | 重构后位置 | 说明 |
| --- | --- | --- |
| VOC / COCO / YOLO → YOLO 标注转换 | `core/dataset_pipeline.py` | 几何归一化规则保持一致（中心点 + 宽高，0~1） |
| 随机划分 train / val / test | `core/dataset_pipeline.py` | 支持比例与种子，可复现 |
| 样本物化与 `data.yaml` 生成 | `core/dataset_pipeline.py` | 输出标准 YOLO 数据集目录 |
| 数据一致性 / 几何 / 类别质检 | `core/validator.py` | 问题分级（ERROR/WARN/INFO）并给出样本 |
| 训练调度与指标抽取 | `core/trainer.py` | 轮次回调、P/R/mAP、best.pt 归档 |
| 验证集评估 | `core/evaluator.py` | P/R/mAP50/mAP50-95、分类别 mAP |
| 多源推理与统计 | `core/inferencer.py` | 图 / 目录 / 视频 / 摄像头 / 流，逐帧回调、检测统计、可取消 |
| 桌面可视化 | `yolo_platform/gui/` | PyQt5 五个页签 + 后台线程 + 信号回传 |

> 原系统中的 lineage 台账、身份戳记、注册表、钩子链、线程化帧管线等重型工程化封装，在重构版中做了简化：核心业务流程与对外功能保持一致，实现代码为全新编写，不复制原有受版权约束的源码片段。
