# 第 4 次作业复现与验收

[报告](report/HW04-目标检测实验报告.docx) · [计划与验收](STATUS.md) · [截图](evidence/) · [数值与预测](results/) · [任务回执](tasks/)

## 运行条件

使用仓库根目录 [P02 环境](../../docs/coordination/P02.md)，Python 3.11、Ultralytics 8.4.249、PyTorch 2.15.0+cu132。本次在 RTX 4070 Laptop GPU 上训练。仅做非 Qt 部分。Python 脚本直接运行，无构建步骤。原始图像和 XML 仅读取，实验输出放在教学工程的独立目录中。

## 完整运行顺序

以下 PowerShell 命令用于有原始数据和本地权重的干净工作副本。首次转换会创建 `hw04_s42`。教学脚本会重建同名目录，已运行的副本请直接查看日志和结果。命令假定 GPU 编号为 0，框架的联网及自动安装已关闭。

```powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
$hw = (Resolve-Path 'assignments/HW04').Path
$env:YOLO_OFFLINE = 'true'
$env:YOLO_AUTOINSTALL = 'false'
$env:MPLBACKEND = 'Agg'
$env:YOLO_CONFIG_DIR = "$hw/private/config"
$env:MPLCONFIGDIR = "$hw/private/mpl"
$env:YOLO_PLATFORM_QT_LIBS = "$hw/private/disabled"
& $py -B -X utf8 -m unittest discover -s tests -p 'test_hw04*.py' -v
Push-Location -LiteralPath 'YOLO训练平台/YOLO训练平台'
try {
    foreach ($dir in @('data/processed/hw04_s42','data/processed/hw04_grouped','runs/train/hw04_smoke','runs/train/hw04_full','runs/val/hw04_lab_val','runs/val/hw04_lab_test','runs/val/hw04_export_val','runs/val/hw04_export_test','runs/infer/hw04_c25','runs/infer/hw04_c50')) {
        if (Test-Path -LiteralPath $dir) { throw "请使用新的工作副本，已有 $dir" }
    }
    foreach ($step in @(
        'labs/lab1_dataset_prepare.py --raw data/raw/rsod --name hw04_s42 --train 0.8 --val 0.1 --seed 42 --format pascal_voc',
        '../../assignments/HW04/code/check_boxes.py --apply',
        'labs/lab2_dataset_validate.py --yaml data/processed/hw04_s42/data.yaml',
        '../../assignments/HW04/code/group_split.py',
        'labs/lab2_dataset_validate.py --yaml data/processed/hw04_grouped/data.yaml',
        'labs/lab3_train.py --data data/processed/hw04_grouped/data.yaml --model weights/yolo11n.pt --name hw04_smoke --epochs 1 --imgsz 320 --batch 4 --workers 0 --fraction 0.04 --seed 42 --device cpu',
        'labs/lab3_train.py --data data/processed/hw04_grouped/data.yaml --model weights/yolo11n.pt --name hw04_full --epochs 15 --imgsz 416 --batch 12 --workers 0 --fraction 1.0 --seed 42 --device 0',
        'labs/lab4_eval.py --data data/processed/hw04_grouped/data.yaml --weights runs/train/hw04_full/weights/best.pt --split val --imgsz 416 --batch 16 --conf 0.001 --iou 0.6 --device 0 --workers 0 --name hw04_lab_val',
        'labs/lab4_eval.py --data data/processed/hw04_grouped/data.yaml --weights runs/train/hw04_full/weights/best.pt --split test --imgsz 416 --batch 16 --conf 0.001 --iou 0.6 --device 0 --workers 0 --name hw04_lab_test',
        '../../assignments/HW04/code/evaluate_export.py --data data/processed/hw04_grouped/data.yaml --weights runs/train/hw04_full/weights/best.pt --split val --imgsz 416 --batch 16 --conf 0.001 --iou 0.6 --device 0 --export-coco --plot-pr --name hw04_export_val',
        '../../assignments/HW04/code/evaluate_export.py --data data/processed/hw04_grouped/data.yaml --weights runs/train/hw04_full/weights/best.pt --split test --imgsz 416 --batch 16 --conf 0.001 --iou 0.6 --device 0 --export-coco --plot-pr --name hw04_export_test',
        'labs/lab5_infer.py --weights runs/train/hw04_full/weights/best.pt --source data/processed/hw04_grouped/images/test --imgsz 416 --conf 0.25 --iou 0.7 --name hw04_c25',
        'labs/lab5_infer.py --weights runs/train/hw04_full/weights/best.pt --source data/processed/hw04_grouped/images/test --imgsz 416 --conf 0.5 --iou 0.7 --name hw04_c50'
    )) {
        $params = $step.Split(' ')
        & $py -B -X utf8 -u @params
        if ($LASTEXITCODE -ne 0) { throw "检查失败 $step" }
    }
} finally { Pop-Location }
```

随机种子固定为 42。首次输出和最终分组目录均保留，后者供训练、评估和推理共用。新的运行受硬件、环境和模型版本影响，耗时和指标可能有差异。

## 实测结果与核验

- 原始清单见 [split.csv](results/split.csv) 和 [dataset.json](results/dataset.json)。两者对应分组前的数据，21 个裁边框单列在 [boxes.csv](results/boxes.csv)。[swaps.csv](results/swaps.csv) 逐行记录分组变化。对每组跨集同图保留靠前划分，将另一张与同类、目标数最接近的单独样本交换，数量差相同时按文件名选择。复查 872 个不同文件摘要后确认跨集同图为零。像素相近但不同的图像仍可能存在。
- [训练记录](results/train.csv) 来自 `runs/train/hw04_full/results.csv`。按同一行读取损失和验证指标，保留最终单独复验的 [终端摘要](evidence/03_best.png)。命令总耗时包含初始化、训练循环和结束复验。
- [导出说明](code/EXPORT.md) 与 [CLI 说明](code/CLI.md) 给出两项拓展的独立入口。评估使用原生 YOLO 指标。原入口提示可选的 faster-coco-eval 未安装，未使用该库重新计分。扩展入口写出配套索引和 COCO 格式检测列表。验证、测试分开编号，分别在 [coco_val](results/coco_val/) 和 [coco_test](results/coco_test/) 中查看。测试集推理目录为 `runs/infer/hw04_c25` 和 `runs/infer/hw04_c50`。
- 在本次工作副本的仓库根目录运行 `& $py -B -X utf8 assignments/HW04/code/audit_outputs.py` 可复查训练权重、划分、指标、导出字段和推理计数。结果见 [audit.txt](results/audit.txt)。实验 4 使用 NMS IoU=0.6，实验 5 使用 0.7，不把两次的检测数直接等同。
- 原始命令输出保存在本地 `private/logs/`。截图通过 [capture_log.py](code/capture_log.py) 和 [evidence.py](code/evidence.py) 离线排版截取，展示关键行和相对路径。原始日志、截图工作目录、具名文件、运行缓存、数据集副本和模型权重仅供本地核验。
