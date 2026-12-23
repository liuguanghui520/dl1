# CIFAR-10 图像分类实验

[实验清单与截图](STATUS.md) · [Word 报告](report/HW03-CIFAR10.docx) · [原题](../../2026-东北大学-深度学习-第3次作业.md)

## 复现实验

按[仓库环境说明](../../README.md)准备 Python 3.11 与非 Qt 依赖，使用仓库中的 CIFAR-10 数据。脚本直接运行，无构建步骤。下列命令在仓库根目录、PowerShell 7 中执行。已经归档的结果无需重新计算。如需重跑，请在独立副本中执行，避免覆盖该副本中相同编号的图、日志和权重。

```powershell
$python = '.\.venv\Scripts\python.exe'
$hw = 'assignments/HW03'
$env:MPLCONFIGDIR = Join-Path (Get-Location) "$hw/private/mpl"
New-Item -ItemType Directory -Path "$hw/evidence","$hw/private" -Force | Out-Null
& $python -B -X utf8 -u -m tools.check_p02 --hw HW03
foreach ($case in 'E01','E02','E03','E04','E05','E06','E90-1') {
  & $python -B -X utf8 -u "$hw/code/run_lab.py" $case
  if ($LASTEXITCODE -ne 0) { throw "检查 $case 的运行输出" }
}
& $python -B -X utf8 "$hw/code/compare_runs.py"
$log = "$hw/evidence/E90-2.txt"
"python assignments/HW03/code/gradcam.py" | Set-Content -LiteralPath $log -Encoding utf8NoBOM
& $python -B -X utf8 -u "$hw/code/gradcam.py" | Tee-Object -FilePath $log -Append
$rc = $LASTEXITCODE
"退出码 $rc" | Add-Content -LiteralPath $log -Encoding utf8NoBOM
if ($rc -ne 0) { throw "检查 Grad-CAM 输出" }
& $python -B -X utf8 -m unittest discover -s tests -p 'test_hw03*.py' -v
```

实验 1 的测试集逐类统计独立读取原始标签，复算命令见 [counts.md](results/E01/counts.md)。实验 2 固定训练集下标 7。实验 6 固定测试集下标 123。下标从 0 开始。

## 计算与证据

- [运行入口](code/run_lab.py)调用教学脚本原有的 `main()`，保留模型、变换、损失、优化器和前向计算。用进程内临时设置分开各项输出，避免改动工程自带的 `outputs/`。原脚本打印的目录名以日志开头的映射为准。图、指标和时间存入 `results/<编号>/`，权重仅存入本机 `private/<编号>/models/`。工程自带的权重不参与评估。
- 训练使用 CPU、6 个计算线程、Adam、学习率 0.001、批量 64。按教学接口的种子 0 和 1 分别抽取训练与测试子集。初始化种子为 2026，采样器种子为 2027，训练图像变换单独使用种子 2028，避免影响 Dropout。各轮耗时包含训练和测试，排除启动、数据集加载、保存和绘图。日志末尾耗时从进入实验调用流程开始计算。
- [增强对照](code/compare_runs.py)核对初始权重、子集和每轮采样顺序的摘要，取同一轮“增强组减基线组”的测试准确率差值。保存逐轮差值和并排曲线，[增强组原始曲线](results/E90-1/训练曲线_smallcnn.png)同时保留。
- E05 与 E04 同用种子 1 抽出的 800 张测试图。逐样本真值与预测保留在 [predictions.csv](results/E05/predictions.csv)。E06 使用同一模型，按单独指定的下标抽样。[Grad-CAM](code/gradcam.py)要求 E04 与 E05 的权重校验值相同，核对原始下标和标签后对预测类别的得分求梯度。各张图分别归一化，不能跨图比较绝对强度。
- 证据目录的 TXT 为运行标准输出，PNG 为这些输出的离线排版截图。实验 1 和 5 的 `-columns` 文件把十行类别值按五行两列排列，原始记录均保留。运行截图中的相对命令以 `assignments/HW03` 为工作目录，Grad-CAM 命令以仓库根目录为工作目录。

## 可选的本地日志截图

[截图工具](code/capture.cjs)使用 Node.js、可由 Node 解析的 Playwright 和本机 Edge。它读取现有日志，用独立的离线页面截图，不重新运行实验。复现示例如下。

```powershell
node assignments/HW03/code/capture.cjs E01 E02 E03 E04 E05 E06 E90-1 E90-2
$env:HW03_COMPACT='1'
node assignments/HW03/code/capture.cjs E01 E05
Remove-Item Env:HW03_COMPACT
```
