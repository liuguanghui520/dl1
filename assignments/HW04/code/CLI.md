# HW04 核心层命令行接口

指导书拓展 6 复用教学工程的 `validate_dataset` 和 `run_inference`。从仓库根目录使用已通过 [P02](../../../docs/coordination/P02.md) 的 Python 3.11 环境。脚本无需构建，校验不加载模型。

## 运行

```powershell
$python = '.\.venv\Scripts\python.exe'
$cli = 'assignments/HW04/code/hw04_cli.py'
$project = 'YOLO训练平台/YOLO训练平台'
$data = "$project/data/processed/hw04_grouped"

& $python -B -X utf8 $cli --help
& $python -B -X utf8 $cli validate --yaml "$data/data.yaml"
& $python -B -X utf8 $cli infer --help
& $python -B -X utf8 $cli infer --weights "$project/runs/train/hw04_full/weights/best.pt" --source "$data/images/test" --imgsz 416 --conf 0.25 --iou 0.7 --output-dir hw04_cli_demo
```

示例复用实验 3 的自训权重和分组后的测试集，需先完成数据准备与训练。复核实验 5 的另一组结果时，改用 `--conf 0.5` 并指定新的输出名。输入路径相对当前工作目录，也可用本地绝对路径。只使用可信的本地 `.pt` 文件。推理支持单张图片、图片目录或本地视频，拒绝摄像头编号和流地址。

- `--output-dir` 指定教学工程 `runs/infer/` 下的新子目录，默认名为 `hw04_cli`。重复名称会返回错误。只需统计时改用 `--no-save`。
- `--device` 可指定 `cpu` 或 GPU 编号。省略即由框架选择。`--max-det` 默认每帧最多 300 个框。
- 两个子命令向标准输出写入单个 JSON 对象，框架日志走标准错误。退出码 0 表示通过或推理成功，1 表示质检发现 ERROR 或运行失败，2 表示参数或路径错误。`--help` 单独显示文本帮助。

## 读取与复核

```powershell
$json = & $python -B -X utf8 $cli validate --yaml "$data/data.yaml"
$exit = $LASTEXITCODE
$result = $json | ConvertFrom-Json
$result.level_counts
$result.split_counts
$result.class_counts
if ($exit -ne 0) { throw $json }
```

校验结果还含 `ok`、`names` 和 `issues`，可根据明细定位问题。推理结果的 `stats` 中，`frames` 为帧数，`detections` 为检测总数，`per_class` 为各类计数，`avg_fps` 为平均帧率。对照时应逐项核对计数，耗时与帧率会波动。`output_dir` 返回相对教学工程的路径，禁用保存时为 `null`。

## 离线测试

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_hw04_cli.py' -v
```

测试使用临时图片、YOLO 标签和 YAML 调用真实校验器，通过模拟模型检查核心层收到的源路径、阈值、设备、保存位置和逐帧统计。测试不下载或加载模型，也不启用摄像头。
