# 实验 4 拓展 · 导出 COCO 检测结果和 PR 曲线

在仓库根目录使用 [P02 环境](../../../docs/coordination/P02.md) 的 Python 3.11 和 Ultralytics 8.4.249。脚本直接运行，无构建步骤。下面用本地课程权重演示参数形式。复现实验时应改用实验 4 实际选定的权重，并保持划分、图像尺寸、设备及其余参数一致。

```powershell
$p = "YOLO训练平台/YOLO训练平台"
.\.venv\Scripts\python.exe -B -X utf8 -u assignments/HW04/code/evaluate_export.py --data "$p/data/processed/hw04_grouped/data.yaml" --weights "$p/weights/rsod_best.pt" --split val --imgsz 416 --device 0 --batch 16 --conf 0.001 --iou 0.6 --name hw04_demo_val --export-coco --plot-pr
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p 'test_hw04_export.py' -v
```

每次使用新的 `--name`。目录为教学工程内 `runs/val/<name>/`。运行另一划分时将 `--split` 改成 `test`，CPU 运行用 `--device cpu`。只读本地可信权重，使用实验 1 格式的 YAML。两个输出开关可分别启用。

- `metrics.json` 记录选项、评估图数、总体 P、R、mAP50、mAP50-95 和每类标注数、P、R、AP50、AP50-95。分类别使用 `box.class_result` 和 `ap_class_index` 对齐，避免把 `maps` 的多阈值均值误记成 AP50。未出现的真值类别不参与均值。
- `--export-coco` 从同一次评估的 NMS 结果生成 `predictions.json`。图像按本划分文件名升序从 1 编号，类别编号取 YOLO 类号加 1。`coco_index.json` 给出对应文件名、原图尺寸和类别名。跨划分使用时须分别读取配套索引。每条检测的 `bbox` 表示原图像素下的左上角横坐标、纵坐标、宽和高。还原至原图后零面积的框单独计数并跳过。回读核验要求图像与类别有效、框在原图内、置信度有效、导出条数等于 NMS 总数减退化框数。这里只导出 COCO 格式，评分沿用 YOLO 的检测评估器。
- `--plot-pr` 将 IoU 取 0.50 时各类的插值精确率包络及宏平均保存为 `PR_curve.png`。横轴是召回率，纵轴是插值精确率。另由置信度曲线插值得到 `interpolated_macro_pr50` 的阈值对照，便于量化取舍。它与按类别求包络后再平均的 PR 图有不同的横轴和平均次序。总体 P、R 使用框架按平滑宏平均 F1 选取的工作点。
