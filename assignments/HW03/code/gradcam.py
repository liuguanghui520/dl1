"""HW03 拓展二。从仓库根执行 python assignments/HW03/code/gradcam.py。"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

HW = Path(__file__).resolve().parents[1]
RESULTS = HW / "results"
OUT = RESULTS / "E90-2"
NAMES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")


def select_examples(rows):
    """优先在出现次数最多的单向误判中配对，同频时按 E05 顺序选样。"""
    if not rows:
        raise ValueError("E05 预测表为空")
    correct = [r for r in rows if r[1] == r[2]]
    errors = [r for r in rows if r[1] != r[2]]
    if not correct or not errors:
        return [rows[0]]
    labels = {r[1] for r in correct}
    counts = Counter((y, p) for _, y, p in errors if y in labels)
    if not counts:
        return [correct[0], errors[0]]
    pair = counts.most_common(1)[0][0]
    return [next(r for r in correct if r[1] == pair[0]),
            next(r for r in errors if r[1:] == pair)]


def gradcam(model, layer, x, expected):
    """单样本预测类 logit 的 Grad-CAM，返回原始正响应和等大相对热图。"""
    if x.ndim != 4 or x.size(0) != 1:
        raise ValueError("需要一张 NCHW 输入图像")
    features = []
    handle = layer.register_forward_hook(lambda m, args, output: features.append(output))
    try:
        logits = model(x)
    finally:
        handle.remove()
    pred = int(logits.argmax(dim=1).item())
    if pred != expected:
        raise ValueError(f"当前模型预测 {pred}，与 E05 记录 {expected} 不一致")
    activation, = features
    score = logits[0, pred]
    gradient, = torch.autograd.grad(score, activation)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    coarse = (activation.detach() * weights).sum(dim=1, keepdim=True).relu()
    if not torch.isfinite(coarse).all():
        raise ValueError("Grad-CAM 含非有限数值")
    heat = F.interpolate(coarse, x.shape[-2:], mode="bilinear", align_corners=False)
    if heat.max() > 0:
        heat = heat / heat.max()
    return (coarse[0, 0].numpy(), heat[0, 0].numpy(), score.item(),
            logits.detach().softmax(dim=1)[0, pred].item())


def draw_summary(panels):
    """左侧保留样本编号及真值，右侧色标仅用于读取每张图内部的相对强度。"""
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    font = {"family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "fontsize": 14}
    height = 0.8 + 2.2 * len(panels)
    fig = Figure(figsize=(9.4, height), dpi=180, facecolor="white")
    FigureCanvasAgg(fig)
    xs = (0.203, 0.442, 0.681)
    width = 0.218
    for x, label in zip(xs, ("原图", "相对响应", "叠加图")):
        fig.text(x + width / 2, 1 - 0.35 / height, label, **font, ha="center", va="center")
    for i, (item, images) in enumerate(panels):
        y = 1 - (0.64 + 2.2 * i + 9.4 * width) / height
        mid = y + 9.4 * width / (2 * height)
        status = "正确" if item["true"] == item["pred"] else "误判"
        fig.text(0.012, mid + 0.55 / height, f'{status}  #{item["index"]}',
                 **font, va="center", fontweight="bold", color="#143653")
        details = (f'真值  {NAMES[item["true"]]}\n预测  {NAMES[item["pred"]]}'
                   f'\n置信度  {item["probability"]:.1%}')
        fig.text(0.012, mid - 0.16 / height, details, **font, va="center", linespacing=1.5)
        for x, img in zip(xs, images):
            ax = fig.add_axes((x, y, width, 9.4 * width / height))
            ax.imshow(img, interpolation="nearest")
            ax.set_axis_off()
    axis = fig.add_axes((0.927, y, 0.016, 1 - 0.64 / height - y))
    scale = ScalarMappable(norm=Normalize(0, 1), cmap=colormaps["inferno"])
    fig.colorbar(scale, cax=axis, ticks=[0, 0.5, 1])
    axis.tick_params(labelsize=13)
    fig.savefig(OUT / "gradcam.png")


def main():
    from matplotlib import colormaps

    sys.path.insert(0, str(HW.parents[1] / "图像分类" / "图像分类"))
    from cls_platform.core import dataset, models

    start = time.perf_counter()
    torch.set_num_threads(4)
    weight = HW / "private/E04/models/resnet18.pt"
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    for case in ("E04", "E05"):
        run = json.loads((RESULTS / case / "run.json").read_text("utf8"))
        if run["weight_sha256"] != digest:
            raise ValueError(f"权重与 {case} 不一致")
    csv_file = RESULTS / "E05/predictions.csv"
    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        rows = [(int(r["index"]), int(r["true"]), int(r["pred"])) for r in csv.DictReader(f)]
    ds = dataset.load_cifar10(train=False)
    tf = dataset.build_transform(train=False)
    net = models.build_model("resnet18")
    net.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    net.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    print("ResNet18 | CPU | layer4[-1] | 目标为预测类 logit")
    print("E04 与 E05 权重校验通过，E05 预测记录数", len(rows))
    panels = []
    for index, true, pred in select_examples(rows):
        if not 0 <= index < len(ds):
            raise ValueError(f"测试集下标 {index} 越界")
        image, label = ds[index]
        if label != true:
            raise ValueError(f"测试集下标 {index} 的真值与 E05 不一致")
        grid, heat, logit, prob = gradcam(net, net.layer4[-1], tf(image)[None], pred)
        rgb = colormaps["inferno"](heat, bytes=True)[:, :, :3]
        colored = Image.fromarray(rgb)
        overlay = Image.blend(image, colored, 0.45)
        images = (image, colored, overlay)
        files = [f"{index}_{key}.png" for key in ("original", "heat", "overlay")]
        for img, name in zip(images, files):
            img.save(OUT / name)
        cell = None
        if grid.max() > 0:
            cell = [int(v) + 1 for v in np.unravel_index(grid.argmax(), grid.shape)]
        item = dict(index=index, true=true, pred=pred, true_name=ds.classes[true],
                    pred_name=ds.classes[pred], predicted_logit=logit, probability=prob,
                    input_size_wh=image.size, raw_positive_grid=grid.tolist(),
                    peak_row_col_1based=cell, files=files)
        panels.append((item, images))
        print(f"#{index}  真值 {NAMES[true]}  预测 {NAMES[pred]}  "
              f"置信度 {prob:.2%}  峰值格（行、列）{cell}")
    draw_summary(panels)
    summary = dict(
        model="resnet18", device="cpu", weight_sha256=digest,
        predictions_sha256=hashlib.sha256(csv_file.read_bytes()).hexdigest(),
        target_layer="layer4[-1]", target="预测类的 Softmax 前 logit",
        selection="同真值且有正确样本的最高频定向误判，各取评估顺序中的首例。"
                  "若无同类配对则各取首例，若结果全对或全错只取首例。",
        method="空间梯度取均值后按通道加权求和，ReLU 后双线性插值至原图大小。"
               "逐图除以最大值，若全零则保留零且峰值格为空。叠加热图权重为 45%。",
        limits="4×4 响应格从左上角起按行、列从 1 编号。插值不增加空间细节，"
               "色值仅在单张图内可比，无法据此确定目标边界或误判的因果关系。",
        samples=[panel[0] for panel in panels], elapsed_s=time.perf_counter() - start,
    )
    (OUT / "gradcam.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8")
    print("已保存至 assignments/HW03/results/E90-2/，汇总图 gradcam.png")


if __name__ == "__main__":
    main()
