"""Run one original CIFAR lab with isolated outputs and capture its actual metrics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import runpy
import sys
import time
from contextlib import ExitStack, redirect_stdout
from datetime import datetime
from unittest.mock import patch

import numpy as np
import torch
import torchvision

HW = Path(__file__).resolve().parents[1]
PROJECT = HW.parents[1] / "图像分类" / "图像分类"
LABS = PROJECT / "labs"
sys.path[:0] = [str(PROJECT), str(LABS)]
os.environ["MPLBACKEND"] = "Agg"

from cls_platform.core import dataset, evaluator, paths, predict, trainer, visualize

CASES = {
    "E01": ("lab1_dataset_vis.py", []),
    "E02": ("lab2_augment.py", ["--index", "7"]),
    "E03": ("lab3_train_smallcnn.py", ["--epochs", "3"]),
    "E04": ("lab4_train_resnet18.py", ["--epochs", "2"]),
    "E05": ("lab5_evaluate.py", ["--model", "resnet18", "--test-size", "800"]),
    "E06": ("lab6_predict.py", ["--model", "resnet18", "--index", "123"]),
    "E90-1": ("lab3_train_smallcnn.py", ["--epochs", "3", "--augment"]),
}
SEED = 2026


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


class SeparateTransform:
    """Use a private CPU RNG stream so image transforms cannot shift Dropout."""
    def __init__(self, transform):
        self.transform = transform
        self.state = torch.Generator().manual_seed(SEED + 2).get_state()

    def __call__(self, image):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.state)
            value = self.transform(image)
            self.state = torch.get_rng_state()
        return value


class Tee:
    def __init__(self, log):
        self.log = log

    def write(self, data):
        self.log.write(data)
        return sys.__stdout__.write(data)

    def flush(self):
        self.log.flush()
        sys.__stdout__.flush()


def observe_training(stack, result):
    loaders, build = dataset.build_loaders, trainer.build_model
    train, evaluate, fit = trainer.train_one_epoch, trainer.evaluate, trainer.train_model
    result["epochs_s"] = []
    result["order_sha256"] = []

    def fixed_loaders(*args, **kwargs):
        tl, vl, tr, te = loaders(*args, **kwargs)
        assert tl.num_workers == 0
        tl.sampler.generator = torch.Generator().manual_seed(SEED + 1)
        tr.dataset.transform = SeparateTransform(tr.dataset.transform)
        result.update(train_sha256=digest(tr.indices), test_sha256=digest(te.indices))
        return tl, vl, tr, te

    def new_model(*args, **kwargs):
        net = build(*args, **kwargs)
        h = hashlib.sha256()
        for w in net.parameters():
            h.update(w.detach().cpu().numpy().tobytes())
        result["initial_sha256"] = h.hexdigest()
        return net

    start = None

    def train_timed(model, loader, *args, **kwargs):
        nonlocal start
        # Read a clone of this epoch's sampler state without consuming the loader.
        rng = torch.Generator().set_state(loader.sampler.generator.get_state())
        shadow = torch.utils.data.RandomSampler(loader.dataset, generator=rng)
        result["order_sha256"].append(digest(list(shadow)))
        start = time.perf_counter()
        return train(model, loader, *args, **kwargs)

    def test_timed(*args, **kwargs):
        scores = evaluate(*args, **kwargs)
        result["epochs_s"].append(time.perf_counter() - start)
        return scores

    def train_recorded(**kwargs):
        run = fit(**kwargs)
        result.update(history=run.history, parameter_count=run.num_params,
                      config={k: v for k, v in kwargs.items() if k != "cb"})
        if run.success:
            result["weight_sha256"] = hashlib.sha256(run.model_path.read_bytes()).hexdigest()
            print("各轮训练与测试耗时 (s):", *(f"{s:.2f}" for s in result["epochs_s"]))
        return run

    for module, key, value in [
        (dataset, "build_loaders", fixed_loaders), (trainer, "build_model", new_model),
        (trainer, "train_one_epoch", train_timed), (trainer, "evaluate", test_timed),
        (trainer, "train_model", train_recorded),
    ]:
        stack.enter_context(patch.object(module, key, value))


def observe_evaluation(stack, result, out):
    collect = evaluator.collect_predictions
    classify = predict.predict_image

    def record(model, loader, device):
        y, p = collect(model, loader, device)
        indices = loader.dataset.indices
        with (out / "predictions.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["index", "true", "pred"])
            writer.writerows(zip(indices, y, p, strict=True))
        stats = evaluator.analyze(y, p)
        result.update(matrix=stats["confusion"].tolist(), accuracy=stats["acc"],
                      recalls=stats["per_class_recall"], test_sha256=digest(indices))
        print("测试样本数:", len(indices), "  预测正确:", int((y == p).sum()))
        return y, p

    def record_one(model, image, device, topk):
        image.save(out / "sample.png")
        scores = classify(model, image, device, topk)
        result["scores"] = scores
        return scores

    stack.enter_context(patch.object(evaluator, "collect_predictions", record))
    stack.enter_context(patch.object(predict, "predict_image", record_one))


def run(case):
    os.chdir(HW)
    name, flags = CASES[case]
    out = Path("results") / case
    out.mkdir(parents=True, exist_ok=True)
    paths.OUTPUTS_DIR = out
    source = "E04" if case in ("E05", "E06") else case
    paths.MODELS_DIR = Path("private") / source / "models"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    result = dict(case=case, started=datetime.now().astimezone().isoformat(),
                  python=platform.python_version(), torch=torch.__version__,
                  torchvision=torchvision.__version__, numpy=np.__version__,
                  device="cpu", threads=torch.get_num_threads(), seed=SEED,
                  command=["labs/" + name, *flags])
    t0 = time.perf_counter()
    with ExitStack() as stack:
        log = stack.enter_context((Path("evidence") / (case + ".txt")).open("w", encoding="utf8"))
        stack.enter_context(redirect_stdout(Tee(log)))
        print("python code/run_lab.py", case)
        print("执行", *result["command"])
        print(f"CPU  |  seed={SEED}  |  outputs/ → {out.as_posix()}/")
        if case in ("E03", "E04", "E90-1"):
            observe_training(stack, result)
        if case in ("E05", "E06"):
            model = paths.model_path("resnet18")
            result["weight_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            expected = json.loads(Path("results/E04/run.json").read_text("utf8"))
            if result["weight_sha256"] != expected["weight_sha256"]:
                raise ValueError("E04 权重不匹配")
            print("权重:", model.as_posix())
            observe_evaluation(stack, result, out)
        stack.enter_context(patch.object(sys, "argv", [name, *flags]))
        rc = runpy.run_path(str(LABS / name))["main"]()
        result.update(exit_code=rc, elapsed_s=time.perf_counter() - t0)
        print(f"退出码 {rc}  |  耗时 {result['elapsed_s']:.2f} s")
        (out / "run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf8")
        return rc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    raise SystemExit(run(parser.parse_args().case))
