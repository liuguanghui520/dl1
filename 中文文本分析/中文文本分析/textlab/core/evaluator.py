# -*- coding: utf-8 -*-
"""模型评估：准确率、宏平均 F1、每类召回、混淆矩阵、易混类别对。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from . import paths


@dataclass
class EvalResult:
    acc: float
    macro_f1: float
    per_class: dict = field(default_factory=dict)   # {类别: {precision, recall, f1}}
    confusion: np.ndarray | None = None
    top_pairs: list = field(default_factory=list)   # [(真, 误判, 次数)]
    report: str = ""


def evaluate(model, texts: list[str], labels: list[str]) -> EvalResult:
    classes = list(paths.CLASSES)
    pred = model.predict(texts)
    y_true = [classes.index(l) for l in labels]
    y_pred = [classes.index(p) for p in pred]

    acc = float(accuracy_score(y_true, y_pred))
    macro = float(f1_score(y_true, y_pred, average="macro"))

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)),
                                                 zero_division=0)
    per_class = {c: {"precision": round(float(p[i]), 4),
                     "recall": round(float(r[i]), 4),
                     "f1": round(float(f[i]), 4)}
                 for i, c in enumerate(classes)}

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))

    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((classes[i], classes[j], int(cm[i, j])))
    pairs.sort(key=lambda x: -x[2])

    return EvalResult(
        acc=round(acc, 4), macro_f1=round(macro, 4), per_class=per_class,
        confusion=cm, top_pairs=pairs[:5],
        report=classification_report(y_true, y_pred, target_names=classes,
                                     zero_division=0, digits=4),
    )
