# -*- coding: utf-8 -*-
"""页签 4：分类模型训练与评估（后台线程）。"""
from __future__ import annotations

from PyQt5.QtCore import QThread
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from ...core import corpus, paths, sampledata, trainer, evaluator, visualize
from .. import widgets
from ..workers import TaskWorker


def train_job(cb, cancel, model_name: str, epochs: int):
    log = cb["log"]
    path = sampledata.ensure_corpus()
    data = corpus.load_jsonl(path)
    train, test = corpus.split_train_test(data)
    log(f"训练集 {len(train)}，测试集 {len(test)}，模型 {model_name}")

    res = trainer.train_model(train.texts, train.labels, model_name=model_name,
                              epochs=epochs, log=log)
    if not res.success:
        return {"ok": False, "message": res.message}
    if cancel.is_set():
        return {"ok": False, "message": "已取消"}

    ev = evaluator.evaluate(res.model, test.texts, test.labels)
    saved = trainer.save_model(res.model)
    return {"ok": True, "model": model_name, "train_acc": res.train_acc,
            "eval": ev, "history": res.history, "saved": str(saved)}


class TrainTab(QWidget):
    def __init__(self):
        super().__init__()
        self.model = QComboBox()
        self.model.addItems(paths.MODEL_NAMES)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 20)
        self.epochs.setValue(5)
        self.btn = widgets.button("开始训练")
        self.btn.clicked.connect(self.start)
        self.stop_btn = widgets.button("停止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.log = widgets.log_box("训练日志")
        self.thread = None
        self.worker = None

        row = QHBoxLayout()
        row.addWidget(QLabel("模型"))
        row.addWidget(self.model)
        row.addWidget(QLabel("epochs"))
        row.addWidget(self.epochs)
        row.addWidget(self.btn)
        row.addWidget(self.stop_btn)

        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.log, 1)

    def start(self):
        self.btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.thread = QThread()
        self.worker = TaskWorker(train_job, model_name=self.model.currentText(),
                                 epochs=self.epochs.value())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.signals.log.connect(lambda s: widgets.append(self.log, s))
        self.worker.signals.finished.connect(self.done)
        self.worker.signals.failed.connect(self.failed)
        self.worker.signals.finished.connect(self.thread.quit)
        self.thread.start()

    def stop(self):
        if self.worker:
            self.worker.request_cancel()
            widgets.append(self.log, "已请求停止…")

    def _reset(self):
        self.btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def done(self, result):
        self._reset()
        if not result.get("ok"):
            widgets.append(self.log, f"失败：{result.get('message')}")
            return
        ev = result["eval"]
        widgets.append(self.log, f"训练准确率 {result['train_acc']:.4f}，"
                                  f"测试准确率 {ev.acc:.4f}，宏 F1 {ev.macro_f1:.4f}")
        for c, m in ev.per_class.items():
            widgets.append(self.log, f"  {c}: P={m['precision']:.3f} "
                                      f"R={m['recall']:.3f} F1={m['f1']:.3f}")
        if ev.top_pairs:
            widgets.append(self.log, f"最易混：{ev.top_pairs[:3]}")
        visualize.plot_history(result["history"], paths.figure_path("train_curve.png"))
        if ev.confusion is not None:
            visualize.plot_confusion(ev.confusion, list(paths.CLASSES),
                                     paths.figure_path("confusion.png"))
        widgets.append(self.log, f"模型已保存：{result['saved']}")

    def failed(self, msg):
        self._reset()
        widgets.append(self.log, msg)
