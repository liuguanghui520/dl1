"""Recompute evaluation from saved checkpoints and row IDs, without fitting."""
import json
import re

from lab import HW, corpus, paths, setup
from split import FILE, frozen_split


def main():
    setup()
    from sklearn.metrics import confusion_matrix
    from textlab.core import trainer

    _, test = frozen_split(corpus.load_jsonl(paths.CORPUS_FILE))
    ids = json.loads(FILE.read_text(encoding="utf-8"))["test"]
    predictions = []
    print("同一测试集 120 条   从本次保存的模型复算")
    print("模型     正确    准确率     宏 F1      训练秒数")
    for key in paths.MODEL_NAMES:
        model = trainer.load_model(paths.model_path(key))
        pred = model.predict(test.texts)
        cm = confusion_matrix(test.labels, pred, labels=paths.CLASSES)
        correct = int(cm.trace())
        acc = correct / len(test)
        macro = (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
        log = (HW / "evidence" / f"05_{key}.log").read_text(encoding="utf-8")
        assert f"测试准确率 {acc:.4f}   宏平均 F1 {macro:.4f}" in log
        seconds = re.search(r"耗时 ([\d.]+)s", log)[1]
        print(f"{key:6}   {correct}     {acc:.4f}     {macro:.6f}   {seconds}")
        predictions.append(dict(model=key, predictions=pred, correct=correct, acc=acc,
                                macro_f1=float(macro), confusion=cm.tolist(), seconds=float(seconds)))
    print("行号  原标签   NB / SVM / CNN    测试标题")
    for idx, label, text, *guesses in zip(ids, test.labels, test.texts,
                                           *(m["predictions"] for m in predictions)):
        if any(x != label for x in guesses):
            print(idx + 1, label, "  ", "/".join(guesses), " ", text)
    target = HW / "results" / "metrics.json"
    target.write_text(json.dumps(dict(classes=paths.CLASSES, rows=ids, labels=test.labels,
                                      scores=predictions), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
