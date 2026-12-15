# -*- coding: utf-8 -*-
"""实验 5：文本分类训练与评估。

运行：
    python labs/lab5_train.py                 # 默认 nb
    python labs/lab5_train.py --model svm
    python labs/lab5_train.py --model cnn --epochs 5
"""
from __future__ import annotations

import _common

from textlab.core import corpus, evaluator, paths, trainer, visualize


def main() -> int:
    ap = _common.parser("文本分类训练与评估")
    ap.add_argument("--model", default="nb", choices=paths.MODEL_NAMES)
    ap.add_argument("--epochs", type=int, default=5, help="仅 CNN 使用")
    args = ap.parse_args()

    data = corpus.load_jsonl(_common.ensure_corpus())
    train, test = corpus.split_train_test(data)
    print("=" * 56)
    print(f"训练集 {len(train)}，测试集 {len(test)}，模型 {args.model}")

    res = trainer.train_model(train.texts, train.labels, model_name=args.model,
                              epochs=args.epochs, log=_common.log)
    if not res.success:
        print("训练失败：", res.message)
        return 1

    ev = evaluator.evaluate(res.model, test.texts, test.labels)
    print(f"\n训练准确率 {res.train_acc:.4f}  耗时 {res.seconds:.1f}s")
    print(f"测试准确率 {ev.acc:.4f}   宏平均 F1 {ev.macro_f1:.4f}\n")
    print(ev.report)
    if ev.top_pairs:
        print("最易混淆的类别对：", ev.top_pairs[:5])

    saved = trainer.save_model(res.model)
    print(f"模型已保存：{saved}")
    visualize.plot_history(res.history, paths.figure_path(f"train_curve_{args.model}.png"))
    if ev.confusion is not None:
        visualize.plot_confusion(ev.confusion, list(paths.CLASSES),
                                 paths.figure_path(f"confusion_{args.model}.png"))
    print(f"图已保存到 {paths.FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
