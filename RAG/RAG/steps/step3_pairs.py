"""Step 3 additional controls. Use assignments/HW06/code/run_local.py pairs R01."""
import csv
import numpy as np

from ragcore.embedder import get_embedder
from steps._util import banner
from steps.step3_embed import SENTENCES


def main():
    out = banner("step3_pairs", "Step 3  后端对照与歧义词")
    texts = SENTENCES[:2] + ["苹果手机", "苹果很甜", "苹果手机如何充电", "这种水果味道很甜"]
    pairs = [(0, 1), (2, 3), (2, 4), (3, 5)]
    with (out / "pairs.csv").open("x", encoding="utf-8-sig", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["backend", "left", "right", "score"])
        for mode in ("bge", "hash"):
            model = get_embedder(mode)
            vectors = model.encode(texts)
            assert model.backend == mode and vectors.shape == (len(texts), 512)
            assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
            for i, j in pairs:
                value = float(vectors[i] @ vectors[j])
                writer.writerow([mode, texts[i], texts[j], value])
                print(f"{mode:4s} {i}/{j} = {value:.5f}", "同义改写" if not i else f"{texts[i]} 与 {texts[j]}")
    print("PAIRS_OK", out / "pairs.csv")


if __name__ == "__main__":
    main()
