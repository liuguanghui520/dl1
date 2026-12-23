"""Prevent exact image leakage while preserving the original split sizes."""
import csv
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

HOME = Path(__file__).resolve().parents[1]
ROOT = HOME.parents[1] / "YOLO训练平台" / "YOLO训练平台" / "data" / "processed"
PARTS = ("train", "val", "test")


def regroup(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    decisions = {r["image"]: r["split"] for r in rows}
    singletons = [g[0] for g in groups.values() if len(g) == 1]
    swaps = []
    for key, group in sorted(groups.items()):
        if len({r["split"] for r in group}) == 1:
            continue
        target = min((r["split"] for r in group), key=PARTS.index)
        for row in group:
            original, image = row["split"], row["image"]
            if original == target:
                continue
            candidates = [s for s in singletons if s["split"] == target
                          and s["image"].split("_")[0] == image.split("_")[0]]
            substitute = min(candidates, key=lambda s: (
                abs(int(s["objects"])-int(row["objects"])), s["image"]))
            singletons.remove(substitute)
            decisions[image] = target
            decisions[substitute["image"]] = original
            swaps.append((key, original, image, target, substitute["image"]))
    assert Counter(decisions.values()) == Counter(r["split"] for r in rows)
    assert all(len({decisions[r["image"]] for r in g}) == 1 for g in groups.values())
    return decisions, swaps


def main():
    src, out = ROOT / "hw04_s42", ROOT / "hw04_grouped"
    with (HOME / "results/split.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decisions, swaps = regroup(rows)
    doc = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    counts = {p: Counter() for p in PARTS}
    out.mkdir(exist_ok=False)
    for part in PARTS:
        for kind in ("images", "labels"):
            (out / kind / part).mkdir(parents=True)
    hashes = defaultdict(set)
    for row in rows:
        name, original = row["image"], row["split"]
        dest = decisions[name]
        for kind, fname in (("images", name), ("labels", Path(name).stem+".txt")):
            source = src / kind / original / fname
            target = out / kind / dest / fname
            shutil.copyfile(source, target)
            if kind == "images":
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                assert digest == row["sha256"]
                hashes[digest].add(dest)
            else:
                assert target.read_bytes() == source.read_bytes()
                for line in target.read_text(encoding="utf-8").splitlines():
                    counts[dest][doc["names"][int(line.split()[0])]] += 1
    assert all(len(parts) == 1 for parts in hashes.values())
    doc["meta"].update(dataset_name=out.name, grouped_by="sha256", swapped_pairs=len(swaps))
    (out / "data.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    with (HOME / "results/swaps.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["sha256", "from_split", "paired_image", "to_split", "exchange_image"])
        writer.writerows(swaps)
    print("Input images:", len(rows), "Unique file hashes:", len(hashes))
    print("Cross-split groups before:", len(swaps), "after:", sum(len(v)>1 for v in hashes.values()))
    for part in PARTS:
        print(part, list(decisions.values()).count(part), dict(counts[part]))
    print((out / "data.yaml").relative_to(ROOT.parents[1]))


if __name__ == "__main__":
    main()
