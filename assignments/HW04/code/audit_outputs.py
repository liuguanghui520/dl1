"""Read-only cross-checks for the HW04 logs, predictions, CLI and labels."""
import csv
import hashlib
import json
import re
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
PROJECT = HOME.parents[1] / "YOLO训练平台" / "YOLO训练平台"
DATA = PROJECT / "data/processed/hw04_grouped"
LOG = HOME / "private/logs"
RESULTS = HOME / "results"


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8-sig"))


def bridge_iou(im, box):
    lines = (DATA / "labels/test" / (Path(im["file_name"]).stem+".txt")).read_text().splitlines()
    annotated = [line for line in lines if line.startswith("2 ")]
    if not annotated:
        return 0
    assert len(annotated) == 1
    cx, cy, w, h = map(float, annotated[0].split()[1:])
    x1, y1 = (cx-w/2)*im["width"], (cy-h/2)*im["height"]
    x2, y2 = (cx+w/2)*im["width"], (cy+h/2)*im["height"]
    x, y, pw, ph = box
    area = max(0, min(x2,x+pw)-max(x,x1)) * max(0, min(y2,y+ph)-max(y,y1))
    return area / ((x2-x1)*(y2-y1)+pw*ph-area)


def main():
    records = list(csv.DictReader((RESULTS/"train.csv").open(encoding="utf-8")))
    assert len(records) == 15
    train = PROJECT / "runs/train/hw04_full"
    assert (train/"results.csv").read_bytes() == (RESULTS/"train.csv").read_bytes()
    assert (train/"weights/best.pt").read_bytes() == (train/"weights/last.pt").read_bytes()
    print("best.pt SHA256", hashlib.sha256((train/"weights/best.pt").read_bytes()).hexdigest())
    hashes = {}
    for part in ("train","val","test"):
        for image in (DATA/"images"/part).glob("*.jpg"):
            assert hashes.setdefault(hashlib.sha256(image.read_bytes()).digest(), part) == part
    print("Distinct SHA256 values:", len(hashes), "Cross-split duplicates: 0")
    assert len(hashes) == 872
    for split in ("val", "test"):
        metrics = load(f"metrics_{split}.json")
        log = (LOG / f"eval_{split}.log").read_text(encoding="utf-8")
        values = re.findall(r"^\s*(?:Precision|Recall|mAP50|mAP50-95|aircraft|oiltank|overpass|playground)\s+([0-9.]+)\s*$",
                            log, re.M)
        expected = list(metrics["overall"].values())+[r["AP50-95"] for r in metrics["per_class"].values()]
        assert list(map(float,values)) == expected
        index = load(f"coco_{split}/coco_index.json")
        rows = load(f"coco_{split}/predictions.json")
        images = {im["id"]: im for im in index["images"]}
        assert len(rows) == metrics["coco"]["exported"]
        assert {im["file_name"] for im in images.values()} == {p.name for p in (DATA/"images"/split).glob("*.jpg")}
        assert [cat["name"] for cat in index["categories"]] == list(metrics["per_class"])
        for row in rows:
            im = images[row["image_id"]]
            x,y,w,h = row["bbox"]
            assert 0 <= x < x+w <= im["width"] and 0 <= y < y+h <= im["height"]
            assert row["category_id"] in (1,2,3,4) and .001 <= row["score"] <= 1
        print(split, "matched all 8 metrics,",len(rows),"valid COCO records")
        if split == "test":
            for threshold in (0.25,0.5):
                boxes = [r for r in rows if r["category_id"] == 3 and r["score"] >= threshold]
                tp = len({r["image_id"] for r in boxes if bridge_iou(images[r["image_id"]],r["bbox"]) >= .5})
                total = metrics["per_class"]["overpass"]["instances"]
                print(f"overpass @ {threshold}: TP={tp}, detected={len(boxes)}, GT={total}, "
                      f"P={tp/len(boxes):.4f}, R={tp/total:.4f}")
    stats = load("infer.json")
    cli = load("cli_infer.json")
    for k in ("frames", "detections", "per_class"):
        assert cli["stats"][k] == stats["25"][k]
    for key in ("25","50"):
        assert sum(stats[key]["per_class"].values()) == stats[key]["detections"]
        assert len(list((PROJECT / "runs/infer" / ("hw04_c"+key)).glob("*.jpg"))) == stats[key]["frames"] == 93
    assert stats["cancel"]["progress"][-1] == [3,93]
    print("PASS training / split / evaluation / COCO / inference / CLI")


if __name__ == "__main__":
    main()
