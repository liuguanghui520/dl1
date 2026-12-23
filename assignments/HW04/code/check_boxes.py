"""Audit the new lab1 output and clip VOC boxes in the processed copy only."""
import argparse
import collections
import csv
import hashlib
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from PIL import Image

HOME = Path(__file__).resolve().parents[1]
DATA = HOME.parents[1] / "YOLO训练平台" / "YOLO训练平台" / "data"
CLASSES = ["aircraft", "oiltank", "overpass", "playground"]


def encode(bounds, width, height):
    x1, y1, x2, y2 = bounds
    return ((x1+x2)/(2*width), (y1+y2)/(2*height),
            (x2-x1)/width, (y2-y1)/height)


def clip(bounds, width, height):
    xy = tuple(max(0, min(v, lim)) for v, lim in zip(bounds, (width, height)*2))
    if xy[2] <= xy[0] or xy[3] <= xy[1]:
        raise ValueError(f"Empty intersection: {bounds}")
    return xy


def check(apply):
    src = DATA / "raw/rsod"
    out = DATA / "processed/hw04_s42"
    doc = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert doc["names"] == dict(enumerate(CLASSES))
    files = {p.stem: p for p in (src / "images").glob("*.jpg")}
    annotations = {p.stem: p for p in (src / "annotations").glob("*.xml")}
    stems = sorted(files.keys() & annotations.keys())
    random.Random(42).shuffle(stems)
    counts, changes, manifest, edits = {}, [], [], {}
    hashes = collections.defaultdict(list)
    for part, expected in zip(("train", "val", "test"), (stems[:749], stems[749:843], stems[843:])):
        images, labels = out / "images" / part, out / "labels" / part
        assert set(expected) == {p.stem for p in images.glob("*.jpg")} == {p.stem for p in labels.glob("*.txt")}
        amounts = collections.Counter()
        for stem in sorted(expected):
            img = files[stem]
            payload = img.read_bytes()
            assert payload == (images / img.name).read_bytes()
            fingerprint = hashlib.sha256(payload).hexdigest()
            hashes[fingerprint].append(part)
            xml = ET.parse(annotations[stem]).getroot()
            w, h = [int(xml.findtext("size/"+k)) for k in ("width", "height")]
            with Image.open(img) as im:
                assert im.size == (w, h), (stem, im.size, w, h)
            label = labels / (stem+".txt")
            assert label.resolve().is_relative_to(out.resolve()) and not label.is_symlink()
            lines = label.read_text(encoding="utf-8").splitlines()
            objects = list(xml.iter("object"))
            assert len(lines) == len(objects)
            manifest.append((part, img.name, fingerprint, len(lines)))
            for j, obj in enumerate(objects):
                name = obj.findtext("name").strip()
                amounts[name] += 1
                box = tuple(int(obj.findtext("bndbox/"+k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                new = clip(box, w, h)
                fields = lines[j].split()
                assert int(fields[0]) == CLASSES.index(name) and len(fields) == 5
                ref = encode(box if apply else new, w, h)
                assert all(abs(float(v)-r) <= 5.001e-7 for v, r in zip(fields[1:], ref)), (stem, j, fields, ref)
                if new != box:
                    changes.append((part, stem, j+1, name, w, h, *box, *new))
                if apply and new != box:
                    lines[j] = fields[0] + " " + " ".join(f"{v:.12f}" for v in encode(new, w, h))
                    edits[label] = lines
                cx, cy, bw, bh = map(float, lines[j].split()[1:])
                assert min(bw, bh) > 0
                # The standard lab script rounds centre and width separately to six decimals.
                assert min(cx-bw/2, cy-bh/2, 1-cx-bw/2, 1-cy-bh/2) >= -7.51e-7
        counts[part] = {"images": len(expected), **{k: amounts[k] for k in CLASSES}}
    summary = dict(raw_images=len(files), xml=len(annotations), matched=len(stems),
                   excluded=len(files)-len(stems), clipped_images=len({x[1] for x in changes}),
                   clipped_boxes=len(changes), cross_split_equal_hashes=sum(len(set(p)) > 1 for p in hashes.values()),
                   splits=counts)
    print(json.dumps(summary, indent=2))
    if apply:
        for path, rows in edits.items():
            path.write_text("\n".join(rows)+"\n", encoding="utf-8")
        return check(False)
    results = HOME / "results"
    results.mkdir(exist_ok=True)
    for filename, columns, records in [
        ("boxes.csv", "split stem row class width height xmin ymin xmax ymax left top right bottom", changes),
        ("split.csv", "split image sha256 objects", manifest),
    ]:
        with (results / filename).open("w", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(columns.split())
            writer.writerows(records)
    (results / "dataset.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print("All split, image, class, coordinate and boundary checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Run once after a fresh lab1 conversion.")
    check(parser.parse_args().apply)
