"""使用微型临时数据核验 P02 检查，不读取教学数据。"""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import p02_inputs as inputs


class InputChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.yolo = self.root / "YOLO训练平台/YOLO训练平台"

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())

    def jsonl(self, path, rows):
        self.write(path, "".join(json.dumps(row) + "\n" for row in rows))

    def test_required_inputs_reject_empty_root(self):
        for check in (inputs.check_mnist, inputs.check_cifar, inputs.check_rsod,
                      inputs.check_news, inputs.check_rag_samples):
            with self.subTest(check=check.__name__), self.assertRaises(ValueError):
                check(self.root)

    @patch.dict(inputs._MNIST, train=2, t10k=1)
    def test_mnist_checks_count_dimensions_and_length(self):
        raw = self.root / "assignments/HW01/data/MNIST/raw"
        for split, n in (("train", 2), ("t10k", 1)):
            self.write(raw / f"{split}-labels-idx1-ubyte", struct.pack(">II", 2049, n) + bytes(n))
            image = raw / f"{split}-images-idx3-ubyte"
            self.write(image, struct.pack(">4I", 2051, n, 28, 28) + bytes(n * 784))
        self.assertEqual(inputs.check_mnist(self.root), {"train": 2, "test": 1, "files": 4})
        for n, w, length in ((2, 28, 784), (1, 27, 784), (1, 28, 783)):
            self.write(image, struct.pack(">4I", 2051, n, w, 28) + bytes(length))
            with self.assertRaisesRegex(ValueError, "t10k-images"):
                inputs.check_mnist(self.root)

    def test_cifar_rejects_altered_batch(self):
        folder = self.root / "图像分类/图像分类/data/cifar-10-batches-py"
        for name in inputs._CIFAR_MD5:
            self.write(folder / name, b"abc")
        checksums = dict.fromkeys(inputs._CIFAR_MD5, "900150983cd24fb0d6963f7d28e17f72")
        with patch.dict(inputs._CIFAR_MD5, checksums):
            self.assertEqual(inputs.check_cifar(self.root)["md5_files"], 7)
            self.write(folder / "test_batch", b"abd")
            with self.assertRaisesRegex(ValueError, "test_batch"):
                inputs.check_cifar(self.root)

    def test_rsod_allows_unlabeled_images_and_rejects_bad_xml(self):
        raw = self.yolo / "data/raw/rsod"
        for name in ("a.jpg", "b.jpg"):
            self.write(raw / "images" / name, b"\xff\xd8\xff\xd9")
        xml = raw / "annotations/a.xml"
        self.write(xml, "<annotation><size><width>12</width><height>8</height></size>"
                        "<object><name>aircraft</name><bndbox><xmin>1</xmin><xmax>4</xmax>"
                        "<ymin>1</ymin><ymax>6</ymax></bndbox></object></annotation>")
        self.assertEqual(inputs.check_rsod(self.root)["unlabeled"], 1)
        self.write(xml, "<annotation>")
        with self.assertRaisesRegex(ValueError, "a.xml"):
            inputs.check_rsod(self.root)

    def test_rsod_rejects_non_image_and_missing_objects(self):
        raw = self.yolo / "data/raw/rsod"
        image = raw / "images/a.jpg"
        self.write(image, "placeholder")
        self.write(raw / "annotations/a.xml",
                   "<annotation><size><width>8</width><height>8</height></size></annotation>")
        with self.assertRaisesRegex(ValueError, "a.jpg"):
            inputs.check_rsod(self.root)
        self.write(image, b"\xff\xd8\xff\xd9")
        with self.assertRaisesRegex(ValueError, "目标"):
            inputs.check_rsod(self.root)

    def test_processed_assets_do_not_replace_raw_inputs(self):
        data = self.yolo / "data/processed/rsod"
        self.write(data / "images/train/a.jpg", b"jpg")
        self.write(data / "labels/train/b.txt", "0 0.5 0.5 0.1 0.1")
        self.write(self.yolo / "weights/yolo11n.pt", b"opaque")
        result = inputs.check_yolo_assets(self.root)
        self.assertEqual(result["train"], {"images": 1, "labels": 1, "matched": 0})
        self.assertTrue(result["yolo11n"])
        self.assertFalse(result["rsod_best"])
        with self.assertRaisesRegex(ValueError, "data/raw/rsod"):
            inputs.check_rsod(self.root)

    def test_news_requires_600_valid_rows(self):
        path = self.root / "中文文本分析/中文文本分析/data/processed/news.jsonl"
        rows = [{"text": "标题", "label": c} for c in ("科技", "财经", "体育", "娱乐", "社会")] * 120
        self.jsonl(path, rows)
        self.assertEqual(inputs.check_news(self.root), {
            "records": 600, "classes": 5, "unique_texts": 1,
            "counts": {row["label"]: 120 for row in rows},
        })
        for bad in (rows[:-1], rows[:-1] + [{}], [rows[0]] * 600):
            self.jsonl(path, bad)
            with self.assertRaises(ValueError):
                inputs.check_news(self.root)

    def test_rag_checks_source_coverage_and_expected_question_counts(self):
        samples = self.root / "RAG/RAG/samples"
        for i in range(10):
            self.write(samples / f"docs/{i}.md", "资料")
        qa = [{"id": str(i), "question": "?", "source": f"{i % 10}.md"} for i in range(17)]
        outside = [{"id": str(i), "question": "?", "expect": "refuse" if i < 5 else "tolerate"}
                   for i in range(6)]
        self.jsonl(samples / "qa.jsonl", qa)
        self.jsonl(samples / "qa_out_of_scope.jsonl", outside)
        self.assertEqual(inputs.check_rag_samples(self.root)["questions"], 17)
        self.jsonl(samples / "qa.jsonl", qa[:-1])
        with self.assertRaisesRegex(ValueError, "评测集"):
            inputs.check_rag_samples(self.root)
        qa[0]["source"] = "missing.md"
        self.jsonl(samples / "qa.jsonl", qa)
        with self.assertRaisesRegex(ValueError, "来源"):
            inputs.check_rag_samples(self.root)
