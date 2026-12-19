"""P02 准备命令的离线测试。所有读写均使用临时目录中的微型样本。"""

import gzip
import hashlib
import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import prepare_p02_data as data


def checksum(content):
    return len(content), hashlib.sha256(content).hexdigest()


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.object(data, "ROOT", self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.opener = self.enterContext(patch.object(data.urllib.request, "build_opener"))
        self.opener.side_effect = AssertionError("不应联网")

    def test_no_options_print_help_without_writing(self):
        with redirect_stdout(io.StringIO()) as out:
            data.main([])
        self.assertIn("--rsod-zip", out.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_mnist_reuses_verified_gzip_and_then_only_checks(self):
        folder = self.root / data.MNIST_DIR
        folder.mkdir(parents=True)
        raw = b"sample"
        packed = gzip.compress(raw)
        (folder / "sample.gz").write_bytes(packed)
        with patch.object(data, "MNIST", {"sample": checksum(raw), "sample.gz": checksum(packed)}):
            data.main(["--mnist"])
            self.assertEqual((folder / "sample").read_bytes(), raw)
            with patch.object(gzip, "open", side_effect=AssertionError("重复解压")):
                data.main(["--mnist"])

    def test_mnist_downloads_only_gzip_on_fresh_checkout(self):
        self.opener.side_effect = None
        raw = b"sample"
        packed = gzip.compress(raw)
        fetch = self.opener.return_value.open
        fetch.return_value = io.BytesIO(packed)
        files = {"sample": checksum(raw), "sample.gz": checksum(packed)}
        with patch.object(data, "MNIST", files):
            data.main(["--mnist"])
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0], data.MNIST_URL + "sample.gz")
        self.assertEqual((self.root / data.MNIST_DIR / "sample").read_bytes(), raw)

    def test_rejects_insecure_redirect(self):
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            data.HTTPSRedirect().redirect_request(None, None, 302, "", {}, "http://example.org/")

    def test_bge_verifies_before_installing_and_skips_present_files(self):
        self.opener.side_effect = None
        fetch = self.opener.return_value.open
        fetch.side_effect = [io.BytesIO(b"bad"), io.BytesIO(b"new")]
        name = "1_Pooling/config.json"
        folder = self.root / data.BGE_DIR
        with patch.object(data, "BGE", {name: checksum(b"new")}):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.prepare_files(folder, data.BGE_URL, data.BGE)
            self.assertFalse((folder / name).exists())
            data.main(["--bge"])
            data.main(["--bge"])
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(fetch.call_args.args[0], data.BGE_URL + name)
        self.assertEqual((folder / name).read_bytes(), b"new")

    def test_existing_conflict_stops_before_any_download(self):
        target = self.root / "keep"
        target.write_bytes(b"old")
        files = {"missing": checksum(b""), "keep": checksum(b"new")}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            data.prepare_files(self.root, data.BGE_URL, files)
        self.assertEqual(target.read_bytes(), b"old")

    def archive(self, extra=None):
        source = self.root / "sample.zip"
        with zipfile.ZipFile(source, "w") as z:
            z.writestr("aircraft/JPEGImages/aircraft_1.jpg", b"image")
            z.writestr("aircraft/Annotation/xml/aircraft_1.xml", b"original")
            z.writestr("aircraft/Annotation/labels/aircraft_1.txt", b"label")
            if extra:
                z.writestr(extra, b"unexpected")
        return source

    def test_rsod_requires_exact_archive_digest(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            data.prepare_rsod(self.root / data.RSOD_DIR, self.archive())
        self.assertFalse((self.root / data.RSOD_DIR).exists())

    @patch.object(data, "RSOD_COUNTS", {"aircraft": 1})
    def test_rsod_flattens_pairs_and_preserves_changed_files(self):
        source = self.archive()
        folder = self.root / data.RSOD_DIR
        with patch.object(data, "RSOD_SHA256", checksum(source.read_bytes())[1]):
            data.main(["--rsod-zip", str(source)])
            data.main(["--rsod-zip", str(source)])
            self.assertEqual((folder / "images/aircraft_1.jpg").read_bytes(), b"image")
            xml = folder / "annotations/aircraft_1.xml"
            self.assertEqual(xml.read_bytes(), b"original")
            self.assertFalse(list(folder.rglob("*.txt")))
            xml.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "未覆盖"):
                data.prepare_rsod(folder, source)
            self.assertEqual(xml.read_bytes(), b"changed")

    @patch.object(data, "RSOD_COUNTS", {"aircraft": 1})
    def test_rsod_can_resume_after_partial_write(self):
        source = self.archive()
        folder = self.root / data.RSOD_DIR
        image = folder / "images/aircraft_1.jpg"
        xml = folder / "annotations/aircraft_1.xml"
        original_open = Path.open

        def interrupt_xml(path, mode="r", *args, **kwargs):
            stream = original_open(path, mode, *args, **kwargs)
            if path.parent == xml.parent and "x" in mode:
                write = stream.write

                def partial_write(content):
                    write(content[:4])
                    raise InterruptedError("模拟写入中断")

                stream.write = partial_write
            return stream

        with patch.object(data, "RSOD_SHA256", checksum(source.read_bytes())[1]):
            with patch.object(Path, "open", interrupt_xml), self.assertRaises(InterruptedError):
                data.prepare_rsod(folder, source)
            self.assertEqual(image.read_bytes(), b"image")
            self.assertFalse(xml.exists())
            data.prepare_rsod(folder, source)
            self.assertEqual(xml.read_bytes(), b"original")
            self.assertEqual(list(xml.parent.iterdir()), [xml])

    @patch.object(data, "RSOD_COUNTS", {"aircraft": 1})
    def test_rsod_preserves_image_created_after_initial_check(self):
        source = self.archive()
        folder = self.root / data.RSOD_DIR
        image = folder / "images/aircraft_1.jpg"
        read = zipfile.ZipFile.read

        def concurrent_write(archive, item):
            image.parent.mkdir(parents=True)
            image.write_bytes(b"other")
            return read(archive, item)

        with patch.object(data, "RSOD_SHA256", checksum(source.read_bytes())[1]):
            with patch.object(zipfile.ZipFile, "read", concurrent_write), self.assertRaises(FileExistsError):
                data.prepare_rsod(folder, source)
            self.assertEqual(image.read_bytes(), b"other")
            self.assertEqual(list(image.parent.iterdir()), [image])

    @patch.object(data, "RSOD_COUNTS", {"aircraft": 1})
    def test_rsod_rejects_traversal_or_unpaired_members_before_writing(self):
        folder = self.root / data.RSOD_DIR
        for name in ("../other.jpg", "aircraft/JPEGImages/../../bad.jpg",
                     "aircraft/Annotation/xml/aircraft_2.xml"):
            source = self.archive(name)
            digest = checksum(source.read_bytes())[1]
            with self.subTest(member=name), patch.object(data, "RSOD_SHA256", digest):
                with self.assertRaises(ValueError):
                    data.prepare_rsod(folder, source)
                self.assertFalse(folder.exists())
