"""Deterministic unit tests for scripts/dataset_audit.py."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import dataset_audit  # noqa: E402


def _make_jpeg_bytes(
    width: int = 32,
    height: int = 24,
    components: int = 3,
    exif_orientation: int | None = None,
    include_eoi: bool = True,
    trailing_bytes: bytes = b"",
) -> bytes:
    """Build a minimal syntactically structured JPEG byte sequence for testing."""
    buf = bytearray(b"\xff\xd8")
    if exif_orientation is not None:
        # Little-endian TIFF header + 1 IFD entry (tag 0x0112 Orientation)
        tiff = bytearray(b"II")
        tiff += struct.pack("<HI", 42, 8)
        tiff += struct.pack("<H", 1)
        tiff += struct.pack("<HHII", 0x0112, 3, 1, exif_orientation)
        tiff += struct.pack("<I", 0)
        app1 = b"Exif\x00\x00" + bytes(tiff)
        buf += b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1

    # SOF0 marker
    sof_payload = struct.pack(">BHHB", 8, height, width, components) + (b"\x01\x11\x00" * components)
    buf += b"\xff\xc0" + struct.pack(">H", len(sof_payload) + 2) + sof_payload
    # SOS marker + dummy scan payload
    sos_payload = struct.pack(">B", components) + (b"\x01\x00" * components) + b"\x00\x3f\x00"
    buf += b"\xff\xda" + struct.pack(">H", len(sos_payload) + 2) + sos_payload
    buf += b"\x00\x11\x22\x33"
    if include_eoi:
        buf += b"\xff\xd9"
    buf += trailing_bytes
    return bytes(buf)


def _make_png_bytes(width: int = 16, height: int = 12, color_type: int = 2) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


class TestInspectImageBytes(unittest.TestCase):
    def test_valid_jpeg_dimensions_and_channels(self) -> None:
        info = dataset_audit.inspect_image_bytes(_make_jpeg_bytes(64, 48, 3))
        self.assertEqual(info["format"], "JPEG")
        self.assertEqual(info["width"], 64)
        self.assertEqual(info["height"], 48)
        self.assertEqual(info["components"], 3)
        self.assertFalse(info["truncated"])
        self.assertEqual(info["notes"], [])

    def test_jpeg_exif_orientation_detected(self) -> None:
        info = dataset_audit.inspect_image_bytes(_make_jpeg_bytes(exif_orientation=6))
        self.assertEqual(info["exif_orientation"], 6)

    def test_jpeg_with_trailing_metadata_after_eoi_not_truncated(self) -> None:
        raw = _make_jpeg_bytes(include_eoi=True, trailing_bytes=b"SEFH" + b"\x00" * 180)
        info = dataset_audit.inspect_image_bytes(raw)
        self.assertFalse(info["truncated"])
        self.assertIn("trailing_metadata_after_EOI", info["notes"])
        self.assertNotIn("missing_EOI", info["notes"])

    def test_truncated_jpeg_without_eoi_flagged(self) -> None:
        info = dataset_audit.inspect_image_bytes(_make_jpeg_bytes(include_eoi=False))
        self.assertTrue(info["truncated"])
        self.assertIn("missing_EOI", info["notes"])

    def test_png_dimensions_and_channels(self) -> None:
        info = dataset_audit.inspect_image_bytes(_make_png_bytes(40, 30, color_type=6))
        self.assertEqual(info["format"], "PNG")
        self.assertEqual(info["width"], 40)
        self.assertEqual(info["height"], 30)
        self.assertEqual(info["components"], 4)
        self.assertFalse(info["truncated"])

    def test_unknown_bytes_flagged(self) -> None:
        info = dataset_audit.inspect_image_bytes(b"not an image at all")
        self.assertEqual(info["format"], "UNKNOWN")
        self.assertIn("unknown_format", info["notes"])


class TestAuditImages(unittest.TestCase):
    def test_detects_cross_split_duplicate_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = _make_jpeg_bytes(32, 32, 3)
            for split in ("train", "test"):
                cls_dir = root / split / "flood"
                cls_dir.mkdir(parents=True)
                (cls_dir / "img.jpg").write_bytes(shared)

            report = dataset_audit.audit_images(root)
            self.assertEqual(len(report["exact_duplicates"]["cross_split"]), 1)
            self.assertEqual(len(report["exact_duplicates"]["cross_class"]), 0)
            self.assertFalse(report["class_mismatch"])

    def test_detects_cross_class_duplicate_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = _make_jpeg_bytes(20, 20, 3)
            for cls in ("flood", "road"):
                tr = root / "train" / cls
                te = root / "test" / cls
                tr.mkdir(parents=True)
                te.mkdir(parents=True)
                (tr / "a.jpg").write_bytes(shared)
                (te / "b.jpg").write_bytes(_make_jpeg_bytes(21 if cls == "flood" else 22, 20, 3))

            report = dataset_audit.audit_images(root)
            self.assertEqual(len(report["exact_duplicates"]["cross_class"]), 1)

    def test_detects_within_split_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dup = _make_jpeg_bytes(18, 18, 3)
            (root / "train" / "trash").mkdir(parents=True)
            (root / "test" / "trash").mkdir(parents=True)
            (root / "train" / "trash" / "a.jpg").write_bytes(dup)
            (root / "train" / "trash" / "b.jpg").write_bytes(dup)
            (root / "test" / "trash" / "c.jpg").write_bytes(_make_jpeg_bytes(19, 18, 3))

            report = dataset_audit.audit_images(root)
            self.assertEqual(len(report["exact_duplicates"]["within_split"]), 1)

    def test_detects_class_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train" / "flood").mkdir(parents=True)
            (root / "test" / "road").mkdir(parents=True)
            report = dataset_audit.audit_images(root)
            self.assertTrue(report["class_mismatch"])


class TestAuditManifest(unittest.TestCase):
    def _write_manifest(self, path: Path, summary: dict, files: list[dict]) -> None:
        path.write_text(json.dumps({"summary": summary, "files": files}), encoding="utf-8")

    def test_valid_manifest_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            (data_dir / "train" / "flood").mkdir(parents=True)
            (data_dir / "train" / "flood" / "a.jpg").write_bytes(_make_jpeg_bytes())
            mpath = root / "manifest.json"
            self._write_manifest(
                mpath,
                {"flood": {"added_train": 1, "added_test": 0, "total_added": 1}},
                [{
                    "file": "train/flood/a.jpg",
                    "class": "flood",
                    "split": "train",
                    "source": "src",
                    "license": "CC0",
                    "title": "t1",
                    "page_url": "https://example.com/1",
                }],
            )
            rep = dataset_audit.audit_manifest(mpath, data_dir=data_dir)
            self.assertEqual(rep["summary_mismatches"], [])
            self.assertEqual(rep["missing_on_disk"], [])
            self.assertEqual(rep["path_mismatches"], [])
            self.assertEqual(rep["duplicate_files"], [])

    def test_mismatched_summary_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            self._write_manifest(
                mpath,
                {"flood": {"added_train": 2, "added_test": 0, "total_added": 2}},
                [{
                    "file": "train/flood/a.jpg",
                    "class": "flood",
                    "split": "train",
                    "source": "src",
                    "license": "CC0",
                    "title": "t1",
                    "page_url": "https://example.com/1",
                }],
            )
            rep = dataset_audit.audit_manifest(mpath)
            self.assertEqual(len(rep["summary_mismatches"]), 1)

    def test_missing_disk_file_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            mpath = root / "manifest.json"
            self._write_manifest(
                mpath,
                {"flood": {"added_train": 1, "added_test": 0, "total_added": 1}},
                [{
                    "file": "train/flood/missing.jpg",
                    "class": "flood",
                    "split": "train",
                    "source": "src",
                    "license": "CC0",
                    "title": "t1",
                    "page_url": "https://example.com/1",
                }],
            )
            rep = dataset_audit.audit_manifest(mpath, data_dir=data_dir)
            self.assertEqual(rep["missing_on_disk"], ["train/flood/missing.jpg"])

    def test_path_split_mismatch_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            self._write_manifest(
                mpath,
                {"flood": {"added_train": 1, "added_test": 0, "total_added": 1}},
                [{
                    "file": "test/flood/a.jpg",
                    "class": "flood",
                    "split": "train",
                    "source": "src",
                    "license": "CC0",
                    "title": "t1",
                    "page_url": "https://example.com/1",
                }],
            )
            rep = dataset_audit.audit_manifest(mpath)
            self.assertEqual(len(rep["path_mismatches"]), 1)

    def test_duplicate_file_entry_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "manifest.json"
            entry = {
                "file": "train/flood/a.jpg",
                "class": "flood",
                "split": "train",
                "source": "src",
                "license": "CC0",
                "title": "t1",
                "page_url": "https://example.com/1",
            }
            self._write_manifest(
                mpath,
                {"flood": {"added_train": 2, "added_test": 0, "total_added": 2}},
                [entry, dict(entry, title="t2")],
            )
            rep = dataset_audit.audit_manifest(mpath)
            self.assertEqual(rep["duplicate_files"], ["train/flood/a.jpg"])

    def test_live_repo_manifest_integrity(self) -> None:
        manifest_path = ROOT / "added_dataset_manifest.json"
        data_dir = ROOT / "data"
        self.assertTrue(manifest_path.is_file())
        rep = dataset_audit.audit_manifest(manifest_path, data_dir=data_dir if data_dir.is_dir() else None)
        self.assertEqual(rep["summary_mismatches"], [])
        self.assertEqual(rep["path_mismatches"], [])
        self.assertEqual(rep["duplicate_files"], [])
        self.assertEqual(rep["duplicate_titles"], {})
        self.assertEqual(rep["missing_keys"], [])
        self.assertEqual(rep["empty_fields"], [])
        if data_dir.is_dir():
            self.assertEqual(rep["missing_on_disk"], [])


if __name__ == "__main__":
    unittest.main()
