"""Deterministic unit tests for scripts/prepare_colab_bundle.py."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_colab_bundle  # noqa: E402


def _make_jpeg_bytes(
    width: int = 32,
    height: int = 24,
    components: int = 3,
    exif_orientation: int | None = None,
) -> bytes:
    """Build a minimal syntactically structured JPEG byte sequence."""
    buf = bytearray(b"\xff\xd8")
    if exif_orientation is not None:
        tiff = bytearray(b"II")
        tiff += struct.pack("<HI", 42, 8)
        tiff += struct.pack("<H", 1)
        tiff += struct.pack("<HHII", 0x0112, 3, 1, exif_orientation)
        tiff += struct.pack("<I", 0)
        app1 = b"Exif\x00\x00" + bytes(tiff)
        buf += b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1

    sof_payload = struct.pack(">BHHB", 8, height, width, components) + (b"\x01\x11\x00" * components)
    buf += b"\xff\xc0" + struct.pack(">H", len(sof_payload) + 2) + sof_payload
    sos_payload = struct.pack(">B", components) + (b"\x01\x00" * components) + b"\x00\x3f\x00"
    buf += b"\xff\xda" + struct.pack(">H", len(sos_payload) + 2) + sos_payload
    buf += b"\x00\x11\x22\x33\xff\xd9"
    return bytes(buf)


def _has_pillow() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


class TestPrepareColabBundle(unittest.TestCase):
    def test_package_and_verify_stdlib_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            for split in ("train", "test"):
                for cls in ("flood", "other"):
                    d = data_dir / split / cls
                    d.mkdir(parents=True)
                    (d / f"{cls}.jpg").write_bytes(_make_jpeg_bytes(64, 48))

            out_zip = root / "out" / "data.zip"
            summary = prepare_colab_bundle.package_dataset_zip(
                data_dir=data_dir,
                output_zip=out_zip,
                max_train_dim=0,
            )
            self.assertEqual(summary["total_files"], 4)
            self.assertEqual(summary["resized_train_count"], 0)
            self.assertEqual(len(summary["sha256"]), 64)

            verify = prepare_colab_bundle.verify_bundle_zip(out_zip)
            self.assertTrue(verify["integrity_ok"])
            self.assertEqual(verify["total_files"], 4)
            self.assertEqual(verify["counts"]["train"], {"flood": 1, "other": 1})
            self.assertEqual(verify["counts"]["test"], {"flood": 1, "other": 1})

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = sorted(zf.namelist())
                self.assertEqual(
                    names,
                    [
                        "data/test/flood/flood.jpg",
                        "data/test/other/other.jpg",
                        "data/train/flood/flood.jpg",
                        "data/train/other/other.jpg",
                    ],
                )

    @unittest.skipUnless(_has_pillow(), "Pillow not installed")
    def test_downscales_oversized_train_keeps_test_verbatim(self) -> None:
        from PIL import Image
        import random

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            (data_dir / "train" / "flood").mkdir(parents=True)
            (data_dir / "test" / "flood").mkdir(parents=True)

            # High-entropy synthetic image so JPEG re-encoding at smaller size is strictly smaller.
            rng = random.Random(42)
            big_img = Image.new("RGB", (600, 400))
            big_img.putdata([(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(600 * 400)])

            train_path = data_dir / "train" / "flood" / "big.jpg"
            test_path = data_dir / "test" / "flood" / "big.jpg"
            big_img.save(train_path, format="JPEG", quality=98)
            test_bytes = train_path.read_bytes()
            test_path.write_bytes(test_bytes)

            out_zip = root / "data.zip"
            summary = prepare_colab_bundle.package_dataset_zip(
                data_dir=data_dir,
                output_zip=out_zip,
                max_train_dim=256,
                jpeg_quality=85,
            )
            self.assertEqual(summary["resized_train_count"], 1)

            with zipfile.ZipFile(out_zip, "r") as zf:
                zipped_test = zf.read("data/test/flood/big.jpg")
                zipped_train = zf.read("data/train/flood/big.jpg")
                self.assertEqual(zipped_test, test_bytes)
                self.assertLess(len(zipped_train), len(test_bytes))

    def test_rejects_exif_rotated_image_when_disallowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            (data_dir / "train" / "trash").mkdir(parents=True)
            (data_dir / "test" / "trash").mkdir(parents=True)
            (data_dir / "train" / "trash" / "rot.jpg").write_bytes(_make_jpeg_bytes(exif_orientation=6))
            (data_dir / "test" / "trash" / "ok.jpg").write_bytes(_make_jpeg_bytes())

            with self.assertRaises(ValueError):
                prepare_colab_bundle.package_dataset_zip(
                    data_dir=data_dir,
                    output_zip=root / "data.zip",
                    max_train_dim=0,
                    allow_exif_rotated=False,
                )

    def test_verify_bundle_rejects_missing_split_or_class_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            missing_test = root / "missing_test.zip"
            with zipfile.ZipFile(missing_test, "w") as zf:
                zf.writestr("data/train/flood/a.jpg", b"abc")
            with self.assertRaises(ValueError):
                prepare_colab_bundle.verify_bundle_zip(missing_test)

            mismatch = root / "mismatch.zip"
            with zipfile.ZipFile(mismatch, "w") as zf:
                zf.writestr("data/train/flood/a.jpg", b"abc")
                zf.writestr("data/test/road/b.jpg", b"def")
            with self.assertRaises(ValueError):
                prepare_colab_bundle.verify_bundle_zip(mismatch)


if __name__ == "__main__":
    unittest.main()
