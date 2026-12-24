#!/usr/bin/env python3
"""Validate, optionally downscale training images, and package data/ for Colab.

Creates a verified ``data.zip`` ready for Google Drive upload at
``/MyDrive/data.zip``. ``ModelHai.ipynb`` detects that archive and extracts it
to Colab's fast local SSD (``/content/data``) automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import dataset_audit  # noqa: E402


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _maybe_resize_train_image(
    fpath: Path,
    raw_bytes: bytes,
    info: dict[str, Any],
    max_train_dim: int,
    jpeg_quality: int,
) -> tuple[bytes, bool, str]:
    """Return ``(payload_bytes, was_resized, suffix_lower)`` for a training image."""
    suffix = fpath.suffix.lower()
    if max_train_dim <= 0:
        return raw_bytes, False, suffix
    width, height = info.get("width"), info.get("height")
    if width is None or height is None or max(width, height) <= max_train_dim:
        return raw_bytes, False, suffix

    try:
        from PIL import Image, ImageOps
    except ImportError:
        return raw_bytes, False, suffix

    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        rgb.thumbnail((max_train_dim, max_train_dim), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        encoded = buf.getvalue()

    # Only keep the resized payload if it is strictly smaller than raw bytes.
    if len(encoded) < len(raw_bytes):
        return encoded, True, ".jpg"
    return raw_bytes, False, suffix


def package_dataset_zip(
    data_dir: Path,
    output_zip: Path,
    max_train_dim: int = 1024,
    jpeg_quality: int = 92,
    allow_exif_rotated: bool = False,
) -> dict[str, Any]:
    """Package ``data_dir/{train,test}`` into a verified Colab-ready zip archive.

    - ``test/`` images are ALWAYS copied byte-for-byte verbatim.
    - ``train/`` images exceeding ``max_train_dim`` are proportionally downscaled
      in memory (BICUBIC) without modifying files on disk.
    - JPEGs are stored with ``ZIP_STORED`` (fast Colab extraction; JPEGs are
      already compressed). Non-JPEG files use ``ZIP_DEFLATED``.
    """
    data_dir = Path(data_dir)
    output_zip = Path(output_zip)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    total_files = 0
    resized_train_count = 0
    raw_bytes_total = 0

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(output_zip.suffix + ".tmp")

    try:
        with zipfile.ZipFile(tmp_zip, mode="w", allowZip64=True) as zf:
            for split_name in ("train", "test"):
                split_dir = data_dir / split_name
                if not split_dir.is_dir():
                    raise FileNotFoundError(f"Expected split folder missing: {split_dir}")
                for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                    cls_name = cls_dir.name
                    cls_count = 0
                    for root, _, filenames in os.walk(cls_dir):
                        for fname in sorted(filenames):
                            fpath = Path(root) / fname
                            if fpath.suffix.lower() not in dataset_audit.IMAGE_EXTENSIONS:
                                continue
                            raw_bytes = fpath.read_bytes()
                            info = dataset_audit.inspect_image_bytes(raw_bytes)
                            if info["truncated"] or info["format"] == "UNKNOWN":
                                raise ValueError(f"Corrupt/unknown image found: {fpath} ({info['notes']})")
                            if not allow_exif_rotated and info["exif_orientation"] not in (None, 1):
                                raise ValueError(
                                    f"EXIF-rotated image found (orientation={info['exif_orientation']}): {fpath}. "
                                    "Run with --fix-exif or `python scripts/dataset_audit.py --fix-exif --apply`."
                                )

                            raw_bytes_total += len(raw_bytes)
                            rel_sub = fpath.relative_to(cls_dir).as_posix()
                            arc_suffix = fpath.suffix.lower()

                            if split_name == "train":
                                payload, was_resized, payload_suffix = _maybe_resize_train_image(
                                    fpath=fpath,
                                    raw_bytes=raw_bytes,
                                    info=info,
                                    max_train_dim=max_train_dim,
                                    jpeg_quality=jpeg_quality,
                                )
                                if was_resized:
                                    resized_train_count += 1
                                    arc_suffix = payload_suffix
                            else:
                                # Keep held-out test set byte-identical.
                                payload = raw_bytes

                            arc_name = f"data/{split_name}/{cls_name}/{rel_sub}"
                            compress_type = (
                                zipfile.ZIP_STORED
                                if arc_suffix in (".jpg", ".jpeg")
                                else zipfile.ZIP_DEFLATED
                            )
                            zf.writestr(arc_name, payload, compress_type=compress_type)
                            cls_count += 1
                            total_files += 1
                    counts[split_name][cls_name] = cls_count
        tmp_zip.replace(output_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise

    zip_bytes = output_zip.stat().st_size
    sha256 = _sha256_file(output_zip)
    return {
        "output_zip": str(output_zip),
        "counts": counts,
        "total_files": total_files,
        "resized_train_count": resized_train_count,
        "raw_bytes": raw_bytes_total,
        "zip_bytes": zip_bytes,
        "sha256": sha256,
    }


def verify_bundle_zip(zip_path: Path) -> dict[str, Any]:
    """Verify zip CRC integrity, ``data/{train,test}/`` layout, and class parity."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Bundle zip not found: {zip_path}")

    counts: dict[str, dict[str, int]] = {
        "train": defaultdict(int),
        "test": defaultdict(int),
    }

    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt member in zip archive: {bad_member}")

        for name in zf.namelist():
            if name.endswith("/"):
                continue
            parts = name.split("/")
            if len(parts) < 4 or parts[0] != "data" or parts[1] not in ("train", "test"):
                continue
            split_name, cls_name = parts[1], parts[2]
            counts[split_name][cls_name] += 1

    train_counts = dict(sorted(counts["train"].items()))
    test_counts = dict(sorted(counts["test"].items()))
    if not train_counts or not test_counts:
        raise ValueError(
            f"Bundle missing populated data/train/ or data/test/ splits "
            f"(train classes={list(train_counts)}, test classes={list(test_counts)})"
        )
    if sorted(train_counts.keys()) != sorted(test_counts.keys()):
        raise ValueError(
            f"Class mismatch in bundle zip: train={sorted(train_counts)} vs test={sorted(test_counts)}"
        )

    total_files = sum(train_counts.values()) + sum(test_counts.values())
    return {
        "zip_path": str(zip_path),
        "integrity_ok": True,
        "total_files": total_files,
        "counts": {
            "train": train_counts,
            "test": test_counts,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit and package AI Hai dataset into a Colab-ready data.zip.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Path to data directory (default: data)")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("added_dataset_manifest.json"),
        help="Path to manifest JSON (default: added_dataset_manifest.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("colab_bundle/data.zip"),
        help="Output zip path (default: colab_bundle/data.zip)",
    )
    parser.add_argument(
        "--max-train-dim",
        type=int,
        default=1024,
        help="Downscale train/ images larger than this max dimension (0 disables; default: 1024)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality when downscaling oversized train/ images (default: 92)",
    )
    parser.add_argument("--skip-near-dups", action="store_true", help="Skip visual near-duplicate check")
    parser.add_argument(
        "--fix-exif",
        action="store_true",
        help="Auto-orient EXIF-rotated JPEGs in place before auditing and packaging",
    )
    parser.add_argument(
        "--include-notebook",
        action="store_true",
        help="Copy ModelHai.ipynb next to data.zip inside the output folder",
    )
    args = parser.parse_args(argv)

    if args.fix_exif:
        fixed = dataset_audit.fix_exif_orientations(args.data_dir, dry_run=False)
        print(f"EXIF auto-orient applied to {len(fixed)} file(s).")

    image_report = dataset_audit.audit_images(args.data_dir, check_near_dups=not args.skip_near_dups)
    manifest_report = None
    if args.manifest and args.manifest.is_file():
        manifest_report = dataset_audit.audit_manifest(args.manifest, data_dir=args.data_dir)

    if dataset_audit._has_strict_failures(image_report, manifest_report):
        dataset_audit._print_report(image_report, manifest_report)
        print("\nERROR: Audit failed strict checks; refusing to build Colab bundle.", file=sys.stderr)
        return 1

    if image_report["exif_rotated"]:
        print(
            f"ERROR: {len(image_report['exif_rotated'])} EXIF-rotated image(s) remain. "
            "Re-run with --fix-exif.",
            file=sys.stderr,
        )
        return 1

    near_dups = image_report.get("near_duplicates")
    if near_dups is not None:
        if near_dups["cross_split"] or near_dups["cross_class"]:
            dataset_audit._print_report(image_report, manifest_report)
            print(
                f"\nERROR: Visual near-duplicates found across splits/classes "
                f"(cross_split={len(near_dups['cross_split'])}, cross_class={len(near_dups['cross_class'])}).",
                file=sys.stderr,
            )
            return 1

    summary = package_dataset_zip(
        data_dir=args.data_dir,
        output_zip=args.output,
        max_train_dim=args.max_train_dim,
        jpeg_quality=args.jpeg_quality,
        allow_exif_rotated=False,
    )
    verify = verify_bundle_zip(args.output)

    raw_mb = summary["raw_bytes"] / (1024 * 1024)
    zip_mb = summary["zip_bytes"] / (1024 * 1024)
    saved_pct = (1.0 - (summary["zip_bytes"] / summary["raw_bytes"])) * 100.0 if summary["raw_bytes"] else 0.0

    print("=== COLAB BUNDLE READY ===")
    print(f"Archive:             {summary['output_zip']}")
    print(f"Files packaged:      {verify['total_files']} (testzip integrity: OK)")
    print(f"  train ({sum(verify['counts']['train'].values()):4d}):      {verify['counts']['train']}")
    print(f"  test  ({sum(verify['counts']['test'].values()):4d}):      {verify['counts']['test']}")
    print(f"Train resized >{args.max_train_dim}px: {summary['resized_train_count']} image(s) (test/ kept verbatim)")
    print(f"Size:                {raw_mb:.2f} MB -> {zip_mb:.2f} MB ({saved_pct:.1f}% smaller)")
    print(f"SHA-256:             {summary['sha256']}")

    if args.include_notebook:
        repo_nb = Path(__file__).resolve().parent.parent / "ModelHai.ipynb"
        if repo_nb.is_file():
            dest_nb = args.output.parent / repo_nb.name
            shutil.copy2(repo_nb, dest_nb)
            print(f"Copied notebook:     {dest_nb}")
        else:
            print(f"WARNING: ModelHai.ipynb not found at {repo_nb}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
