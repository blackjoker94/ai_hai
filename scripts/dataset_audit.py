#!/usr/bin/env python3
"""Zero-dependency CLI audit tool for the AI Hai image dataset and manifest.

Uses only the Python standard library for core auditing. If Pillow is installed,
also supports visual near-duplicate detection (--near-dups) and safe in-place
EXIF auto-orientation (--fix-exif --apply).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
REQUIRED_MANIFEST_KEYS = ("file", "class", "split", "source", "license", "title", "page_url")

SUSPICIOUS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "road": (
        "khalge", "river", "gorge", "canyon", "geolog", "rock", "stream",
        "glacier", "cave", "lake", "beach", "waterfall", "kund", "natural",
        "granite", "basalt", "park", "mountain",
    ),
    "flood": (
        "seat", "interior", "dashboard", "engine", "carpet", "map", "diagram",
        "chart", "logo", "plaque", "sign", "marker", "memorial", "monument",
        "gauge", "newspaper", "stamp", "museum", "portrait",
        "trunk", "tornado", "wreck",
    ),
    "trash": (
        "logo", "sign", "poster", "chart", "map", "diagram", "cartoon",
        "icon", "museum", "sculpture", "art", "statue", "protest", "meeting",
    ),
}

_JPEG_SOF_MARKERS = frozenset({
    0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
})


def _parse_exif_orientation(app1_payload: bytes) -> int | None:
    """Extract EXIF Orientation (tag 0x0112) from a JPEG APP1 Exif payload."""
    tiff = app1_payload[6:]
    if len(tiff) < 8:
        return None
    if tiff[:2] == b"II":
        endian = "<"
    elif tiff[:2] == b"MM":
        endian = ">"
    else:
        return None

    ifd_off = struct.unpack(endian + "I", tiff[4:8])[0]
    if ifd_off + 2 > len(tiff):
        return None
    num_entries = struct.unpack(endian + "H", tiff[ifd_off : ifd_off + 2])[0]
    for e in range(num_entries):
        off = ifd_off + 2 + e * 12
        if off + 12 > len(tiff):
            break
        tag = struct.unpack(endian + "H", tiff[off : off + 2])[0]
        if tag == 0x0112:
            return int(struct.unpack(endian + "H", tiff[off + 8 : off + 10])[0])
    return None


def inspect_image_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Inspect image bytes for format, dimensions, channels, EXIF orientation, and integrity.

    For JPEGs, trailing vendor metadata after a valid EOI marker (e.g. Samsung
    SEF Camera_Scene_Info / SEFH blocks) is NOT treated as truncation; instead
    ``notes`` records ``"trailing_metadata_after_EOI"``. ``missing_EOI`` is only
    reported when ZERO ``0xFFD9`` EOI markers exist anywhere in the file.
    """
    size = len(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    fmt = "UNKNOWN"
    width: int | None = None
    height: int | None = None
    comps: int | None = None
    exif_orient: int | None = None
    truncated = False
    notes: list[str] = []

    if raw_bytes[:3] == b"\xff\xd8\xff":
        fmt = "JPEG"
        last_eoi = raw_bytes.rfind(b"\xff\xd9")
        if last_eoi == -1:
            truncated = True
            notes.append("missing_EOI")
        elif last_eoi < size - 64:
            notes.append("trailing_metadata_after_EOI")

        i = 2
        n = size
        while i < n - 1:
            if raw_bytes[i] != 0xFF:
                i += 1
                continue
            while i < n and raw_bytes[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw_bytes[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                if marker == 0xD9:
                    break
                continue
            if i + 2 > n:
                truncated = True
                notes.append("trunc_seg_len")
                break
            seg_len = struct.unpack(">H", raw_bytes[i : i + 2])[0]
            seg_start = i + 2
            seg_end = i + seg_len
            if seg_len < 2 or seg_end > n:
                truncated = True
                notes.append("seg_overrun")
                break
            if marker in _JPEG_SOF_MARKERS and seg_start + 6 <= seg_end:
                height, width = struct.unpack(">HH", raw_bytes[seg_start + 1 : seg_start + 5])
                comps = int(raw_bytes[seg_start + 5])
            elif marker == 0xE1 and raw_bytes[seg_start : seg_start + 6] == b"Exif\x00\x00":
                orient = _parse_exif_orientation(raw_bytes[seg_start:seg_end])
                if orient is not None:
                    exif_orient = orient
            if marker == 0xDA:
                break
            i = seg_end

    elif raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        fmt = "PNG"
        if size >= 26:
            width, height = struct.unpack(">II", raw_bytes[16:24])
            ctype = raw_bytes[25]
            comps = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ctype, ctype)
        else:
            truncated = True
            notes.append("trunc_png_header")

    elif raw_bytes[:4] == b"RIFF" and size >= 12 and raw_bytes[8:12] == b"WEBP":
        fmt = "WEBP"
    elif raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        fmt = "GIF"
        if size >= 10:
            width, height = struct.unpack("<HH", raw_bytes[6:10])
    elif raw_bytes[:2] == b"BM":
        fmt = "BMP"
        if size >= 26:
            width, height = struct.unpack("<ii", raw_bytes[18:26])
            height = abs(height)
    elif size >= 12 and raw_bytes[4:8] == b"ftyp":
        fmt = "HEIF/AVIF"
    else:
        notes.append("unknown_format")

    return {
        "size": size,
        "sha256": sha,
        "format": fmt,
        "width": width,
        "height": height,
        "components": comps,
        "exif_orientation": exif_orient,
        "truncated": truncated,
        "notes": notes,
    }


def _compute_dhash_grid(path: Path) -> tuple[int, list[int]]:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        small = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
    dhash = 0
    bit = 0
    for y in range(8):
        for x in range(8):
            if pixels[y * 9 + x] > pixels[y * 9 + x + 1]:
                dhash |= 1 << bit
            bit += 1
    return dhash, pixels


def audit_images(data_dir: Path, check_near_dups: bool = False) -> dict[str, Any]:
    """Audit train/ and test/ image folders under ``data_dir``."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    counts: dict[str, dict[str, int]] = {}
    formats: Counter[str] = Counter()
    components: Counter[str] = Counter()
    exif_rotated: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, Any]] = []
    trailing_meta: list[str] = []
    sha_map: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    total_files = 0
    image_entries: list[tuple[str, str, str, Path]] = []

    for split_name in ("train", "test"):
        split_dir = data_dir / split_name
        if not split_dir.is_dir():
            counts[split_name] = {}
            continue
        split_counts: dict[str, int] = {}
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_name = cls_dir.name
            cls_count = 0
            for root, _, filenames in os.walk(cls_dir):
                for fname in sorted(filenames):
                    fpath = Path(root) / fname
                    if fpath.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    rel = fpath.relative_to(data_dir).as_posix()
                    raw = fpath.read_bytes()
                    info = inspect_image_bytes(raw)
                    total_files += 1
                    cls_count += 1
                    formats[info["format"]] += 1
                    components[str(info["components"])] += 1
                    sha_map[info["sha256"]].append((rel, split_name, cls_name))
                    image_entries.append((rel, split_name, cls_name, fpath))

                    if info["exif_orientation"] not in (None, 1):
                        exif_rotated.append({"file": rel, "orientation": info["exif_orientation"]})
                    if info["truncated"] or info["format"] == "UNKNOWN":
                        corrupt_files.append({
                            "file": rel,
                            "format": info["format"],
                            "notes": info["notes"],
                        })
                    elif "trailing_metadata_after_EOI" in info["notes"]:
                        trailing_meta.append(rel)
            split_counts[cls_name] = cls_count
        counts[split_name] = split_counts

    train_classes = sorted(counts.get("train", {}).keys())
    test_classes = sorted(counts.get("test", {}).keys())
    class_mismatch = train_classes != test_classes

    exact_cross_class: list[list[str]] = []
    exact_cross_split: list[list[str]] = []
    exact_within_split: list[list[str]] = []
    for items in sha_map.values():
        if len(items) < 2:
            continue
        rels = [x[0] for x in items]
        if len({x[2] for x in items}) > 1:
            exact_cross_class.append(rels)
        elif len({x[1] for x in items}) > 1:
            exact_cross_split.append(rels)
        else:
            exact_within_split.append(rels)

    result: dict[str, Any] = {
        "data_dir": str(data_dir),
        "total_files": total_files,
        "counts": counts,
        "class_mismatch": class_mismatch,
        "train_classes": train_classes,
        "test_classes": test_classes,
        "formats": dict(formats),
        "components": dict(components),
        "exif_rotated": exif_rotated,
        "trailing_metadata_files": trailing_meta,
        "corrupt_files": corrupt_files,
        "exact_duplicates": {
            "cross_class": exact_cross_class,
            "cross_split": exact_cross_split,
            "within_split": exact_within_split,
        },
        "near_duplicates": None,
        "near_dup_skipped_reason": None,
    }

    if check_near_dups:
        try:
            import PIL  # noqa: F401
        except ImportError:
            result["near_dup_skipped_reason"] = "Pillow is not installed; install Pillow to run --near-dups."
        else:
            hashed = []
            for rel, split_name, cls_name, fpath in image_entries:
                dhash, grid = _compute_dhash_grid(fpath)
                hashed.append((rel, split_name, cls_name, dhash, grid))
            near_cross_class = []
            near_cross_split = []
            near_within = []
            n = len(hashed)
            for i in range(n):
                r1, s1, c1, h1, g1 = hashed[i]
                for j in range(i + 1, n):
                    r2, s2, c2, h2, g2 = hashed[j]
                    dist = (h1 ^ h2).bit_count()
                    if dist <= 5:
                        mae = sum(abs(a - b) for a, b in zip(g1, g2)) / 72.0
                        if mae < 15.0:
                            rec = {"dist": dist, "mae": round(mae, 2), "a": r1, "b": r2}
                            if c1 != c2:
                                near_cross_class.append(rec)
                            elif s1 != s2:
                                near_cross_split.append(rec)
                            else:
                                near_within.append(rec)
            result["near_duplicates"] = {
                "cross_class": near_cross_class,
                "cross_split": near_cross_split,
                "within_split": near_within,
            }

    return result


def audit_manifest(manifest_path: Path, data_dir: Path | None = None) -> dict[str, Any]:
    """Audit ``added_dataset_manifest.json`` for schema, consistency, and distribution gaps."""
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    summary = manifest.get("summary", {})
    entries = manifest.get("files", [])

    empty_fields: list[dict[str, Any]] = []
    missing_keys: list[dict[str, Any]] = []
    bad_urls: list[dict[str, Any]] = []
    path_mismatches: list[dict[str, Any]] = []
    missing_on_disk: list[str] = []
    file_counter: Counter[str] = Counter()
    title_map: dict[str, list[str]] = defaultdict(list)
    counts_by_cls_split: dict[str, Counter[str]] = defaultdict(Counter)
    source_split_counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"train": 0, "test": 0})
    suspicious_titles: list[dict[str, str]] = []

    check_disk = data_dir is not None and Path(data_dir).is_dir()
    base_data = Path(data_dir) if data_dir is not None else None

    for idx, entry in enumerate(entries):
        for key in REQUIRED_MANIFEST_KEYS:
            if key not in entry:
                missing_keys.append({"index": idx, "file": entry.get("file"), "key": key})
            else:
                val = entry[key]
                if val is None or (isinstance(val, str) and not val.strip()):
                    empty_fields.append({"index": idx, "file": entry.get("file"), "key": key})

        fp = str(entry.get("file", "")).replace("\\", "/")
        cls = str(entry.get("class", ""))
        spl = str(entry.get("split", ""))
        src = str(entry.get("source", ""))
        title = str(entry.get("title", ""))
        url = str(entry.get("page_url", ""))

        file_counter[fp] += 1
        counts_by_cls_split[cls][spl] += 1
        if spl in ("train", "test"):
            source_split_counts[(cls, src)][spl] += 1
        if title:
            title_map[title].append(fp)

        expected_prefix = f"{spl}/{cls}/"
        if fp and not fp.startswith(expected_prefix):
            path_mismatches.append({"index": idx, "file": fp, "split": spl, "class": cls})

        if url and not (url.startswith("http://") or url.startswith("https://")):
            bad_urls.append({"index": idx, "file": fp, "page_url": url})

        if check_disk and base_data is not None and fp:
            if not (base_data / fp).is_file():
                missing_on_disk.append(fp)

        keywords = SUSPICIOUS_KEYWORDS.get(cls, ())
        tl = title.lower()
        if any(kw in tl for kw in keywords):
            suspicious_titles.append({"class": cls, "file": fp, "source": src, "title": title})

    summary_mismatches: list[dict[str, Any]] = []
    all_classes = sorted(set(summary.keys()) | set(counts_by_cls_split.keys()))
    for cls in all_classes:
        declared = summary.get(cls, {})
        actual_tr = int(counts_by_cls_split[cls]["train"])
        actual_te = int(counts_by_cls_split[cls]["test"])
        actual_total = actual_tr + actual_te
        if (
            declared.get("added_train") != actual_tr
            or declared.get("added_test") != actual_te
            or declared.get("total_added") != actual_total
        ):
            summary_mismatches.append({
                "class": cls,
                "declared": declared,
                "actual": {
                    "added_train": actual_tr,
                    "added_test": actual_te,
                    "total_added": actual_total,
                },
            })

    duplicate_files = sorted(fp for fp, cnt in file_counter.items() if cnt > 1)
    duplicate_titles = {t: fps for t, fps in title_map.items() if len(fps) > 1}

    source_distribution_gaps = [
        {"class": cls, "source": src, "train": cnts["train"], "test": cnts["test"]}
        for (cls, src), cnts in sorted(source_split_counts.items())
        if (cnts["train"] == 0 or cnts["test"] == 0) and (cnts["train"] + cnts["test"] >= 5)
    ]

    return {
        "manifest_path": str(manifest_path),
        "total_entries": len(entries),
        "missing_keys": missing_keys,
        "empty_fields": empty_fields,
        "bad_urls": bad_urls,
        "path_mismatches": path_mismatches,
        "missing_on_disk": missing_on_disk,
        "summary_mismatches": summary_mismatches,
        "duplicate_files": duplicate_files,
        "duplicate_titles": duplicate_titles,
        "source_distribution_gaps": source_distribution_gaps,
        "suspicious_titles": suspicious_titles,
    }


def fix_exif_orientations(data_dir: Path, dry_run: bool = True) -> list[str]:
    """Auto-orient EXIF-rotated images in place using Pillow (dry-run by default)."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required for --fix-exif. Install it with: pip install Pillow") from exc

    fixed: list[str] = []
    data_dir = Path(data_dir)
    for split_name in ("train", "test"):
        split_dir = data_dir / split_name
        if not split_dir.is_dir():
            continue
        for root, _, filenames in os.walk(split_dir):
            for fname in sorted(filenames):
                fpath = Path(root) / fname
                if fpath.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                with Image.open(fpath) as im:
                    orient = im.getexif().get(274, 1)
                    if orient not in (None, 1):
                        rel = fpath.relative_to(data_dir).as_posix()
                        fixed.append(rel)
                        if not dry_run:
                            transposed = ImageOps.exif_transpose(im).convert("RGB")
                            transposed.save(fpath, quality=95)
    return fixed


def _print_report(image_report: dict[str, Any] | None, manifest_report: dict[str, Any] | None) -> None:
    if image_report is not None:
        print("=== DATASET IMAGE AUDIT ===")
        print(f"Directory:   {image_report['data_dir']}")
        print(f"Total files: {image_report['total_files']}")
        for split_name, cls_counts in image_report["counts"].items():
            print(f"  {split_name:5s} ({sum(cls_counts.values()):4d}): {cls_counts}")
        print(f"Class mismatch:        {image_report['class_mismatch']}")
        print(f"Formats:               {image_report['formats']}")
        print(f"Color components:      {image_report['components']}")
        print(f"Corrupt/truncated:     {len(image_report['corrupt_files'])}")
        for rec in image_report["corrupt_files"][:10]:
            print(f"  - {rec['file']} ({rec['format']}: {rec['notes']})")
        print(f"Trailing meta (valid): {len(image_report['trailing_metadata_files'])}")
        print(f"EXIF orientation != 1: {len(image_report['exif_rotated'])}")
        for rec in image_report["exif_rotated"][:10]:
            print(f"  - {rec['file']} (orientation={rec['orientation']})")
        ed = image_report["exact_duplicates"]
        print(
            f"Exact SHA-256 dups:    cross_class={len(ed['cross_class'])}, "
            f"cross_split={len(ed['cross_split'])}, within_split={len(ed['within_split'])}"
        )
        if image_report["near_dup_skipped_reason"]:
            print(f"Near-dup check:        skipped ({image_report['near_dup_skipped_reason']})")
        elif image_report["near_duplicates"] is not None:
            nd = image_report["near_duplicates"]
            print(
                f"Visual near-dups:      cross_class={len(nd['cross_class'])}, "
                f"cross_split={len(nd['cross_split'])}, within_split={len(nd['within_split'])}"
            )
            for rec in nd["cross_split"][:10]:
                print(f"  - [LEAK] dHash={rec['dist']} MAE={rec['mae']}: {rec['a']} <-> {rec['b']}")

    if manifest_report is not None:
        print("\n=== MANIFEST AUDIT ===")
        print(f"File:                  {manifest_report['manifest_path']}")
        print(f"Total entries:         {manifest_report['total_entries']}")
        print(f"Missing keys:          {len(manifest_report['missing_keys'])}")
        print(f"Empty fields:          {len(manifest_report['empty_fields'])}")
        print(f"Bad URLs:              {len(manifest_report['bad_urls'])}")
        print(f"Path mismatches:       {len(manifest_report['path_mismatches'])}")
        print(f"Missing on disk:       {len(manifest_report['missing_on_disk'])}")
        print(f"Summary mismatches:    {len(manifest_report['summary_mismatches'])}")
        print(f"Duplicate files:       {len(manifest_report['duplicate_files'])}")
        print(f"Duplicate titles:      {len(manifest_report['duplicate_titles'])}")
        print(f"Source gaps (>=5, 0):  {len(manifest_report['source_distribution_gaps'])}")
        for g in manifest_report["source_distribution_gaps"][:10]:
            print(f"  - [{g['class']}] train={g['train']:3d} test={g['test']:3d} | {g['source']}")
        print(f"Suspicious titles:     {len(manifest_report['suspicious_titles'])}")
        for s in manifest_report["suspicious_titles"][:10]:
            print(f"  - [{s['class']}] {s['file']} | {s['title']}")


def _has_strict_failures(image_report: dict[str, Any] | None, manifest_report: dict[str, Any] | None) -> bool:
    if image_report is not None:
        if (
            image_report["class_mismatch"]
            or image_report["corrupt_files"]
            or image_report["exact_duplicates"]["cross_class"]
            or image_report["exact_duplicates"]["cross_split"]
        ):
            return True
    if manifest_report is not None:
        if (
            manifest_report["missing_keys"]
            or manifest_report["empty_fields"]
            or manifest_report["bad_urls"]
            or manifest_report["path_mismatches"]
            or manifest_report["missing_on_disk"]
            or manifest_report["summary_mismatches"]
            or manifest_report["duplicate_files"]
            or manifest_report["duplicate_titles"]
        ):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit AI Hai image dataset and manifest.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Path to data directory (default: data)")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("added_dataset_manifest.json"),
        help="Path to manifest JSON (default: added_dataset_manifest.json)",
    )
    parser.add_argument("--near-dups", action="store_true", help="Check visual near-duplicates (requires Pillow)")
    parser.add_argument("--fix-exif", action="store_true", help="Auto-orient EXIF-rotated images (dry-run unless --apply)")
    parser.add_argument("--apply", action="store_true", help="Apply --fix-exif modifications in place")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON audit report")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on integrity, duplicate, or manifest errors")
    args = parser.parse_args(argv)

    if args.fix_exif:
        dry_run = not args.apply
        targets = fix_exif_orientations(args.data_dir, dry_run=dry_run)
        mode_label = "DRY RUN (pass --apply to modify)" if dry_run else "APPLIED"
        print(f"EXIF auto-orient [{mode_label}]: {len(targets)} file(s)")
        for rel in targets:
            print(f"  - {rel}")

    image_report: dict[str, Any] | None = None
    manifest_report: dict[str, Any] | None = None

    if args.data_dir and args.data_dir.is_dir():
        image_report = audit_images(args.data_dir, check_near_dups=args.near_dups)
    else:
        print(f"NOTE: Data directory not found ({args.data_dir}); skipping image audit.", file=sys.stderr)

    if args.manifest and args.manifest.is_file():
        manifest_report = audit_manifest(args.manifest, data_dir=args.data_dir)
    else:
        print(f"NOTE: Manifest not found ({args.manifest}); skipping manifest audit.", file=sys.stderr)

    _print_report(image_report, manifest_report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.json_out.open("w", encoding="utf-8") as f:
            json.dump({"images": image_report, "manifest": manifest_report}, f, indent=2)
        print(f"\nJSON report written to: {args.json_out}")

    if args.strict and _has_strict_failures(image_report, manifest_report):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
