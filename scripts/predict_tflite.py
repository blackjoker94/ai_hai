#!/usr/bin/env python3
"""Standalone CLI inference, contract verifier, and hai_app policy simulator.

Pure-Python contract validation, prediction summarization, evaluation, and
hai_app policy simulation helpers have zero third-party imports so they can
be unit-tested without TensorFlow/LiteRT installed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")

# Thresholds mirrored exactly from hai_app
APP_REJECT_THRESHOLD = 0.40
APP_BORDERLINE_UPPER = 0.65
APP_FLOOD_CRITICAL_THRESHOLD = 0.75


def load_labels(labels_path: Path) -> list[str]:
    """Load non-empty stripped class labels from a text file."""
    labels_path = Path(labels_path)
    text = labels_path.read_text(encoding="utf-8")
    labels = [line.strip() for line in text.splitlines() if line.strip()]
    if not labels:
        raise ValueError(f"Labels file is empty: {labels_path}")
    return labels


def validate_contract(
    in_shape: list[int] | tuple[int, ...],
    in_dtype_name: str,
    in_quant_scale: float,
    out_shape: list[int] | tuple[int, ...],
    out_dtype_name: str,
    out_quant_scale: float,
    num_classes: int,
    expected_img_size: tuple[int, int] = (224, 224),
) -> list[str]:
    """Validate the mobile app TFLite input/output contract.

    Returns an empty list when valid, or a list of human-readable violations.
    """
    violations: list[str] = []
    expected_in = [1, expected_img_size[0], expected_img_size[1], 3]
    expected_out = [1, num_classes]

    if list(in_shape) != expected_in:
        violations.append(f"input shape {list(in_shape)} != expected {expected_in}")
    if "float32" not in str(in_dtype_name).lower():
        violations.append(f"input dtype {in_dtype_name!r} != expected float32")
    if float(in_quant_scale) != 0.0:
        violations.append(f"input tensor must be unquantized (scale=0.0), got {in_quant_scale}")

    if list(out_shape) != expected_out:
        violations.append(f"output shape {list(out_shape)} != expected {expected_out}")
    if "float32" not in str(out_dtype_name).lower():
        violations.append(f"output dtype {out_dtype_name!r} != expected float32")
    if float(out_quant_scale) != 0.0:
        violations.append(f"output tensor must be unquantized (scale=0.0), got {out_quant_scale}")

    return violations


def summarize_prediction(
    probs: list[float],
    class_names: list[str],
    confidence_threshold: float = APP_BORDERLINE_UPPER,
) -> dict[str, Any]:
    """Summarize a single softmax probability vector against ``class_names``."""
    if not class_names:
        raise ValueError("class_names must not be empty")
    if len(probs) != len(class_names):
        raise ValueError(f"Probability length ({len(probs)}) != class count ({len(class_names)})")

    float_probs = [float(p) for p in probs]
    ranked = sorted(range(len(float_probs)), key=lambda i: float_probs[i], reverse=True)
    top_idx = ranked[0]
    second_idx = ranked[1] if len(ranked) > 1 else top_idx
    conf = float_probs[top_idx]
    margin = conf - float_probs[second_idx]

    return {
        "predicted_index": top_idx,
        "predicted_label": class_names[top_idx],
        "confidence": conf,
        "second_label": class_names[second_idx],
        "margin": margin,
        "is_low_confidence": conf < confidence_threshold,
        "scores": {class_names[i]: float_probs[i] for i in range(len(class_names))},
    }


def simulate_hai_app_decision(
    probs: list[float],
    class_names: list[str],
    reject_threshold: float = APP_REJECT_THRESHOLD,
    borderline_upper: float = APP_BORDERLINE_UPPER,
    flood_critical_threshold: float = APP_FLOOD_CRITICAL_THRESHOLD,
) -> dict[str, Any]:
    """Simulate hai_app's exact ClassificationService + ReportTriageService decision."""
    summary = summarize_prediction(probs, class_names, confidence_threshold=borderline_upper)
    label = summary["predicted_label"].strip().lower()
    conf = float(summary["confidence"])

    if label == "other":
        decision = "rejected_other"
        severity = "none"
    elif conf < reject_threshold:
        decision = "rejected_low_conf"
        severity = "none"
    else:
        decision = "borderline" if conf < borderline_upper else "auto_accepted"
        if label == "flood" and conf >= flood_critical_threshold:
            severity = "critical"
        elif label in ("road", "flood") or conf >= borderline_upper:
            severity = "medium"
        else:
            severity = "low"

    return {
        "decision": decision,
        "predicted_label": summary["predicted_label"],
        "confidence": conf,
        "triage_severity": severity,
    }


def evaluate_hai_app_policy(
    records: list[dict[str, Any]],
    class_names: list[str],
    reject_threshold: float = APP_REJECT_THRESHOLD,
    borderline_upper: float = APP_BORDERLINE_UPPER,
    flood_critical_threshold: float = APP_FLOOD_CRITICAL_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate predictions under hai_app's 0.40/0.65/0.75 gates and compute 10-bin ECE."""
    if not records:
        raise ValueError("records must not be empty")

    n_total = len(records)
    other_total = 0
    other_rejected = 0
    issue_total = 0
    issue_auto = 0
    issue_borderline = 0
    issue_rejected = 0
    auto_all = 0
    auto_correct = 0
    non_flood_total = 0
    false_critical_flood = 0

    bin_counts = [0] * 10
    bin_conf_sums = [0.0] * 10
    bin_correct_sums = [0.0] * 10

    for rec in records:
        true_lbl = str(rec["true_label"]).strip().lower()
        pred_lbl = str(rec["predicted_label"]).strip().lower()
        conf = float(rec["confidence"])
        is_correct = 1.0 if true_lbl == pred_lbl else 0.0
        is_rejected = pred_lbl == "other" or conf < reject_threshold

        if true_lbl == "other":
            other_total += 1
            if is_rejected:
                other_rejected += 1
        else:
            issue_total += 1
            if is_rejected:
                issue_rejected += 1
            elif conf < borderline_upper:
                issue_borderline += 1
            else:
                issue_auto += 1

        if not is_rejected and conf >= borderline_upper:
            auto_all += 1
            if true_lbl == pred_lbl:
                auto_correct += 1

        if true_lbl != "flood":
            non_flood_total += 1
            if pred_lbl == "flood" and conf >= flood_critical_threshold:
                false_critical_flood += 1

        bin_idx = min(int(max(0.0, min(1.0, conf)) * 10), 9)
        bin_counts[bin_idx] += 1
        bin_conf_sums[bin_idx] += conf
        bin_correct_sums[bin_idx] += is_correct

    ece = 0.0
    for i in range(10):
        c = bin_counts[i]
        if c > 0:
            ece += (c / n_total) * abs((bin_correct_sums[i] / c) - (bin_conf_sums[i] / c))

    return {
        "other_rejection_rate": round(other_rejected / other_total, 5) if other_total else 0.0,
        "issue_auto_accept_accuracy": round(auto_correct / auto_all, 5) if auto_all else 0.0,
        "issue_auto_accept_rate": round(issue_auto / issue_total, 5) if issue_total else 0.0,
        "issue_borderline_rate": round(issue_borderline / issue_total, 5) if issue_total else 0.0,
        "issue_false_rejection_rate": round(issue_rejected / issue_total, 5) if issue_total else 0.0,
        "false_critical_flood_count": false_critical_flood,
        "false_critical_flood_rate": round(false_critical_flood / non_flood_total, 5) if non_flood_total else 0.0,
        "ece_10_bin": round(ece, 5),
    }


def evaluate_predictions(records: list[dict[str, Any]], class_names: list[str]) -> dict[str, Any]:
    """Compute accuracy, confusion matrix, per-class metrics, and macro F1."""
    if not records:
        raise ValueError("records must not be empty")
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    n = len(class_names)
    cm = [[0 for _ in range(n)] for _ in range(n)]
    correct = 0

    for rec in records:
        true_lbl = rec["true_label"]
        pred_lbl = rec["predicted_label"]
        ti = label_to_idx[true_lbl]
        pi = label_to_idx[pred_lbl]
        cm[ti][pi] += 1
        if ti == pi:
            correct += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for i, name in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return {
        "total": len(records),
        "correct": correct,
        "accuracy": round(correct / len(records), 5),
        "macro_f1": round(sum(f1s) / len(f1s), 5) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def create_interpreter(model_path: Path):
    """Create a LiteRT / TFLite interpreter."""
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
        return LiteRTInterpreter(model_path=str(model_path))
    except ImportError:
        try:
            import tensorflow as tf
            return tf.lite.Interpreter(model_path=str(model_path))
        except ImportError as exc:
            raise RuntimeError(
                "Neither ai-edge-litert nor tensorflow is installed. "
                "Install one of them (e.g. `pip install -r requirements.txt` on Python 3.9–3.12)."
            ) from exc


def preprocess_image(image_path: Path, img_size: tuple[int, int] = (224, 224)):
    """Load, EXIF-transpose, resize (BICUBIC matching hai_app), normalize to [0.0, 1.0]."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(image_path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB").resize(img_size, Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_single(
    interpreter: Any,
    in_detail: dict[str, Any],
    out_detail: dict[str, Any],
    image_path: Path,
    class_names: list[str],
    confidence_threshold: float = APP_BORDERLINE_UPPER,
) -> dict[str, Any]:
    """Run single-image TFLite inference and return prediction summary with hai_app decision."""
    inp = preprocess_image(image_path, img_size=(int(in_detail["shape"][1]), int(in_detail["shape"][2])))
    t0 = time.perf_counter()
    interpreter.set_tensor(in_detail["index"], inp)
    interpreter.invoke()
    probs = interpreter.get_tensor(out_detail["index"])[0].tolist()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    summary = summarize_prediction(probs, class_names, confidence_threshold=confidence_threshold)
    app_sim = simulate_hai_app_decision(probs, class_names, borderline_upper=confidence_threshold)
    summary["hai_app_decision"] = app_sim["decision"]
    summary["triage_severity"] = app_sim["triage_severity"]
    summary["file"] = str(image_path)
    summary["latency_ms"] = round(latency_ms, 3)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify contract and run inference with AI Hai TFLite model.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/GradModel0.1.tflite"),
        help="Path to GradModel0.1.tflite or LightModel.tflite",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("outputs/GradLabels.txt"),
        help="Path to GradLabels.txt or labels.txt",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--image", type=Path, help="Single image file to classify")
    target_group.add_argument("--dir", type=Path, help="Folder of images (or labeled class subfolders) to evaluate")
    parser.add_argument(
        "--threshold",
        type=float,
        default=APP_BORDERLINE_UPPER,
        help="hai_app borderline/auto-accept confidence threshold (default: 0.65)",
    )
    parser.add_argument("--verify-contract-only", action="store_true", help="Only verify TFLite I/O contract")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON output")
    args = parser.parse_args(argv)

    if not args.model.is_file():
        print(f"ERROR: Model file not found: {args.model}", file=sys.stderr)
        return 1
    if not args.labels.is_file():
        print(f"ERROR: Labels file not found: {args.labels}", file=sys.stderr)
        return 1

    class_names = load_labels(args.labels)
    interpreter = create_interpreter(args.model)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    violations = validate_contract(
        in_shape=in_detail["shape"].tolist(),
        in_dtype_name=str(in_detail["dtype"]),
        in_quant_scale=float(in_detail["quantization"][0]),
        out_shape=out_detail["shape"].tolist(),
        out_dtype_name=str(out_detail["dtype"]),
        out_quant_scale=float(out_detail["quantization"][0]),
        num_classes=len(class_names),
    )
    size_kb = args.model.stat().st_size / 1024.0
    print(f"Model: {args.model} ({size_kb:.2f} KB) | Labels: {class_names}")
    if violations:
        print("CONTRACT VIOLATIONS:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("Contract verification: OK")

    output_payload: dict[str, Any] = {
        "model": str(args.model),
        "size_kb": round(size_kb, 2),
        "class_names": class_names,
        "contract_ok": True,
    }

    if args.verify_contract_only or (args.image is None and args.dir is None):
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        return 0

    if args.image is not None:
        if not args.image.is_file():
            print(f"ERROR: Image not found: {args.image}", file=sys.stderr)
            return 1
        rec = predict_single(interpreter, in_detail, out_detail, args.image, class_names, args.threshold)
        print(
            f"{rec['file']} -> {rec['predicted_label'].upper()} ({rec['confidence'] * 100:.1f}%) "
            f"[{rec['hai_app_decision']} | severity={rec['triage_severity']}] "
            f"| margin vs {rec['second_label']}: +{rec['margin'] * 100:.1f}% | {rec['latency_ms']:.2f} ms"
        )
        output_payload["prediction"] = rec
    elif args.dir is not None:
        if not args.dir.is_dir():
            print(f"ERROR: Directory not found: {args.dir}", file=sys.stderr)
            return 1
        records: list[dict[str, Any]] = []
        has_labels = all((args.dir / name).is_dir() for name in class_names)
        if has_labels:
            for cls_name in class_names:
                for fpath in sorted((args.dir / cls_name).rglob("*")):
                    if fpath.is_file() and fpath.suffix.lower() in IMAGE_EXTENSIONS:
                        rec = predict_single(interpreter, in_detail, out_detail, fpath, class_names, args.threshold)
                        rec["true_label"] = cls_name
                        records.append(rec)
            if records:
                metrics = evaluate_predictions(records, class_names)
                policy = evaluate_hai_app_policy(records, class_names, borderline_upper=args.threshold)
                metrics["hai_app_policy"] = policy
                print(
                    f"Evaluated {metrics['total']} images -> "
                    f"accuracy={metrics['accuracy'] * 100:.2f}%, macro_f1={metrics['macro_f1']:.3f}"
                )
                print(
                    f"hai_app policy -> 'other' reject={policy['other_rejection_rate'] * 100:.1f}%, "
                    f"auto-accept acc={policy['issue_auto_accept_accuracy'] * 100:.1f}%, "
                    f"false crit-flood={policy['false_critical_flood_count']}, "
                    f"ECE={policy['ece_10_bin']:.4f}"
                )
                output_payload["metrics"] = metrics
        else:
            for fpath in sorted(args.dir.rglob("*")):
                if fpath.is_file() and fpath.suffix.lower() in IMAGE_EXTENSIONS:
                    rec = predict_single(interpreter, in_detail, out_detail, fpath, class_names, args.threshold)
                    records.append(rec)
                    print(
                        f"{fpath} -> {rec['predicted_label']} ({rec['confidence'] * 100:.1f}%) "
                        f"[{rec['hai_app_decision']}]"
                    )
        output_payload["predictions"] = records

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(f"JSON output written to: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
