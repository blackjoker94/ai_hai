"""Regression tests for ModelHai.ipynb and unit tests for scripts/predict_tflite.py."""
from __future__ import annotations

import ast
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import predict_tflite  # noqa: E402


def _load_notebook() -> dict:
    nb_path = ROOT / "ModelHai.ipynb"
    return json.loads(nb_path.read_text(encoding="utf-8"))


def _code_cell_sources(nb: dict) -> list[str]:
    return ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]


class TestNotebookStructureAndRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nb = _load_notebook()
        cls.code_cells = _code_cell_sources(cls.nb)

    def test_nbformat_v4_with_five_code_cells(self) -> None:
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertEqual(len(self.code_cells), 5)

    def test_all_code_cells_compile_cleanly(self) -> None:
        for idx, src in enumerate(self.code_cells, start=1):
            with self.subTest(cell=idx):
                tree = ast.parse(src, filename=f"ModelHai.ipynb#cell{idx}")
                compile(tree, filename=f"ModelHai.ipynb#cell{idx}", mode="exec")

    def test_mobile_contract_constants_present(self) -> None:
        cell1 = self.code_cells[0]
        self.assertIn("IMG_SIZE = (224, 224)", cell1)
        self.assertIn('MODEL_NAME = "GradModel0.1.tflite"', cell1)
        self.assertIn('LABELS_NAME = "GradLabels.txt"', cell1)

    def test_data_test_not_used_as_val_path(self) -> None:
        cell2 = self.code_cells[1]
        self.assertNotIn('val_path = os.path.join(BASE_PATH, "test")', cell2)
        self.assertIn("test_root", cell2)
        self.assertIn("VAL_SPLIT", cell2)

    def test_shuffle_occurs_before_batch(self) -> None:
        cell2 = self.code_cells[1]
        shuffle_pos = cell2.index(".shuffle(")
        batch_pos = cell2.index(".batch(BATCH_SIZE)")
        self.assertLess(shuffle_pos, batch_pos)

    def test_augmentation_clips_to_unit_interval(self) -> None:
        cell2 = self.code_cells[1]
        self.assertIn("tf.clip_by_value(x, 0.0, 1.0)", cell2)

    def test_cell3_reloads_best_checkpoint_and_avoids_predict_in_loop(self) -> None:
        cell3 = self.code_cells[2]
        self.assertIn("load_model(best_keras_path)", cell3)
        self.assertNotIn("model.predict(", cell3)
        self.assertNotIn("eval_model.predict(", cell3)

    def test_cell3_uses_no_lambda_layer_and_freezes_bn_in_stage2(self) -> None:
        cell3 = self.code_cells[2]
        self.assertNotIn("layers.Lambda", cell3)
        self.assertIn("layers.Rescaling(scale=2.0, offset=-1.0", cell3)
        self.assertIn("isinstance(layer, layers.BatchNormalization)", cell3)

    def test_cell4_verifies_contract_and_parity(self) -> None:
        cell4 = self.code_cells[3]
        self.assertIn("in_details['dtype'] == np.float32", cell4)
        self.assertIn("in_details['quantization'][0]", cell4)
        self.assertIn("out_details['dtype'] == np.float32", cell4)
        self.assertIn("max_abs_diff", cell4)
        self.assertIn('f.write("\\n".join(class_names))', cell4)

    def test_cell5_is_standalone_safe_and_handles_exif(self) -> None:
        cell5 = self.code_cells[4]
        self.assertIn("import tensorflow as tf", cell5)
        self.assertIn("ImageOps.exif_transpose", cell5)
        self.assertIn("if 'IN_COLAB' not in globals():", cell5)

    def test_bicubic_resize_aligned_with_hai_app(self) -> None:
        self.assertIn("ResizeMethod.BICUBIC", self.code_cells[1])
        self.assertIn("Resampling.BICUBIC", self.code_cells[4])

    def test_label_smoothing_and_sample_weight_in_notebook(self) -> None:
        cell2 = self.code_cells[1]
        cell3 = self.code_cells[2]
        self.assertIn("to_weighted_onehot", cell2)
        self.assertIn("CategoricalCrossentropy(label_smoothing=", cell3)
        self.assertNotIn("class_weight=class_weights", cell3)

    def test_hai_app_thresholds_and_asset_copies_present(self) -> None:
        cell1 = self.code_cells[0]
        cell3 = self.code_cells[2]
        cell4 = self.code_cells[3]
        self.assertIn("APP_REJECT_THRESHOLD = 0.40", cell1)
        self.assertIn("APP_BORDERLINE_UPPER = 0.65", cell1)
        self.assertIn("APP_FLOOD_CRITICAL_THRESHOLD = 0.75", cell1)
        self.assertIn("compute_hai_app_policy_metrics", cell3)
        self.assertIn('"LightModel.tflite"', cell1)
        self.assertIn('"labels.txt"', cell1)
        self.assertIn('"hai_app_policy"', cell3)
        self.assertIn('"hai_app_thresholds"', cell4)

    def test_colab_zip_staging_and_output_dir(self) -> None:
        cell1 = self.code_cells[0]
        self.assertIn("import zipfile", cell1)
        self.assertIn("DRIVE_DATA_ZIP", cell1)
        self.assertIn("/content/data", cell1)
        self.assertIn("ai_hai_outputs", cell1)

    def test_cell3_explicit_unfreeze_local_ckpt_and_val_sweep(self) -> None:
        cell3 = self.code_cells[2]
        self.assertIn("layer.trainable = True", cell3)
        self.assertIn("tempfile.mkdtemp", cell3)
        self.assertIn("val_threshold_sweep", cell3)

    def test_cell4_tflite_policy_and_release_zip(self) -> None:
        cell4 = self.code_cells[3]
        self.assertIn("tflite_hai_app_policy", cell4)
        self.assertIn("hai_model_release.zip", cell4)

    def test_cell4_defaults_dynamic_range_saved_model_and_probes_val_ds(self) -> None:
        cell4 = self.code_cells[3]
        self.assertIn('["dynamic_range", "float16"]', cell4)
        self.assertIn("keras.export.ExportArchive()", cell4)
        self.assertIn("from_saved_model(tmp_dir)", cell4)
        self.assertIn('export_methods = ["saved_model", "concrete_function", "keras_model"]', cell4)
        self.assertIn("probe_tflite_candidate", cell4)
        self.assertIn("for bx, by in val_ds:", cell4)
        self.assertIn("PARITY_THRESHOLDS", cell4)
        self.assertIn("mean_abs_diff", cell4)
        self.assertIn("max_acc_drop", cell4)
        self.assertIn("np.all(np.isfinite(prob))", cell4)
        self.assertNotIn("SELECT_TF_OPS", cell4)

    def test_load_existing_checkpoint_and_shuffle_false(self) -> None:
        cell1 = self.code_cells[0]
        cell3 = self.code_cells[2]
        self.assertIn("LOAD_EXISTING_CHECKPOINT = False", cell1)
        self.assertIn("if LOAD_EXISTING_CHECKPOINT:", cell3)
        self.assertEqual(cell3.count("shuffle=False"), 3)

    def test_no_hardcoded_secrets_or_tokens(self) -> None:
        secret_pattern = re.compile(r"(AIza[0-9A-Za-z_-]{35}|sk-[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{36})")
        targets = [
            ROOT / "ModelHai.ipynb",
            ROOT / "scripts" / "dataset_audit.py",
            ROOT / "scripts" / "predict_tflite.py",
        ]
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(secret_pattern.search(text), f"Potential secret found in {path}")


class TestPredictTfliteHelpers(unittest.TestCase):
    def test_load_labels_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "GradLabels.txt"
            lbl.write_text("flood\nother\nroad\ntrash", encoding="utf-8")
            self.assertEqual(predict_tflite.load_labels(lbl), ["flood", "other", "road", "trash"])

    def test_load_labels_empty_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "empty.txt"
            lbl.write_text("\n  \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                predict_tflite.load_labels(lbl)

    def test_validate_contract_valid(self) -> None:
        violations = predict_tflite.validate_contract(
            [1, 224, 224, 3], "float32", 0.0,
            [1, 4], "float32", 0.0,
            num_classes=4,
        )
        self.assertEqual(violations, [])

    def test_validate_contract_rejects_wrong_shape(self) -> None:
        violations = predict_tflite.validate_contract(
            [1, 160, 160, 3], "float32", 0.0,
            [1, 4], "float32", 0.0,
            num_classes=4,
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("input shape", violations[0])

    def test_validate_contract_rejects_quantized_input(self) -> None:
        violations = predict_tflite.validate_contract(
            [1, 224, 224, 3], "uint8", 0.00392,
            [1, 4], "float32", 0.0,
            num_classes=4,
        )
        self.assertGreaterEqual(len(violations), 2)

    def test_validate_contract_rejects_wrong_class_count(self) -> None:
        violations = predict_tflite.validate_contract(
            [1, 224, 224, 3], "float32", 0.0,
            [1, 3], "float32", 0.0,
            num_classes=4,
        )
        self.assertEqual(len(violations), 1)
        self.assertIn("output shape", violations[0])

    def test_summarize_prediction_normal(self) -> None:
        res = predict_tflite.summarize_prediction([0.1, 0.75, 0.1, 0.05], ["flood", "other", "road", "trash"])
        self.assertEqual(res["predicted_label"], "other")
        self.assertEqual(res["predicted_index"], 1)
        self.assertFalse(res["is_low_confidence"])
        self.assertAlmostEqual(res["margin"], 0.65)

    def test_summarize_prediction_low_confidence_flag(self) -> None:
        res = predict_tflite.summarize_prediction(
            [0.45, 0.30, 0.15, 0.10],
            ["flood", "other", "road", "trash"],
            confidence_threshold=0.60,
        )
        self.assertTrue(res["is_low_confidence"])
        self.assertEqual(res["second_label"], "other")

    def test_summarize_prediction_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            predict_tflite.summarize_prediction([0.5, 0.5], ["flood", "other", "road"])

    def test_evaluate_predictions_metrics(self) -> None:
        classes = ["flood", "other", "road", "trash"]
        records = [
            {"true_label": "flood", "predicted_label": "flood"},
            {"true_label": "other", "predicted_label": "other"},
            {"true_label": "road", "predicted_label": "trash"},
            {"true_label": "trash", "predicted_label": "trash"},
        ]
        metrics = predict_tflite.evaluate_predictions(records, classes)
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(metrics["correct"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["per_class"]["trash"]["precision"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["trash"]["recall"], 1.0)

    def test_hai_app_decision_rejects_other(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.05, 0.85, 0.05, 0.05], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "rejected_other")
        self.assertEqual(res["triage_severity"], "none")

    def test_hai_app_decision_rejects_low_confidence(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.20, 0.25, 0.35, 0.20], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "rejected_low_conf")
        self.assertEqual(res["triage_severity"], "none")

    def test_hai_app_decision_borderline_trash_is_low_severity(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.15, 0.15, 0.15, 0.55], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "borderline")
        self.assertEqual(res["triage_severity"], "low")

    def test_hai_app_decision_auto_accepted_trash_is_medium_severity(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.10, 0.10, 0.10, 0.70], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "auto_accepted")
        self.assertEqual(res["triage_severity"], "medium")

    def test_hai_app_decision_borderline_road_is_medium_severity(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.20, 0.15, 0.50, 0.15], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "borderline")
        self.assertEqual(res["triage_severity"], "medium")

    def test_hai_app_decision_high_conf_flood_is_critical(self) -> None:
        res = predict_tflite.simulate_hai_app_decision(
            [0.80, 0.05, 0.10, 0.05], ["flood", "other", "road", "trash"]
        )
        self.assertEqual(res["decision"], "auto_accepted")
        self.assertEqual(res["triage_severity"], "critical")

    def test_evaluate_hai_app_policy_metrics(self) -> None:
        classes = ["flood", "other", "road", "trash"]
        records = [
            {"true_label": "other", "predicted_label": "other", "confidence": 0.90},
            {"true_label": "other", "predicted_label": "road", "confidence": 0.30},   # rejected (low conf)
            {"true_label": "road", "predicted_label": "road", "confidence": 0.80},    # auto-accepted correct
            {"true_label": "road", "predicted_label": "flood", "confidence": 0.85},   # auto-accepted wrong + false crit flood
            {"true_label": "trash", "predicted_label": "trash", "confidence": 0.55},  # borderline
            {"true_label": "flood", "predicted_label": "other", "confidence": 0.70},  # false rejection
        ]
        pol = predict_tflite.evaluate_hai_app_policy(records, classes)
        self.assertAlmostEqual(pol["other_rejection_rate"], 1.0)
        self.assertAlmostEqual(pol["issue_auto_accept_accuracy"], 0.5)
        self.assertEqual(pol["false_critical_flood_count"], 1)
        self.assertGreater(pol["ece_10_bin"], 0.0)


if __name__ == "__main__":
    unittest.main()
