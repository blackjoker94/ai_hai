# AI Hai — Urban Issue Image Classifier

A lightweight 4-class CNN image classifier trained in TensorFlow/Keras and exported to **TensorFlow Lite / LiteRT** (`GradModel0.1.tflite`) for on-device Flutter/Dart mobile inference.

## Classes

Classes are mapped alphabetically (matching `GradLabels.txt`):

| Index | Label | Description |
|-------|-------|-------------|
| 0 | `flood` | Flooded roads and streets |
| 1 | `other` | General scenes / negative examples |
| 2 | `road` | Road damage / potholes |
| 3 | `trash` | Street litter / garbage |

## Mobile App Contract (`hai_app`)

Strictly aligned with `D:\programming\projects\hai_app` (`tflite_flutter: 0.12.1` / LiteRT 1.4.0):

- **Input:** `[1, 224, 224, 3]`, `float32`, unquantized (`scale == 0.0`), RGB normalized to `[0.0, 1.0]` (`pixel / 255.0`)
- **Resize interpolation:** `BICUBIC` (matches `hai_app`'s `img.copyResize(..., interpolation: img.Interpolation.cubic)`)
- **Output:** `[1, 4]`, `float32`, unquantized (`scale == 0.0`), softmax probabilities in alphabetical class order
- **Labels file:** `GradLabels.txt` / `labels.txt` joined with `"\n"` (no trailing newline)
- **Size target:** `< 1 MB` (`<= 1024 KB`)
- **Asset mapping (drop-in copies exported by Cell 4):**
  - `outputs/LightModel.tflite` (copy of `GradModel0.1.tflite`) → `hai_app/assets/LightModel.tflite`
  - `outputs/labels.txt` (copy of `GradLabels.txt`) → `hai_app/assets/labels.txt`

### `hai_app` Decision & Triage Gates Simulated in Evaluation

- `label == 'other'` or `confidence < 0.40` → Rejected (`PostClassificationFailed` / manual category picker)
- `0.40 <= confidence < 0.65` → Borderline (shows confirmation chips and logs `aiFeedback`)
- `confidence >= 0.65` → Auto-accepted
- `flood` with `confidence >= 0.75` → Auto-escalated to `ReportSeverity.critical`

Training uses `CategoricalCrossentropy(label_smoothing=0.05)` with per-sample class weights to keep softmax probabilities calibrated against those `0.65` and `0.75` gates.

## Model Architectures

Configured in Cell 1 of [`ModelHai.ipynb`](ModelHai.ipynb) via `MODEL_ARCH`:

- **`mobilenetv2_transfer` (default):** ImageNet-pretrained `MobileNetV2(alpha=0.35)` with a lean head (`GAP -> Dropout(0.35) -> Dense(4)`), native `layers.Rescaling(scale=2.0, offset=-1.0)` (no `Lambda` layers), and 2-stage frozen-BatchNorm fine-tuning. Exports via Keras 3 SavedModel with `dynamic_range` quantization (INT8 weights with `float32` scales, avoiding `float16` NaN overflow/underflow) and probe-verified fallback while preserving unquantized `float32` input/output tensors.
- **`custom_cnn`:** 5-block depthwise-separable CNN trained from scratch (~116K parameters, ~465 KB pure `float32`).

## Dataset Summary

The raw image dataset (`data/`, 1,490 JPEGs) is **excluded from Git** to keep the repository lightweight and to respect third-party image licenses (`CC BY`, `CC BY-SA`, `MIT`, academic datasets).

| Split | `flood` | `other` | `road` | `trash` | Total |
|-------|---------|---------|--------|---------|-------|
| `train` (split 85/15 into train/val inside notebook) | 264 | 345 | 285 | 290 | **1,184** |
| `test` (strictly held-out) | 73 | 87 | 73 | 73 | **306** |

Full provenance, source URLs, and licenses for the 1,128 added external images are recorded in [`added_dataset_manifest.json`](added_dataset_manifest.json).

## Latest Evaluation Results

Full machine-readable metrics are saved in [`training_report.json`](training_report.json).

| Metric | Value |
|--------|-------|
| Architecture | `MobileNetV2 (alpha=0.35)` (2-stage frozen-BN fine-tuning, TF `2.22.0`) |
| Export / Size | `dynamic_range` via Keras 3 SavedModel — **581.26 KB** (budget ≤ 1024 KB) |
| Median CPU Latency | **5.55 ms** (mean 6.00 ms) |
| Validation Accuracy / Macro F1 (179 images) | **86.59%** / **0.868** |
| Held-Out Test Keras Accuracy / Macro F1 (306 images) | **83.99%** / **0.839** |
| **Held-Out Test TFLite Accuracy** | **84.31%** (top-1 agreement 96.41%, mean abs diff 0.0111, p95 diff 0.0479) |
| **TFLite `hai_app` Auto-Accept Accuracy** (conf ≥ 0.65) | **96.13%** (69.4% auto-accepted, 16.4% borderline, 14.2% false-rejected) |
| **TFLite `other` Rejection Rate** | **91.95%** |
| **TFLite False Critical-Flood Alarms** (conf ≥ 0.75) | **1 / 233 (0.43%)** |
| **TFLite Calibration (10-bin ECE)** | **0.0423** |

### Per-Class Held-Out Test Metrics (Keras, 306 images)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| `flood` | 0.787 | 0.658 | 0.716 | 73 |
| `other` | 0.746 | 0.943 | 0.833 | 87 |
| `road` | 0.943 | 0.904 | 0.923 | 73 |
| `trash` | 0.939 | 0.836 | 0.884 | 73 |

## Usage

### Google Colab (Recommended for Training)
1. Package your dataset locally into a verified zip archive (fast upload + auto-stages to Colab's local SSD):
   ```bash
   python scripts/prepare_colab_bundle.py --include-notebook
   ```
   This validates images & manifest, checks for cross-split/cross-class visual near-duplicates, keeps `test/` byte-identical, optionally downscales oversized `train/` images (`> 1024px`), and writes `colab_bundle/data.zip` + `colab_bundle/ModelHai.ipynb`.
2. Upload `data.zip` to Google Drive at `/MyDrive/data.zip` (or upload the raw `data/` folder to `/MyDrive/data/`).
3. Open [`ModelHai.ipynb`](ModelHai.ipynb) in Google Colab (recommended runtime: **T4 GPU**) and run cells 1–5. Cell 1 automatically extracts `/MyDrive/data.zip` to `/content/data` for fast training I/O.
4. Outputs are saved to `/MyDrive/ai_hai_outputs/` and packaged into `hai_model_release.zip` (containing `GradModel0.1.tflite`, `GradLabels.txt`, `LightModel.tflite`, `labels.txt`, and `training_report.json`) for a single browser download.

### Local Setup
```bash
# TensorFlow 2.15–2.20 requires Python 3.9–3.12
pip install -r requirements.txt
jupyter notebook ModelHai.ipynb
```
When running outside Colab, the notebook automatically reads from `./data` and writes outputs to `./outputs`.

### CLI Tools

- **Audit dataset & manifest** (stdlib-only; optional Pillow for `--near-dups` and `--fix-exif`):
  ```bash
  python scripts/dataset_audit.py --data-dir data --manifest added_dataset_manifest.json
  python scripts/dataset_audit.py --near-dups --strict
  python scripts/dataset_audit.py --fix-exif          # dry-run
  python scripts/dataset_audit.py --fix-exif --apply  # rewrite EXIF-rotated JPEGs in place
  ```
- **Verify TFLite contract, benchmark `hai_app/assets/LightModel.tflite`, & run policy simulation** (requires `ai-edge-litert` or `tensorflow`, plus `numpy`/`Pillow`):
  ```bash
  python scripts/predict_tflite.py --model outputs/GradModel0.1.tflite --labels outputs/GradLabels.txt --verify-contract-only
  python scripts/predict_tflite.py --model D:/programming/projects/hai_app/assets/LightModel.tflite --labels D:/programming/projects/hai_app/assets/labels.txt --dir data/test
  ```

### Running Unit Tests
The unit test suite uses only the Python standard library (no TensorFlow required):
```bash
python -m unittest discover -s tests -v
```

## Project Files

- `ModelHai.ipynb` — End-to-end validation, stratified 3-way split, transfer learning / custom CNN training, unbiased held-out evaluation, error analysis gallery, TFLite export, contract & parity verification, and standalone-safe inference testing.
- `scripts/prepare_colab_bundle.py` — Validates dataset/manifest, checks near-duplicates, downscales oversized `train/` images (keeping `test/` verbatim), and builds a CRC-verified `data.zip` for fast Colab uploads.
- `scripts/dataset_audit.py` — Zero-dependency dataset & manifest integrity auditor (EXIF orientation, corruption/SEF handling, duplicate detection, source gaps, suspicious title check).
- `scripts/predict_tflite.py` — Standalone TFLite contract verifier and CLI inference/evaluation script.
- `tests/` — Deterministic stdlib unit tests for dataset auditing, notebook syntax/regressions, and contract validation.
- `training_report.json` — Verified training, held-out evaluation, TFLite parity, and `hai_app` policy report for the latest release.
- `added_dataset_manifest.json` — Metadata manifest for added external images (source, license, title, URL, split, class).
- `requirements.txt` — Python dependencies for local notebook training.
- `.gitignore` — Excludes raw dataset images, model binaries, caches, and environment files.
