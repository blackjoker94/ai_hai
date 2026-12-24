# AI Hai — Urban Issue Image Classifier

A lightweight 4-class CNN image classifier trained in TensorFlow/Keras and exported to **TensorFlow Lite** (`GradModel0.1.tflite`) for on-device Flutter/Dart mobile inference.

## Classes

Classes are mapped alphabetically (matching `image_dataset_from_directory` and `GradLabels.txt`):

| Index | Label | Description |
|-------|-------|-------------|
| 0 | `flood` | Flooded roads and streets |
| 1 | `other` | General scenes / negative examples |
| 2 | `road` | Road damage / potholes |
| 3 | `trash` | Street litter / garbage |

## Mobile App Contract

- **Input:** `(1, 224, 224, 3)`, `float32`, RGB normalized to `[0.0, 1.0]` (`pixel / 255.0`)
- **Output:** `(1, 4)`, `float32`, softmax probabilities in alphabetical class order
- **Size target:** `< 1 MB` (`float32` TFLite)

## Dataset Summary

The raw image dataset (`data/`, ~303 MB, 1,521 verified JPEGs) is **excluded from Git** to keep the repository lightweight and to respect third-party image licenses (`CC BY`, `CC BY-SA`, `MIT`, academic datasets).

| Split | `flood` | `other` | `road` | `trash` | Total |
|-------|---------|---------|--------|---------|-------|
| `train` | 290 | 345 | 290 | 290 | **1,215** |
| `test` | 73 | 87 | 73 | 73 | **306** |

Full provenance, source URLs, and licenses for the 1,159 added external images are recorded in [`added_dataset_manifest.json`](added_dataset_manifest.json).

## Usage

### Google Colab (Recommended)
1. Upload your `data/` folder to Google Drive at `/MyDrive/data/` (containing `train/` and `test/` class subfolders).
2. Open [`ModelHai.ipynb`](ModelHai.ipynb) in Google Colab and run cells 1–5.
3. The notebook saves and downloads `GradModel0.1.tflite` and `GradLabels.txt` after verifying the exported TFLite input/output contract.

### Local Setup
```bash
pip install -r requirements.txt
jupyter notebook ModelHai.ipynb
```
When running outside Colab, the notebook automatically reads from `./data` and writes outputs to `./outputs`.

## Project Files

- `ModelHai.ipynb` — End-to-end data validation, training, evaluation (confusion matrix + per-class precision/recall/F1), TFLite export, and inference testing notebook.
- `added_dataset_manifest.json` — Metadata manifest for added external images (source, license, title, URL, split, class).
- `requirements.txt` — Python dependencies for local execution.
- `.gitignore` — Excludes raw dataset images, model binaries, caches, and environment files.
