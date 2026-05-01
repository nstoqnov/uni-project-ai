# ИИСИ — Pneumonia Classification from Chest X-Rays

University AI project: a binary image classifier (NORMAL vs. PNEUMONIA) trained on the Kaggle Chest X-Ray Pneumonia dataset, plus a small web frontend to view predictions.

## Dataset

The `chest_xray/` dataset is **not** included in this repo. Download it from Kaggle:

**https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia**

After downloading, extract it so the structure looks like:

```
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Place the `chest_xray/` folder in the project root.

## Project structure

| Path | Purpose |
|---|---|
| `pneumonia_kaggle.py` | Main training script (PyTorch + FastAI, ResNet transfer learning) |
| `pneumonia.ipynb` | Notebook version of training |
| `predict.py` | Run inference on a single image with the trained model |
| `batch_test.py` | Run inference on a batch of images |
| `generate_predictions.py` | Generate predictions for the web frontend |
| `image_classification_demo.py` | Generic image-classification demo |
| `pneumonia_results/` | Trained model (`model.pkl`), metrics, confusion matrix, sample predictions |
| `web/` | Static frontend (HTML/JS/CSS) for browsing predictions |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow is optional — see `requirements-tensorflow.txt` (note: TensorFlow does not officially support Python 3.13/3.14 yet).

## Usage

**Train:**
```bash
python pneumonia_kaggle.py
```

**Predict on a single image:**
```bash
python predict.py path/to/image.jpeg
```

**Run the web frontend:**
```bash
cd web && python -m http.server 8000
```
Then open http://localhost:8000.

## Trained model

A pre-trained model is included at [pneumonia_results/2026-04-11_113347/model.pkl](pneumonia_results/2026-04-11_113347/model.pkl) (FastAI export, ~45 MB), along with its evaluation metrics in [metrics.txt](pneumonia_results/2026-04-11_113347/metrics.txt).
