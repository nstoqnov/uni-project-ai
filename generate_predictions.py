"""
Генерира web/predictions.js — записва предсказанията на модела за всички
изображения в chest_xray/test/ като JavaScript обект, за да може статичната
HTML страница да ги зареди без сървър.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

# --- Съвместимост при зареждане на model.pkl ---
class _UnionTypeShim:
    def __class_getitem__(cls, item):
        if not isinstance(item, tuple):
            item = (item,)
        result = item[0]
        for t in item[1:]:
            result = result | t
        return result

types.UnionType = _UnionTypeShim  # type: ignore[misc,assignment]

import pathlib  # noqa: E402
pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc,assignment]

from fastai.vision.all import load_learner, PILImage  # noqa: E402


MODEL = Path("pneumonia_results/2026-04-11_113347/model.pkl")
TEST_ROOT = Path("chest_xray/chest_xray/test")
OUTPUT = Path("web/predictions.js")
CLASSES = ["NORMAL", "PNEUMONIA"]


def main() -> int:
    print(f"Зареждане на модел: {MODEL}")
    learn = load_learner(MODEL, cpu=True)
    vocab = list(learn.dls.vocab)
    print(f"Класове: {vocab}")

    predictions: dict[str, dict] = {}
    confusion = {c: {c2: 0 for c2 in CLASSES} for c in CLASSES}
    total = 0
    correct = 0

    for cls in CLASSES:
        folder = TEST_ROOT / cls
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"\n[{cls}] {len(images)} изображения")
        for i, img_path in enumerate(images, 1):
            img = PILImage.create(img_path)
            pred_class, _, probs = learn.predict(img)
            pred = str(pred_class)
            probs_list = probs.tolist()
            predictions[img_path.name] = {
                "true": cls,
                "pred": pred,
                "probs": {vocab[j]: round(float(p), 6) for j, p in enumerate(probs_list)},
            }
            confusion[cls][pred] += 1
            total += 1
            if pred == cls:
                correct += 1
            if i % 50 == 0 or i == len(images):
                print(f"  {i}/{len(images)}…", flush=True)

    # Per-class metrics
    per_class = {}
    for cls in CLASSES:
        tp = confusion[cls][cls]
        fn = sum(confusion[cls][p] for p in CLASSES if p != cls)
        fp = sum(confusion[other][cls] for other in CLASSES if other != cls)
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    stats = {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "confusion_matrix": confusion,
        "per_class": per_class,
        "classes": CLASSES,
    }

    payload = {"stats": stats, "predictions": predictions}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as f:
        f.write("window.PREDICTIONS = ")
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write(";\n")

    print(f"\nЗаписано: {OUTPUT}")
    print(f"Обща точност: {stats['accuracy']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
