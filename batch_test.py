"""
Тест на обучения модел върху целия chest_xray/test/ комплект.
Отпечатва общ и per-клас резултат, плюс матрица на объркване.
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

# --- Съвместимост при зареждане на model.pkl (виж predict.py) ---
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
CLASSES = ["NORMAL", "PNEUMONIA"]


def main() -> int:
    if not MODEL.exists():
        print(f"Моделът не е намерен: {MODEL}", file=sys.stderr)
        return 2
    if not TEST_ROOT.exists():
        print(f"Тест папката не е намерена: {TEST_ROOT}", file=sys.stderr)
        return 2

    print(f"Зареждане на модел: {MODEL}")
    learn = load_learner(MODEL, cpu=True)
    vocab = list(learn.dls.vocab)
    print(f"Класове в модела: {vocab}")

    # confusion[truth_idx][pred_idx]
    confusion = {c: {c2: 0 for c2 in CLASSES} for c in CLASSES}
    total = 0
    correct = 0
    t0 = time.perf_counter()

    for cls in CLASSES:
        folder = TEST_ROOT / cls
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"\n[{cls}] {len(images)} изображения")
        for i, img_path in enumerate(images, 1):
            img = PILImage.create(img_path)
            pred_class, _, _ = learn.predict(img)
            pred = str(pred_class)
            confusion[cls][pred] += 1
            total += 1
            if pred == cls:
                correct += 1
            if i % 50 == 0 or i == len(images):
                print(f"  {i}/{len(images)}…", flush=True)

    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 50)
    print(f"Общо изображения:  {total}")
    print(f"Правилни:          {correct}")
    print(f"Точност (accuracy): {correct/total*100:.2f}%")
    print(f"Време:             {elapsed:.1f} s  ({elapsed/total*1000:.1f} ms/img)")

    print("\n=== Матрица на объркване ===")
    header = "truth\\pred   " + "  ".join(f"{c:>10s}" for c in CLASSES)
    print(header)
    for cls in CLASSES:
        row = f"{cls:12s} " + "  ".join(f"{confusion[cls][p]:>10d}" for p in CLASSES)
        print(row)

    print("\n=== Per-клас резултати ===")
    for cls in CLASSES:
        tp = confusion[cls][cls]
        fn = sum(confusion[cls][p] for p in CLASSES if p != cls)
        fp = sum(confusion[other][cls] for other in CLASSES if other != cls)
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        print(f"  {cls:10s}  precision={precision:.4f}  recall={recall:.4f}  F1={f1:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
