"""
Предсказване на едно рентгеново изображение с обучен модел (model.pkl).

Употреба:
    python predict.py път/до/снимка.jpg
    python predict.py път/до/снимка.jpg --model pneumonia_results/2026-04-11_113347/model.pkl
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

# Compatibility shim: some exported models were pickled in a way that tries to
# do `types.UnionType[X, Y]` at unpickle time — which is normally a TypeError
# because UnionType is not subscriptable. We swap the module attribute for a
# subscriptable wrapper that builds a real Union at runtime.
class _UnionTypeShim:
    def __class_getitem__(cls, item):
        if not isinstance(item, tuple):
            item = (item,)
        result = item[0]
        for t in item[1:]:
            result = result | t
        return result

types.UnionType = _UnionTypeShim  # type: ignore[misc,assignment]

# Compatibility shim: the model was trained on Windows, so its pickle references
# pathlib.WindowsPath. On POSIX that class refuses to instantiate. Alias it to
# PosixPath so unpickling succeeds.
import pathlib  # noqa: E402
pathlib.WindowsPath = pathlib.PosixPath  # type: ignore[misc,assignment]

from fastai.vision.all import load_learner, PILImage  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Предсказване на пневмония от рентгенова снимка")
    ap.add_argument("image", type=Path, help="Път до .jpg/.jpeg/.png файл")
    ap.add_argument(
        "--model",
        type=Path,
        default=Path("pneumonia_results/2026-04-11_113347/model.pkl"),
        help="Път до експортиран FastAI модел (.pkl)",
    )
    args = ap.parse_args()

    if not args.image.exists():
        print(f"Грешка: файлът не съществува: {args.image}", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"Грешка: моделът не е намерен: {args.model}", file=sys.stderr)
        return 2

    learn = load_learner(args.model, cpu=True)
    img = PILImage.create(args.image)
    pred_class, pred_idx, probs = learn.predict(img)

    classes = list(learn.dls.vocab)
    print(f"Файл:        {args.image}")
    print(f"Предсказание: {pred_class}")
    print("Вероятности:")
    for cls, p in zip(classes, probs.tolist()):
        print(f"  {cls:10s} {p*100:6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
