"""
Пневмония от гръден рентген — данни от Kaggle (папки по класове).

Типичен набор: „Chest X-Ray Images (Pneumonia)“ — след изтегляне и разархивиране:

    DATA_ROOT/
      train/
        NORMAL/
        PNEUMONIA/
      val/          (ако липсва, скриптът ползва 20% от train или папка test)
        NORMAL/
        PNEUMONIA/

Обучение + запазване на отчет и графики:
    python pneumonia_kaggle.py --data "D:/път/chest_xray" --epochs 5

Само преоценка с вече обучен модел (БЕЗ обучение):
    python pneumonia_kaggle.py --eval-only --model pneumonia_results/.../model.pkl --data "D:/път/chest_xray"

Само доклад и графики от запазени числа (БЕЗ модел, БЕЗ обучение):
    python pneumonia_kaggle.py --from-run "pneumonia_results/2026-04-11_153045"

В папката на run се записват: meta.json, y_true.npy, y_pred.npy, pred_proba.npy,
metrics.txt, confusion_matrix.png, sample_predictions.png, top_losses.png, model.pkl (ако е включен export).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def _find_data_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "train" / "NORMAL").is_dir() or (path / "train" / "PNEUMONIA").is_dir():
        return path
    for child in path.iterdir():
        if child.is_dir() and (child / "train").is_dir():
            return child
    return path


def build_dls(root: Path, img_size: int, bs: int):
    """Същата логика като при обучение — важно за --eval-only (същото val разделяне)."""
    from fastai.vision.all import ImageDataLoaders, Resize

    val_dir = root / "val"
    test_dir = root / "test"
    if val_dir.is_dir() and (val_dir / "NORMAL").exists():
        msg = f"train + val от {root}"
        dls = ImageDataLoaders.from_folder(
            root,
            train="train",
            valid="val",
            item_tfms=Resize((img_size, img_size)),
            bs=bs,
            num_workers=0,
        )
    elif test_dir.is_dir() and (test_dir / "NORMAL").exists():
        msg = f"train + test като val от {root}"
        dls = ImageDataLoaders.from_folder(
            root,
            train="train",
            valid="test",
            item_tfms=Resize((img_size, img_size)),
            bs=bs,
            num_workers=0,
        )
    else:
        msg = "20% от train за валидация (seed=42)"
        dls = ImageDataLoaders.from_folder(
            root,
            train="train",
            valid_pct=0.2,
            seed=42,
            item_tfms=Resize((img_size, img_size)),
            bs=bs,
            num_workers=0,
        )
    return dls, msg


def _sensitivity_block(names: list[str], y: np.ndarray, y_hat: np.ndarray) -> str:
    buf = StringIO()
    try:
        p_idx = names.index("PNEUMONIA")
    except ValueError:
        try:
            p_idx = names.index("Pneumonia")
        except ValueError:
            return ""
    cm = confusion_matrix(y, y_hat)
    tp = cm[p_idx, p_idx]
    fn = cm[p_idx, :].sum() - tp
    fp = cm[:, p_idx].sum() - tp
    tn = cm.sum() - tp - fn - fp
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    print(
        f"\nОриентировъчно за класа „{names[p_idx]}“:",
        file=buf,
    )
    print(
        f"  Чувствителност (recall, Sensitivity): {sens:.4f}",
        file=buf,
    )
    print(
        f"  Специфичност (Specificity):          {spec:.4f}",
        file=buf,
    )
    return buf.getvalue()


def build_metrics_text(names: list[str], y: np.ndarray, y_hat: np.ndarray) -> str:
    buf = StringIO()
    print("\n=== Матрица на объркване (ред: истина, колона: предсказание) ===", file=buf)
    print("Класове:", names, file=buf)
    cm = confusion_matrix(y, y_hat)
    print(cm, file=buf)
    print("\n=== Отчет (precision / recall / F1 по клас) ===", file=buf)
    print(
        classification_report(y, y_hat, target_names=names, digits=4),
        file=buf,
        end="",
    )
    print(_sensitivity_block(names, y, y_hat), file=buf, end="")
    return buf.getvalue()


def plot_confusion_matrix_png(cm: np.ndarray, labels: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Истина",
        xlabel="Предсказание",
        title="Матрица на объркване",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_numpy_run(
    results_dir: Path,
    names: list[str],
    y: np.ndarray,
    y_hat: np.ndarray,
    pred_proba: np.ndarray,
    meta_extra: dict[str, Any],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / "y_true.npy", y)
    np.save(results_dir / "y_pred.npy", y_hat)
    np.save(results_dir / "pred_proba.npy", pred_proba)
    meta = {"vocab": names, **meta_extra}
    (results_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_text_and_cm(results_dir: Path, names: list[str], y: np.ndarray, y_hat: np.ndarray) -> None:
    text = build_metrics_text(names, y, y_hat)
    (results_dir / "metrics.txt").write_text(text, encoding="utf-8")
    cm = confusion_matrix(y, y_hat)
    plot_confusion_matrix_png(cm, names, results_dir / "confusion_matrix.png")
    print(text)


def save_learn_plots(learn: Any, results_dir: Path) -> None:
    """Визуализации от FastAI — изискват обучен learn."""
    try:
        learn.show_results(max_n=6, nrows=2, ncols=3)
        plt.savefig(results_dir / "sample_predictions.png", dpi=150, bbox_inches="tight")
        plt.close("all")
    except Exception as e:
        print(f"(Пропуск sample_predictions: {e})", file=sys.stderr)

    try:
        from fastai.interpret import ClassificationInterpretation

        interp = ClassificationInterpretation.from_learner(learn)
        interp.plot_top_losses(9, figsize=(11, 11))
        plt.savefig(results_dir / "top_losses.png", dpi=150, bbox_inches="tight")
        plt.close("all")
    except Exception as e:
        print(f"(Пропуск top_losses: {e})", file=sys.stderr)


def report_from_run_dir(run_dir: Path) -> None:
    run_dir = run_dir.expanduser().resolve()
    y = np.load(run_dir / "y_true.npy")
    y_hat = np.load(run_dir / "y_pred.npy")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    names = list(meta["vocab"])
    print(f"Прегенериране на отчет от: {run_dir}\n")
    save_text_and_cm(run_dir, names, y, y_hat)
    print(f"\nОбновени: {run_dir / 'metrics.txt'}, {run_dir / 'confusion_matrix.png'}")


def train_or_eval(args: argparse.Namespace, *, eval_only: bool) -> None:
    from fastai.learner import load_learner
    from fastai.losses import CrossEntropyLossFlat
    from fastai.metrics import RocAucBinary, accuracy
    from fastai.vision.all import vision_learner
    from torchvision.models import resnet18

    root = _find_data_root(args.data)
    train_dir = root / "train"
    if not train_dir.is_dir():
        print(f"Грешка: не намирам {train_dir}", file=sys.stderr)
        sys.exit(1)

    dls, dls_msg = build_dls(root, args.img_size, args.bs)
    print(f"Зареждане: {dls_msg}")
    n_out = len(dls.vocab)
    names = list(dls.vocab)
    if n_out != 2:
        print(f"Предупреждение: очаквам 2 класа, намерени: {dls.vocab}")

    results_dir = args.results_dir
    if results_dir is None:
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        results_dir = Path(__file__).resolve().parent / "pneumonia_results" / stamp
    results_dir = Path(results_dir).expanduser().resolve()

    if eval_only:
        if args.model is None or not Path(args.model).is_file():
            print("За --eval-only подайте --model път/към/model.pkl", file=sys.stderr)
            sys.exit(1)
        learn = load_learner(str(args.model), cpu=not args.cuda)
        learn.dls = dls
        t0 = time.perf_counter()
        preds, targs = learn.get_preds(dl=dls.valid)
        print(f"Преоценка (без обучение): {time.perf_counter() - t0:.1f} s")
    else:
        metrics = [accuracy, RocAucBinary()] if n_out == 2 else [accuracy]
        learn = vision_learner(
            dls,
            resnet18,
            pretrained=True,
            metrics=metrics,
            n_out=n_out,
            loss_func=CrossEntropyLossFlat(),
        )
        t0 = time.perf_counter()
        if args.freeze_epochs > 0:
            learn.freeze()
            learn.fit_one_cycle(args.freeze_epochs, lr_max=args.lr)
        learn.unfreeze()
        learn.fit_one_cycle(
            args.epochs,
            lr_max=args.lr / 10 if args.freeze_epochs else args.lr,
        )
        print(f"\nОбучение (общо): {time.perf_counter() - t0:.1f} s")
        preds, targs = learn.get_preds()

    y_hat = preds.argmax(dim=1).numpy()
    y = targs.numpy()
    pred_proba = preds.numpy()

    results_dir.mkdir(parents=True, exist_ok=True)
    meta_extra: dict[str, Any] = {
        "data_root": str(root),
        "img_size": args.img_size,
        "bs": args.bs,
        "mode": "eval_only" if eval_only else "train",
        "dls_note": dls_msg,
    }
    if not eval_only:
        meta_extra["epochs"] = args.epochs
        meta_extra["lr"] = args.lr
        meta_extra["freeze_epochs"] = args.freeze_epochs
    else:
        meta_extra["loaded_model"] = str(Path(args.model).resolve())

    save_numpy_run(results_dir, names, y, y_hat, pred_proba, meta_extra)
    save_text_and_cm(results_dir, names, y, y_hat)
    save_learn_plots(learn, results_dir)

    export_path = args.export
    if export_path is None:
        export_path = results_dir / "model.pkl"
    if not eval_only:
        learn.export(str(export_path))
        print(f"\nМодел записан: {export_path}")
    else:
        print(f"\n(eval-only) Без нов export; зареден модел: {args.model}")

    print(f"Папка с резултати: {results_dir}")
    print("\nДоклад без обучение (само от запазени .npy):")
    print(f'  python pneumonia_kaggle.py --from-run "{results_dir}"')


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Пневмония от рентген — FastAI + ResNet; отчети, графики, експорт, преоценка без обучение."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Корен с train/ (+ val или test). Задължително освен при --from-run.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Къде да се запишат метрики/графики/npy. По подразбиране pneumonia_results/<дата_час>/",
    )
    parser.add_argument(
        "--export",
        type=Path,
        default=None,
        help="Път за model.pkl (по подразбиране: <results-dir>/model.pkl)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Без обучение: зарежда --model, преоценява върху същия val според --data.",
    )
    parser.add_argument("--model", type=Path, default=None, help="За --eval-only: експортиран .pkl")
    parser.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="Само прегенерира metrics.txt и confusion_matrix.png от запазени .npy (без модел).",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="При --eval-only зарежда модела на GPU (ако има).",
    )
    args = parser.parse_args()

    if args.from_run is not None:
        report_from_run_dir(args.from_run)
        return

    if args.data is None:
        print("Подайте --data или използвайте --from-run за само доклад.", file=sys.stderr)
        sys.exit(1)

    train_or_eval(args, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
