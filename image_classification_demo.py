"""
Класификация на изображения — проект по ИИСИ (методически файл „ИИСИ.docx“).

Организация (от заданието за защита): тема по избор; индивидуално или екип;
защита 14.04.2026, 17:30, зала 706 (или изпитна сесия).

Съответствие с темите от ИИСИ.docx:
  1.2 Jupyter — препоръчителна среда; вижте samostoyatelna_iisi.ipynb
  1.3 Markdown — клетки с обяснения в същата тетрадка
  1.4 FastAI — course.fast.ai Part 1 (задължителна за курса); vision_learner по-долу
  1.5 VM — Kaggle / Colab с GPU при нужда
  1.6 HuggingFace — hub за модели; по курса след запознаване с FastAI
  1.7 scikit-learn — класическо ML (в документа „информативно“)
  1.8 PyTorch — основа под FastAI; тук и директен CNN

TensorFlow/Keras не е в ИИСИ.docx; оставен е по избор за сравнение с Keras.

Данни: CIFAR-10 (10×32×32 RGB). За друга тема — папки по класове и нов num_classes.
"""

from __future__ import annotations

import argparse
import importlib.util
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import CIFAR10


# --- Общи настройки ---
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def _data_dir() -> Path:
    return Path(__file__).resolve().parent / "data" / "cifar10_torchvision"


@contextmanager
def _suppress_cifar_numpy_pickling_warnings():
    """NumPy 2.4 + pickle в torchvision CIFAR — шумно, безвредно предупреждение."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*align should be passed as Python or NumPy boolean.*",
        )
        warnings.filterwarnings("ignore", module="torchvision.datasets.cifar")
        yield


class _CifarView(Dataset):
    """Подмножество от CIFAR10 с .classes за fastai (Subset ги скрива и get_c(dls) е None)."""

    def __init__(self, base: CIFAR10, indices: np.ndarray):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.classes = base.classes

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.base[int(self.indices[i])]


def tensorflow_available() -> bool:
    """TensorFlow няма официални wheels за Python 3.13+ (към 2026); при липса пропускаме Keras."""
    return importlib.util.find_spec("tensorflow") is not None


def load_cifar10_numpy() -> tuple[np.ndarray, ...]:
    """CIFAR-10 като numpy [N, 32, 32, 3] uint8 (torchvision — без TensorFlow)."""
    root = _data_dir()
    with _suppress_cifar_numpy_pickling_warnings():
        train_ds = CIFAR10(root=root, train=True, download=True)
        test_ds = CIFAR10(root=root, train=False, download=True)
    x_train = np.asarray(train_ds.data, dtype=np.uint8)
    y_train = np.asarray(train_ds.targets, dtype=np.int64)
    x_test = np.asarray(test_ds.data, dtype=np.uint8)
    y_test = np.asarray(test_ds.targets, dtype=np.int64)
    return x_train, y_train, x_test, y_test


def subset(
    x: np.ndarray, y: np.ndarray, n: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(n, len(x)), replace=False)
    return x[idx], y[idx]


# --- 1) scikit-learn: плоски признаци + линеен модел (SGD + log loss) ---
def train_sklearn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    """
    Класически ML: плоски пиксели + StandardScaler + SGDClassifier(log_loss).
    LogisticRegression+lbfgs върху ~3000 признака е непрактично бавна; SGD е стандартен избор за висока размерност.
    """
    x_tr = x_train.reshape(len(x_train), -1).astype(np.float32) / 255.0
    x_te = x_test.reshape(len(x_test), -1).astype(np.float32) / 255.0

    # early_stopping спира при плато на валидацията — без стотици епохи като при фиксиран max_iter.
    n = len(x_tr)
    if n >= 2500:
        clf_est = SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=500,
            random_state=42,
            average=True,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=7,
            tol=1e-3,
        )
    else:
        clf_est = SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=100,
            random_state=42,
            average=True,
            tol=1e-2,
        )

    clf = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True)),
            ("clf", clf_est),
        ]
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        clf.fit(x_tr, y_train)
    pred = clf.predict(x_te)
    elapsed = time.perf_counter() - t0
    acc = accuracy_score(y_test, pred)
    print(f"\n[scikit-learn] Точност на тест: {acc:.4f} (време за fit+predict: {elapsed:.1f}s)")
    print(classification_report(y_test, pred, target_names=CLASS_NAMES, zero_division=0))
    return acc


# --- 2) TensorFlow / Keras: CNN (по избор; изисква TensorFlow + поддържана версия на Python) ---
def build_tf_cnn(num_classes: int) -> Any:
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_tensorflow(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
) -> float:
    if not tensorflow_available():
        raise ImportError(
            "TensorFlow не е инсталиран или не се поддържа за вашата версия на Python. "
            "Вижте requirements-tensorflow.txt и използвайте Python 3.11 или 3.12."
        )
    model = build_tf_cnn(num_classes=len(CLASS_NAMES))
    t0 = time.perf_counter()
    model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=64,
        verbose=1,
    )
    elapsed = time.perf_counter() - t0
    _, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n[TensorFlow/Keras] Тестова точност: {acc:.4f} (общо време обучение: {elapsed:.1f}s)")
    return float(acc)


# --- 3) PyTorch: CNN ---
class TorchCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_pytorch(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    device: str,
) -> float:
    # NHWC uint8 -> NCHW float [0,1]
    def to_chw_float(a: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
        return t

    x_tr = to_chw_float(x_train)
    x_te = to_chw_float(x_test)
    y_tr = torch.from_numpy(y_train).long()
    y_te = torch.from_numpy(y_test).long()

    train_loader = DataLoader(
        TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=256, shuffle=False)

    model = TorchCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    acc = correct / total
    elapsed = time.perf_counter() - t0
    print(f"\n[PyTorch] Тестова точност: {acc:.4f} (обучение {epochs} епохи: {elapsed:.1f}s)")
    return acc


# --- 4) FastAI: vision_learner (PyTorch под капака) ---
def train_fastai(cnn_samples: int, epochs: int) -> float:
    """
    FastAI: готови DataLoaders + предварителна архитектура (ResNet18 без pretrained).
    Използва torchvision.datasets.CIFAR10 за съвместимост с подмножество от същия seed логика.
    """
    from fastai.losses import CrossEntropyLossFlat
    from fastai.metrics import accuracy
    from fastai.vision.all import ImageDataLoaders, vision_learner
    from torchvision.datasets import CIFAR10
    from torchvision.models import resnet18
    from torchvision.transforms import ToTensor

    tfm = ToTensor()
    with _suppress_cifar_numpy_pickling_warnings():
        train_full = CIFAR10(root=_data_dir(), train=True, download=True, transform=tfm)
        test_set = CIFAR10(root=_data_dir(), train=False, download=True, transform=tfm)
    rng = np.random.default_rng(43)
    idx = rng.choice(len(train_full), size=min(cnn_samples, len(train_full)), replace=False)
    train_subset = _CifarView(train_full, idx)

    dls = ImageDataLoaders.from_dsets(
        train_subset,
        test_set,
        bs=64,
        num_workers=0,
    )
    # from_dsets + torchvision не задава блок за етикети — Learner не познава loss; подаваме изрично.
    learn = vision_learner(
        dls,
        resnet18,
        pretrained=False,
        metrics=accuracy,
        n_out=len(CLASS_NAMES),
        loss_func=CrossEntropyLossFlat(),
    )
    t0 = time.perf_counter()
    learn.fit_one_cycle(epochs, lr_max=3e-3)
    elapsed = time.perf_counter() - t0
    out = learn.validate()
    loss = out[0]
    acc = out[1]
    acc_f = float(acc.item() if hasattr(acc, "item") else acc)
    print(
        f"\n[FastAI] Валидационна точност: {acc_f:.4f} "
        f"(fit_one_cycle {epochs} еп.: {elapsed:.1f}s; loss={loss:.4f})"
    )
    return acc_f


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Класификация на изображения — sklearn, TensorFlow, PyTorch, FastAI"
    )
    parser.add_argument("--sklearn-samples", type=int, default=8000, help="Брой train примери за sklearn")
    parser.add_argument("--cnn-samples", type=int, default=10000, help="Брой train примери за CNN (TF, PyTorch, FastAI)")
    parser.add_argument("--epochs", type=int, default=5, help="Епохи за TensorFlow, PyTorch и FastAI")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-sklearn", action="store_true")
    parser.add_argument("--skip-tf", action="store_true")
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--skip-fastai", action="store_true")
    args = parser.parse_args()

    print("Зареждане на CIFAR-10 (първо пускане може да отнеме минута за изтегляне)...")
    x_train_full, y_train_full, x_test, y_test = load_cifar10_numpy()

    x_sk, y_sk = subset(x_train_full, y_train_full, args.sklearn_samples)
    x_cnn, y_cnn = subset(x_train_full, y_train_full, args.cnn_samples, seed=43)

    results: dict[str, float] = {}

    if not args.skip_sklearn:
        results["sklearn"] = train_sklearn(x_sk, y_sk, x_test, y_test)
    if not args.skip_tf:
        if tensorflow_available():
            results["tensorflow"] = train_tensorflow(
                x_cnn, y_cnn, x_test, y_test, epochs=args.epochs
            )
        else:
            print(
                "\n[TensorFlow/Keras] Пропуск: няма пакет `tensorflow` "
                "(за Python 3.13+ официално няма готов wheel). "
                "За Keras инсталирайте Python 3.11 или 3.12 и: pip install -r requirements-tensorflow.txt "
                "или подайте --skip-tf."
            )
    if not args.skip_torch:
        results["pytorch"] = train_pytorch(
            x_cnn, y_cnn, x_test, y_test, epochs=args.epochs, device=args.device
        )
    if not args.skip_fastai:
        results["fastai"] = train_fastai(cnn_samples=args.cnn_samples, epochs=args.epochs)

    print("\n--- Обобщение ---")
    for name, acc in results.items():
        print(f"  {name}: {acc:.4f}")


if __name__ == "__main__":
    main()
