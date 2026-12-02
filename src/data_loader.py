"""Download, cache and load Fashion-MNIST and CIFAR-10 as flat float32 arrays.

Both datasets are fetched from their original public mirrors (no torch /
tensorflow dependency), checksum-verified, and cached as compressed ``.npz``
files so that later runs start instantly.

Returned arrays:
    X_train, X_test : float32, shape (n, d), raw pixel values in [0, 255]
    y_train, y_test : int64,   shape (n,)
"""

from __future__ import annotations

import gzip
import hashlib
import pickle
import shutil
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

FASHION_MNIST_URL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
FASHION_MNIST_FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
}
FASHION_MNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

DATASETS = {
    "Fashion-MNIST": {"classes": FASHION_MNIST_CLASSES, "n_features": 784},
    "CIFAR-10": {"classes": CIFAR10_CLASSES, "n_features": 3072},
}

# Sample sizes used by --mode fast (stratified).
FAST_TRAIN_SIZE = 10_000
FAST_TEST_SIZE = 2_000


# --------------------------------------------------------------------------- #
# Download helpers
# --------------------------------------------------------------------------- #
def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, md5: str | None = None) -> Path:
    """Download ``url`` to ``dest`` (atomically) unless a valid copy exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or _md5(dest) == md5):
        return dest

    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    if md5 is not None and _md5(tmp) != md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {url}; please retry.")
    tmp.replace(dest)
    return dest


# --------------------------------------------------------------------------- #
# Fashion-MNIST
# --------------------------------------------------------------------------- #
def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28 * 28)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8)


def _build_fashion_mnist(data_dir: Path) -> dict[str, np.ndarray]:
    raw_dir = data_dir / "raw" / "fashion_mnist"
    paths = {
        key: _download(FASHION_MNIST_URL + fname, raw_dir / fname, md5)
        for key, (fname, md5) in FASHION_MNIST_FILES.items()
    }
    return {
        "X_train": _read_idx_images(paths["train_images"]),
        "y_train": _read_idx_labels(paths["train_labels"]),
        "X_test": _read_idx_images(paths["test_images"]),
        "y_test": _read_idx_labels(paths["test_labels"]),
    }


# --------------------------------------------------------------------------- #
# CIFAR-10
# --------------------------------------------------------------------------- #
def _build_cifar10(data_dir: Path) -> dict[str, np.ndarray]:
    raw_dir = data_dir / "raw" / "cifar10"
    archive = _download(CIFAR10_URL, raw_dir / "cifar-10-python.tar.gz", CIFAR10_MD5)

    def load_batch(tar: tarfile.TarFile, name: str):
        member = tar.extractfile(f"cifar-10-batches-py/{name}")
        batch = pickle.load(member, encoding="bytes")
        # data is (10000, 3072) uint8 laid out as [R(1024) | G(1024) | B(1024)]
        return batch[b"data"], np.asarray(batch[b"labels"], dtype=np.uint8)

    with tarfile.open(archive, "r:gz") as tar:
        train = [load_batch(tar, f"data_batch_{i}") for i in range(1, 6)]
        X_test, y_test = load_batch(tar, "test_batch")

    return {
        "X_train": np.concatenate([b[0] for b in train]),
        "y_train": np.concatenate([b[1] for b in train]),
        "X_test": X_test,
        "y_test": y_test,
    }


_BUILDERS = {"Fashion-MNIST": _build_fashion_mnist, "CIFAR-10": _build_cifar10}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _cache_path(data_dir: Path, name: str) -> Path:
    return data_dir / f"{name.lower().replace('-', '_')}.npz"


def load_dataset(name: str, mode: str = "fast", data_dir: str | Path = "data"):
    """Return ``(X_train, X_test, y_train, y_test)`` for ``name``.

    ``mode="fast"`` draws a stratified subset of FAST_TRAIN_SIZE / FAST_TEST_SIZE
    samples (fixed seed); ``mode="full"`` returns the official splits.
    """
    if name not in _BUILDERS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(_BUILDERS)}")
    if mode not in {"fast", "full"}:
        raise ValueError("mode must be 'fast' or 'full'")

    data_dir = Path(data_dir)
    cache = _cache_path(data_dir, name)
    if not cache.exists():
        print(f"[data] preparing {name} ...")
        arrays = _build_and_validate(name, data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **arrays)

    with np.load(cache) as d:
        X_train, y_train = d["X_train"], d["y_train"].astype(np.int64)
        X_test, y_test = d["X_test"], d["y_test"].astype(np.int64)

    if mode == "fast":
        X_train, _, y_train, _ = train_test_split(
            X_train, y_train, train_size=FAST_TRAIN_SIZE,
            stratify=y_train, random_state=RANDOM_STATE,
        )
        X_test, _, y_test, _ = train_test_split(
            X_test, y_test, train_size=FAST_TEST_SIZE,
            stratify=y_test, random_state=RANDOM_STATE,
        )

    # float32 halves memory vs float64; libsvm still computes in double internally.
    X_train = np.ascontiguousarray(X_train, dtype=np.float32)
    X_test = np.ascontiguousarray(X_test, dtype=np.float32)
    return X_train, X_test, y_train, y_test


def _build_and_validate(name: str, data_dir: Path) -> dict[str, np.ndarray]:
    arrays = _BUILDERS[name](data_dir)
    expected_d = DATASETS[name]["n_features"]
    for split in ("X_train", "X_test"):
        assert arrays[split].shape[1] == expected_d, (name, split, arrays[split].shape)
    return arrays
