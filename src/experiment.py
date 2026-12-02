"""Run the Dataset x Scaler x Kernel grid of SVM experiments.

Every (dataset, scaler, kernel) combination is an independent task:
    1. fit the scaler on X_train only, transform X_test with it (no leakage),
    2. train ``SVC`` and time it,
    3. predict on X_test and time it,
    4. append one row to the results CSV and save the predictions.

Rows are appended as soon as each task finishes, so an interrupted run can be
resumed: combinations already present in the CSV (for the same mode) are
skipped.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MinMaxScaler, Normalizer, RobustScaler, StandardScaler
from sklearn.svm import SVC

from .data_loader import RANDOM_STATE, load_dataset

SCALERS = ["Raw", "StandardScaler", "MinMaxScaler", "RobustScaler", "L2 Normalizer"]
KERNELS = ["Linear", "Polynomial", "RBF"]

RESULT_COLUMNS = [
    "Mode", "Dataset", "Scaler", "Kernel", "Train_Samples", "Test_Samples",
    "Features", "Test_Accuracy (%)", "Macro_F1", "Train_Time_Sec",
    "Inference_Time_Sec", "N_Support_Vectors",
]
KEY_COLUMNS = ["Mode", "Dataset", "Scaler", "Kernel"]


def make_scaler(name: str):
    """Return a fresh, unfitted scaler (``None`` for the raw baseline)."""
    return {
        "Raw": lambda: None,
        "StandardScaler": StandardScaler,
        "MinMaxScaler": lambda: MinMaxScaler(feature_range=(0, 1)),
        "RobustScaler": RobustScaler,
        "L2 Normalizer": lambda: Normalizer(norm="l2"),
    }[name]()


def make_svc(kernel: str, cache_size: int = 1000, max_iter: int = -1) -> SVC:
    common = dict(cache_size=cache_size, random_state=RANDOM_STATE, max_iter=max_iter)
    if kernel == "Linear":
        return SVC(kernel="linear", **common)
    if kernel == "Polynomial":
        return SVC(kernel="poly", degree=3, gamma="scale", **common)
    if kernel == "RBF":
        return SVC(kernel="rbf", gamma="scale", **common)
    raise ValueError(f"Unknown kernel {kernel!r}")


def slug(*parts: str) -> str:
    return "_".join(p.lower().replace(" ", "_").replace("-", "_") for p in parts)


def run_single(X_train, X_test, y_train, y_test, *, mode, dataset, scaler_name,
               kernel, pred_dir: Path, cache_size: int, max_iter: int) -> dict:
    """Train and evaluate one combination; returns a result row."""
    scaler = make_scaler(scaler_name)
    if scaler is None:
        Xtr, Xte = X_train, X_test
    else:
        # Zero leakage: statistics come from the training split only.
        Xtr = scaler.fit_transform(X_train).astype(np.float32, copy=False)
        Xte = scaler.transform(X_test).astype(np.float32, copy=False)

    model = make_svc(kernel, cache_size=cache_size, max_iter=max_iter)
    t0 = time.perf_counter()
    model.fit(Xtr, y_train)
    train_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(Xte)
    infer_time = time.perf_counter() - t0

    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{slug(mode, dataset, scaler_name, kernel)}.npz",
                        y_true=y_test, y_pred=y_pred)

    return {
        "Mode": mode,
        "Dataset": dataset,
        "Scaler": scaler_name,
        "Kernel": kernel,
        "Train_Samples": len(y_train),
        "Test_Samples": len(y_test),
        "Features": X_train.shape[1],
        "Test_Accuracy (%)": round(100.0 * accuracy_score(y_test, y_pred), 4),
        "Macro_F1": round(f1_score(y_test, y_pred, average="macro"), 6),
        "Train_Time_Sec": round(train_time, 3),
        "Inference_Time_Sec": round(infer_time, 3),
        "N_Support_Vectors": int(model.n_support_.sum()),
    }


def load_results(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame(columns=RESULT_COLUMNS)


def _append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=RESULT_COLUMNS).to_csv(
        csv_path, mode="a", header=not csv_path.exists(), index=False)


def run_experiments(mode: str, datasets: list[str], results_dir: Path,
                    data_dir: Path, n_jobs: int = 1, cache_size: int = 1000,
                    max_iter: int = -1, scalers: list[str] | None = None,
                    kernels: list[str] | None = None) -> pd.DataFrame:
    scalers = scalers or SCALERS
    kernels = kernels or KERNELS
    csv_path = results_dir / "experiment_results.csv"
    pred_dir = results_dir / "predictions"

    done = load_results(csv_path)
    done_keys = set(map(tuple, done[KEY_COLUMNS].astype(str).values))

    for dataset in datasets:
        todo = [(s, k) for s in scalers for k in kernels
                if (mode, dataset, s, k) not in done_keys]
        skipped = len(scalers) * len(kernels) - len(todo)
        print(f"\n=== {dataset} | mode={mode} | {len(todo)} to run, "
              f"{skipped} already in checkpoint ===")
        if not todo:
            continue

        X_train, X_test, y_train, y_test = load_dataset(dataset, mode, data_dir)
        print(f"  train={X_train.shape}  test={X_test.shape}  dtype={X_train.dtype}")

        tasks = (
            delayed(run_single)(
                X_train, X_test, y_train, y_test, mode=mode, dataset=dataset,
                scaler_name=s, kernel=k, pred_dir=pred_dir,
                cache_size=cache_size, max_iter=max_iter)
            for s, k in todo
        )
        parallel = Parallel(n_jobs=min(n_jobs, len(todo)),
                            return_as="generator_unordered", max_nbytes="1M")
        for i, row in enumerate(parallel(tasks), 1):
            _append_row(csv_path, row)  # checkpoint immediately
            print(f"  [{i:>2}/{len(todo)}] {row['Scaler']:<15} {row['Kernel']:<10} "
                  f"acc={row['Test_Accuracy (%)']:6.2f}%  F1={row['Macro_F1']:.4f}  "
                  f"train={row['Train_Time_Sec']:9.2f}s  "
                  f"infer={row['Inference_Time_Sec']:8.2f}s", flush=True)

    results = load_results(csv_path)
    return results[results["Mode"] == mode]


def print_summary(results: pd.DataFrame) -> None:
    if results.empty:
        print("No results to summarise.")
        return
    order_s = {s: i for i, s in enumerate(SCALERS)}
    order_k = {k: i for i, k in enumerate(KERNELS)}
    df = results.copy()
    df["_s"] = df["Scaler"].map(order_s)
    df["_k"] = df["Kernel"].map(order_k)
    df = df.sort_values(["Dataset", "_s", "_k"])
    cols = ["Dataset", "Scaler", "Kernel", "Test_Accuracy (%)", "Macro_F1",
            "Train_Time_Sec", "Inference_Time_Sec"]

    print("\n" + "=" * 96)
    print("RESULTS SUMMARY")
    print("=" * 96)
    print(df[cols].to_markdown(index=False, floatfmt=".4g"))

    print("\nBest combination per dataset (by test accuracy):")
    best = df.loc[df.groupby("Dataset")["Test_Accuracy (%)"].idxmax(), cols]
    print(best.to_markdown(index=False, floatfmt=".4g"))
