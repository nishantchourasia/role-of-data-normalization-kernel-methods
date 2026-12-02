"""Publication-ready plots from ``results/experiment_results.csv``.

Can be run on its own:
    python -m src.visualize --mode fast
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from .data_loader import DATASETS  # noqa: E402
from .experiment import KERNELS, SCALERS, load_results, slug  # noqa: E402

DPI = 300
KERNEL_PALETTE = dict(zip(KERNELS, ["#4C72B0", "#DD8452", "#55A868"]))
DATASET_PALETTE = {"Fashion-MNIST": "#8172B3", "CIFAR-10": "#C44E52"}

# Combinations shown in the confusion-matrix figure (the study's hypotheses).
DEFAULT_CM_COMBOS = [
    ("Fashion-MNIST", "StandardScaler", "RBF"),
    ("CIFAR-10", "RobustScaler", "RBF"),
]


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    plt.rcParams.update({
        "savefig.dpi": DPI, "savefig.bbox": "tight", "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    })


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Scaler"] = pd.Categorical(df["Scaler"], SCALERS, ordered=True)
    df["Kernel"] = pd.Categorical(df["Kernel"], KERNELS, ordered=True)
    return df.sort_values(["Scaler", "Kernel"])


def plot_accuracy(df: pd.DataFrame, dataset: str, out_path: Path, mode: str) -> None:
    sub = _ordered(df[df["Dataset"] == dataset])
    if sub.empty:
        print(f"  [skip] no rows for {dataset}")
        return

    fig, ax = plt.subplots(figsize=(10, 5.2))
    sns.barplot(data=sub, x="Scaler", y="Test_Accuracy (%)", hue="Kernel",
                palette=KERNEL_PALETTE, ax=ax, edgecolor="white", linewidth=0.8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8.5, padding=2)

    best = sub.loc[sub["Test_Accuracy (%)"].idxmax()]
    lo = max(0.0, sub["Test_Accuracy (%)"].min() - 8)
    ax.set_ylim(lo, min(100.0, sub["Test_Accuracy (%)"].max() + 6))
    ax.set_xlabel("Normalization strategy")
    ax.set_ylabel("Test accuracy (%)")
    n_tr, n_te = int(sub["Train_Samples"].iloc[0]), int(sub["Test_Samples"].iloc[0])
    ax.set_title(f"{dataset}: SVM test accuracy by scaler and kernel\n"
                 f"({mode} mode, {n_tr:,} train / {n_te:,} test; best: "
                 f"{best['Scaler']} + {best['Kernel']} = {best['Test_Accuracy (%)']:.2f}%)",
                 fontsize=12)
    ax.legend(title="Kernel", frameon=False, ncol=3, loc="upper left")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_scalability(df: pd.DataFrame, out_path: Path, mode: str) -> None:
    sub = _ordered(df)
    if sub["Dataset"].nunique() < 1:
        return
    sub["Dataset (d)"] = sub["Dataset"].map(
        lambda d: f"{d} ({DATASETS[d]['n_features']:,}-d)")
    palette = {f"{d} ({DATASETS[d]['n_features']:,}-d)": c
               for d, c in DATASET_PALETTE.items()}

    kernels = [k for k in KERNELS if k in set(sub["Kernel"].astype(str))]
    fig, axes = plt.subplots(1, len(kernels), figsize=(5.2 * len(kernels), 5),
                             sharey=True, squeeze=False)
    for ax, kernel in zip(axes[0], kernels):
        ks = sub[sub["Kernel"] == kernel]
        sns.barplot(data=ks, x="Scaler", y="Train_Time_Sec", hue="Dataset (d)",
                    palette=palette, ax=ax, edgecolor="white", linewidth=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{kernel} kernel")
        ax.set_xlabel("")
        ax.set_ylabel("Training time (s, log scale)" if ax is axes[0][0] else "")
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        if ax is axes[0][0]:
            handles, labels = ax.get_legend_handles_labels()
        ax.get_legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 0.99))

    # Overall CIFAR / Fashion slowdown (median over matched scaler x kernel pairs)
    piv = sub.pivot_table(index=["Scaler", "Kernel"], columns="Dataset",
                          values="Train_Time_Sec", observed=True)
    subtitle = ""
    if {"Fashion-MNIST", "CIFAR-10"} <= set(piv.columns):
        ratio = (piv["CIFAR-10"] / piv["Fashion-MNIST"]).dropna()
        if len(ratio):
            subtitle = (f"  |  median CIFAR-10 / Fashion-MNIST training-time ratio: "
                        f"{ratio.median():.1f}x")
    fig.suptitle(f"Training-time scalability: 784 -> 3,072 features ({mode} mode)"
                 + subtitle, fontsize=13, y=1.07)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_confusion_matrices(df: pd.DataFrame, pred_dir: Path, out_path: Path,
                            mode: str, combos=DEFAULT_CM_COMBOS) -> None:
    available = []
    for dataset, scaler, kernel in combos:
        f = pred_dir / f"{slug(mode, dataset, scaler, kernel)}.npz"
        if f.exists():
            available.append((dataset, scaler, kernel, f))
        else:
            print(f"  [skip] no predictions for {dataset} / {scaler} / {kernel}")
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(7.6 * len(available), 6.8),
                             squeeze=False)
    for ax, (dataset, scaler, kernel, f) in zip(axes[0], available):
        with np.load(f) as d:
            y_true, y_pred = d["y_true"], d["y_pred"]
        classes = DATASETS[dataset]["classes"]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)),
                              normalize="true") * 100
        sns.heatmap(cm, ax=ax, cmap="Blues", vmin=0, vmax=100, square=True,
                    annot=True, fmt=".0f", annot_kws={"fontsize": 8},
                    cbar_kws={"label": "% of true class", "shrink": 0.75},
                    xticklabels=classes, yticklabels=classes, linewidths=0.4,
                    linecolor="white")
        acc = 100.0 * np.mean(y_true == y_pred)
        rank_df = df[df["Dataset"] == dataset].sort_values(
            "Test_Accuracy (%)", ascending=False).reset_index(drop=True)
        hit = rank_df[(rank_df["Scaler"] == scaler) & (rank_df["Kernel"] == kernel)]
        rank = f", rank {hit.index[0] + 1}/{len(rank_df)}" if len(hit) else ""
        ax.set_title(f"{dataset}: {scaler} + {kernel}\naccuracy {acc:.2f}%{rank}",
                     fontsize=12)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.tick_params(axis="y", rotation=0)
    fig.suptitle(f"Row-normalised confusion matrices ({mode} mode)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  saved {out_path}")


def generate_all_plots(results_dir: Path, mode: str) -> None:
    _style()
    results_dir = Path(results_dir)
    df = load_results(results_dir / "experiment_results.csv")
    df = df[df["Mode"] == mode]
    if df.empty:
        print(f"[plots] no '{mode}' results in {results_dir}; run experiments first.")
        return

    plot_dir = results_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[plots] writing figures to {plot_dir}/")
    plot_accuracy(df, "Fashion-MNIST", plot_dir / "fashion_mnist_accuracy_comparison.png", mode)
    plot_accuracy(df, "CIFAR-10", plot_dir / "cifar10_accuracy_comparison.png", mode)
    plot_scalability(df, plot_dir / "scalability_training_time.png", mode)
    plot_confusion_matrices(df, results_dir / "predictions",
                            plot_dir / "best_models_confusion_matrices.png", mode)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate plots from experiment results.")
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    generate_all_plots(Path(args.results_dir), args.mode)


if __name__ == "__main__":
    main()
