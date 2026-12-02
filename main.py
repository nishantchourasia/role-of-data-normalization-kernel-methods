"""Entry point: Role of Data Normalization in Kernel Methods.

Examples
--------
    python main.py --mode fast                 # ~minutes, stratified 10k/2k subset
    python main.py --mode full --n-jobs 15     # full datasets, resumable
    python main.py --mode fast --plots-only    # regenerate figures from the CSV
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import DATASETS
from src.experiment import KERNELS, SCALERS, print_summary, run_experiments, load_results
from src.visualize import generate_all_plots


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Effect of feature normalization on SVM kernels "
                    "(Fashion-MNIST & CIFAR-10).")
    p.add_argument("--mode", choices=["fast", "full"], default="fast",
                   help="fast: stratified 10k train / 2k test subset; "
                        "full: complete official splits (default: fast)")
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                   default=list(DATASETS))
    p.add_argument("--scalers", nargs="+", choices=SCALERS, default=SCALERS)
    p.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    p.add_argument("--n-jobs", type=int, default=1,
                   help="combinations trained in parallel (each SVC is single-"
                        "threaded). Each CIFAR-10 full worker needs ~3-4 GB RAM.")
    p.add_argument("--cache-size", type=int, default=1000,
                   help="libsvm kernel cache per model, in MB (default: 1000)")
    p.add_argument("--max-iter", type=int, default=-1,
                   help="libsvm iteration cap, -1 = until convergence (default)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--plots-only", action="store_true",
                   help="skip training; rebuild summary and plots from the CSV")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)

    if args.plots_only:
        results = load_results(results_dir / "experiment_results.csv")
        results = results[results["Mode"] == args.mode]
    else:
        results = run_experiments(
            mode=args.mode, datasets=args.datasets, results_dir=results_dir,
            data_dir=Path(args.data_dir), n_jobs=args.n_jobs,
            cache_size=args.cache_size, max_iter=args.max_iter,
            scalers=args.scalers, kernels=args.kernels)

    print_summary(results)
    if not args.no_plots:
        generate_all_plots(results_dir, args.mode)


if __name__ == "__main__":
    main()
