# Role of Data Normalization in Kernel Methods

How much does feature scaling change what a Support Vector Machine learns? This
project trains every combination of **2 datasets × 5 normalization strategies × 3
SVM kernels** (30 models) under identical, leakage-free conditions. It logs
accuracy, macro-F1, training time and inference time, and produces
publication-ready figures.

| Factor | Levels |
|---|---|
| Dataset | Fashion-MNIST (28×28 grey → 784 features, 60k/10k) · CIFAR-10 (32×32×3 RGB → 3,072 features, 50k/10k) |
| Scaler | Raw (none) · `StandardScaler` · `MinMaxScaler` [0,1] · `RobustScaler` (median/IQR) · `Normalizer(norm='l2')` |
| Kernel | `SVC(kernel='linear')` · `SVC(kernel='poly', degree=3)` · `SVC(kernel='rbf')` |

---

## Project structure

```
.
├── main.py                 # CLI entry point (argparse): run grid → summary → plots
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # download + MD5 check + .npz cache + stratified fast subset
│   ├── experiment.py       # scalers, SVC factory, grid runner, CSV checkpointing
│   └── visualize.py        # matplotlib/seaborn figures (also runnable standalone)
├── data/                   # created automatically (raw downloads + cached .npz)
└── results/
    ├── experiment_results.csv
    ├── predictions/        # y_true / y_pred per run (used for confusion matrices)
    └── plots/
        ├── fashion_mnist_accuracy_comparison.png
        ├── cifar10_accuracy_comparison.png
        ├── scalability_training_time.png
        └── best_models_confusion_matrices.png
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python ≥ 3.10
pip install -r requirements.txt
```

The first run downloads the datasets from their original sources: Fashion-MNIST
(~30 MB, Zalando S3 mirror) and CIFAR-10 (~163 MB, University of Toronto). Both are
checksum-verified and cached in `data/`. The Toronto server can be slow (we saw
~100 KB/s, about 25 minutes).

## Running

```bash
# Fast mode: stratified 10,000 train / 2,000 test per dataset
python main.py --mode fast

# Full mode: official splits (60k/10k and 50k/10k), resumable
python main.py --mode full

# Train several combinations at once (each SVC uses one core)
python main.py --mode fast --n-jobs 15

# Rebuild the summary table and figures from the CSV without training
python main.py --mode full --plots-only
python -m src.visualize --mode full          # equivalent, plots only

# Subsets of the grid
python main.py --mode full --datasets CIFAR-10 --kernels RBF --scalers StandardScaler RobustScaler
```

| Flag | Default | Meaning |
|---|---|---|
| `--mode {fast,full}` | `fast` | subset vs complete data |
| `--n-jobs N` | 1 | combinations trained in parallel. A CIFAR-10 full-mode worker needs roughly 3–4 GB RAM |
| `--cache-size MB` | 1000 | libsvm kernel cache per model |
| `--max-iter N` | -1 | libsvm iteration cap (-1 = run to convergence). See *Runtime* below |
| `--datasets / --scalers / --kernels` | all | restrict the grid |
| `--plots-only`, `--no-plots` | | skip training / skip figures |

### Checkpointing

Each finished combination is appended to `results/experiment_results.csv`
immediately. On restart, any `(Mode, Dataset, Scaler, Kernel)` already present is
skipped, so you can interrupt a long `--mode full` run with Ctrl-C and resume it with
the same command. Fast and full results share one CSV and are separated by the
`Mode` column. To rerun a combination, delete its row.

### Runtime

| | Fast mode (measured, 15 jobs on a many-core server) | Full mode (rough extrapolation) |
|---|---|---|
| Fashion-MNIST, typical combination | 7–25 s | minutes to tens of minutes |
| Fashion-MNIST, RobustScaler + Linear | **763 s** | possibly many hours |
| CIFAR-10, any combination | 145–245 s | ~1–2 h each |
| Whole grid | 33 min wall-clock (one slow outlier dominates) | many hours even in parallel |

Kernel-SVM training cost grows between quadratically and cubically with the number
of samples, so going from 10k to 50–60k training samples costs roughly 25–200×
per model. The full-mode column is an extrapolation, not a measurement. Use
`--n-jobs` and checkpointing. If one combination will not converge in a reasonable
time, `--max-iter` caps it; libsvm then emits a `ConvergenceWarning` and the result
is no longer exact, so report it as such.

---

## Methodology

1. **Loading.** Images are flattened to row vectors and cast to `np.float32`, which
   halves memory compared with float64. Pixel values are kept in their raw [0, 255]
   range so that the *Raw* baseline is genuinely unscaled.
2. **Fast-mode subsetting.** `train_test_split(..., stratify=y, random_state=42)`
   draws 10,000 training and 2,000 test images, keeping the class balance at
   exactly 10% per class.
3. **Zero data leakage.** For each run a *fresh* scaler is created, fitted with
   `fit_transform(X_train)`, and applied to the test set with `transform(X_test)`
   only. Test-set statistics never reach the model. (`Normalizer` is stateless and
   per-sample, so it cannot leak either way.)
4. **Model.** `SVC(cache_size=1000, random_state=42)`, with `gamma='scale'` for poly
   and RBF, `degree=3`, `coef0=0` and `C=1` (sklearn defaults). No hyperparameter
   tuning is done, so each scaler is judged at the same default operating point.
5. **Metrics.** Test accuracy (%), macro-averaged F1, wall-clock `fit` time and
   wall-clock `predict` time on the test set. The number of support vectors is
   logged too.
6. **Reproducibility.** `random_state=42` is used everywhere. Dataset files are
   MD5-verified. libsvm's SMO solver is deterministic for a fixed input.

---

## Results (fast mode: 10,000 train / 2,000 test)

These are the measured numbers from `results/experiment_results.csv`. Run
`--mode full` to replace them with full-dataset results.

**Fashion-MNIST: test accuracy (%)**

| Scaler | Linear | Polynomial | RBF |
|---|---:|---:|---:|
| Raw | 78.75 | 81.15 | 85.45 |
| StandardScaler | 80.15 | 81.80 | 85.45 |
| MinMaxScaler | 82.10 | 81.25 | 85.50 |
| RobustScaler | 79.40 | **50.00** | **68.55** |
| L2 Normalizer | 82.65 | **87.35** | 85.95 |

**CIFAR-10: test accuracy (%)**

| Scaler | Linear | Polynomial | RBF |
|---|---:|---:|---:|
| Raw | 29.20 | 42.85 | 46.35 |
| StandardScaler | 29.80 | 36.45 | 46.55 |
| MinMaxScaler | 32.50 | 42.85 | 46.35 |
| RobustScaler | 29.55 | 35.60 | 46.55 |
| L2 Normalizer | 38.25 | 42.50 | **47.75** |

**Statistical caveat.** With 2,000 test images, the standard error of an accuracy
estimate is about 0.8 percentage points near 85% and about 1.1 points near 47%.
Differences under ~2 points, such as most of the RBF column, should not be treated
as real rankings without full-mode results or repeated subsamples.

### What the experiment shows

- **RBF is the most robust kernel.** Under four of the five scalers it scores
  85.5–86% on Fashion-MNIST and 46–48% on CIFAR-10.
- **Raw, MinMaxScaler and StandardScaler give almost identical RBF results.** This
  is expected from how sklearn sets the RBF width:
  `gamma='scale' = 1 / (n_features · X.var())`. A *uniform* rescaling of all
  features changes `X.var()` by exactly the inverse factor, so the kernel matrix is
  unchanged. Pixels already share one unit (0–255) and nearly every pixel spans
  close to that full range, so MinMaxScaler is almost a uniform rescaling. Raw and
  MinMax therefore tie, both at 85.45/85.50% and both at 46.35%. The same holds for
  the polynomial kernel (81.15/81.25% and 42.85/42.85%).
- **The linear kernel is the most sensitive to scaling.** Unscaled linear SVMs were
  both the least accurate and the slowest to converge on Fashion-MNIST (21 s vs 8 s).
  The SMO solver's progress depends on the conditioning of the Gram matrix.
- **RobustScaler hurts sparse grayscale images badly.** In Fashion-MNIST the
  background and border pixels are almost always 0, so their interquartile range
  is 0 or tiny. sklearn leaves a zero IQR unscaled, but a tiny one divides
  occasional non-zero values into extreme outliers. Under a cubic polynomial kernel
  those blow up further (50% accuracy, versus 81–87% for the other scalers), and the
  linear SVM needs 763 s to converge.
- **L2 per-sample normalization is the best or tied for best on both datasets.**
  It is the only scaler here that acts *per image*, not per pixel.
  1. It divides each image by its own Euclidean norm, which removes global
     intensity and contrast differences between images.
  2. That turns the RBF kernel into a function of cosine similarity.
  3. That is a better notion of "same object" for photographs taken under
     different lighting.
- **Dimensionality makes CIFAR-10 expensive.** Training is a median 15.7× slower
  than Fashion-MNIST at the same sample count. That ratio is much larger than the
  3.9× increase in features. Natural images are also far less linearly separable,
  so the SVM keeps many more support vectors.

### The initial hypothesis, and what the data say

The project was motivated by the hypothesis that **StandardScaler + RBF** is best on
clean grayscale images (Fashion-MNIST) and **RobustScaler + RBF** is best on complex
RGB images with lighting/background outliers (CIFAR-10). The reasoning was:

- *StandardScaler* puts every pixel on a common zero-mean, unit-variance scale, so
  no pixel dominates the squared-Euclidean distance inside the RBF kernel.
- *RobustScaler* centres on the median and scales by the IQR, which is less affected
  by extreme values. It should therefore be less distorted by unusually bright or
  dark images.

At fast-mode scale the data support this only partly:

| Hypothesis | Measured | Verdict |
|---|---|---|
| StandardScaler + RBF best on Fashion-MNIST | 85.45%, rank 5/15. Within noise of Raw/MinMax RBF; L2 + Poly 87.35% is best | **Not supported.** StandardScaler adds nothing over raw pixels for RBF |
| RobustScaler + RBF best on CIFAR-10 | 46.55%, tied rank 2/15 with StandardScaler + RBF; L2 + RBF 47.75% is best | **Partly supported.** Competitive, but not better than StandardScaler, and below L2 |

**Why RobustScaler does not deliver the expected lighting robustness.** Per-feature
scalers compute one statistic *per pixel across all images*. A dark photograph is
an outlier *across features within one sample*. Subtracting a per-pixel median and
dividing by a per-pixel IQR shifts and stretches every image identically, so a dark
image stays dark relative to the others. Per-*sample* normalization is the
operation that addresses lighting, and the L2 Normalizer is the per-sample scaler
here, which is consistent with it scoring best on CIFAR-10. Pixel intensities are
also bounded to [0, 255], so there are no unbounded feature outliers for
RobustScaler to protect against. On CIFAR-10's dense, roughly uniform pixel
distributions its median/IQR behave much like StandardScaler's mean/std, hence the
identical 46.55%.

Full-mode results (5–6× more training data) may change the fine ordering within the
RBF column. They are unlikely to change the structural findings above:

- the RBF invariance under uniform rescaling,
- the RobustScaler failure on sparse images,
- the per-sample vs per-feature distinction.

## Figures

All figures below are from the fast-mode run.

### Fashion-MNIST: accuracy by scaler and kernel
![Fashion-MNIST accuracy comparison](results/plots/fashion_mnist_accuracy_comparison.png)

### CIFAR-10: accuracy by scaler and kernel
![CIFAR-10 accuracy comparison](results/plots/cifar10_accuracy_comparison.png)

### Training-time scalability (784 → 3,072 features)
![Training time scalability](results/plots/scalability_training_time.png)

### Confusion matrices: StandardScaler + RBF (Fashion-MNIST) and RobustScaler + RBF (CIFAR-10)
![Confusion matrices](results/plots/best_models_confusion_matrices.png)

| File | Content |
|---|---|
| `fashion_mnist_accuracy_comparison.png` | grouped bars: accuracy by scaler (x) and kernel (colour) |
| `cifar10_accuracy_comparison.png` | same for CIFAR-10 |
| `scalability_training_time.png` | log-scale training time, Fashion-MNIST (784-d) vs CIFAR-10 (3,072-d), one panel per kernel |
| `best_models_confusion_matrices.png` | row-normalized confusion matrices for StandardScaler + RBF (Fashion-MNIST) and RobustScaler + RBF (CIFAR-10); titles show each model's measured accuracy and rank |

To show different combinations in the confusion-matrix figure, edit
`DEFAULT_CM_COMBOS` in `src/visualize.py`.

All figures are saved at 300 DPI.

## Limitations

- Default `C=1` and `gamma='scale'` are used throughout, with no tuning. A tuned SVM
  per scaler could narrow or reorder the gaps. The comparison is "scaler at the
  default operating point".
- Fast-mode test sets are small (see the statistical caveat above).
- With `--n-jobs > 1`, models share the machine, so absolute timings depend on load.
  Compare timings within one run.
- Raw pixels are a weak representation for CIFAR-10. State-of-the-art accuracy needs
  learned features. This study isolates the effect of *normalization*, not the best
  achievable accuracy.
