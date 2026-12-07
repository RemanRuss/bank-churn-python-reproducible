# STATS 607 Final Project: Computational Optimization of Bank Churn Models

## Motivation

Repeated cross-validation and prediction can spend considerable time recomputing the same quantities. This project uses 10,000 bank-customer observations to study how exact computational reuse, search strategies, memory-aware batching and stable arithmetic change runtime and predictive performance. The reusable functions in `optimization/` apply to other binary classification datasets, not only bank churn.

## Run the project

Use the complete submission archive (includes the real CSV). From its root, with Python and GNU Make installed, run:

```sh
make demo
```

This creates a local virtual environment if necessary, installs flexible dependencies and runs the existing four-model benchmark on all 10,000 real observations with one timing repetition. The output is `results/reproduction/demo/`. No synthetic data or additional data download is required for the complete archive. `--synthetic` remains an optional original command-line flag, not the submitted demonstration.

To run the test suite, all main and supplementary benchmarks with three repetitions, and write their tables and figures:

```sh
make all
```

`make all` automatically includes setup; no separate `make setup` is required. Output goes to `results/reproduction/final/` and `results/reproduction/extra/`. The historical Windows results under `results/final/` and `results/extra/` are not overwritten. On another machine, speedups and memory readings may differ. The one-repeat demo is intended to run in under 30 minutes; installation and computation times depend on the machine and network. For a one-repeat complete experiment use `make all REPEATS=1`.

### Environment

Python 3.13 is the reference version (the archived experiments used Python 3.13.6 on Windows). GNU Make is optional. First-time installation requires package-index access. `requirements.txt` lists minimum direct dependencies rather than pinning every version; `requirements-lock.txt` records the original direct versions, not a complete transitive lockfile. The minimum versions are compatibility targets, not an exhaustive tested version matrix. The latest Python versions, including 3.15, are not certified: a compatible version of Python with available NumPy/SciPy/scikit-learn wheels may be required. If installing under a new interpreter fails, use Python 3.13; e.g. `make demo PYTHON=python3.13` on macOS/Linux, or `make demo PYTHON="py -3.13"` on Windows. A fresh install was not verified in an offline environment.

Without Make, run these equivalent commands in an activated Python environment:

```sh
python -m pip install -r requirements.txt
python -m pytest
python demo.py --repeats 1 --output results/reproduction/demo
```

Full benchmarks:

```sh
python demo.py --repeats 3 --output results/reproduction/final
python extra_experiments.py --repeats 3 --jobs 2 --output results/reproduction/extra
python -m optimization.verify_results
```

GNU Make targets use Python for directory/file operations instead of Unix-only shell utilities. `make test`, `make benchmark`, `make stability`, `make memory`, `make figures`, and `make verify` also prepare the environment automatically. `make clean` removes generated reproduction outputs and legacy intermediate artifacts, not the historical benchmark evidence. The older Python conversion pipeline is still available via `make reproduce` (data preparation, training, analysis and HTML report); it is not the final optimization experiment.

## Experimental design and data

Data: [Bank Customer Churn Dataset, Gaurav Topre, Kaggle](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset). Required path: `data/raw/Bank Customer Churn Prediction.csv`. The complete private submission includes the CSV. If using a Git repository without the raw data, obtain it from the original source and place it at that path; check its redistribution license before public upload.

Eight numeric predictors are retained after excluding customer ID, country and gender. Use the original 80/20 stratified split, seed 123, and five-fold stratified CV. Training-set medians are used for imputation; scaling is fitted within CV folds for scaled models. The dataset has no missing predictor values, so the outer training imputation introduces no within-CV leakage for this dataset. Generalizing to datasets with missing predictors would require fold-local imputation. The held-out metric is ROC AUC (plus accuracy); search-plus-refit timings exclude held-out prediction. Main archived timings are medians of three repeats, with native BLAS/OpenMP limited to one thread. The reference is a controlled serial workflow, not all possible optimized scikit-learn configurations.

## Results (original Windows measurements)

| Method | Baseline (s) | New (s) | Speedup | Test AUC |
|---|---:|---:|---:|---:|
| KNN cached CV | 1.750 | 0.178 | 9.81x | 0.8160 |
| Tree halving | 0.940 | 0.683 | 1.38x | 0.8347 |
| SVM two-worker parallel grid | 11.062 | 6.472 | 1.71x | 0.8138 |
| Logistic custom solver | 0.0245 | 0.0373 | 0.66x | 0.7408 |

SVM uses the supplementary serial baseline (`results/extra/svm_summary.csv`); the main benchmark's experimental SVM is halving, not parallel search. The custom logistic solver is slower than sklearn, although fused evaluation speeds up that solver by 1.86x and stable arithmetic eliminates nonfinite losses in the 18-case extreme-logit experiment. KNN batch size 32 reduced sampled incremental peak RSS by 97.1% relative to full-matrix prediction. Tree halving changed its selected parameter and slightly reduced AUC. These are measurements, not a formal statistical equivalence result. See `report-Jiang.pdf` for figures and details.

## Code organization

- `demo.py`: original real-data demonstration, now split into data loading, benchmark, prediction and plotting functions.
- `optimization/config.py`: shared candidate grids; `search.py`: reusable cached KNN and standard search; `knn.py`: exact loop/full/batch predictions; `stable_logistic.py` and `stability.py`: logistic objective and stability; `svm_search.py`: fold-local RBF reuse.
- `extra_experiments.py`: CLI for supplemental benchmarks; `optimization/experiment_*.py`: independent SVM, KNN and logistic experiments, with shared output utilities.
- `src/`: preserved legacy data, training and reporting pipeline. `original/`: original R analysis.
- `tests/`: preprocessing, fitting, model selection, probabilities, numerical gradients, numerical stability, parallel search, repeatability and ROC evaluation.
- `results/final/`, `results/extra/`: original measured results. `results/reproduction/`: new runs; excluded from Git by default.
- `docs/VALIDATION.md`: validation scope and known limitations. `docs/final_project_summary.md`: results provenance.

## Reusable example

The cached search routine can also operate on other binary-label NumPy datasets:

```python
from sklearn.model_selection import StratifiedKFold
from optimization.search import cached_knn

# X_train and y_train are arrays; y_train contains labels 0 and 1.
cv = StratifiedKFold(5, shuffle=True, random_state=123)
model, params, cv_auc = cached_knn(X_train, y_train, cv, candidates=[3, 5, 7])
probabilities = model.predict_proba(X_test)[:, 1]
```

ExactKNN supports different batch sizes and multiclass label voting. Computed-distance ties are resolved by original training index; near-ties may differ across arithmetic methods or library versions. Cached search may differ from separate sklearn neighbor queries at tie boundaries. RBF kernel storage is quadratic, and its memory guard covers explicit arrays only. Halving need not outperform full grid search; the sampled RSS delta is not total memory. See the report for the original trade-offs. Use `python -m optimization.verify_results` to check the key rounded report claims against archived data without rerunning benchmarks.
