# STATS 607 Final Project: Computational Optimization of Bank Churn Models

## Start here (final-project reviewer)

From the repository root, in PowerShell, Terminal or Git Bash:

```bash
python -m pip install -r requirements.txt
python -m pytest
python demo.py --synthetic --output results/smoke
python extra_experiments.py --synthetic --repeats 1 --output results/extra_smoke_local
```

The two synthetic scripts are the self-contained quick demo; no external dataset is required. Do not use synthetic results as bank-data results. To reproduce the submitted real-data experiments (hardware-dependent duration):

```bash
python demo.py --repeats 3 --output results/final
python extra_experiments.py --repeats 3 --jobs 2 --output results/extra
```

The archive includes the completed Windows outputs in both result folders. The main computational contributions are exact KNN neighbor reuse, batched KNN prediction, stable/fused logistic calculations, and RBF kernel reuse and parallel grid search. The legacy R analysis and Python pipeline are retained below. Use `demo.py` and `extra_experiments.py` for the final project, not the legacy `make reproduce` target.

# Reproducible Bank Customer Churn Project — Python Version

## Purpose

This repository converts the original single-file R Markdown bank-customer-churn analysis into a
structured, documented, testable, and reproducible **Python** workflow. The statistical scope is
kept the same: clean the customer data, create an 80/20 train/test split, fit Logistic Regression,
Decision Tree, K-nearest neighbors (KNN), and RBF-SVM models, compare held-out ROC AUC, and
produce figures, tables, and an HTML report.

The original analysis is preserved unchanged in `original/original_analysis.Rmd` for provenance.
It is **not required to run the Python pipeline**.

## Principal outputs

Running the project produces:

- `results/tables/model_auc.csv` — held-out AUC for each model
- `results/tables/churn_distribution.csv` — test-set churn counts and percentages
- `results/figures/roc_comparison.png` — ROC comparison
- `results/figures/churn_distribution.png` — churn class distribution
- `results/figures/numeric_histograms.png` — numeric predictor distributions
- `results/report/churn_report.html` — final reproducible report

## Data source

The dataset used in this project is the Bank Customer Churn Dataset by
Gaurav Topre on Kaggle.

A copy of `Bank Customer Churn Prediction.csv` is included in
`data/raw/`, so the full analysis can be reproduced directly after
cloning the repository.

Original source:
https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset
reproduction workflow.

## Computational environment

### System requirements

- Python 3.13 recommended
- GNU Make
- Internet access for the first package installation

### Windows note

On Windows, run the `make` commands from **Git Bash**. The Makefile uses Unix-style shell
commands and is not intended to be run directly from PowerShell or Command Prompt.

The active analysis uses only Python. A project-local virtual environment is stored in `.venv/`
and is excluded from Git. Exact direct package versions are recorded in `requirements.txt`.

### Create the environment on a fresh system

From the repository root:

```bash
make setup
```

This creates `.venv/` and installs the pinned packages in `requirements.txt`.

If GNU Make is unavailable, the Windows/Git-Bash equivalent is:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS/Linux, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## One-command reproduction

After the CSV is present in `data/raw/` and the environment has been created, run:

```bash
make reproduce
```

The command is non-interactive and executes four stages:

1. validate, clean, split, and impute the data;
2. train the four model families using five-fold stratified cross-validation;
3. evaluate held-out AUC and generate figures/tables;
4. render the final HTML report.

Randomness is fixed with seed `123`. Missing numeric predictor values are imputed using medians
learned from the **training set only**. KNN and SVM use `StandardScaler` inside their scikit-learn
pipelines so scaling is learned within each cross-validation fold.

## Run the tests

```bash
make test
```

The tests cover two validation categories:

1. **Data validation** — required columns and valid binary churn values.
2. **Function correctness** — deterministic seeded splitting, expected column exclusions, and
   training-median imputation with no remaining predictor missingness.

## Repository structure

```text
bank-churn-python-reproducible/
├── original/
│   └── original_analysis.Rmd       # archived source analysis only
├── data/
│   ├── raw/                        # source CSV (not committed)
│   └── processed/                  # generated clean/train/test checkpoints
├── src/
│   ├── churn/                      # reusable Python functions
│   ├── pipeline/                   # data preparation + model training
│   └── analysis/                   # evaluation + report generation
├── artifacts/
│   ├── models/                     # fitted joblib models + tuning metadata
│   └── sufficient-stats/           # reserved shareable checkpoint location
├── results/
│   ├── tables/
│   ├── figures/
│   └── report/
├── tests/                          # pytest tests
├── docs/                           # reflection and requirement mapping
├── requirements.txt                # pinned direct Python dependencies
├── pytest.ini
├── Makefile                        # setup, test, reproduce, clean
├── README.md
└── .gitignore
```

## Modeling correspondence to the original analysis

The Python refactor retains the original predictor exclusions and model families. It uses
scikit-learn equivalents rather than `caret`:

| Original model | Python implementation |
|---|---|
| Logistic regression (`glm`) | `LogisticRegression` |
| Decision tree (`rpart`) | `DecisionTreeClassifier` with pruning-parameter CV |
| KNN (`knn`) | `StandardScaler` + `KNeighborsClassifier` |
| Radial SVM (`svmRadial`) | `StandardScaler` + `SVC(kernel="rbf")` |

Because R/caret and scikit-learn use different implementations and tuning grids, reproduced AUC
values may differ slightly from the old R report. The project therefore computes and displays the
current Python results rather than copying old numerical AUC values into the narrative.

## Expected grader workflow

```bash
make setup
make test
make reproduce
```

Then open:

```text
results/report/churn_report.html
```

## Final Project: computational optimization

The original four-stage workflow remains unchanged. The new `demo.py` benchmarks the original model specifications against a stable unregularized logistic solver, cached KNN cross-validation, and successive halving for tree and SVM. Both sides use the original exclusions, seed, split, and candidate grids. All searches use one worker for a controlled comparison; halving may choose different parameters and need not improve speed or AUC. KNN prediction-only timings compare loop, full matrix and batched implementations separately. Floating-point distance ties may affect neighbor selection.

From the project root, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python -m pytest
python demo.py --synthetic --output results/smoke
python demo.py --repeats 3 --output results/final
```

The synthetic demo is self-contained and does not require the CSV. The real-data run uses the included CSV; full SVM searches may take longer depending on hardware. The benchmark CSV is updated after each completed model; PNGs and KNN prediction comparison are written after all model searches finish. Synthetic results are not real-bank results. The submitted results/final folder contains the completed Windows benchmark. Review the dataset license before publishing the raw CSV.

## Final Project v2: supplementary experiments

This version retains `demo.py`, the original project, and the user's previously completed
real-data benchmark (in `results/final/`, from a Windows run). The extra script does not
modify that folder. Run the following from the project root using PowerShell or Git Bash:

```bash
python -m pip install -r requirements.txt
python -m pytest
python extra_experiments.py --synthetic --repeats 1 --output results/extra_smoke_local
python extra_experiments.py --repeats 3 --jobs 2 --output results/extra
```

The last command uses the real CSV and the same eight numeric predictors, seed 123,
80/20 stratified split, five-fold stratified cross-validation and original candidate grids.
It runs the following experiments and saves raw timing rows and plots when applicable:

- **Logistic stability:** a deterministic 18-case stress test of naive versus stable Bernoulli
  loss, plus separate versus fused objective/gradient calculations for the custom solver.
  This does not demonstrate superiority to scikit-learn's numerical implementation.
- **KNN scalability:** 1,000, 2,000, 4,000 and 8,000 training rows (real data), with a fixed
  held-out set. A fixed random permutation defines nested smaller subsets. The full-size
  benchmark retains original row order. Timing includes CV and refit, not test prediction.
- **KNN memory:** prediction-only benchmark in a fresh spawned process per method, K=23;
  RSS sampled approximately every 2 ms; incremental RSS is peak minus the post-fit baseline.
  This is a sampled estimate, can miss transient allocations, and varies with OS and allocator.
  The `distance_workspace_mib` column is the size of just one distance buffer, not total RSS.
- **SVM:** serial grid, successive halving, two-worker threaded grid, 512 MiB libsvm cache,
  and one precomputed RBF kernel per CV fold reused across all C values. The exact grid methods
  use the same five candidates and refit an ordinary RBF SVC. Kernel scaling and gamma are
  estimated separately inside each training fold. The precomputed kernel may be slower and
  requires substantial memory: about 391 MiB for two explicit arrays at full training size,
  plus other allocations. `--kernel-mib 512` guards explicit arrays, not peak process RSS.
  If memory is constrained, `--kernel-mib 256` skips precomputed kernels. `--jobs 1` reduces
  parallel grid memory/CPU usage (but does not test a parallel speedup).
  Halving may select another C; its final CV score may use different resources. Stage timing
  is an estimated sum of recorded mean fold fit/score times, not a line-by-line CPU profile.
  All timing includes search and refit, and excludes held-out prediction. No speedup is guaranteed.

For independent execution, use the same output directory and `--only stability`, `--only scale`,
`--only memory`, or `--only svm`. To re-run a single experiment use the desired `--repeats`.
The SVM progress table is updated after each method; the summary is written only on completion.
The real run can be substantially slower than the synthetic smoke test. Use the smoke test as
an independent demo under 30 minutes; actual timing is hardware-dependent.

### Outputs

`results/extra/` contains `svm_summary.csv`, `svm_runs.csv`, `svm_progress.csv`,
`svm_halving_stages.csv`, `svm_speedup.png`, `knn_scalability.csv`,
`knn_scalability_runs.csv`, `knn_scalability.png`, `knn_memory.csv`, `knn_memory.png`,
`logistic_stability.csv`, `logistic_stability.png`, `logistic_fused_runs.csv`, and environment metadata.

### Validation and limitations

The submitted `results/final/` and `results/extra/` contain the two completed real-data benchmark runs supplied from the same Windows computer. The supplementary environment JSON records Python 3.13.6, scikit-learn 1.8.0, 32 logical CPUs, one BLAS/OpenMP thread, two workers for parallel grid search, and three repetitions. KNN RSS measurements are one sampled run per method, not repeated medians. The original grid baseline in the benchmark is controlled serial search; it is not a speed claim against every possible parallel configuration of the legacy workflow. Logistic stability is compared against a naive formula, not against scikit-learn. Halving is approximate and may select different parameters. Kernel reuse has quadratic memory requirements. The raw CSV is included in this private archive; check its redistribution license before publishing it to a public repository.
