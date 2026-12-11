# KNN baseline profiling — bottleneck diagnosis

## Question and protocol

Where does the original KNN grid search spend its time, and which costs are eliminated by caching? The diagnostic runs the exact original and cached search/refit entry points from `demo.py` and `optimization/search.py`, not a substitute algorithm. Use the original 10,000 real records, 8 predictors, 8,000 training and 2,000 held-out observations, seed 123, five stratified folds, ten k values 5–23, scaling inside each fold, and one native thread. Each fold fits on 6,400 rows and scores 1,600. Held-out predictions and metrics are evaluated after profiling; imports and data preparation are not profiled.

`python -m optimization.profile_knn --repeats 3` (or `make profile`) collects three alternating profiles for each method. The reference uses Linux, Python 3.13.5 and sklearn 1.8.0; the Windows benchmark is separate. Each representative row is the actual middle run sorted by total profiled time (upper middle for an even number of runs), not independently computed component medians. cProfile adds overhead; do not compare its seconds directly to unprofiled Windows benchmark timings.

## Evidence: representative reference runs

| Function boundary | Original calls | Original inclusive s | Original share | Cached calls | Cached inclusive s |
|---|---:|---:|---:|---:|---:|
| `kneighbors` | 50 | 1.993 | 74.3% | 5 | 0.195 |
| Neighbor estimator `_fit` | 51 | 0.270 | 10.1% | 6 | 0.008 |
| StandardScaler `fit` | 51 | 0.063 | 2.4% | 6 | 0.007 |
| StandardScaler `transform` | 101 | 0.033 | 1.2% | 11 | 0.003 |
| `roc_auc_score` | 50 | 0.126 | 4.7% | 50 | 0.097 |
| Other work (residual) | — | 0.197 | 7.3% | — | 0.015 |
| **Total** | | **2.681** | **100%** | | **0.324** |

These inclusive boundaries are disjoint in the reference call path; the residual is the total self time across all functions minus these boundary times. It includes orchestration, voting outside the query, estimator cloning, and other work. `kneighbors` includes neighbor-search implementation and related overhead; it is not a measurement of the distance arithmetic alone. Some sklearn versions fuse lookup and voting inside `predict_proba`, bypassing `kneighbors`. The diagnostic explicitly labels that broader boundary when needed, rather than assuming the same internal call tree. `profile_functions.csv` records all function times and calls. The `self_seconds` column excludes subcalls; `cumulative_seconds` includes subcalls. Do not add arbitrary cumulative rows because parents and children overlap. For example, the reference baseline `sklearn.utils.parallel.__call__` records 100 calls (50 primitive), 1.953 s self and 2.642 s cumulative; much of the native work is attributed to wrappers by cProfile, so it is not correct to label that entire time as parallel overhead. `kneighbors` is the actionable higher-level boundary. cProfile does not independently resolve all compiled kernels.

The original path queries nearest neighbors for all ten candidate k values in each fold. The cached path queries the largest k (23) once per fold and uses cumulative binary labels to obtain the probability for each smaller k. This reduces the number of queries 50 to 5 and scaling fits 51 to 6; the extra fit is the final refit, which does not query held-out neighbors. Both paths still evaluate ROC AUC 50 times. All six profiles select k=23, CV AUC 0.81858573 and test AUC 0.81596157, with zero maximum difference in held-out probabilities. This demonstrates why caching targets the measured bottleneck; it is not a formal equivalence test and distance ties may affect generalization.

## Files and verification

- `results/profiling_reference/environment.json`: reference environment and design.
- `profile_runs.csv`, `profile_summary.csv`: all six runs and selected runs.
- `profile_breakdown.csv`, `profile_phases_all.csv`: disjoint phase breakdowns for representative and all runs.
- `profile_functions.csv`, `profile_functions_selected.csv`: full cProfile function tables with call counts and exclusive/cumulative time.
- `original_*.prof`, `cached_*.prof`: raw pstats profiles, inspect e.g. `python -m pstats results/profiling_reference/original_2.prof`, then `sort cumulative` and `stats 20` (or `sort time`).
- `make verify-profile` checks the archived evidence; `python -m optimization.verify_profile --output results/reproduction/profile` checks newly reproduced evidence.

This is a focused function-level diagnosis of KNN, the primary algorithmic optimization. SVM, tree and logistic results remain separate benchmark/stability experiments; they are not presented as function-level profiles.
