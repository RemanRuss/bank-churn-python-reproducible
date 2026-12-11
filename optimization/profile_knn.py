"""Profile the real-data KNN search and refit; preserve historical timing runs."""
import argparse
import cProfile
import json
import platform
import pstats
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from demo import load_data, _cv
from optimization.config import KS, SEED
from optimization.search import cached_knn, search

ROOT = Path(__file__).resolve().parents[1]


def run_search(method, X, y):
    """Run the same serial or cached search and final refit as demo.py."""
    cv = _cv(SEED)
    if method == 'original':
        estimator = make_pipeline(StandardScaler(), KNeighborsClassifier())
        return search(estimator, {'kneighborsclassifier__n_neighbors': KS}, X, y, cv)
    if method == 'cached':
        return cached_knn(X, y, cv)
    raise ValueError(f'Unknown method: {method}')


def function_rows(stats):
    """Return the full cProfile table, keeping self and cumulative times distinct."""
    rows = []
    for (filename, line, name), (primitive, calls, self_s, cumulative_s, _) in stats.stats.items():
        rows.append(dict(file=filename.replace('\\', '/'), line=line, function=name,
                         calls=calls, primitive_calls=primitive, self_seconds=self_s,
                         cumulative_seconds=cumulative_s,
                         self_share= self_s / stats.total_tt if stats.total_tt else 0.0))
    return sorted(rows, key=lambda row: row['self_seconds'], reverse=True)


def extract_function(rows, suffix, name):
    """Sum records matching a named sklearn function and source-file suffix."""
    selected = [row for row in rows if row['file'].endswith(suffix) and row['function'] == name]
    return dict(calls=sum(row['calls'] for row in selected),
                self_seconds=sum(row['self_seconds'] for row in selected),
                cumulative_seconds=sum(row['cumulative_seconds'] for row in selected))


def phase_rows(rows, total, method):
    """Use disjoint inclusive function boundaries; put everything else in a residual.

    On sklearn versions using fused class-probability computation, the baseline
    predict_proba boundary is used if kneighbors is not called on every CV score.
    Its scope includes voting, so its label explicitly differs from kneighbors.
    """
    neighbor = extract_function(rows, 'sklearn/neighbors/_base.py', 'kneighbors')
    predict = extract_function(rows, 'sklearn/neighbors/_classification.py', 'predict_proba')
    use_predict = method == 'original' and neighbor['calls'] != predict['calls']
    lookup = predict if use_predict else neighbor
    phases = [('Neighbor query path' if not use_predict else 'KNN predict_proba (includes voting)', lookup)]
    phases.extend((label, extract_function(rows, suffix, name)) for label, suffix, name in [
        ('Neighbor estimator fit', 'sklearn/neighbors/_base.py', '_fit'),
        ('Scaler fit', 'sklearn/preprocessing/_data.py', 'fit'),
        ('Scaler transform', 'sklearn/preprocessing/_data.py', 'transform'),
        ('ROC AUC scoring', 'sklearn/metrics/_ranking.py', 'roc_auc_score'),
    ])
    result = [dict(phase=label, calls=value['calls'], seconds=value['cumulative_seconds'])
              for label, value in phases]
    residual = total - sum(row['seconds'] for row in result)
    if residual < -1e-6:
        raise RuntimeError('Inclusive phase boundaries overlap or exceed total; inspect full profile.')
    result.append(dict(phase='Other work (residual)', calls=None, seconds=max(0.0, residual)))
    for row in result:
        row['share_percent'] = 100 * row['seconds'] / total if total else 0.0
    return result


def profile_experiment(X, X_test, y, y_test, repeats, output):
    """Collect paired profiles; report the run at the median total for each method."""
    output.mkdir(parents=True, exist_ok=True)
    summaries, all_functions, all_phases = [], [], []
    reference = None
    with threadpool_limits(limits=1):
        for repeat in range(1, repeats + 1):
            for method in ('original', 'cached'):
                profiler = cProfile.Profile()
                model, params, cv_auc = profiler.runcall(run_search, method, X, y)
                stats = pstats.Stats(profiler)
                rows = function_rows(stats)
                phases = phase_rows(rows, stats.total_tt, method)
                probabilities = model.predict_proba(X_test)[:, 1]  # outside profile
                if reference is None:
                    reference = probabilities.copy()
                neighbor = extract_function(rows, 'sklearn/neighbors/_base.py', 'kneighbors')
                predict = extract_function(rows, 'sklearn/neighbors/_classification.py', 'predict_proba')
                summary = dict(method=method, repeat=repeat, profiled_seconds=stats.total_tt,
                               function_calls=stats.total_calls, primitive_calls=stats.prim_calls,
                               kneighbors_calls=neighbor['calls'], knn_predict_proba_calls=predict['calls'],
                               query_path_calls=phases[0]['calls'], query_path_seconds=phases[0]['seconds'],
                               query_path_share_percent=phases[0]['share_percent'],
                               best_k=int(next(iter(params.values()))), cv_auc=cv_auc,
                               test_auc=roc_auc_score(y_test, probabilities),
                               max_probability_difference=float(np.max(np.abs(probabilities-reference))))
                summaries.append(summary)
                all_functions.extend(dict(method=method, repeat=repeat, **row) for row in rows)
                all_phases.extend(dict(method=method, repeat=repeat, **row) for row in phases)
                profiler.dump_stats(str(output / f'{method}_{repeat}.prof'))
                print(summary, flush=True)
    runs = pd.DataFrame(summaries)
    functions = pd.DataFrame(all_functions)
    phases = pd.DataFrame(all_phases)
    selected = pd.DataFrame([group.iloc[len(group)//2] for _, group in
                             runs.sort_values('profiled_seconds').groupby('method', sort=False)])
    representative_phases = phases.merge(selected[['method', 'repeat']], on=['method', 'repeat'])
    representative_functions = functions.merge(selected[['method', 'repeat']], on=['method', 'repeat'])
    runs.to_csv(output / 'profile_runs.csv', index=False)
    functions.to_csv(output / 'profile_functions.csv', index=False)
    phases.to_csv(output / 'profile_phases_all.csv', index=False)
    selected.to_csv(output / 'profile_summary.csv', index=False)
    representative_phases.to_csv(output / 'profile_breakdown.csv', index=False)
    representative_functions.to_csv(output / 'profile_functions_selected.csv', index=False)
    return selected, representative_phases


def main():
    """Load the full dataset, profile, and record the actual environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/raw/Bank Customer Churn Prediction.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduction/profile')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    X, X_test, y, y_test = load_data(SimpleNamespace(synthetic=False, data=args.data))
    profile_experiment(X, X_test, y, y_test, args.repeats, args.output)
    environment = dict(python=platform.python_version(), platform=platform.platform(),
                       cpu=platform.processor(), numpy=np.__version__, pandas=pd.__version__,
                       sklearn=sklearn.__version__, native_threads=1, n_train=len(X), n_test=len(X_test),
                       n_predictors=X.shape[1], folds=5, candidates=KS, seed=SEED, repeats=args.repeats,
                       profiler='cProfile', scope='search + refit; held-out prediction excluded',
                       representative='middle run by profiled total for each method (upper middle if even)')
    (args.output / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
