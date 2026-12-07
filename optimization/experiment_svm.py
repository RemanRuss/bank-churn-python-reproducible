"""Serial, parallel, halving and cached-kernel SVM experiments."""
from time import perf_counter
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from demo import _cv
from .config import CS
from .svm_search import cached_rbf_search, kernel_bytes
from .experiment_common import save, bar


def svm_experiment(X, X_test, y, y_test, args, out):
    """Compare five SVM search strategies on the same folds; record timings, decision-score differences and fit counts."""
    cv = _cv(123)
    grid = {'svc__C': CS, 'svc__gamma': ['scale']}
    records = []
    stages = []
    progress = []
    methods = ['serial_grid', 'halving', 'parallel_grid', 'larger_cache', 'reused_kernel']
    train_idx, valid_idx = next(cv.split(X, y))
    if kernel_bytes(len(train_idx), len(valid_idx)) > args.kernel_mib * 2 ** 20:
        methods.remove('reused_kernel')
        print('Skipping reused_kernel: explicit arrays exceed budget.', flush=True)
    for rep in range(args.repeats):
        method_results = {}
        order = methods[rep % len(methods):] + methods[:rep % len(methods)]
        for method in order:
            print(f'SVM {rep + 1}/{args.repeats}: {method}', flush=True)
            estimator = make_pipeline(StandardScaler(), SVC(kernel='rbf', gamma='scale', cache_size=512 if method == 'larger_cache' else 200, random_state=123))
            start = perf_counter()
            if method == 'reused_kernel':
                model, C, cv_auc, _ = cached_rbf_search(X, y, cv, CS, args.kernel_mib)
                fit_count = len(CS) * 5 + 1
                elapsed = perf_counter() - start
            else:
                if method == 'halving':
                    fitted_search = HalvingGridSearchCV(estimator, grid, cv=cv, scoring='roc_auc', n_jobs=1, factor=2, min_resources='exhaust', random_state=123, error_score='raise')
                else:
                    fitted_search = GridSearchCV(estimator, grid, cv=cv, scoring='roc_auc', n_jobs=args.jobs if method == 'parallel_grid' else 1, error_score='raise')
                with parallel_backend('threading'):
                    fitted_search.fit(X, y)
                elapsed = perf_counter() - start
                model, C, cv_auc = (fitted_search.best_estimator_, fitted_search.best_params_['svc__C'], fitted_search.best_score_)
                r = pd.DataFrame(fitted_search.cv_results_)
                fit_count = len(r) * 5 + 1
                if method == 'halving':
                    for i, g in r.groupby('iter'):
                        stages.append(dict(repeat=rep + 1, stage=i, resources=int(g.n_resources.iloc[0]), candidates=len(g), cv_fits=len(g) * 5, estimated_sum_fit_seconds=float(g.mean_fit_time.sum() * 5), estimated_sum_score_seconds=float(g.mean_score_time.sum() * 5)))
                    save(stages, out, 'svm_halving_stages')
            p = model.decision_function(X_test)
            method_results[method] = (dict(repeat=rep + 1, method=method, seconds=elapsed, auc=roc_auc_score(y_test, p), accuracy=accuracy_score(y_test, model.predict(X_test)), best_C=C, cv_auc=cv_auc, fit_count=fit_count), p)
            progress.append(method_results[method][0].copy())
            save(progress, out, 'svm_progress')
            print(method_results[method][0], flush=True)
        reference = method_results['serial_grid'][1]
        for method, (row, p) in method_results.items():
            row['max_decision_difference'] = float(np.max(np.abs(p - reference)))
            records.append(row)
        save(records, out, 'svm_runs')
    results = pd.DataFrame(records)
    summary = results.groupby('method', sort=False).agg(seconds=('seconds', 'median'), min_seconds=('seconds', 'min'), max_seconds=('seconds', 'max'), auc=('auc', 'median'), accuracy=('accuracy', 'median'), cv_auc=('cv_auc', 'median'), best_C=('best_C', 'first'), fit_count=('fit_count', 'first'), max_decision_difference=('max_decision_difference', 'max')).reset_index()
    summary['speedup'] = float(summary.loc[summary.method == 'serial_grid', 'seconds'].iloc[0]) / summary.seconds
    save(summary, out, 'svm_summary')
    bar(summary, out, 'svm_speedup', 'method', 'speedup', 'Speedup vs serial grid', 1)
