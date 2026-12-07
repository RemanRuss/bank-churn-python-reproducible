"""Reproduce original and optimized model comparisons on the same split."""
import argparse
import ast
import os
import sys
from pathlib import Path
from time import perf_counter
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from churn.functions import clean_churn_data, split_and_impute, _cv
from optimization.stable_logistic import StableLogistic
from optimization.knn import ExactKNN
from optimization.config import KS, ALPHAS, CS
from optimization.search import cached_knn, search



def load_data(args):
    """Return the original stratified train/test features and labels."""
    if args.synthetic:
        from sklearn.datasets import make_classification
        from sklearn.model_selection import train_test_split
        X, y = make_classification(n_samples=2000, n_features=8, n_informative=5, random_state=123)
        X, X_test, y, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)
    else:
        train, test, _ = split_and_impute(clean_churn_data(pd.read_csv(args.data)))
        X, y = (train.drop(columns='churn').to_numpy(), train.churn.to_numpy())
        X_test, y_test = (test.drop(columns='churn').to_numpy(), test.churn.to_numpy())
    return X, X_test, y, y_test


def benchmark_models(X, X_test, y, y_test, args, output):
    """Time search plus refit and evaluate held-out AUC outside the timed section."""
    cv = _cv(123)
    rows = []
    configs = [('Logistic Regression', make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=2000, random_state=123)), {}), ('Decision Tree', DecisionTreeClassifier(random_state=123), {'ccp_alpha': ALPHAS}), ('KNN', make_pipeline(StandardScaler(), KNeighborsClassifier()), {'kneighborsclassifier__n_neighbors': KS}), ('SVM', make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=False, random_state=123)), {'svc__C': CS, 'svc__gamma': ['scale']})]
    for name, estimator, grid in configs:
        for method in ['original', 'optimized']:
            times = []
            for _ in range(args.repeats):
                start = perf_counter()
                if method == 'original':
                    model, params, cv_auc = search(estimator, grid, X, y, cv)
                elif name == 'KNN':
                    model, params, cv_auc = cached_knn(X, y, cv)
                elif name == 'Logistic Regression':
                    model, params, cv_auc = search(make_pipeline(StandardScaler(), StableLogistic(C=np.inf)), {}, X, y, cv)
                else:
                    model, params, cv_auc = search(estimator, grid, X, y, cv, True)
                times.append(perf_counter() - start)
            scores = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
            rows.append(dict(model=name, method=method, seconds=np.median(times), auc=roc_auc_score(y_test, scores), accuracy=accuracy_score(y_test, model.predict(X_test)), cv_auc=cv_auc, params=str(params), repeats=args.repeats))
            pd.DataFrame(rows).to_csv(output / 'benchmark.csv', index=False)
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def plot_benchmark(results, output):
    """Write runtime and held-out AUC bar charts."""
    for metric in ['seconds', 'auc']:
        ax = results.pivot(index='model', columns='method', values=metric).plot.bar(rot=15, figsize=(9, 5))
        ax.set_ylabel(metric)
        ax.figure.tight_layout()
        ax.figure.savefig(output / f'{metric}.png', dpi=160)
        plt.close(ax.figure)


def benchmark_prediction(X, X_test, y, y_test, k, args, output):
    """Compare loop, full and batched KNN predictions on the same scaled data."""
    scale = StandardScaler().fit(X)
    train_scaled, test_scaled = (scale.transform(X), scale.transform(X_test))
    prediction_rows = []
    reference = None
    for method in ['loop', 'full', 'batch']:
        model = ExactKNN(n_neighbors=k, method=method).fit(train_scaled, y)
        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            probabilities = model.predict_proba(test_scaled)[:, 1]
            times.append(perf_counter() - start)
        if reference is None:
            reference = probabilities.copy()
        prediction_rows.append(dict(method=method, seconds=np.median(times), auc=roc_auc_score(y_test, probabilities), max_probability_difference=np.max(np.abs(probabilities - reference))))
    pd.DataFrame(prediction_rows).to_csv(output / 'knn_prediction.csv', index=False)


def run(args):
    """Orchestrate the existing benchmark without changing experimental settings."""
    X, X_test, y, y_test = load_data(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results = benchmark_models(X, X_test, y, y_test, args, output)
    plot_benchmark(results, output)
    k = int(ast.literal_eval(results[(results.model == 'KNN') & (results.method == 'optimized')].iloc[0].params)['n_neighbors'])
    benchmark_prediction(X, X_test, y, y_test, k, args, output)


def main():
    """Parse the existing command-line options and limit native threads."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=ROOT / 'data/raw/Bank Customer Churn Prediction.csv')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--output', default=ROOT / 'results/final')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
