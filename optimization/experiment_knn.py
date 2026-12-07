"""KNN scalability and isolated-process memory experiments."""
import multiprocessing as mp
import threading
from time import perf_counter
import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from demo import _cv
from .config import KS
from .search import cached_knn, search
from .knn import ExactKNN
from .experiment_common import save, bar


def knn_scale(X, X_test, y, y_test, args, out):
    """Measure grid versus cached neighbor search across nested training-set sizes."""
    rows = []
    order = np.random.default_rng(123).permutation(len(X))
    sizes = sorted(set([max(150, len(X) // 8), len(X) // 4, len(X) // 2, len(X)]))
    for n in sizes:
        a, b = (X, y) if n == len(X) else (X[order[:n]], y[order[:n]])
        for rep in range(args.repeats):
            method_results = {}
            for method in ['grid', 'cached'] if rep % 2 == 0 else ['cached', 'grid']:
                print(f'KNN CV: n={n}, repeat={rep + 1}, {method}', flush=True)
                start = perf_counter()
                if method == 'grid':
                    model, params, score = search(make_pipeline(StandardScaler(), KNeighborsClassifier()), {'kneighborsclassifier__n_neighbors': KS}, a, b, _cv(123))
                else:
                    model, params, score = cached_knn(a, b, _cv(123))
                elapsed = perf_counter() - start
                p = model.predict_proba(X_test)[:, 1]
                method_results[method] = (dict(n_train=n, repeat=rep + 1, method=method, seconds=elapsed, k=list(params.values())[0], cv_auc=score, auc=roc_auc_score(y_test, p)), p)
            for method, (row, p) in method_results.items():
                row['max_probability_difference'] = float(np.max(np.abs(p - method_results['grid'][1])))
                rows.append(row)
            save(rows, out, 'knn_scalability_runs')
    results = pd.DataFrame(rows).groupby(['n_train', 'method'], sort=True).agg(seconds=('seconds', 'median'), auc=('auc', 'median'), max_probability_difference=('max_probability_difference', 'max')).reset_index()
    base = results[results.method == 'grid'].set_index('n_train').seconds
    results['speedup'] = results.n_train.map(base) / results.seconds
    save(results, out, 'knn_scalability')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, g in results.groupby('method'):
        ax.plot(g.n_train, g.seconds, marker='o', label=label)
    ax.set(xlabel='Training rows', ylabel='CV search + refit (seconds)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'knn_scalability.png', dpi=160)
    plt.close(fig)

def memory_worker(conn, A, y, B, method, batch, k, repeats):
    """Measure prediction time and sampled incremental RSS in an isolated process; send results through the pipe."""
    with threadpool_limits(limits=1):
        model = ExactKNN(n_neighbors=k, batch_size=batch, method=method).fit(A, y)
        process = psutil.Process()
        base = process.memory_info().rss
        peak = [base]
        stop = threading.Event()

        def sample():
            """Sample process RSS until the parent thread signals completion."""
            while not stop.wait(0.002):
                peak[0] = max(peak[0], process.memory_info().rss)
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        times = []
        try:
            for _ in range(repeats):
                t = perf_counter()
                p = model.predict_proba(B)[:, 1]
                times.append(perf_counter() - t)
                peak[0] = max(peak[0], process.memory_info().rss)
        finally:
            stop.set()
            sampler.join()
        conn.send((float(np.median(times)), base, peak[0], p))
        conn.close()

def memory_experiment(X, X_test, y, y_test, args, out):
    """Compare loop, full and batched KNN prediction in separate spawned processes."""
    scale = StandardScaler().fit(X)
    A, B = (scale.transform(X), scale.transform(X_test))
    ctx = mp.get_context('spawn')
    rows = []
    reference = None
    for label, method, batch in [('loop', 'loop', 1), ('full', 'full', len(B)), ('batch_32', 'batch', 32), ('batch_128', 'batch', 128), ('batch_512', 'batch', 512)]:
        print(f'KNN memory: {label}', flush=True)
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=memory_worker, args=(child, A, y, B, method, batch, 23, args.repeats))
        process.start()
        child.close()
        try:
            while not parent.poll(0.2):
                if not process.is_alive():
                    raise RuntimeError(f'Memory worker failed: {label} ({process.exitcode})')
            elapsed_seconds, base, peak, p = parent.recv()
        finally:
            parent.close()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
        if reference is None:
            reference = p.copy()
        rows.append(dict(method=label, n_train=len(A), n_test=len(B), k=23, seconds=elapsed_seconds, baseline_rss_mib=base / 2 ** 20, peak_rss_mib=peak / 2 ** 20, incremental_peak_mib=(peak - base) / 2 ** 20, distance_workspace_mib=8 * len(A) * (1 if method == 'loop' else min(batch, len(B))) / 2 ** 20, auc=roc_auc_score(y_test, p), max_probability_difference=float(np.max(np.abs(p - reference)))))
        save(rows, out, 'knn_memory')
    bar(pd.DataFrame(rows), out, 'knn_memory', 'method', 'incremental_peak_mib', 'Sampled incremental peak RSS (MiB)')
