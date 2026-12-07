"""Extreme-logit and fused objective/gradient timing experiments."""
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from .stability import naive_nll, stable_nll, stable_residual
from .stable_logistic import StableLogistic
from .experiment_common import save


def stability_experiment(X, X_test, y, y_test, args, out):
    """Compare Bernoulli loss on extreme logits and time fused versus separate logistic fitting."""
    logits = np.array([-1000.0, -100.0, -40.0, -10.0, 0.0, 10.0, 40.0, 100.0, 1000.0])
    case_logits = np.repeat(logits, 2)
    case_labels = np.tile([0, 1], len(logits))
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        naive = naive_nll(case_logits, case_labels)
    stable = stable_nll(case_logits, case_labels)
    grad = stable_residual(case_logits, case_labels)
    results = pd.DataFrame(dict(logit=case_logits, label=case_labels, naive_loss=naive, stable_loss=stable, stable_gradient=grad, naive_finite=np.isfinite(naive), stable_finite=np.isfinite(stable)))
    save(results, out, 'logistic_stability')
    print(f'Naive nonfinite: {(~np.isfinite(naive)).sum()}/{len(naive)}; stable: {(~np.isfinite(stable)).sum()}/{len(stable)}', flush=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, g in results.groupby('label'):
        ax.plot(g.logit, g.stable_loss, marker='o', label=f'Stable, y={label}')
        bad = g[~g.naive_finite]
        ax.scatter(bad.logit, bad.stable_loss, marker='x', s=80, label=f'Naive nonfinite, y={label}')
    ax.set(xlabel='Linear predictor (logit)', ylabel='Bernoulli negative log likelihood')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'logistic_stability.png', dpi=160)
    plt.close(fig)
    scale = StandardScaler().fit(X)
    A, B = (scale.transform(X), scale.transform(X_test))
    rows = []
    for rep in range(args.repeats):
        method_results = {}
        for fused in [False, True] if rep % 2 == 0 else [True, False]:
            t = perf_counter()
            model = StableLogistic(C=np.inf, fused=fused).fit(A, y)
            elapsed_seconds = perf_counter() - t
            p = model.predict_proba(B)[:, 1]
            method_results[fused] = (dict(repeat=rep + 1, method='fused' if fused else 'separate', seconds=elapsed_seconds, auc=roc_auc_score(y_test, p)), p)
        for fused, (r, p) in method_results.items():
            r['max_probability_difference'] = float(np.max(np.abs(p - method_results[False][1])))
            rows.append(r)
    save(rows, out, 'logistic_fused_runs')
