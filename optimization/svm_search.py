"""Reuse one RBF kernel per CV fold across the full C grid."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC


def scale_gamma(X):
    variance = X.var()
    return 1.0 / (X.shape[1] * variance) if variance else 1.0


def rbf_matrix(A, B, gamma):
    K = cdist(A, B, metric='sqeuclidean')
    K *= -gamma
    np.exp(K, out=K)
    return K


def kernel_bytes(n_train, n_valid):
    return 8 * n_train * (n_train + n_valid)


def cached_rbf_search(X, y, cv, candidates, max_kernel_mib=512):
    """Use fold-specific scaling and gamma; refit ordinary SVC on all training rows.

    The budget covers explicit kernel arrays only, not peak process memory.
    """
    scores = np.empty((cv.get_n_splits(), len(candidates)))
    for i, (tr, va) in enumerate(cv.split(X, y)):
        if kernel_bytes(len(tr), len(va)) > max_kernel_mib * 2**20:
            raise MemoryError('Explicit kernel matrices exceed memory budget.')
        scaler = StandardScaler().fit(X[tr])
        A, B = scaler.transform(X[tr]), scaler.transform(X[va])
        gamma = scale_gamma(A)
        K_train, K_valid = rbf_matrix(A, A, gamma), rbf_matrix(B, A, gamma)
        for j, C in enumerate(candidates):
            model = SVC(C=C, kernel='precomputed', random_state=123).fit(K_train, y[tr])
            scores[i, j] = roc_auc_score(y[va], model.decision_function(K_valid))
        del model, K_train, K_valid
    means = scores.mean(axis=0)
    j = int(np.argmax(means))
    model = make_pipeline(StandardScaler(), SVC(C=candidates[j], gamma='scale', random_state=123)).fit(X, y)
    return model, candidates[j], float(means[j]), means
