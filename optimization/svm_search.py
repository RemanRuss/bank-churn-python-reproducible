"""Reuse one RBF kernel per CV fold across the full C grid."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

def scale_gamma(X):
    """Compute the same scale gamma as sklearn SVC on the supplied training array."""
    variance = X.var()
    return 1.0 / (X.shape[1] * variance) if variance else 1.0

def rbf_matrix(A, B, gamma):
    """Return the RBF kernel between rows of two feature matrices."""
    K = cdist(A, B, metric='sqeuclidean')
    K *= -gamma
    np.exp(K, out=K)
    return K

def kernel_bytes(n_train, n_valid):
    """Estimate bytes for explicit float64 training and validation kernel arrays."""
    return 8 * n_train * (n_train + n_valid)

def cached_rbf_search(X, y, cv, candidates, max_kernel_mib=512):
    """Use fold-specific scaling and gamma; refit ordinary SVC on all training rows.

    The budget covers explicit kernel arrays only, not peak process memory.
    """
    scores = np.empty((cv.get_n_splits(), len(candidates)))
    for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X, y)):
        if kernel_bytes(len(train_idx), len(valid_idx)) > max_kernel_mib * 2 ** 20:
            raise MemoryError('Explicit kernel matrices exceed memory budget.')
        scaler = StandardScaler().fit(X[train_idx])
        A, B = (scaler.transform(X[train_idx]), scaler.transform(X[valid_idx]))
        gamma = scale_gamma(A)
        K_train, K_valid = (rbf_matrix(A, A, gamma), rbf_matrix(B, A, gamma))
        for candidate_idx, C in enumerate(candidates):
            model = SVC(C=C, kernel='precomputed', random_state=123).fit(K_train, y[train_idx])
            scores[fold_idx, candidate_idx] = roc_auc_score(y[valid_idx], model.decision_function(K_valid))
        del model, K_train, K_valid
    mean_scores = scores.mean(axis=0)
    candidate_idx = int(np.argmax(mean_scores))
    model = make_pipeline(StandardScaler(), SVC(C=candidates[candidate_idx], gamma='scale', random_state=123)).fit(X, y)
    return (model, candidates[candidate_idx], float(mean_scores[candidate_idx]), mean_scores)
