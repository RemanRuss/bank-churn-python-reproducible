"""Reusable cross-validation search algorithms."""
import numpy as np
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from .config import KS


def cached_knn(X, y, cv, candidates=KS):
    """Select K using fold-specific scaling and a single maximum-K neighbor query per fold. Return a refitted pipeline, best parameter dictionary and mean CV AUC. Binary labels are required; ties can affect agreement with separate queries."""
    X, y = np.asarray(X), np.asarray(y)
    candidates = tuple(candidates)
    if not candidates or any(not isinstance(k, (int, np.integer)) or k < 1 for k in candidates):
        raise ValueError("Candidate neighbor counts must be positive integers")
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Cached search requires binary labels 0/1")
    scores = np.zeros((cv.get_n_splits(), len(candidates)))
    for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X, y)):
        scale = StandardScaler().fit(X[train_idx])
        train_scaled, valid_scaled = (scale.transform(X[train_idx]), scale.transform(X[valid_idx]))
        neighbor_indices = NearestNeighbors(n_neighbors=max(candidates), algorithm='brute').fit(train_scaled).kneighbors(valid_scaled, return_distance=False)
        cumulative_votes = np.cumsum(y[train_idx][neighbor_indices], axis=1)
        for candidate_idx, k in enumerate(candidates):
            scores[fold_idx, candidate_idx] = roc_auc_score(y[valid_idx], cumulative_votes[:, k - 1] / k)
    k = candidates[int(np.argmax(scores.mean(axis=0)))]
    return (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X, y), {'n_neighbors': k}, float(scores.mean(axis=0).max()))

def search(estimator, grid, X, y, cv, halving=False):
    """Run serial grid search or successive halving and return the refitted estimator, parameters and CV AUC."""
    search_class = HalvingGridSearchCV if halving else GridSearchCV
    kwargs = {'factor': 2, 'min_resources': 'exhaust', 'random_state': 123} if halving else {}
    fitted_search = search_class(estimator, grid, cv=cv, scoring='roc_auc', n_jobs=1, **kwargs).fit(X, y)
    return (fitted_search.best_estimator_, fitted_search.best_params_, float(fitted_search.best_score_))
