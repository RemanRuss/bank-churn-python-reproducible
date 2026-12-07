import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class ExactKNN(ClassifierMixin, BaseEstimator):
    """Exact Euclidean KNN with loop, full-matrix and batched prediction."""

    def __init__(self, n_neighbors=15, batch_size=128, method='batch'):
        """Configure neighbor count, distance evaluation method and batch size."""
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.method = method

    def fit(self, X, y):
        """Validate training arrays, store labels and cache squared norms; return self."""
        X, y = check_X_y(X, y, dtype=np.float64)
        if not isinstance(self.n_neighbors, int) or not 1 <= self.n_neighbors <= len(X):
            raise ValueError('Invalid n_neighbors')
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError('Invalid batch_size')
        if self.method not in ('loop', 'batch', 'full'):
            raise ValueError('Invalid method')
        self.X_ = X.copy()
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        self.norm_ = np.einsum('ij,ij->i', X, X)
        self.n_features_in_ = X.shape[1]
        return self

    def _neighbors(self, X):
        """Yield selected training indices per query, resolving computed distance ties by training index."""
        if self.method == 'loop':
            for query in X:
                distances = np.sum((self.X_ - query) ** 2, axis=1)
                yield np.argsort(distances, kind='stable')[:self.n_neighbors][None, :]
        else:
            step = len(X) if self.method == 'full' else self.batch_size
            for start in range(0, len(X), step):
                query = X[start:start + step]
                distances = np.maximum(np.einsum('ij,ij->i', query, query)[:, None] + self.norm_[None, :] - 2 * query @ self.X_.T, 0)
                k = self.n_neighbors
                partition = np.argpartition(distances, k - 1, axis=1)[:, :k]
                threshold = np.take_along_axis(distances, partition, axis=1).max(axis=1)
                for i, row in enumerate(distances):
                    below = partition[i][row[partition[i]] < threshold[i]]
                    equal = np.flatnonzero(row == threshold[i])[:k - len(below)]
                    yield np.concatenate((below, equal))[None, :]

    def predict_proba(self, X):
        """Return class probabilities from neighbor label frequencies."""
        check_is_fitted(self, 'X_')
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature mismatch')
        probabilities = np.empty((len(X), len(self.classes_)))
        for i, indices in enumerate(self._neighbors(X)):
            probabilities[i] = np.bincount(self.y_[indices.ravel()], minlength=len(self.classes_)) / self.n_neighbors
        return probabilities

    def predict(self, X):
        """Return the class with the highest estimated probability."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
