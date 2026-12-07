"""Check fitting, model selection, prediction, evaluation and reproducibility."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from optimization.knn import ExactKNN
from optimization.search import cached_knn
from optimization.stable_logistic import StableLogistic
from optimization.config import CS
from demo import _cv
from churn.functions import evaluate_roc


@pytest.fixture
def classification_data():
    """Create deterministic continuous features with both classes."""
    return make_classification(n_samples=160, n_features=6, n_informative=4, random_state=123)


def test_cached_knn_model_selection(classification_data):
    """Cached selection agrees with exhaustive grid search on continuous data."""
    X, y = classification_data
    cv = StratifiedKFold(3, shuffle=True, random_state=123)
    candidates = [3, 5, 7, 9]
    with threadpool_limits(limits=1):
        baseline = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsClassifier()), {'kneighborsclassifier__n_neighbors': candidates}, cv=cv, scoring='roc_auc').fit(X, y)
        model, params, auc = cached_knn(X, y, cv, candidates)
        assert params['n_neighbors'] == baseline.best_params_['kneighborsclassifier__n_neighbors']
        assert auc == pytest.approx(baseline.best_score_, abs=1e-12)
        np.testing.assert_allclose(model.predict_proba(X), baseline.predict_proba(X))


@pytest.mark.parametrize('batch_size', [1, 3, 32])
def test_knn_batch_and_ties(batch_size):
    """Exact integer-coordinate ties and multiple batch sizes retain label votes."""
    X = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.], [3., 3.]])
    y = np.array([0, 1, 1, 0, 1])
    queries = np.array([[0., 0.], [1., 1.], [3., 3.]])
    reference = ExactKNN(3, method='loop').fit(X, y).predict_proba(queries)
    candidate = ExactKNN(3, batch_size=batch_size).fit(X, y)
    np.testing.assert_allclose(candidate.predict_proba(queries), reference)
    np.testing.assert_array_equal(candidate.predict(queries), reference.argmax(axis=1))
    np.testing.assert_allclose(reference.sum(axis=1), 1)


def test_invalid_knn_parameters(classification_data):
    """Reject invalid counts and invalid cached-search candidates."""
    X, y = classification_data
    with pytest.raises(ValueError):
        ExactKNN(n_neighbors=0).fit(X, y)
    with pytest.raises(ValueError):
        cached_knn(X, y, _cv(123), [0])


def test_fused_logistic_and_reproducibility(classification_data):
    """Fused and separate objectives converge to equivalent predictions."""
    X, y = classification_data
    fused = StableLogistic(C=1., fused=True).fit(X, y)
    separate = StableLogistic(C=1., fused=False).fit(X, y)
    repeated = StableLogistic(C=1., fused=True).fit(X, y)
    np.testing.assert_allclose(fused.predict_proba(X), separate.predict_proba(X), atol=1e-10)
    np.testing.assert_allclose(fused.predict_proba(X), repeated.predict_proba(X), atol=1e-12)
    assert roc_auc_score(y, fused.predict_proba(X)[:, 1]) > .5


def test_parallel_svm_selection(classification_data):
    """Threaded grid search retains serial parameters and decision scores."""
    from joblib import parallel_backend
    X, y = classification_data
    estimator = make_pipeline(StandardScaler(), SVC())
    grid = {'svc__C': CS}
    cv = StratifiedKFold(3, shuffle=True, random_state=123)
    with threadpool_limits(limits=1), parallel_backend('threading'):
        serial = GridSearchCV(estimator, grid, cv=cv, scoring='roc_auc', n_jobs=1).fit(X, y)
        parallel = GridSearchCV(estimator, grid, cv=cv, scoring='roc_auc', n_jobs=2).fit(X, y)
    assert serial.best_params_ == parallel.best_params_
    np.testing.assert_allclose(serial.decision_function(X), parallel.decision_function(X), atol=1e-12)


def test_evaluation_known_auc():
    """A perfectly ordered binary prediction has AUC one."""
    class PerfectModel:
        def predict_proba(self, X):
            """Return probabilities equal to the supplied score column."""
            p = X['score'].to_numpy()
            return np.column_stack([1-p, p])
    result = evaluate_roc(PerfectModel(), pd.DataFrame({'score': [.1, .2, .8, .9], 'churn': [0, 0, 1, 1]}))
    assert result['auc'] == pytest.approx(1)
    assert np.all(np.diff(result['fpr']) >= 0)
    assert np.all(np.diff(result['tpr']) >= 0)
