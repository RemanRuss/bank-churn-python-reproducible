import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from optimization.svm_search import rbf_matrix, scale_gamma, cached_rbf_search, kernel_bytes
from optimization.stability import stable_nll, stable_residual, naive_nll


def test_rbf_matrix():
    X=StandardScaler().fit_transform(np.arange(30.).reshape(10,3))
    np.testing.assert_allclose(rbf_matrix(X,X,scale_gamma(X)),rbf_kernel(X,gamma=scale_gamma(X)),atol=1e-14)
    assert kernel_bytes(10,3)==1040


def test_cached_search_equivalent():
    X,y=make_classification(n_samples=120,n_features=5,random_state=123)
    cv=StratifiedKFold(3,shuffle=True,random_state=123); cs=[.25,.5,1.,2.]
    baseline=GridSearchCV(make_pipeline(StandardScaler(),SVC()),{'svc__C':cs},cv=cv,scoring='roc_auc').fit(X,y)
    model,c,auc,means=cached_rbf_search(X,y,cv,cs)
    np.testing.assert_allclose(means,baseline.cv_results_['mean_test_score'],atol=1e-12)
    assert c==baseline.best_params_['svc__C']
    np.testing.assert_allclose(model.decision_function(X),baseline.decision_function(X),atol=1e-12)
    with pytest.raises(MemoryError): cached_rbf_search(X,y,cv,cs,max_kernel_mib=.001)


def test_extreme_logistic_loss():
    z=np.array([-1000.,-1000.,1000.,1000.]); y=np.array([0,1,0,1])
    np.testing.assert_allclose(stable_nll(z,y),[0,1000,1000,0])
    np.testing.assert_allclose(stable_residual(z,y),[0,-1,1,0])
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
        assert not np.isfinite(naive_nll(z,y)).all()


def test_moderate_logistic_loss():
    z=np.array([-2.,0.,3.]); y=np.array([0,1,1]); np.testing.assert_allclose(stable_nll(z,y),naive_nll(z,y))
    eps=1e-5
    np.testing.assert_allclose((stable_nll(z+eps,y)-stable_nll(z-eps,y))/(2*eps),stable_residual(z,y),atol=1e-8)
