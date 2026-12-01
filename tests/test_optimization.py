import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression
from optimization.knn import ExactKNN
from optimization.stable_logistic import StableLogistic

def test_knn_equivalence():
    rng=np.random.default_rng(123)
    X=rng.normal(size=(80,4)); y=rng.integers(0,2,80); T=rng.normal(size=(20,4))
    p=ExactKNN(7,method='loop').fit(X,y).predict_proba(T)
    for method in ['full','batch']:
        np.testing.assert_allclose(ExactKNN(7,batch_size=3,method=method).fit(X,y).predict_proba(T),p)

def test_unregularized_logistic():
    rng=np.random.default_rng(123); X=rng.normal(size=(300,4)); y=rng.binomial(1,1/(1+np.exp(-X[:,0])))
    a=StableLogistic(C=np.inf).fit(X,y).predict_proba(X)
    b=LogisticRegression(C=np.inf,tol=1e-10).fit(X,y).predict_proba(X)
    np.testing.assert_allclose(a,b,atol=1e-5)
