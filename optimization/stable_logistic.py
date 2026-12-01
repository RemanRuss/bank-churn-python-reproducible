import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class StableLogistic(ClassifierMixin, BaseEstimator):
    def __init__(self,C=1.,fused=True):
        self.C=C; self.fused=fused
    def fit(self,X,y):
        X,y=check_X_y(X,y,dtype=np.float64)
        if np.isnan(self.C) or self.C<=0 or not np.array_equal(np.unique(y),[0,1]): raise ValueError('Positive C and binary labels required')
        self.classes_=np.array([0,1]); self.n_features_in_=X.shape[1]
        def both(w):
            z=X@w[:-1]+w[-1]; r=expit(z)-y
            return np.sum(np.logaddexp(0,(1-2*y)*z))+np.dot(w[:-1],w[:-1])/(2*self.C),np.r_[X.T@r+w[:-1]/self.C,r.sum()]
        kw=dict(method='L-BFGS-B',options={'gtol':1e-7,'ftol':1e-13,'maxiter':1000}); init=np.zeros(X.shape[1]+1)
        result=minimize(both,init,jac=True,**kw) if self.fused else minimize(lambda w:both(w)[0],init,jac=lambda w:both(w)[1],**kw)
        if not result.success: raise RuntimeError(result.message)
        self.coef_=result.x[:-1][None,:]; self.intercept_=result.x[-1:]; return self
    def predict_proba(self,X):
        check_is_fitted(self,'coef_'); X=check_array(X); p=expit(X@self.coef_[0]+self.intercept_[0]); return np.c_[1-p,p]
    def predict(self,X): return (self.predict_proba(X)[:,1]>.5).astype(int)
