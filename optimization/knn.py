import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class ExactKNN(ClassifierMixin, BaseEstimator):
    def __init__(self, n_neighbors=15, batch_size=128, method='batch'):
        self.n_neighbors=n_neighbors
        self.batch_size=batch_size
        self.method=method

    def fit(self, X, y):
        X,y=check_X_y(X,y,dtype=np.float64)
        if not isinstance(self.n_neighbors,int) or not 1<=self.n_neighbors<=len(X): raise ValueError('Invalid n_neighbors')
        if not isinstance(self.batch_size,int) or self.batch_size<1: raise ValueError('Invalid batch_size')
        if self.method not in ('loop','batch','full'): raise ValueError('Invalid method')
        self.X_=X.copy(); self.classes_,self.y_=np.unique(y,return_inverse=True)
        self.norm_=np.einsum('ij,ij->i',X,X); self.n_features_in_=X.shape[1]
        return self

    def _neighbors(self, X):
        # Stable sorting defines distance ties by original training index.
        if self.method=='loop':
            for q in X:
                d=np.sum((self.X_-q)**2,axis=1)
                yield np.argsort(d,kind='stable')[:self.n_neighbors][None,:]
        else:
            step=len(X) if self.method=='full' else self.batch_size
            for start in range(0,len(X),step):
                q=X[start:start+step]
                d=np.maximum(np.einsum('ij,ij->i',q,q)[:,None]+self.norm_[None,:]-2*q@self.X_.T,0)
                # Partition first, then explicitly resolve boundary ties.
                k=self.n_neighbors
                part=np.argpartition(d,k-1,axis=1)[:,:k]
                threshold=np.take_along_axis(d,part,axis=1).max(axis=1)
                for i,row in enumerate(d):
                    below=part[i][row[part[i]]<threshold[i]]
                    equal=np.flatnonzero(row==threshold[i])[:k-len(below)]
                    yield np.concatenate((below,equal))[None,:]

    def predict_proba(self,X):
        check_is_fitted(self,'X_'); X=check_array(X,dtype=np.float64)
        if X.shape[1]!=self.n_features_in_: raise ValueError('Feature mismatch')
        out=np.empty((len(X),len(self.classes_)))
        for i,idx in enumerate(self._neighbors(X)):
            out[i]=np.bincount(self.y_[idx.ravel()],minlength=len(self.classes_))/self.n_neighbors
        return out

    def predict(self,X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
