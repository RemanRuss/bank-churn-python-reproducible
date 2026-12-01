"""Reproduce original and optimized model comparisons on the same split."""
import argparse
import ast
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
from churn.functions import clean_churn_data, split_and_impute, _cv
from optimization.stable_logistic import StableLogistic
from optimization.knn import ExactKNN

KS = list(range(5,24,2))
ALPHAS = [0., .0005,.001,.002,.005,.01,.02,.05,.1,.2]
CS = [.25,.5,1.,2.,4.]

def cached_knn(X,y,cv):
    scores = np.zeros((cv.get_n_splits(),len(KS)))
    for i,(tr,va) in enumerate(cv.split(X,y)):
        scale=StandardScaler().fit(X[tr])
        a,b=scale.transform(X[tr]),scale.transform(X[va])
        idx=NearestNeighbors(n_neighbors=max(KS),algorithm='brute').fit(a).kneighbors(b,return_distance=False)
        votes=np.cumsum(y[tr][idx],axis=1)
        for j,k in enumerate(KS):
            scores[i,j]=roc_auc_score(y[va],votes[:,k-1]/k)
    k=KS[int(np.argmax(scores.mean(axis=0)))]
    return make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=k)).fit(X,y), {'n_neighbors':k}, float(scores.mean(axis=0).max())

def search(est,grid,X,y,cv,halving=False):
    cls=HalvingGridSearchCV if halving else GridSearchCV
    kwargs={'factor':2,'min_resources':'exhaust','random_state':123} if halving else {}
    s=cls(est,grid,cv=cv,scoring='roc_auc',n_jobs=1,**kwargs).fit(X,y)
    return s.best_estimator_,s.best_params_,float(s.best_score_)

def run(args):
    if args.synthetic:
        from sklearn.datasets import make_classification
        from sklearn.model_selection import train_test_split
        X,y=make_classification(n_samples=2000,n_features=8,n_informative=5,random_state=123)
        X,T,y,z=train_test_split(X,y,test_size=.2,stratify=y,random_state=123)
    else:
        a,b,_=split_and_impute(clean_churn_data(pd.read_csv(args.data)))
        X,y=a.drop(columns='churn').to_numpy(),a.churn.to_numpy(); T,z=b.drop(columns='churn').to_numpy(),b.churn.to_numpy()
    cv=_cv(123)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    configs=[('Logistic Regression',make_pipeline(StandardScaler(),LogisticRegression(C=np.inf,max_iter=2000,random_state=123)),{}),('Decision Tree',DecisionTreeClassifier(random_state=123),{'ccp_alpha':ALPHAS}),('KNN',make_pipeline(StandardScaler(),KNeighborsClassifier()),{'kneighborsclassifier__n_neighbors':KS}),('SVM',make_pipeline(StandardScaler(),SVC(kernel='rbf',probability=False,random_state=123)),{'svc__C':CS,'svc__gamma':['scale']})]
    for name,est,grid in configs:
        for method in ['original','optimized']:
            times=[]
            for _ in range(args.repeats):
                start=perf_counter()
                if method=='original': model,params,cvauc=search(est,grid,X,y,cv)
                elif name=='KNN': model,params,cvauc=cached_knn(X,y,cv)
                elif name=='Logistic Regression': model,params,cvauc=search(make_pipeline(StandardScaler(),StableLogistic(C=np.inf)),{},X,y,cv)
                else: model,params,cvauc=search(est,grid,X,y,cv,True)
                times.append(perf_counter()-start)
            scores=model.predict_proba(T)[:,1] if hasattr(model,'predict_proba') else model.decision_function(T)
            rows.append(dict(model=name,method=method,seconds=np.median(times),auc=roc_auc_score(z,scores),accuracy=accuracy_score(z,model.predict(T)),cv_auc=cvauc,params=str(params),repeats=args.repeats))
            pd.DataFrame(rows).to_csv(out/'benchmark.csv',index=False)
            print(rows[-1],flush=True)
    df=pd.DataFrame(rows)
    for metric in ['seconds','auc']:
        ax=df.pivot(index='model',columns='method',values=metric).plot.bar(rot=15,figsize=(9,5)); ax.set_ylabel(metric); ax.figure.tight_layout(); ax.figure.savefig(out/f'{metric}.png',dpi=160); plt.close(ax.figure)
    # Separate prediction-only benchmark: same K, same scaled training/test data.
    k=int(ast.literal_eval(df[(df.model=='KNN') & (df.method=='optimized')].iloc[0].params)['n_neighbors'])
    scale=StandardScaler().fit(X); a,b=scale.transform(X),scale.transform(T)
    pred=[]; reference=None
    for method in ['loop','full','batch']:
        model=ExactKNN(n_neighbors=k,method=method).fit(a,y); times=[]
        for _ in range(args.repeats):
            start=perf_counter(); p=model.predict_proba(b)[:,1]; times.append(perf_counter()-start)
        if reference is None: reference=p.copy()
        pred.append(dict(method=method,seconds=np.median(times),auc=roc_auc_score(z,p),max_probability_difference=np.max(np.abs(p-reference))))
    pd.DataFrame(pred).to_csv(out/'knn_prediction.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default=ROOT/'data/raw/Bank Customer Churn Prediction.csv'); p.add_argument('--synthetic',action='store_true'); p.add_argument('--repeats',type=int,default=1); p.add_argument('--output',default=ROOT/'results/final'); args=p.parse_args()
    if args.repeats<1: p.error('repeats must be positive')
    with threadpool_limits(limits=1): run(args)
