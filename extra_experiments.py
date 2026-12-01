"""Supplementary benchmarks, independent of the original demo."""
import argparse
import json
import multiprocessing as mp
import platform
import threading
from time import perf_counter
from pathlib import Path

from demo import ROOT, KS, CS, cached_knn, search, clean_churn_data, split_and_impute, _cv, ExactKNN
import numpy as np
import pandas as pd
import psutil
import sklearn
import scipy
from joblib import parallel_backend
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import GridSearchCV, HalvingGridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits, threadpool_info
import matplotlib.pyplot as plt
from optimization.svm_search import cached_rbf_search, kernel_bytes
from optimization.stability import naive_nll, stable_nll, stable_residual
from optimization.stable_logistic import StableLogistic


def save(rows, out, name):
    pd.DataFrame(rows).to_csv(out/f'{name}.csv', index=False)


def bar(df, out, name, x, y, ylabel, reference=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(df[x], df[y]); ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylabel(ylabel); ax.tick_params(axis='x', rotation=15); ax.margins(y=.18)
    if reference is not None: ax.axhline(reference, linestyle='--', color='gray')
    fig.tight_layout(); fig.savefig(out/f'{name}.png', dpi=160); plt.close(fig)


def load_data(args):
    if args.synthetic:
        from sklearn.datasets import make_classification
        X,y=make_classification(n_samples=1000,n_features=8,n_informative=5,random_state=123)
        return train_test_split(X,y,test_size=.2,stratify=y,random_state=123)
    a,b,_=split_and_impute(clean_churn_data(pd.read_csv(args.data)))
    return a.drop(columns='churn').to_numpy(),b.drop(columns='churn').to_numpy(),a.churn.to_numpy(),b.churn.to_numpy()


def svm_experiment(X,T,y,z,args,out):
    cv=_cv(123); grid={'svc__C':CS,'svc__gamma':['scale']}
    records=[]; stages=[]; progress=[]
    methods=['serial_grid','halving','parallel_grid','larger_cache','reused_kernel']
    tr,va=next(cv.split(X,y))
    if kernel_bytes(len(tr),len(va))>args.kernel_mib*2**20:
        methods.remove('reused_kernel'); print('Skipping reused_kernel: explicit arrays exceed budget.',flush=True)
    for rep in range(args.repeats):
        vals={}; order=methods[rep%len(methods):]+methods[:rep%len(methods)]
        for method in order:
            print(f'SVM {rep+1}/{args.repeats}: {method}',flush=True)
            est=make_pipeline(StandardScaler(),SVC(kernel='rbf',gamma='scale',cache_size=512 if method=='larger_cache' else 200,random_state=123))
            start=perf_counter()
            if method=='reused_kernel':
                model,C,cvauc,_=cached_rbf_search(X,y,cv,CS,args.kernel_mib); fit_count=len(CS)*5+1
                elapsed=perf_counter()-start
            else:
                if method=='halving':
                    s=HalvingGridSearchCV(est,grid,cv=cv,scoring='roc_auc',n_jobs=1,factor=2,min_resources='exhaust',random_state=123,error_score='raise')
                else:
                    s=GridSearchCV(est,grid,cv=cv,scoring='roc_auc',n_jobs=args.jobs if method=='parallel_grid' else 1,error_score='raise')
                with parallel_backend('threading'): s.fit(X,y)
                elapsed=perf_counter()-start
                model,C,cvauc=s.best_estimator_,s.best_params_['svc__C'],s.best_score_
                r=pd.DataFrame(s.cv_results_); fit_count=len(r)*5+1
                if method=='halving':
                    for i,g in r.groupby('iter'):
                        stages.append(dict(repeat=rep+1,stage=i,resources=int(g.n_resources.iloc[0]),candidates=len(g),cv_fits=len(g)*5,estimated_sum_fit_seconds=float(g.mean_fit_time.sum()*5),estimated_sum_score_seconds=float(g.mean_score_time.sum()*5)))
                    save(stages,out,'svm_halving_stages')
            p=model.decision_function(T)
            vals[method]=(dict(repeat=rep+1,method=method,seconds=elapsed,auc=roc_auc_score(z,p),accuracy=accuracy_score(z,model.predict(T)),best_C=C,cv_auc=cvauc,fit_count=fit_count),p)
            progress.append(vals[method][0].copy()); save(progress,out,'svm_progress')
            print(vals[method][0],flush=True)
        ref=vals['serial_grid'][1]
        for method,(row,p) in vals.items():
            row['max_decision_difference']=float(np.max(np.abs(p-ref))); records.append(row)
        save(records,out,'svm_runs')
    df=pd.DataFrame(records)
    summary=df.groupby('method',sort=False).agg(seconds=('seconds','median'),min_seconds=('seconds','min'),max_seconds=('seconds','max'),auc=('auc','median'),accuracy=('accuracy','median'),cv_auc=('cv_auc','median'),best_C=('best_C','first'),fit_count=('fit_count','first'),max_decision_difference=('max_decision_difference','max')).reset_index()
    summary['speedup']=float(summary.loc[summary.method=='serial_grid','seconds'].iloc[0])/summary.seconds
    save(summary,out,'svm_summary'); bar(summary,out,'svm_speedup','method','speedup','Speedup vs serial grid',1)


def knn_scale(X,T,y,z,args,out):
    rows=[]; order=np.random.default_rng(123).permutation(len(X))
    sizes=sorted(set([max(150,len(X)//8),len(X)//4,len(X)//2,len(X)]))
    for n in sizes:
        a,b=(X,y) if n==len(X) else (X[order[:n]],y[order[:n]])
        for rep in range(args.repeats):
            vals={}
            for method in (['grid','cached'] if rep%2==0 else ['cached','grid']):
                print(f'KNN CV: n={n}, repeat={rep+1}, {method}',flush=True)
                start=perf_counter()
                if method=='grid': model,params,score=search(make_pipeline(StandardScaler(),KNeighborsClassifier()),{'kneighborsclassifier__n_neighbors':KS},a,b,_cv(123))
                else: model,params,score=cached_knn(a,b,_cv(123))
                elapsed=perf_counter()-start; p=model.predict_proba(T)[:,1]
                vals[method]=(dict(n_train=n,repeat=rep+1,method=method,seconds=elapsed,k=list(params.values())[0],cv_auc=score,auc=roc_auc_score(z,p)),p)
            for method,(row,p) in vals.items():
                row['max_probability_difference']=float(np.max(np.abs(p-vals['grid'][1]))); rows.append(row)
            save(rows,out,'knn_scalability_runs')
    df=pd.DataFrame(rows).groupby(['n_train','method'],sort=True).agg(seconds=('seconds','median'),auc=('auc','median'),max_probability_difference=('max_probability_difference','max')).reset_index()
    base=df[df.method=='grid'].set_index('n_train').seconds; df['speedup']=df.n_train.map(base)/df.seconds
    save(df,out,'knn_scalability')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for label,g in df.groupby('method'): ax.plot(g.n_train,g.seconds,marker='o',label=label)
    ax.set(xlabel='Training rows',ylabel='CV search + refit (seconds)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'knn_scalability.png',dpi=160); plt.close(fig)


def memory_worker(conn,A,y,B,method,batch,k,repeats):
    with threadpool_limits(limits=1):
        model=ExactKNN(n_neighbors=k,batch_size=batch,method=method).fit(A,y)
        proc=psutil.Process(); base=proc.memory_info().rss; peak=[base]; stop=threading.Event()
        def sample():
            while not stop.wait(.002): peak[0]=max(peak[0],proc.memory_info().rss)
        sampler=threading.Thread(target=sample,daemon=True); sampler.start(); times=[]
        try:
            for _ in range(repeats):
                t=perf_counter(); p=model.predict_proba(B)[:,1]; times.append(perf_counter()-t); peak[0]=max(peak[0],proc.memory_info().rss)
        finally: stop.set(); sampler.join()
        conn.send((float(np.median(times)),base,peak[0],p)); conn.close()


def memory_experiment(X,T,y,z,args,out):
    scale=StandardScaler().fit(X); A,B=scale.transform(X),scale.transform(T)
    ctx=mp.get_context('spawn'); rows=[]; ref=None
    for label,method,batch in [('loop','loop',1),('full','full',len(B)),('batch_32','batch',32),('batch_128','batch',128),('batch_512','batch',512)]:
        print(f'KNN memory: {label}',flush=True)
        parent,child=ctx.Pipe(duplex=False); proc=ctx.Process(target=memory_worker,args=(child,A,y,B,method,batch,23,args.repeats)); proc.start(); child.close()
        try:
            while not parent.poll(.2):
                if not proc.is_alive(): raise RuntimeError(f'Memory worker failed: {label} ({proc.exitcode})')
            sec,base,peak,p=parent.recv()
        finally:
            parent.close(); proc.join(timeout=10)
            if proc.is_alive(): proc.terminate(); proc.join()
        if ref is None: ref=p.copy()
        rows.append(dict(method=label,n_train=len(A),n_test=len(B),k=23,seconds=sec,baseline_rss_mib=base/2**20,peak_rss_mib=peak/2**20,incremental_peak_mib=(peak-base)/2**20,distance_workspace_mib=8*len(A)*(1 if method=='loop' else min(batch,len(B)))/2**20,auc=roc_auc_score(z,p),max_probability_difference=float(np.max(np.abs(p-ref)))))
        save(rows,out,'knn_memory')
    bar(pd.DataFrame(rows),out,'knn_memory','method','incremental_peak_mib','Sampled incremental peak RSS (MiB)')


def stability_experiment(X,T,y,z,args,out):
    logits=np.array([-1000.,-100.,-40.,-10.,0.,10.,40.,100.,1000.]); zz=np.repeat(logits,2); yy=np.tile([0,1],len(logits))
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'): naive=naive_nll(zz,yy)
    stable=stable_nll(zz,yy); grad=stable_residual(zz,yy)
    df=pd.DataFrame(dict(logit=zz,label=yy,naive_loss=naive,stable_loss=stable,stable_gradient=grad,naive_finite=np.isfinite(naive),stable_finite=np.isfinite(stable)))
    save(df,out,'logistic_stability'); print(f'Naive nonfinite: {(~np.isfinite(naive)).sum()}/{len(naive)}; stable: {(~np.isfinite(stable)).sum()}/{len(stable)}',flush=True)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for label,g in df.groupby('label'):
        ax.plot(g.logit,g.stable_loss,marker='o',label=f'Stable, y={label}'); bad=g[~g.naive_finite]; ax.scatter(bad.logit,bad.stable_loss,marker='x',s=80,label=f'Naive nonfinite, y={label}')
    ax.set(xlabel='Linear predictor (logit)',ylabel='Bernoulli negative log likelihood'); ax.legend(); fig.tight_layout(); fig.savefig(out/'logistic_stability.png',dpi=160); plt.close(fig)
    scale=StandardScaler().fit(X); A,B=scale.transform(X),scale.transform(T); rows=[]
    for rep in range(args.repeats):
        vals={}
        for fused in ([False,True] if rep%2==0 else [True,False]):
            t=perf_counter(); model=StableLogistic(C=np.inf,fused=fused).fit(A,y); sec=perf_counter()-t; p=model.predict_proba(B)[:,1]
            vals[fused]=(dict(repeat=rep+1,method='fused' if fused else 'separate',seconds=sec,auc=roc_auc_score(z,p)),p)
        for fused,(r,p) in vals.items(): r['max_probability_difference']=float(np.max(np.abs(p-vals[False][1]))); rows.append(r)
    save(rows,out,'logistic_fused_runs')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default=ROOT/'data/raw/Bank Customer Churn Prediction.csv'); p.add_argument('--synthetic',action='store_true'); p.add_argument('--repeats',type=int,default=3); p.add_argument('--jobs',type=int,default=2); p.add_argument('--kernel-mib',type=float,default=512); p.add_argument('--output',default=ROOT/'results/extra'); p.add_argument('--only',choices=['all','svm','scale','memory','stability'],default='all'); args=p.parse_args()
    if args.repeats<1 or args.jobs<1 or args.kernel_mib<=0: p.error('Positive repeats, jobs and kernel budget required')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); X,T,y,z=load_data(args)
    with threadpool_limits(limits=1):
        (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,cpu=platform.processor(),logical_cpus=psutil.cpu_count(),repeats=args.repeats,jobs=args.jobs,kernel_mib=args.kernel_mib,n_train=len(X),n_test=len(T),synthetic=args.synthetic,threadpools=threadpool_info()),indent=2))
        for name,fn in [('stability',stability_experiment),('scale',knn_scale),('memory',memory_experiment),('svm',svm_experiment)]:
            if args.only in ('all',name):
                (out/f'environment_{name}.json').write_text((out/'environment.json').read_text())
                fn(X,T,y,z,args,out)
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    mp.freeze_support(); main()
