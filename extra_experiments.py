"""Command-line driver for the existing supplementary benchmarks."""
import argparse
import json
import multiprocessing as mp
import platform
from pathlib import Path
import numpy as np
import psutil
import sklearn
import scipy
from threadpoolctl import threadpool_limits, threadpool_info
from demo import ROOT

from optimization.experiment_common import load_data
from optimization.experiment_svm import svm_experiment
from optimization.experiment_knn import knn_scale, memory_experiment
from optimization.experiment_logistic import stability_experiment

def main():
    """Parse options, record environment metadata and dispatch the selected benchmark."""
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=ROOT / 'data/raw/Bank Customer Churn Prediction.csv')
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--kernel-mib', type=float, default=512)
    p.add_argument('--output', default=ROOT / 'results/extra')
    p.add_argument('--only', choices=['all', 'svm', 'scale', 'memory', 'stability'], default='all')
    args = p.parse_args()
    if args.repeats < 1 or args.jobs < 1 or args.kernel_mib <= 0:
        p.error('Positive repeats, jobs and kernel budget required')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    X, X_test, y, y_test = load_data(args)
    with threadpool_limits(limits=1):
        (out / 'environment.json').write_text(json.dumps(dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, cpu=platform.processor(), logical_cpus=psutil.cpu_count(), repeats=args.repeats, jobs=args.jobs, kernel_mib=args.kernel_mib, n_train=len(X), n_test=len(X_test), synthetic=args.synthetic, threadpools=threadpool_info()), indent=2))
        for name, experiment in [('stability', stability_experiment), ('scale', knn_scale), ('memory', memory_experiment), ('svm', svm_experiment)]:
            if args.only in ('all', name):
                (out / f'environment_{name}.json').write_text((out / 'environment.json').read_text())
                experiment(X, X_test, y, y_test, args, out)
    print(f'Completed: {out}', flush=True)

if __name__ == "__main__":
    mp.freeze_support()
    main()
