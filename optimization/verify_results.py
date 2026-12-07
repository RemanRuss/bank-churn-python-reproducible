"""Validate key historical report claims against saved real-data CSV outputs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Check report rounding, agreement of predictions and stability counts."""
    final = pd.read_csv(ROOT / 'results/final/benchmark.csv')
    extra = ROOT / 'results/extra'
    timings = final.pivot(index='model', columns='method', values='seconds')
    for model, expected in [('KNN', 9.81), ('Decision Tree', 1.38), ('Logistic Regression', .66)]:
        observed = timings.loc[model, 'original'] / timings.loc[model, 'optimized']
        assert round(observed, 2) == expected, (model, observed)
    svm = pd.read_csv(extra / 'svm_summary.csv').set_index('method')
    assert round(svm.loc['parallel_grid', 'speedup'], 2) == 1.71
    assert round(svm.loc['reused_kernel', 'speedup'], 2) == 1.67
    assert np.allclose(svm.max_decision_difference, 0, atol=1e-12)
    memory = pd.read_csv(extra / 'knn_memory.csv').set_index('method')
    reduction = 100 * (1 - memory.loc['batch_32', 'incremental_peak_mib'] / memory.loc['full', 'incremental_peak_mib'])
    assert round(reduction, 1) == 97.1
    stability = pd.read_csv(extra / 'logistic_stability.csv')
    assert len(stability) == 18 and (~stability.naive_finite).sum() == 8 and stability.stable_finite.all()
    print('Historical real-data report values match the saved CSV files.')


if __name__ == '__main__':
    main()
