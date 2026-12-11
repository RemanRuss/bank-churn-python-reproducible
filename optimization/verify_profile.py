"""Verify the saved profiling evidence without rerunning model fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(output):
    """Check each representative run, phase partition and predictive agreement."""
    runs = pd.read_csv(output / 'profile_runs.csv')
    summary = pd.read_csv(output / 'profile_summary.csv')
    breakdown = pd.read_csv(output / 'profile_breakdown.csv')
    assert set(summary.method) == {'original', 'cached'} and len(summary) == 2
    assert (runs.max_probability_difference <= 1e-12).all()
    assert runs.best_k.nunique() == 1
    assert np.allclose(runs.cv_auc, runs.cv_auc.iloc[0], atol=1e-12, rtol=0)
    assert np.allclose(runs.test_auc, runs.test_auc.iloc[0], atol=1e-12, rtol=0)
    for row in summary.itertuples(index=False):
        phases = breakdown[breakdown.method == row.method].set_index('phase')
        assert np.isclose(phases.seconds.sum(), row.profiled_seconds, rtol=1e-8)
        assert np.isclose(phases.share_percent.sum(), 100, rtol=1e-8)
        assert phases.loc['ROC AUC scoring', 'calls'] == 50
        assert row.query_path_calls == (50 if row.method == 'original' else 5)
        assert phases.loc['Scaler fit', 'calls'] == (51 if row.method == 'original' else 6)
    print('Profiling evidence verified: phase totals, query counts, scoring counts and predictive agreement.')


def main():
    """Validate the reference output or a newly generated profile directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/profiling_reference')
    verify(parser.parse_args().output)


if __name__ == '__main__':
    main()
