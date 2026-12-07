"""Regenerate comparison charts from the archived benchmark without retiming."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Read the historical tables and plot speedups with the correct baselines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduction/figures')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / 'results/final/benchmark.csv')
    times = table.pivot(index='model', columns='method', values='seconds')
    speedup = times.original / times.optimized
    svm = pd.read_csv(ROOT / 'results/extra/svm_summary.csv').set_index('method')
    speedup.loc['SVM'] = svm.loc['parallel_grid', 'speedup']
    ax = speedup.plot.bar(rot=15, figsize=(8, 4.5))
    ax.axhline(1, linestyle='--', color='gray')
    ax.set_ylabel('Speedup vs serial baseline')
    ax.set_title('Archived Windows benchmark (SVM: parallel grid)')
    ax.figure.tight_layout()
    ax.figure.savefig(args.output / 'speedup.png', dpi=160)
    plt.close(ax.figure)


if __name__ == '__main__':
    main()
