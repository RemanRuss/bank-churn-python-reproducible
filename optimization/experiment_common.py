"""Shared data loading and output helpers for supplementary experiments."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from demo import clean_churn_data, split_and_impute


def save(rows, out, name):
    """Write experiment records to a CSV in the chosen output directory."""
    pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)

def bar(results, out, name, x, y, ylabel, reference=None):
    """Plot a labeled bar chart and optionally mark a reference value."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(results[x], results[y])
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis='x', rotation=15)
    ax.margins(y=0.18)
    if reference is not None:
        ax.axhline(reference, linestyle='--', color='gray')
    fig.tight_layout()
    fig.savefig(out / f'{name}.png', dpi=160)
    plt.close(fig)

def load_data(args):
    """Read the real bank dataset or the existing optional synthetic dataset; return train/test arrays."""
    if args.synthetic:
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=1000, n_features=8, n_informative=5, random_state=123)
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)
    a, b, _ = split_and_impute(clean_churn_data(pd.read_csv(args.data)))
    return (a.drop(columns='churn').to_numpy(), b.drop(columns='churn').to_numpy(), a.churn.to_numpy(), b.churn.to_numpy())
