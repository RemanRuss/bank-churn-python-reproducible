"""Stable and intentionally naive Bernoulli loss for comparison."""
import numpy as np
from scipy.special import expit

def naive_nll(z, y):
    """Compute Bernoulli loss using the intentionally unstable probability formula."""
    p = 1.0 / (1.0 + np.exp(-z))
    return -y * np.log(p) - (1 - y) * np.log(1 - p)

def stable_nll(z, y):
    """Compute Bernoulli negative log likelihood using logaddexp."""
    return np.logaddexp(0, (1 - 2 * y) * z)

def stable_residual(z, y):
    """Return the derivative of Bernoulli loss with respect to the logit."""
    return expit(z) - y
