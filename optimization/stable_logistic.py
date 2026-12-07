import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

class StableLogistic(ClassifierMixin, BaseEstimator):
    """Binary logistic estimator with stable objective and optional fused gradient."""

    def __init__(self, C=1.0, fused=True):
        """Configure inverse regularization strength C and fused objective/gradient evaluation."""
        self.C = C
        self.fused = fused

    def fit(self, X, y):
        """Fit binary logistic regression with an unpenalized intercept and stable L-BFGS-B objective; return self."""
        X, y = check_X_y(X, y, dtype=np.float64)
        if np.isnan(self.C) or self.C <= 0 or (not np.array_equal(np.unique(y), [0, 1])):
            raise ValueError('Positive C and binary labels required')
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        def objective_and_gradient(parameters):
            """Evaluate penalized negative log likelihood and analytical gradient at the supplied parameters."""
            logits = X @ parameters[:-1] + parameters[-1]
            residuals = expit(logits) - y
            return (np.sum(np.logaddexp(0, (1 - 2 * y) * logits)) + np.dot(parameters[:-1], parameters[:-1]) / (2 * self.C), np.r_[X.T @ residuals + parameters[:-1] / self.C, residuals.sum()])
        solver_options = dict(method='L-BFGS-B', options={'gtol': 1e-07, 'ftol': 1e-13, 'maxiter': 1000})
        initial_parameters = np.zeros(X.shape[1] + 1)
        result = minimize(objective_and_gradient, initial_parameters, jac=True, **solver_options) if self.fused else minimize(lambda parameters: objective_and_gradient(parameters)[0], initial_parameters, jac=lambda parameters: objective_and_gradient(parameters)[1], **solver_options)
        if not result.success:
            raise RuntimeError(result.message)
        self.coef_ = result.x[:-1][None, :]
        self.intercept_ = result.x[-1:]
        return self

    def predict_proba(self, X):
        """Return probabilities for classes zero and one."""
        check_is_fitted(self, 'coef_')
        X = check_array(X)
        positive_probability = expit(X @ self.coef_[0] + self.intercept_[0])
        return np.c_[1 - positive_probability, positive_probability]

    def predict(self, X):
        """Classify using a probability threshold of one half."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
