import numpy as np
from src.api.risk_api import sri_eval_exact, sri_eval_bounds
def test_bounds_degenerate():
    x = np.array([0.0, 1.0, -0.5, 0.3])
    b = sri_eval_bounds(x, eta=0.2, tol=1e-8)
    assert b.lb <= b.ub
def test_exact_runs():
    x = np.array([0.0, 1.0, -0.5, 0.3])
    val = sri_eval_exact(x, eta=0.2, tol=1e-8)
    assert np.isfinite(val)
