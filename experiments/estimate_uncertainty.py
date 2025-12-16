import numpy as np


def estimate_residual_bounds(data):
    """
    data: list of (state, control, residual_error)
    """
    residuals = np.array([d[2] for d in data])
    w_max = np.max(np.abs(residuals), axis=0)
    return w_max