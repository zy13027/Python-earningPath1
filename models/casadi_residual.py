import casadi as ca


def casadi_residual_nn(x, u, params):
    """
    x: ca.SX (state)
    u: ca.SX (control)
    params: list of (W, b)
    """

    z = ca.vertcat(x, u)

    for i, (W, b) in enumerate(params):
        z = W @ z + b
        if i < len(params) - 1:
            z = ca.fmax(z, 0.0)  # ReLU

    return z