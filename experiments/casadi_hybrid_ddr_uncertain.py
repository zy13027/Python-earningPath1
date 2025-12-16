import casadi as ca
from models.casadi_hybrid_ddr import hybrid_ddr_dynamics


def hybrid_ddr_uncertain_dynamics(x, u, dt, nn_params, w):
    """
    w: additive disturbance
    """
    return hybrid_ddr_dynamics(x, u, dt, nn_params) + w