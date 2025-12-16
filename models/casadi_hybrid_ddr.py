import casadi as ca
from models.casadi_residual import casadi_residual_nn


def hybrid_ddr_dynamics(x, u, dt, nn_params):
    """
    x = [x, y, theta]
    u = [v, omega]
    """

    # Physics model
    px = x[0] + u[0] * ca.cos(x[2]) * dt
    py = x[1] + u[0] * ca.sin(x[2]) * dt
    ptheta = x[2] + u[1] * dt

    x_physics = ca.vertcat(px, py, ptheta)

    # Learned residual
    residual = casadi_residual_nn(x, u, nn_params)

    return x_physics + residual