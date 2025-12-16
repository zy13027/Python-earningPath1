import numpy as np


class DDRModel:
    """
    Differential Drive Robot (kinematic model)
    State: [x, y, theta]
    Control: [v, omega]
    """

    def __init__(self):
        self.state_dim = 3
        self.control_dim = 2

    def step(
            self,
            state: np.ndarray,
            control: np.ndarray,
            dt: float
    ) -> np.ndarray:
        x, y, theta = state
        v, omega = control

        dx = v * np.cos(theta)
        dy = v * np.sin(theta)
        dtheta = omega

        next_state = state + np.array([dx, dy, dtheta]) * dt
        return next_state