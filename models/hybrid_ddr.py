import numpy as np
import torch

from models.ddr import DDRModel


class HybridDDRModel:
    """
    x_{k+1} = f_physics(x, u) + f_learned(x, u)
    """

    def __init__(
            self,
            physics_model: DDRModel,
            residual_model,
            device="cpu"
    ):
        self.physics_model = physics_model
        self.residual_model = residual_model
        self.device = device

    def step(self, state, control, dt):
        # physics prediction
        next_state_physics = self.physics_model.step(
            state, control, dt
        )

        # learned residual
        state_t = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        control_t = torch.tensor(
            control, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            residual = self.residual_model(
                state_t, control_t
            ).cpu().numpy().squeeze(0)

        return next_state_physics + residual