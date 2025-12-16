import torch
import torch.nn as nn


class ResidualDynamicsNN(nn.Module):
    """
    Learn residual dynamics:
    Δx = f_theta(x, u)
    """

    def __init__(self, state_dim, control_dim, hidden_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim + control_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

    def forward(self, state, control):
        """
        state:  (batch, state_dim)
        control:(batch, control_dim)
        """
        x = torch.cat([state, control], dim=-1)
        return self.net(x)