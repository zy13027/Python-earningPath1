import torch
import torch.optim as optim
import numpy as np

from models.learned_residual import ResidualDynamicsNN


def train_residual_model(data, state_dim, control_dim, epochs=50):
    model = ResidualDynamicsNN(state_dim, control_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    states = torch.tensor(
        np.array([d[0] for d in data]), dtype=torch.float32
    )
    controls = torch.tensor(
        np.array([d[1] for d in data]), dtype=torch.float32
    )
    residuals = torch.tensor(
        np.array([d[2] for d in data]), dtype=torch.float32
    )

    for epoch in range(epochs):
        pred = model(states, controls)
        loss = loss_fn(pred, residuals)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, loss = {loss.item():.4e}")

    return model