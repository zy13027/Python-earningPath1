import numpy as np


def collect_data(
        true_model,
        nominal_model,
        controller,
        x0,
        dt,
        steps
):
    data = []

    state = x0.copy()

    for _ in range(steps):
        control = controller(state)
        next_true = true_model.step(state, control, dt)
        next_nominal = nominal_model.step(state, control, dt)

        residual = next_true - next_nominal

        data.append((state, control, residual))
        state = next_true

    return data