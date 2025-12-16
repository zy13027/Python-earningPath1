import numpy as np
import matplotlib.pyplot as plt

from models.ddr import DDRModel
from controllers.pid import PIDController
from simulation.simulator import simulate


def circle_reference(t, radius=5.0, omega=0.2):
    x = radius * np.cos(omega * t)
    y = radius * np.sin(omega * t)
    return np.array([x, y])


def main():
    model = DDRModel()
    controller = PIDController(kp=2.0, ki=0.0, kd=0.5)

    x0 = np.array([5.0, 0.0, 0.0])

    traj = simulate(
        model=model,
        controller=controller,
        x0=x0,
        reference_fn=circle_reference,
        dt=0.05,
        steps=400
    )

    plt.plot(traj[:, 0], traj[:, 1], label="robot")
    plt.axis("equal")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()