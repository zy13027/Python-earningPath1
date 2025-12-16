import casadi as ca
import numpy as np

from models.casadi_hybrid_ddr import hybrid_ddr_dynamics


class RobustMPCController:
    def __init__(
            self,
            horizon,
            dt,
            Q,
            R,
            x_min,
            x_max,
            u_min,
            u_max,
            w_max,
            nn_params
    ):
        self.N = horizon
        self.dt = dt
        self.Q = Q
        self.R = R
        self.x_min, self.x_max = self._tighten_x(
            x_min, x_max, w_max
        )
        self.u_min = u_min
        self.u_max = u_max
        self.nn_params = nn_params

        self._build_solver()

    def _tighten_x(self, x_min, x_max, w_max):
        inflation = self.N * w_max
        return x_min + inflation, x_max - inflation

    def _build_solver(self):
        nx = 3
        nu = 2

        X = ca.SX.sym("X", nx, self.N + 1)
        U = ca.SX.sym("U", nu, self.N)

        X0 = ca.SX.sym("X0", nx)
        Xref = ca.SX.sym("Xref", nx)

        cost = 0
        constraints = []

        constraints.append(X[:, 0] - X0)

        for k in range(self.N):
            xk = X[:, k]
            uk = U[:, k]

            x_next = hybrid_ddr_dynamics(
                xk, uk, self.dt, self.nn_params
            )

            constraints.append(X[:, k + 1] - x_next)

            cost += ca.mtimes(
                [(xk - Xref).T, self.Q, (xk - Xref)]
            )
            cost += ca.mtimes([uk.T, self.R, uk])

            # Tightened state constraints
            constraints.append(xk - self.x_min)
            constraints.append(self.x_max - xk)

            # Control constraints
            constraints.append(uk - self.u_min)
            constraints.append(self.u_max - uk)

        opt_vars = ca.vertcat(
            ca.reshape(X, -1, 1),
            ca.reshape(U, -1, 1)
        )

        g = ca.vertcat(*constraints)

        nlp = {
            "x": opt_vars,
            "f": cost,
            "g": g,
            "p": ca.vertcat(X0, Xref),
        }

        self.solver = ca.nlpsol(
            "solver", "ipopt", nlp,
            {"ipopt.print_level": 0}
        )

        self.nx = nx
        self.nu = nu

    def solve(self, x0, x_ref):
        sol = self.solver(
            p=np.concatenate([x0, x_ref]),
            lbg=0,
            ubg=0
        )

        w_opt = sol["x"].full().flatten()
        offset = self.nx * (self.N + 1)
        return w_opt[offset : offset + self.nu]