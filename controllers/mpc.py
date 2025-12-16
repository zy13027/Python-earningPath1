import casadi as ca
import numpy as np

from models.casadi_hybrid_ddr import hybrid_ddr_dynamics


class MPCController:
    def __init__(
            self,
            horizon,
            dt,
            Q,
            R,
            u_min,
            u_max,
            nn_params
    ):
        self.N = horizon
        self.dt = dt
        self.Q = Q
        self.R = R
        self.u_min = u_min
        self.u_max = u_max
        self.nn_params = nn_params

        self._build_solver()

    def _build_solver(self):
        nx = 3
        nu = 2

        X = ca.SX.sym("X", nx, self.N + 1)
        U = ca.SX.sym("U", nu, self.N)

        X0 = ca.SX.sym("X0", nx)
        X_ref = ca.SX.sym("Xref", nx)

        cost = 0
        constraints = []

        constraints.append(X[:, 0] - X0)

        for k in range(self.N):
            x_k = X[:, k]
            u_k = U[:, k]

            x_next = hybrid_ddr_dynamics(
                x_k, u_k, self.dt, self.nn_params
            )

            constraints.append(X[:, k + 1] - x_next)

            state_error = x_k - X_ref
            cost += ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([u_k.T, self.R, u_k])

        opt_vars = ca.vertcat(
            ca.reshape(X, -1, 1),
            ca.reshape(U, -1, 1)
        )

        nlp = {
            "x": opt_vars,
            "f": cost,
            "g": ca.vertcat(*constraints),
            "p": ca.vertcat(X0, X_ref),
        }

        opts = {"ipopt.print_level": 0}
        self.solver = ca.nlpsol("solver", "ipopt", nlp, opts)

        self.nx = nx
        self.nu = nu
        self.X = X
        self.U = U

    def solve(self, x0, x_ref):
        p = np.concatenate([x0, x_ref])

        sol = self.solver(
            p=p,
            lbg=0,
            ubg=0
        )

        w_opt = sol["x"].full().flatten()

        offset = self.nx * (self.N + 1)
        u0 = w_opt[offset : offset + self.nu]

        return u0