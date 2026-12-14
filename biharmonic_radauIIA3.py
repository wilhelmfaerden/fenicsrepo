from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl

# ----------------------------------------------------------------------
# Mesh
# ----------------------------------------------------------------------
n = 32  # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

# ----------------------------------------------------------------------
# 2-stage Radau IIA time stepping solver
# for the linear biharmonic test (mixed formulation)
# ----------------------------------------------------------------------
def solve_biharmonic_radau2(num_time_steps: int, endtime: float):
    P1 = element("Lagrange", msh.basix_cell(), 1)

    # Main mixed space for current solution (phi, mu)
    V = fem.functionspace(msh, mixed_element([P1, P1]))

    # Stage space: (phi1, mu1, phi2, mu2)
    V_stage = fem.functionspace(msh, mixed_element([P1, P1, P1, P1]))

    # Current and old solutions
    xi = fem.Function(V)      # (phi^{n}, mu^{n}) / (phi^{n+1}, mu^{n+1})
    xi_old = fem.Function(V)  # (phi^{n}, mu^{n})

    # Stage unknowns
    Y = fem.Function(V_stage)  # (phi1, mu1, phi2, mu2)

    # Split for UFL
    phi, mu = ufl.split(xi)
    phi_old, mu_old = ufl.split(xi_old)

    phi1, mu1, phi2, mu2 = ufl.split(Y)
    v1, w1, v2, w2 = ufl.TestFunctions(V_stage)

    V_phi, dofs_phi = V.sub(0).collapse()
    V_mu, dofs_mu = V.sub(1).collapse()
    phi_exact_P1 = fem.Function(V_phi)

    dt = endtime / num_time_steps
    t = 0.0
    dtm = fem.Constant(msh, ScalarType(dt))

    # Initial condition for phi; mu is determined by constraint
    phi0 = lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])
    xi.sub(0).interpolate(phi0)
    xi.x.scatter_forward()
    xi_old.x.array[:] = xi.x.array
    xi_old.x.scatter_forward()

    # 2-stage Radau IIA coefficients (order 3)
    a11 = ScalarType(5.0 / 12.0)
    a12 = ScalarType(-1.0 / 12.0)
    a21 = ScalarType(3.0 / 4.0)
    a22 = ScalarType(1.0 / 4.0)
    # b1 = 3/4, b2 = 1/4, but we use stiffly accurate property: Y_2 = y^{n+1}

    # Stage 1: phi-equation
    F_phi1 = (
        (phi1 - phi_old) * v1 * ufl.dx
        - dtm * (
            a11 * ufl.dot(ufl.grad(mu1), ufl.grad(v1))
            + a12 * ufl.dot(ufl.grad(mu2), ufl.grad(v1))
        ) * ufl.dx
    )
    # Stage 2: phi-equation
    F_phi2 = (
        (phi2 - phi_old) * v2 * ufl.dx
        - dtm * (
            a21 * ufl.dot(ufl.grad(mu1), ufl.grad(v2))
            + a22 * ufl.dot(ufl.grad(mu2), ufl.grad(v2))
        ) * ufl.dx
    )
    # Stage constraints: mu_i + Δ phi_i = 0 (same structure as original F_mu)
    F_mu1 = (mu1 * w1 + ufl.dot(ufl.grad(phi1), ufl.grad(w1))) * ufl.dx
    F_mu2 = (mu2 * w2 + ufl.dot(ufl.grad(phi2), ufl.grad(w2))) * ufl.dx

    F_radau = F_phi1 + F_phi2 + F_mu1 + F_mu2

    problem = NonlinearProblem(
        F_radau,
        Y,
        petsc_options_prefix="radau2_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "none",
            "snes_stol": 1e-8,
            "snes_atol": 0,
            "snes_rtol": 0,
            "snes_max_it": 50,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
        },
    )

    # Dof indices for stage 2 components
    V_stage_phi2, dofs_phi2 = V_stage.sub(2).collapse()
    V_stage_mu2, dofs_mu2 = V_stage.sub(3).collapse()

    # Time loop
    for _ in range(num_time_steps):
        t += dt
        dtm.value = ScalarType(dt)

        # Set xi_old = current xi
        xi_old.x.array[:] = xi.x.array
        xi_old.x.scatter_forward()

        # Optional: initialise stages with xi_old to help Newton
        # (phi1,mu1,phi2,mu2) ≈ (phi_old,mu_old)
        Y.x.array[:] = 0.0
        # copy phi_old,mu_old into stage 1 and 2 (same values)
        Y.x.array[dofs_phi2] = xi.x.array[dofs_phi]  # quick reuse for initial guess
        Y.x.array[dofs_mu2] = xi.x.array[dofs_mu]

        # Solve for stages
        solution = problem.solve()
        Y.x.array[:] = solution.x.array
        Y.x.scatter_forward()

        # Extract stage 2 as new step solution (stiffly accurate)
        xi.x.array[dofs_phi] = Y.x.array[dofs_phi2]
        xi.x.array[dofs_mu]  = Y.x.array[dofs_mu2]
        xi.x.scatter_forward()


    # Exact solution at final time:
    # eigenvalue of Δ² on cos(pi x)cos(pi y is 4*pi^4, giving factor exp(-4*pi^4 t)
    phi_exact_P1.interpolate(
        lambda x, t=t: np.exp(-4 * (np.pi ** 4) * t)
        * np.cos(np.pi * x[0]) * np.cos(np.pi * x[1])
    )

    # Extract phi_h in scalar space
    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    return phi_h, phi_exact_P1


# ----------------------------------------------------------------------
# Convergence driver (Richardson: compare dt vs dt/2)
# ----------------------------------------------------------------------
t_end = 0.01                            # final time
timesteps = [1, 2, 4, 8, 16, 32, 64]    # time steps for convergence test

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Time-convergence study for the biharmonic test using 2-stage Radau IIA.")
    parser.add_argument("--endtime", type=float, default=t_end,
                        help="Final time for the convergence test.")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=timesteps,
        help="Number of time steps to test.",
    )
    args = parser.parse_args()

    dt_values = []
    errors = []

    for num_time_steps in args.steps:
        dt = args.endtime / num_time_steps

        # Solve with dt
        phi, _ = solve_biharmonic_radau2(num_time_steps, args.endtime)
        # Solve with dt/2
        phi_half, _ = solve_biharmonic_radau2(num_time_steps * 2, args.endtime)

        # Richardson error: difference between coarse and fine solutions
        error = np.sqrt(
            fem.assemble_scalar(
                fem.form((phi - phi_half) ** 2 * ufl.dx)
            )
        )
        dt_values.append(dt)
        errors.append(error)
        print(f"steps={num_time_steps:4d}  dt={dt:.6e}  L2err={error:.6e}")

    if len(errors) > 1:
        print("Observed orders (Richardson):")
        for i in range(len(errors) - 1):
            order = np.log(errors[i] / errors[i + 1]) / np.log(
                dt_values[i] / dt_values[i + 1]
            )
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")


if __name__ == "__main__":
    main()
