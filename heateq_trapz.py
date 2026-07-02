from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
#from collocationNodes import compute_A_from_nodes


n = 32 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

def solve_biharmonic_sdc(num_time_steps: int, sweeps: int, endtime: float):
    # Heat equation in scalar space (P1)
    P1 = element("Lagrange", msh.basix_cell(), 1)
    V = fem.functionspace(msh, P1)

    phi = fem.Function(V)
    phi_old = fem.Function(V)
    v = ufl.TestFunction(V)

    phi_exact_P1 = fem.Function(V)

    dt = endtime / num_time_steps
    t = 0.0
    dtm = fem.Constant(msh, ScalarType(dt))

    # Initial condition
    phi0 = lambda x: (np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))
    phi.interpolate(phi0)
    phi.x.scatter_forward()
    phi_old.x.array[:] = phi.x.array
    phi_old.x.scatter_forward()

    # Trapezoidal rule (Crank–Nicolson) for heat equation:
    #
    # (phi^{n+1}, v) + dt/2 (∇phi^{n+1}, ∇v)
    # = (phi^n, v) - dt/2 (∇phi^n, ∇v)
    #
    F = (
        (phi * v + (dtm / 2.0) * ufl.dot(ufl.grad(phi), ufl.grad(v))) * ufl.dx
        - (phi_old * v - (dtm / 2.0) * ufl.dot(ufl.grad(phi_old), ufl.grad(v))) * ufl.dx
    )

    problem = NonlinearProblem(
        F,
        phi,
        petsc_options_prefix="trap_",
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

    for _ in range(num_time_steps):
        t += dt
        dtm.value = ScalarType(dt)

        phi_old.x.array[:] = phi.x.array
        phi_old.x.scatter_forward()

        phi_sol = problem.solve()
        phi.x.array[:] = phi_sol.x.array
        phi.x.scatter_forward()

    # Exact solution for heat equation:
    # phi(x, y, t) = exp(-2*pi^2*t) cos(pi x) cos(pi y)
    phi_exact_P1.interpolate(
        lambda x, t=t: np.exp(-2.0 * (np.pi ** 2) * t)
        * (np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))
    )
    phi_exact_P1.x.scatter_forward()

    return phi, phi_exact_P1


N_sweeps = 2                            # number of SDC correction sweeps (unused now)
t_end = 0.01                            # final time
timesteps = [1, 2, 4, 8, 16, 32, 64]    # add/remove powers of 2 to this list for longer/shorter convergence tests

def main() -> None:
    parser = argparse.ArgumentParser(description="Time-convergence study for the heat equation (trapezoidal).")
    parser.add_argument("--sweeps", type=int, default=N_sweeps+1, help="Dummy argument (kept for compatibility).")
    parser.add_argument("--endtime", type=float, default=t_end, help="Final time for the convergence test.")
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

        phi, phi_exact = solve_biharmonic_sdc(num_time_steps, args.sweeps, args.endtime)
        phi_half, phi_exact_half = solve_biharmonic_sdc(num_time_steps*2, args.sweeps, args.endtime)

        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_half)**2 * ufl.dx)))
        dt_values.append(dt)
        errors.append(error)
        print(f"steps={num_time_steps:4d}  dt={dt:.6e}  L2err={error:.6e}")

    if len(errors) > 1:
        print(f"Observed orders for {N_sweeps} corr. sweeps:")
        for i in range(len(errors) - 1):
            order = np.log(errors[i] / errors[i + 1]) / np.log(dt_values[i] / dt_values[i + 1])
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")


if __name__ == "__main__":
    main()
