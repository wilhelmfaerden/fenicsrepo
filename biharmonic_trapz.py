from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem, LinearProblem
from basix.ufl import element, mixed_element
import ufl

# Mesh grid
n = 32  # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

# Crank-Nicolson solver function
def solve_biharmonic_trapezoidal(num_time_steps: int, endtime: float):
    # MFEM space
    P1 = element("Lagrange", msh.basix_cell(), 1)
    V = fem.functionspace(msh, mixed_element([P1, P1]))

    xi = fem.Function(V)      # current solution (phi, mu)
    xi_old = fem.Function(V)  # previous time step solution

    phi, mu = ufl.split(xi)
    v, w = ufl.TestFunctions(V)

    V_phi, dofs_phi = V.sub(0).collapse()
    V_mu,  dofs_mu  = V.sub(1).collapse()
    phi_exact_P1 = fem.Function(V_phi)

    dt = endtime / num_time_steps
    t  = 0.0
    dtm = fem.Constant(msh, ScalarType(dt))

    # Initial conditions
    phi0 = lambda x: np.cos(2*np.pi * x[0]) * np.cos(2*np.pi * x[1])
    mu0 = lambda x: 8*(np.pi**4)*np.cos(2*np.pi * x[0]) * np.cos(2*np.pi * x[1])
    xi.sub(0).interpolate(phi0)
    xi.sub(1).interpolate(mu0)
    xi.x.scatter_forward()

    # Initialise xi_old = xi0
    xi_old.x.array[:] = xi.x.array
    xi_old.x.scatter_forward()

    # Implicit Euler problem
    phi_old, mu_old = ufl.split(xi_old)

    F_euler_phi = (
        (phi * v - phi_old * v) * ufl.dx
        - dtm * ufl.dot(ufl.grad(mu), ufl.grad(v)) * ufl.dx
    )
    F_euler_mu = (mu * w + ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
    F_euler = F_euler_phi + F_euler_mu

    euler_problem = NonlinearProblem(
        F_euler,
        xi,
        petsc_options_prefix="eulerprestep",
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

    # Perform the Euler start step (only if we have at least 1 step)
    if num_time_steps >= 1:
        t += dt
        dtm.value = ScalarType(dt)

        # solve for xi^1
        sol1 = euler_problem.solve()
        xi.x.array[:] = sol1.x.array
        xi.x.scatter_forward()



    F_phi = (
        (phi * v - phi_old * v) * ufl.dx
        - (dtm / 2.0) * ufl.dot(ufl.grad(mu), ufl.grad(v)) * ufl.dx
        - (dtm / 2.0) * ufl.dot(ufl.grad(mu_old), ufl.grad(v)) * ufl.dx
    )
    F_mu = (mu * w + ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
    F = F_phi + F_mu

    cn_problem = NonlinearProblem(
        F,
        xi,
        petsc_options_prefix="CN",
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

    # Time loop: we have already done the first step with Euler, so range(1,...)
    for step in range(1, num_time_steps):
        t += dt
        dtm.value = ScalarType(dt)

        # make xi_old = xi^n
        xi_old.x.array[:] = xi.x.array
        xi_old.x.scatter_forward()

        # Solve CN step for xi^{n+1}
        solution = cn_problem.solve()
        xi.x.array[:] = solution.x.array
        xi.x.scatter_forward()

    # Exact solution at final time:
    phi_exact_P1.interpolate(lambda x, t=t: np.exp(-4 * (np.pi ** 4) * t)* np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))

    # Get solution for phi
    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    return phi_h, phi_exact_P1


# Convergence test
t_end = 0.0001
timesteps = [1, 2, 4, 8, 16, 32, 64]

def main() -> None:
    parser = argparse.ArgumentParser(description="Time-convergence study for the biharmonic test using trapezoidal rule with DAE-aware start.")
    parser.add_argument("--endtime", type=float, default=t_end,help="Final time for the convergence test.")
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
        phi, _ = solve_biharmonic_trapezoidal(num_time_steps, args.endtime)
        # Solve with dt/2
        phi_half, _ = solve_biharmonic_trapezoidal(num_time_steps * 2, args.endtime)

        # Richardson error
        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_half) ** 2 * ufl.dx)))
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
