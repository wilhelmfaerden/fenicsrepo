from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem, LinearProblem
from basix.ufl import element, mixed_element
import ufl
import sympy as sp

# Mesh grid
n = 512 # Mesh resolution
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
    P2 = element("Lagrange", msh.basix_cell(), 2)
    V = fem.functionspace(msh, mixed_element([P1, P1]))

    xi = fem.Function(V)      # current solution (phi, mu)
    xi_old = fem.Function(V)  # previous time step solution

    phi, mu = ufl.split(xi)
    phi_old, mu_old = ufl.split(xi_old)
    v, w = ufl.TestFunctions(V)
    
    V_phi, dofs_phi = V.sub(0).collapse()
    V_mu,  dofs_mu  = V.sub(1).collapse()
    phi_exact_P1 = fem.Function(V_phi)
    mu0_nonlin = fem.Function(V_mu)

    dt = endtime / num_time_steps
    t  = 0.0
    dtm = fem.Constant(msh, ScalarType(dt))

    # Construct consistent phi0 and mu0
    #phi0 = fem.Function(V_phi)
    #phi0.interpolate(lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))

    mu_trial = ufl.TrialFunction(V_mu)
    w_test   = ufl.TestFunction(V_mu)
    phi_trial = ufl.TrialFunction(V_phi)
    v_test   = ufl.TestFunction(V_phi)

    x_sp, y_sp, t_sp = sp.symbols(['x[0]', 'x[1]', 't'])    
    kappa = 1/1024
    phi_exact_sp = sp.cos(sp.pi* x_sp) * sp.cos(sp.pi*y_sp) #* sp.exp(-64*sp.pi*sp.pi*sp.pi*sp.pi*t_sp*kappa)    
    phi_exact_f = sp.lambdify((x_sp, y_sp, t_sp), phi_exact_sp, "numpy")
    mu_exact_sp = sp.diff(phi_exact_sp, x_sp, 2) + sp.diff(phi_exact_sp, y_sp, 2)
    mu_exact_f = sp.lambdify((x_sp, y_sp, t_sp), mu_exact_sp, "numpy")

    t0 = 0.0
    xi_old.sub(0).interpolate(lambda x, t=t0: phi_exact_f(x[0], x[1], t))
    #xi.sub(1).interpolate(lambda x, t=t0: mu_exact_f(x[0], x[1], t))
    xi_old.x.scatter_forward()

    """
    x_coord = ufl.SpatialCoordinate(msh)
    a_phi0 = phi_trial * v_test * ufl.dx
    L_phi0 = ufl.cos(2*np.pi * x_coord[0]) * ufl.cos(2*np.pi * x_coord[1]) * v_test * ufl.dx

    phi0_problem = LinearProblem(
        a_phi0, L_phi0, petsc_options_prefix="phi_init",
        petsc_options={
            "ksp_type": "preonly", 
            "pc_type": "lu",   
        }
    )

    phi0 = fem.Function(V_phi)
    phi0 = phi0_problem.solve()
    
    a = (mu_trial * w_test) * ufl.dx
    L = - ufl.dot(ufl.grad(phi0), ufl.grad(w_test)) * ufl.dx

    mu0_problem = LinearProblem(
        a, L, petsc_options_prefix="muinit",
        petsc_options={
            "ksp_type": "preonly", 
            "pc_type": "lu",   
        }
    )

    F_mu0 = (mu0_nonlin * w_test) * ufl.dx + ufl.dot(ufl.grad(phi0), ufl.grad(w_test)) * ufl.dx

    mu0_problem_nonlinear = NonlinearProblem(
        F_mu0,
        mu0_nonlin,
        petsc_options_prefix="muinitnonlin",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "none",
            "snes_stol": 1e-3,
            "snes_atol": 0,
            "snes_rtol": 0,
            "snes_max_it": 50,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
        },
    )

    
    mu0 = mu0_problem_nonlinear.solve()

    # Initial conditions
    xi.sub(0).interpolate(phi0)
    xi.sub(1).interpolate(mu0)
    xi.x.scatter_forward()
    
    """
    F_0 = (phi - phi_old)*v*ufl.dx + (-mu * w) * ufl.dx + ufl.dot(ufl.grad(phi_old), ufl.grad(w)) * ufl.dx

    xi0_problem_nonlinear = NonlinearProblem(
        F_0,
        xi,
        petsc_options_prefix="xiinitnonlin",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "none",
            "snes_stol": 1e-8,
            "snes_atol": 0,
            "snes_rtol": 0,
            "snes_max_it": 100,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
        },
    )
    
    xi.x.array[:] = xi0_problem_nonlinear.solve().x.array
    xi.x.scatter_forward()
    

    F_phi = (
        (phi * v - phi_old * v) * ufl.dx
        - (dtm / 2.0) * ufl.dot(ufl.grad(-mu), ufl.grad(v)) * ufl.dx
        - (dtm / 2.0) * ufl.dot(ufl.grad(-mu_old), ufl.grad(v)) * ufl.dx
    )
    F_mu = (-mu * w + ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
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
    for step in range(num_time_steps):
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

    return xi, phi_h, phi_exact_P1


# Convergence test
t_end = 0.001
timesteps = [1, 2, 4, 8, 16, 32, 64, 128, 256]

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
        xi, phi, phi_exact = solve_biharmonic_trapezoidal(num_time_steps, args.endtime)
        # Solve with dt/2
        #xi_half, phi_half, phi_exact = solve_biharmonic_trapezoidal(num_time_steps * 2, args.endtime)

        # Richardson error
        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_exact) ** 2 * ufl.dx)))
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
