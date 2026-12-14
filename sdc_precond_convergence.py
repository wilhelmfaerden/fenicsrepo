from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from collocationNodes import compute_A_from_nodes
import scipy as sp


n = 16 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

# Function space CH
P1 = element("Lagrange", msh.basix_cell(), 1)
P2 = element("Lagrange", msh.basix_cell(), 2)
P4 = element("Lagrange", msh.basix_cell(), 4)
P5 = element("Lagrange", msh.basix_cell(), 5)
P6 = element("Lagrange", msh.basix_cell(), 6)
V = fem.functionspace(msh, mixed_element([P6,P6]))

# Test functions CH
v, w = ufl.TestFunction(V)

# CH test functions
xi = fem.Function(V)
xi_old = fem.Function(V)
phi, mu = ufl.split(xi)
phi_old, mu_old = ufl.split(xi_old)
V_phi, dofs_phi = V.sub(0).collapse()
V_mu, dofs_mu = V.sub(1).collapse()
phi_exact_h = fem.Function(V_phi)

# Initial condition
phi0 = fem.Function(V_phi)
phi0.interpolate(lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))


def solve_biharmonic_sdc(num_time_steps: int, sweeps: int, endtime: float):
    dt = endtime / num_time_steps
    t = 0.0

    F_0 = (phi - phi0)*v*ufl.dx + (mu * w) * ufl.dx - ufl.dot(ufl.grad(phi), ufl.grad(w)) * ufl.dx

    xi0_problem_nonlinear = NonlinearProblem(
        F_0,
        xi,
        petsc_options_prefix="xiinitnonlin",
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

    xi.x.array[:] = xi0_problem_nonlinear.solve().x.array
    xi.x.scatter_forward()
    
    # SDC nodes 
    # Radau IIA
    #c_nodes = np.array([1/3, 1.0])                                         # Order 3
    #c_nodes = np.array([(4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0])         # Order 5
    c_nodes = np.array([0.0885879595, 0.4094668644, 0.7876594618, 1.0])     # Order 7

    # Lobato IIIA
    #c_nodes = np.array([0.0, 1/2, 1.0])                                         # Order 4
    #c_nodes = np.array([0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0])      # Order 6

    # Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
    Q = compute_A_from_nodes(c_nodes, nquad=8)
    M = len(c_nodes)
    dc_IE = np.diff(np.insert(c_nodes, 0, 0))
    dc_EE = np.append(np.diff(c_nodes), 0)

    # Precondtioner matrix Q_Delta

    # 'Standard' choices
    #Q_Delta = np.zeros((M,M))                          # No preconditioner ("Picard" in Bolten 2026)
    #Q_Delta = np.eye(M)                                # Identity
    #Q_Delta = np.diag(c_nodes)                         # Implicit Euler (parallel)
    #Q_Delta = np.tril(np.tile(dc_IE, (M,1)))           # Implicit Euler
    #Q_Delta = np.tril(np.tile(dc_EE, (M,1)), k=-1)     # Explicit Euler
    #Q_Delta = np.diag(Q)                               # Diagonal of Q as preconditioner
    Q_Delta = sp.linalg.lu(Q.T)[-1].T                  # LU preconditioner
    
    # Spectral radius minimizing (taken from Caklovic 2025 Appendix A)
    #Q_Delta = np.diag([0.17534868, 0.0619158, 0.1381934, 0.19617814])          # MIN  (Speck 2018) for order 7 Radau IIA
    #Q_Delta = np.diag([0.31987868, 0.08887606, 0.18123663, 0.23273925])        # MIN3 (Speck 2024) for order 7 Radau IIA
    #Q_Delta = np.diag(c_nodes/M)                                               # MIN-SR-NS
    #Q_Delta = np.diag([0.05363588, 0.18297728, 0.31493338, 0.38516736])        # MIN-SR-S for order 7 Radau IIA
    # MIN-SR-FLEX ?

    xi_new = [fem.Function(V) for _ in range(M)]
    xi_stages = [fem.Function(V) for _ in range(M)]

    # UFL stage expressions for phi and mu
    phi_s_curr, mu_s_curr = [], []
    phi_s_prev, mu_s_prev = [], []
    for j in range(M):
        phi_c, mu_c = ufl.split(xi_new[j])
        phi_p, mu_p = ufl.split(xi_stages[j])
        phi_s_curr.append(phi_c)
        mu_s_curr.append(mu_c)
        phi_s_prev.append(phi_p)
        mu_s_prev.append(mu_p)

    # UFL forms for f at previous sweep stages:
    F_stage_prev = [-ufl.dot(ufl.grad(mu_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M)]

    # Time-/stage-/sweep-dependent coefficients as Constants
    alpha_dt = fem.Constant(msh, ScalarType(0.0))
    gamma_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    delta_F = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]

    RHS_prelhs = sum(gamma_mu[j] * ufl.dot(ufl.grad(mu_s_curr[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS_prequad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS = RHS_prelhs + RHS_prequad

    F_phi = ((phi - phi_old)*v + alpha_dt*ufl.dot(ufl.grad(mu), ufl.grad(v)))*ufl.dx - RHS
    F_mu = (mu*w - ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
    F = F_phi + F_mu

    problem = NonlinearProblem(
        F,
        xi,
        petsc_options_prefix="sdc_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "none",
            "snes_stol": 1e-3,
            "snes_atol": 0,
            "snes_rtol": 0,
            "snes_max_it": 100,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
        },
    )



    for _ in range(num_time_steps):
        t += dt

        # Update 'old' solution (from previous timestep)
        xi_old.x.array[:] = xi.x.array
        xi_old.x.scatter_forward()

        # Initialise stage data for this timestep from xi_old
        for j in range(M):
            xi_new[j].x.array[:] = xi_old.x.array
            xi_new[j].x.scatter_forward()
            xi_stages[j].x.array[:] = xi_old.x.array
            xi_stages[j].x.scatter_forward()

        # SDC sweeps
        for k in range(sweeps):
            # Node iteration
            for m in range(M):
                if np.isclose(c_nodes[m], 0.0): # Skip singular Lobatto solve
                    xi_new[m].x.array[:] = xi_old.x.array
                    xi_new[m].x.scatter_forward()
                    continue
                
                alpha_dt.value = ScalarType(c_nodes[m]*dt)

                # Reset coefficients to zero
                for j in range(M):
                    gamma_mu[j].value = ScalarType(0.0)
                    delta_F[j].value = ScalarType(0.0)
                
                if k > 0:
                    # Applying Preconditioner Q_Delta
                    alpha_dt.value = ScalarType(dt * Q_Delta[m, m])
                    for j in range(m):
                        gamma_mu[j].value = ScalarType(dt * (-Q_Delta[m, j]))

                    # SDC correction: dt * ∑_j Q[m,j] * F_stage_prev[j]
                    for j in range(M):
                        delta_F[j].value = ScalarType(dt * (Q[m, j] - Q_Delta[m, j]))

                xi_new[m].x.array[:] = problem.solve().x.array
                xi_new[m].x.scatter_forward()

            # Update xi_stages at the end of sweep
            for j in range(M):
                xi_stages[j].x.array[:] = xi_new[j].x.array
                xi_stages[j].x.scatter_forward()

        # Update solution at the end of timestep
        xi.x.array[:] = xi_new[-1].x.array
        xi.x.scatter_forward()

    # Exact solution at final time
    phi_exact_h.interpolate(lambda x, t=t: np.exp(-4*(np.pi**4)*t) * (np.cos(np.pi*x[0]) * np.cos(np.pi * x[1])))

    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    return phi_h, phi_exact_h


N_sweeps = 5                           # number of SDC correction sweeps
t_end = 0.001                       # final time
timesteps = [1, 2, 4, 8, 16, 32]   # add/remove powers of 2 to this list for longer/shorter convergence tests

def main() -> None:
    parser = argparse.ArgumentParser(description="Time-convergence study for the biharmonic SDC test.")
    parser.add_argument("--sweeps", type=int, default=N_sweeps+1, help="Number of SDC sweeps per time step.")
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

        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_exact)**2 * ufl.dx)))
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