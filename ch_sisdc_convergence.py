from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from collocationNodes import compute_A_from_nodes


eps = 0.03

n = 32 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

# Function space CH
P1 = element("Lagrange", msh.basix_cell(), 1)
V = fem.functionspace(msh, mixed_element([P1,P1]))

# Test functions CH
v, w = ufl.TestFunction(V)

# CH test functions
xi = fem.Function(V)
xi_old = fem.Function(V)
phi, muI = ufl.split(xi)
phi_old, muI_old = ufl.split(xi_old)
V_phi, dofs_phi = V.sub(0).collapse()
V_mu, dofs_mu = V.sub(1).collapse()
phi_exact_P1 = fem.Function(V_phi)

# Initial condition
rng = np.random.default_rng(42)
phi0 = fem.Function(V_phi)
phi0.interpolate(lambda x: rng.random(x.shape[1]).clip(-0.5,0.5))

def solve_ch_sdc(num_time_steps: int, sweeps: int, endtime: float):
    dt = endtime / num_time_steps
    t = 0.0
    dtm = fem.Constant(msh, ScalarType(0.0))

    F_0 = (phi - phi0)*v*ufl.dx + (muI * w) * ufl.dx - (phi**3)*w * ufl.dx - (eps**2)*ufl.dot(ufl.grad(phi), ufl.grad(w)) * ufl.dx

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
    #c_nodes = np.array([0.0, 1/3, 1.0])                                         # Order 3
    c_nodes = np.array([0.0, (4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0])         # Order 5
    #c_nodes = np.array([0.0, 0.0885879595, 0.4094668644, 0.7876594618, 1.0])     # Order 7

    # Lobato IIIA
    #c_nodes = np.array([ 0.0, 1/2, 1.0])                                         # Order 4
    #c_nodes = np.array([ 0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0])      # Order 6

    # Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
    A = compute_A_from_nodes(c_nodes, nquad=8)
    qms_delta = A[1:, :] - A[:-1, :]
    # Substep lengths
    dtms = (c_nodes[1:] - c_nodes[:-1]) * dt
    M = len(dtms) + 1

    xi_new = [fem.Function(V) for _ in range(M)]
    xi_stages = [fem.Function(V) for _ in range(M)]

    # UFL stage expressions for phi and muI
    phi_s_curr, muI_s_curr = [], []
    phi_s_prev, muI_s_prev = [], []
    for j in range(M):
        phi_c, muI_c = ufl.split(xi_new[j])
        phi_p, muI_p = ufl.split(xi_stages[j])
        phi_s_curr.append(phi_c)
        muI_s_curr.append(muI_c)
        phi_s_prev.append(phi_p)
        muI_s_prev.append(muI_p)

    # UFL forms for f at previous sweep stages:
    # F_stage_prev[j](v) = - ∫ ∇muI_s_prev[j] · ∇v dx
    F_stage_prev = [-ufl.dot(ufl.grad(muI_s_prev[j] - phi_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M)]

    # ----------------------------------------------------------------------
    # Time-/stage-/sweep-dependent coefficients as Constants
    #   beta_phi[j]  : coefficient for ∫ phi_s_curr[j] * v dx
    #   gamma_mu[j]  : coefficient for ∫ ∇muI_s_prev[j] · ∇v dx
    #   delta_F[j]   : coefficient for F_stage_prev[j]
    # ----------------------------------------------------------------------
    alpha_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)] 
    beta_phi = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    gamma_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    delta_F = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    zeta_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    
    RHS_exp_diff = sum(alpha_mu[j] * -ufl.dot(ufl.grad(phi_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS_phi = sum(beta_phi[j] * phi_s_curr[j] * v * ufl.dx for j in range(M))
    RHS_imp_diff = sum(gamma_mu[j] * ufl.dot(ufl.grad(muI_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS_quad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS_exp = sum(zeta_mu[j] * ufl.dot(ufl.grad(phi_s_curr[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS = RHS_phi + RHS_imp_diff + RHS_quad + RHS_exp + RHS_exp_diff

    F_phi = (phi*v + dtm*ufl.dot(ufl.grad(muI), ufl.grad(v)))*ufl.dx - RHS
    F_mu = (muI*w - (phi**3)*w - (eps**2)*ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
    F = F_phi + F_mu

    # Using NonlinearProblem even though the problem is linear, because CH is not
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

        # Update 'old' solution (fromprevious timestep)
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
            # Current sweep starts from xi_old (initialised in xi_stages)
            xi_new[0].x.array[:] = xi_stages[0].x.array[:]
            xi_new[0].x.scatter_forward()

            # Node iteration
            for m in range(M-1):
                # Set current substep size
                dtm.value = ScalarType(dtms[m])

                # Reset all coefficients to zero
                for j in range(M):
                    alpha_mu[j].value = ScalarType(0.0)
                    beta_phi[j].value = ScalarType(0.0)
                    gamma_mu[j].value = ScalarType(0.0)
                    delta_F[j].value = ScalarType(0.0)
                    zeta_mu[j].value = ScalarType(0.0)

                # Predictor RHS terms
                beta_phi[m].value = ScalarType(1.0)
                zeta_mu[m].value = ScalarType(dtm.value)
                
                if k > 0:
                    # Basic corrector term uses muI at stage m+1 from PREVIOUS sweep:
                    # dtm * ∫ ∇muI_s_prev[m+1] · ∇v dx
                    alpha_mu[m].value = ScalarType(dtm.value)
                    gamma_mu[m+1].value = ScalarType(dtm.value)

                    # SDC correction: dt * ∑_j qms_delta[m,j] * F_stage_prev[j]
                    for j in range(M):
                        delta_F[j].value = ScalarType(dt * qms_delta[m, j])

                xi_new[m+1].x.array[:] = problem.solve().x.array
                xi_new[m+1].x.scatter_forward()

            # Update xi_stages at the end of sweep
            for j in range(M):
                xi_stages[j].x.array[:] = xi_new[j].x.array
                xi_stages[j].x.scatter_forward()

        # Update solution at the end of timestep
        xi.x.array[:] = xi_new[-1].x.array
        xi.x.scatter_forward()

    # Exact solution at final time
    phi_exact_P1.interpolate(lambda x, t=t: np.exp(-4*(np.pi**4)*t) * (np.cos(np.pi*x[0]) * np.cos(np.pi * x[1])))

    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    return phi_h, phi_exact_P1


N_sweeps = 4                           # number of SDC correction sweeps
t_end = 0.000001                       # final time
timesteps = [1, 2, 4, 8, 16, 32]       # add/remove powers of 2 to this list for longer/shorter convergence tests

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

        phi, phi_exact = solve_ch_sdc(num_time_steps, args.sweeps, args.endtime)
        phi_half, phi_exact_half = solve_ch_sdc(num_time_steps*2, args.sweeps, args.endtime)

        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_half)**2 * ufl.dx))) # Use 'phi_exact' for convergence to true solution, and 'phi_half' for Richardson convergence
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