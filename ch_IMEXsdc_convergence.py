from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from collocationNodes import compute_A_from_nodes
from ch_radauIIA5_convergence import solve_ch_radau5


eps = 0.03

n = 32 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)
msh2 = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(64, 64),
    cell_type=mesh.CellType.triangle,
)

P1 = element("Lagrange", msh.basix_cell(), 1)
P2 = element("Lagrange", msh.basix_cell(), 2)
P3 = element("Lagrange", msh.basix_cell(), 3)
P4 = element("Lagrange", msh.basix_cell(), 4)
P6 = element("Lagrange", msh.basix_cell(), 6)

def solve_ch_sdc(element: element, num_time_steps: int, sweeps: int, endtime: float):
    # Function space CH
    V = fem.functionspace(msh, mixed_element([element,element]))

    # Test functions CH
    v, w = ufl.TestFunction(V)

    # CH test functions
    xi = fem.Function(V)
    xi_old = fem.Function(V)
    phi, muI = ufl.split(xi)
    phi_old, muI_old = ufl.split(xi_old)
    V_phi, dofs_phi = V.sub(0).collapse()
    V_mu, dofs_mu = V.sub(1).collapse()

    # Initial condition
    phi0 = fem.Function(V_phi)
    phi0.interpolate(lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))

    dt = endtime / num_time_steps
    t = 0.0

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
    #c_nodes = np.array([1/3, 1.0])                                         # Order 3
    c_nodes = np.array([(4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0])         # Order 5
    #c_nodes = np.array([0.0885879595, 0.4094668644, 0.7876594618, 1.0])     # Order 7

    # Lobato IIIA
    #c_nodes = np.array([0.0, 1/2, 1.0])                                         # Order 4
    #c_nodes = np.array([0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0])      # Order 6

    # Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
    Q = compute_A_from_nodes(c_nodes, nquad=8)
    M = len(c_nodes)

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
    F_stage_prev = [-ufl.dot(ufl.grad(muI_s_prev[j] - phi_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M)]

    # Time-/stage-/sweep-dependent coefficients as Constants
    alpha_dt = fem.Constant(msh, ScalarType(0.0))
    gamma_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    delta_F = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    zeta_dt = fem.Constant(msh, ScalarType(0.0))

    RHS_phi = phi_old * v * ufl.dx
    RHS_imp_diff = sum(gamma_mu[j] * ufl.dot(ufl.grad(muI_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS_quad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS_exp = zeta_dt * ufl.dot(ufl.grad(phi_old), ufl.grad(v)) * ufl.dx
    RHS = RHS_phi + RHS_imp_diff + RHS_quad + RHS_exp

    F_phi = (phi*v + alpha_dt*ufl.dot(ufl.grad(muI), ufl.grad(v)))*ufl.dx - RHS
    F_mu = (muI*w - (phi**3)*w - (eps**2)*ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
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
                zeta_dt.value = ScalarType(c_nodes[m]*dt)

                # Reset coefficients to zero
                for j in range(M):
                    gamma_mu[j].value = ScalarType(0.0)
                    delta_F[j].value = ScalarType(0.0)
                
                if k > 0:
                    alpha_dt.value = ScalarType(dt)
                    gamma_mu[m].value = ScalarType(dt)
                    zeta_dt.value = ScalarType(0.0)

                    # SDC correction: dt * ∑_j Q[m,j] * F_stage_prev[j]
                    for j in range(M):
                        delta_F[j].value = ScalarType(dt * Q[m, j])

                xi_new[m].x.array[:] = problem.solve().x.array
                xi_new[m].x.scatter_forward()

            # Update xi_stages at the end of sweep
            for j in range(M):
                xi_stages[j].x.array[:] = xi_new[j].x.array
                xi_stages[j].x.scatter_forward()

        # Update solution at the end of timestep
        xi.x.array[:] = xi_new[-1].x.array
        xi.x.scatter_forward()

    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    return phi_h


N_sweeps = 2                           # number of SDC correction sweeps
t_end = 0.000001                       # final time
timesteps = [1, 2, 4, 8, 16, 32, 64]   # add/remove powers of 2 to this list for longer/shorter convergence tests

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

    el = P1
    #phi_fine = solve_ch_sdc(P4, 64, 1, args.endtime)
    #V_sol = fem.functionspace(msh, el)
    #phi_ref = fem.Function(V_sol)
    #phi_ref.interpolate(phi_fine)

    for num_time_steps in args.steps:
        dt = args.endtime / num_time_steps

        phi = solve_ch_sdc(el, num_time_steps, args.sweeps, args.endtime)
        phi_half = solve_ch_sdc(el, num_time_steps*2, args.sweeps, args.endtime)

        error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_half)**2 * ufl.dx))) # Richardson convergence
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