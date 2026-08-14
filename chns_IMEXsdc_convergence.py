from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from ufl import grad, inner, div, nabla_grad, dot, outer, sym
from collocationNodes import compute_A_from_nodes
from ch_radauIIA5_convergence import solve_ch_radau5


n = 32 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)

# Parameters
lid_speed = 0
eps = 0.03
sigma = 1
rho1 = 2 # "oil"
rho2 = 3 # "water"
nu = 0.005
m0 = 1
f = fem.Constant(msh, ScalarType((0.0, 0.0))) # body forces
# advective CH test
uADV = fem.Constant(msh, ScalarType((0.0, 0.0)))

# Elements
P1 = element("Lagrange", msh.basix_cell(), 1)
P2 = element("Lagrange", msh.basix_cell(), 2, shape=(msh.geometry.dim,))

def solve_chns_sdc(num_time_steps: int, sweeps: int, endtime: float):
    # Function spaces (Taylor-Hood for NS)
    V = fem.functionspace(msh, mixed_element([P1,P1,P2,P1]))
    V_phi, dofs_phi = V.sub(0).collapse()
    Q, _ = V.sub(2).collapse()
    L, _ = V.sub(3).collapse()

    # Test functions CHNS
    v, w, q, l = ufl.TestFunctions(V)

    # CHNS functions
    xi = fem.Function(V)
    xi_old = fem.Function(V)
    phi, muI, u, p = ufl.split(xi)
    phi_old, muI_old, u_old, p_old = ufl.split(xi_old)
    muE = -sigma*phi_old/eps
    mu = muI - sigma*phi/eps
    J = (rho1-rho2)*eps*m0*grad(mu)/2
    J_I = (rho1-rho2)*eps*m0*grad(muI)/2
    J_E = (rho1-rho2)*eps*m0*grad(muE)/2
    rho = (1-phi)*rho1/2 + (1+phi)*rho2/2
    rho_E =  (1-phi_old)*rho1/2 + (1+phi_old)*rho2/2

    # Driven lid cavity markers
    def walls(x):
        return (
            np.isclose(x[0], 0.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[0], 1.0)
        )

    def lid(x):
        return np.isclose(x[1], 1.0)

    # Boundary conditions
    u_lid = fem.Function(Q)
    u_walls = fem.Function(Q)

    u_lid.interpolate(lambda x: np.vstack((-lid_speed * np.ones(x.shape[1]), np.zeros(x.shape[1]))))
    u_walls.interpolate(lambda x: np.vstack((np.zeros(x.shape[1]), np.zeros(x.shape[1]))))

    lid_dofs = fem.locate_dofs_geometrical((V.sub(2), Q), lid)
    wall_dofs = fem.locate_dofs_geometrical((V.sub(2), Q), walls)
    bc_lid = fem.dirichletbc(u_lid, lid_dofs, V.sub(2))
    bc_walls = fem.dirichletbc(u_walls, wall_dofs, V.sub(2))
    bc_u = [bc_lid, bc_walls]

    p_zero = fem.Constant(msh, ScalarType(0))
    p_dofs = fem.locate_dofs_geometrical((V.sub(3), L), lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0))[0]
    bc_p = [fem.dirichletbc(p_zero, p_dofs, V.sub(3))]

    bcs = bc_u + bc_p

    # Initial condition
    phi0 = fem.Function(V_phi)
    phi0.interpolate(lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))
    u0 = fem.Constant(msh, ScalarType((0.0, 0.0)))
    p0 = fem.Constant(msh, ScalarType(0.0))

    dt = endtime / num_time_steps
    t = 0.0

    F0_u = dot(u - u0, q)*ufl.dx
    F0_p = (p - p0)*l*ufl.dx
    F0_phi = (phi - phi0)*v*ufl.dx
    F0_mu = (muI*w - sigma*(phi**3)*w/eps - sigma*eps*dot(grad(phi), grad(w)))*ufl.dx
    F0 = F0_phi + F0_mu + F0_u + F0_p

    xi0_problem_nonlinear = NonlinearProblem(
        F0,
        xi,
        bcs=bcs,
        petsc_options_prefix="chns_xiinit",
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
            #"pc_factor_zero_pivot": 1.0e-12,
            "ksp_error_if_not_converged": True,
        },
    )

    xi.x.array[:] = xi0_problem_nonlinear.solve().x.array
    xi.x.scatter_forward()
    
    # SDC nodes 
    # Radau IIA
    #c_nodes = np.array([1/3, 1.0])                                         # Order 3
    #c_nodes = np.array([(4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0])         # Order 5
    #c_nodes = np.array([0.0885879595, 0.4094668644, 0.7876594618, 1.0])     # Order 7

    # Lobato IIIA
    c_nodes = np.array([0.0, 1/2, 1.0])                                         # Order 4
    #c_nodes = np.array([0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0])      # Order 6

    # Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
    A = compute_A_from_nodes(c_nodes, nquad=8)
    M = len(c_nodes)

    xi_new = [fem.Function(V) for _ in range(M)]
    xi_stages = [fem.Function(V) for _ in range(M)]

    # UFL stage expressions for phi and muI
    phi_s_curr, muI_s_curr, u_s_curr, p_s_curr, mu_s_curr, J_s_curr, rho_s_curr  = [], [], [], [], [], [], []
    phi_s_prev, muI_s_prev, u_s_prev, p_s_prev, mu_s_prev, J_s_prev, rho_s_prev, J_I_s_prev  = [], [], [], [], [], [], [], []
    for j in range(M):
        phi_c, muI_c, u_c, p_c = ufl.split(xi_new[j])
        phi_p, muI_p, u_p, p_p = ufl.split(xi_stages[j])
        phi_s_curr.append(phi_c)
        muI_s_curr.append(muI_c)
        u_s_curr.append(u_c)
        p_s_curr.append(p_c)
        phi_s_prev.append(phi_p)
        muI_s_prev.append(muI_p)
        u_s_prev.append(u_p)
        p_s_prev.append(p_p)

        mu_p = muI_p - sigma*phi_p/eps
        mu_c = muI_c - sigma*phi_c/eps
        J_p = (rho1-rho2)*eps*m0*grad(mu_p)/2
        J_c = (rho1-rho2)*eps*m0*grad(mu_c)/2
        J_I_p = (rho1-rho2)*eps*m0*grad(muI_p)/2
        rho_p = (1-phi_p)*rho1/2 + (1+phi_p)*rho2/2
        rho_c = (1-phi_c)*rho1/2 + (1+phi_c)*rho2/2
        mu_s_curr.append(mu_c)
        J_s_curr.append(J_c)
        rho_s_curr.append(rho_c)
        mu_s_prev.append(mu_p)
        J_s_prev.append(J_p)
        rho_s_prev.append(rho_p)
        J_I_s_prev.append(J_I_p)

    # UFL forms for f at previous sweep stages:
    F_stage_prev = [phi_s_prev[j]*dot(u_s_prev[j], grad(v)) * ufl.dx - eps*m0*dot(grad(mu_s_prev[j]), grad(v)) * ufl.dx
                    + dot(- dot(rho_s_prev[j]*u_s_prev[j] + J_s_prev[j], nabla_grad(u_s_prev[j])) + f + (mu_s_prev[j])*grad(phi_s_prev[j]), q) * ufl.dx
                    - 2*nu*inner(sym(grad(u_s_prev[j])), grad(q)) * ufl.dx + dot(p_s_prev[j], div(q)) * ufl.dx for j in range(M)]

    # Time-/stage-/sweep-dependent coefficients as Constants
    alpha_dt = fem.Constant(msh, ScalarType(0.0))
    gamma_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    delta_F = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    zeta_dt = fem.Constant(msh, ScalarType(0.0))

    RHS_diff = (phi_old * v + rho*dot(u_old, q)) * ufl.dx  
    RHS_imp_diff = sum(gamma_mu[j] * -(phi_s_prev[j]*dot(u_s_prev[j], grad(v)) * ufl.dx - eps*m0*dot(grad(muI_s_prev[j]), grad(v)) * ufl.dx
                    + dot(- dot(rho_s_prev[j]*u_s_prev[j] + J_s_prev[j], nabla_grad(u_s_prev[j])) + f + (mu_s_prev[j])*grad(phi_s_prev[j]), q) * ufl.dx 
                    - 2*nu*inner(sym(grad(u_s_prev[j])), grad(q)) * ufl.dx + dot(p_s_prev[j], div(q)) * ufl.dx) for j in range(M))
    RHS_quad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS_exp = zeta_dt * (-eps*m0*ufl.dot(ufl.grad(muE), ufl.grad(v))) * ufl.dx
                         #- dot(dot(J_E, nabla_grad(u_old)), q) + muE*dot(grad(phi_old), q)) * ufl.dx
    RHS = RHS_diff + RHS_imp_diff + RHS_quad + RHS_exp

    F_u = (rho*dot(u, q) + alpha_dt * (dot(dot(rho*u + J, nabla_grad(u)), q)
            + 2*nu*inner(sym(grad(u)), grad(q)) - dot(p, div(q)) - dot(f, q) - mu*dot(grad(phi), q)))*ufl.dx
    F_inc = div(u)*l*ufl.dx
    F_phi = (phi*v - alpha_dt * phi*dot(u, grad(v)) + alpha_dt * eps*m0*dot(grad(muI), grad(v)))*ufl.dx # Conservative advection form, m = eps*m0 for Case II (AGG)
    F_mu = (muI*w - sigma*(phi**3)*w/eps - sigma*eps*dot(grad(phi), grad(w)))*ufl.dx
    F = F_phi + F_mu + F_u + F_inc - RHS

    problem = NonlinearProblem(
        F,
        xi,
        bcs=bcs,
        petsc_options_prefix="chns_problem",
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
            #"pc_factor_zero_pivot": 1.0e-12,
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
                        delta_F[j].value = ScalarType(dt * A[m, j])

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

    for num_time_steps in args.steps:
        dt = args.endtime / num_time_steps

        phi = solve_chns_sdc(num_time_steps, args.sweeps, args.endtime)
        phi_half = solve_chns_sdc(num_time_steps*2, args.sweeps, args.endtime)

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