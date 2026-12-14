from mpi4py import MPI
import argparse
from pathlib import Path
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from ufl import grad, inner, div, nabla_grad, dot, outer, sym
from collocationNodes import compute_A_from_nodes
from ch_radauIIA5_convergence import solve_ch_radau5
import scipy as sp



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

    
# SDC nodes
# Radau IIA
#c_nodes, b_weights, colScheme = np.array([1/3, 1.0]), np.array([3/4, 1/4]), "3Radau" 
#c_nodes, b_weights, colScheme = np.array([(4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0]), [(16-np.sqrt(6))/36, (16+np.sqrt(6))/36, 1/9], "5Radau"

# Lobatto IIIA
#c_nodes, b_weights, colScheme = np.array([0.0, 1.0]), np.array([0.0, 1.0]), "2Lobatto"
#c_nodes, b_weights, colScheme = np.array([0.0, 1/2, 1.0]), np.array([1/6, 2/3, 1/6]), "4Lobatto"
c_nodes, b_weights, colScheme = np.array([0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0]), np.array([1/12, 5/12, 5/12, 1/12]), "6Lobatto"


# Free Energy Functional
def E(y):
    phi_g, mu_g, u_g = y.sub(0), y.sub(1), y.sub(2)
    doublewell = (sigma/(4*eps))*(phi_g**4 - 2*phi_g**2 + 1)
    rho_ = (1-phi_g)*rho1/2 + (1+phi_g)*rho2/2
    return fem.assemble_scalar(fem.form((doublewell + (eps*sigma/2)*inner(grad(phi_g), grad(phi_g)) + (rho_/2)*inner(u_g, u_g))*ufl.dx))

# Energy Dissipation Rate
def dEdt(y):
    phi_g, mu_g, u_g = y.sub(0), y.sub(1), y.sub(2)
    return fem.assemble_scalar(fem.form((-(eps*m0)*inner(grad(mu_g), grad(mu_g)) - (2*nu)*inner(sym(grad(u_g)), sym(grad(u_g))))*ufl.dx))

# Free Energy gamma function
def make_E_func(y_new, y_old):
    y_gamma = fem.Function(y_new.function_space)
    phi_g, mu_g, u_g = y_gamma.sub(0), y_gamma.sub(1), y_gamma.sub(2)

    y_old_arr = y_old.x.array.copy()
    y_new_arr = y_new.x.array.copy()

    def E_func(gamma: float) -> float:
        y_gamma.x.array[:] = y_old_arr + gamma * (y_new_arr - y_old_arr)

        doublewell = (sigma/(4*eps)) * (phi_g**4 - 2*phi_g**2 + 1)
        rho_ = (1 - phi_g)*rho1/2 + (1 + phi_g)*rho2/2

        energy_density = (doublewell + (eps*sigma/2)*ufl.inner(ufl.grad(phi_g), ufl.grad(phi_g)) + (rho_/2)*ufl.inner(u_g, u_g))
        E_form = fem.form(energy_density * ufl.dx)
        return fem.assemble_scalar(E_form)

    return E_func

# Elements
P1 = element("Lagrange", msh.basix_cell(), 1)
P2 = element("Lagrange", msh.basix_cell(), 2)
P2_vector = element("Lagrange", msh.basix_cell(), 2, shape=(msh.geometry.dim,))

def solve_chns_sdc(num_time_steps: int, sweeps: int, endtime: float, relax: bool):
    # Function spaces (Taylor-Hood for NS)
    V = solution_function_space()
    V_phi, dofs_phi = V.sub(0).collapse()
    Q, _ = V.sub(2).collapse()
    L, _ = V.sub(3).collapse()

    # Test functions CHNS
    v, w, q, l = ufl.TestFunctions(V)

    # CHNS functions
    xi = fem.Function(V)
    xi_old = fem.Function(V)
    phi, mu, u, p = ufl.split(xi)
    phi_old, mu_old, u_old, p_old = ufl.split(xi_old)
    J = (rho1-rho2)*eps*m0*grad(mu)/2
    rho = (1-phi)*rho1/2 + (1+phi)*rho2/2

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

    # Initial condition
    #rng = np.random.default_rng(42)
    #phi0 = fem.Function(V_phi)
    #phi0.interpolate(lambda x: rng.random(x.shape[1]).clip(-0.5,0.5))
    #u0 = fem.Constant(msh, ScalarType((0.0, 0.0)))
    #p0 = fem.Constant(msh, ScalarType(0.0))

    dt = endtime / num_time_steps
    t = 0.0

    F0_u = dot(u - u0, q)*ufl.dx
    F0_p = (p - p0)*l*ufl.dx
    F0_phi = (phi - phi0)*v*ufl.dx
    F0_mu = (mu*w - sigma*(phi**3 - phi)*w/eps - sigma*eps*dot(grad(phi), grad(w)))*ufl.dx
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

    # Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
    A = compute_A_from_nodes(c_nodes, nquad=16)
    M = len(c_nodes)

    xi_new = [fem.Function(V) for _ in range(M)]
    xi_stages = [fem.Function(V) for _ in range(M)]

    # UFL stage expressions for phi and mu
    phi_s_curr, u_s_curr, p_s_curr, mu_s_curr, J_s_curr, rho_s_curr  = [], [], [], [], [], []
    phi_s_prev, u_s_prev, p_s_prev, mu_s_prev, J_s_prev, rho_s_prev  = [], [], [], [], [], []
    for j in range(M):
        phi_c, mu_c, u_c, p_c = ufl.split(xi_new[j])
        phi_p, mu_p, u_p, p_p = ufl.split(xi_stages[j])
        phi_s_curr.append(phi_c)
        u_s_curr.append(u_c)
        p_s_curr.append(p_c)
        phi_s_prev.append(phi_p)
        u_s_prev.append(u_p)
        p_s_prev.append(p_p)

        J_p = (rho1-rho2)*eps*m0*grad(mu_p)/2
        J_c = (rho1-rho2)*eps*m0*grad(mu_c)/2
        rho_p = (1-phi_p)*rho1/2 + (1+phi_p)*rho2/2
        rho_c = (1-phi_c)*rho1/2 + (1+phi_c)*rho2/2
        mu_s_curr.append(mu_c)
        J_s_curr.append(J_c)
        rho_s_curr.append(rho_c)
        mu_s_prev.append(mu_p)
        J_s_prev.append(J_p)
        rho_s_prev.append(rho_p)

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
    RHS_imp_diff = sum(gamma_mu[j] * -(phi_s_prev[j]*dot(u_s_prev[j], grad(v)) * ufl.dx - eps*m0*dot(grad(mu_s_prev[j]), grad(v)) * ufl.dx
                    + dot(- dot(rho_s_prev[j]*u_s_prev[j] + J_s_prev[j], nabla_grad(u_s_prev[j])) + f + (mu_s_prev[j])*grad(phi_s_prev[j]), q) * ufl.dx 
                    - 2*nu*inner(sym(grad(u_s_prev[j])), grad(q)) * ufl.dx + dot(p_s_prev[j], div(q)) * ufl.dx) for j in range(M))
    RHS_quad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS = RHS_diff + RHS_imp_diff + RHS_quad

    F_u = (rho*dot(u, q) + alpha_dt * (dot(dot(rho*u + J, nabla_grad(u)), q)
            + 2*nu*inner(sym(grad(u)), sym(grad(q))) - dot(p, div(q)) - dot(f, q) - mu*dot(grad(phi), q)))*ufl.dx
    F_inc = div(u)*l*ufl.dx
    F_phi = (phi*v - alpha_dt * phi*dot(u, grad(v)) + alpha_dt * eps*m0*dot(grad(mu), grad(v)))*ufl.dx # Conservative advection form, m = eps*m0 for Case II (AGG)
    F_mu = (mu*w - sigma*(phi**3 - phi)*w/eps - sigma*eps*dot(grad(phi), grad(w)))*ufl.dx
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
            "snes_atol": 1e-8,
            "snes_rtol": 1e-8,
            "snes_max_it": 100,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            #"pc_factor_zero_pivot": 1.0e-12,
            "ksp_error_if_not_converged": True,
        },
    )


    energy_vals = []
    mass_vals = []
    times = []
    
    energy_vals.append(E(xi))
    mass_vals.append(fem.assemble_scalar(fem.form(phi*ufl.dx)))
    times.append(t)

    for _ in range(num_time_steps):
        # Update 'old' solution (from previous timestep)
        xi_old.x.array[:] = xi.x.array
        xi_old.x.scatter_forward()

        # Relaxation params
        gamma = 1 # reset relaxation gamma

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

        # After SDC solution, but before updating the value, perform the relaxation method:
        if relax == True:
            E_func = make_E_func(xi_new[-1], xi_old) # E_func(gamma) = E(xi_old) + gamma*(xi_new[-1] - xi_old)
            E_star = E(xi_old) + dt*sum(b_weights[i]*dEdt(xi_new[i]) for i in range(M))
            F_gamma = lambda gamma: E_func(gamma) - E(xi_old) - gamma*(E_star - E(xi_old))
            dF = lambda gamma: sp.optimize.approx_fprime(gamma, F_gamma, epsilon=1e-13)
            gamma = sp.optimize.fsolve(F_gamma, x0=1.0, fprime=dF, xtol=1.0e-13)[0]
            print(gamma)

        #update time
        t += dt*gamma
        times.append(t)
        
        # Update solution at the end of timestep using relaxation gamma
        xi.x.array[:] = xi_old.x.array + gamma*(xi_new[-1].x.array - xi_old.x.array)
        xi.x.scatter_forward()
        # store energy and mass values
        energy_vals.append(E(xi))
        mass_vals.append(fem.assemble_scalar(fem.form(phi*ufl.dx)))

    return xi, np.array(energy_vals), np.array(mass_vals), np.array(times)


def solution_function_space():
    return fem.functionspace(msh, mixed_element([P1, P1, P2_vector, P1]))


N_sweeps = 3                         # number of SDC correction sweeps
t_end = 0.00001                        # final time
timesteps = [1,2,4,8,16,32]   # add/remove powers of 2 to this list for longer/shorter convergence tests
refSolution = "output/relaxation_data/solution_ref_5Radau_5sweeps_16steps_1e-05t.npy"
refSteps = 16
relStatus = False

OUTPUT_DIR = Path("output/relaxation_data")
COLLOCATION_SCHEME = colScheme

def main() -> None:
    parser = argparse.ArgumentParser(description="Time-convergence study for the biharmonic SDC test.")
    parser.add_argument("--sweeps", type=int, default=N_sweeps+1, help="Number of SDC sweeps per time step.")
    parser.add_argument("--endtime", type=float, default=t_end, help="Final time for the convergence test.")
    parser.add_argument("--steps", type=int, nargs="+",default=timesteps, help="Number of time steps to test.")
    parser.add_argument("--relax", type=bool, default=relStatus, help="Whether or not to apply relaxation.")

    reference_group = parser.add_mutually_exclusive_group()
    reference_group.add_argument(
        "--reference-steps",
        type=int,
        default=refSteps,
        help="Number of time steps for a reusable fine reference solution.",
    )
    reference_group.add_argument(
        "--reference-file",
        type=Path,
        default=refSolution,
        help="Path to an existing .npy reference solution coefficient array.",
    )
    args = parser.parse_args()

    dt_values = []
    L2errors = []
    energy_errors = []
    OUTPUT_DIR.mkdir(exist_ok=True)
    correction_sweeps = max(args.sweeps - 1, 0)
    file_tag = f"CHNS_{COLLOCATION_SCHEME}_{correction_sweeps}sweeps"

    reference_solution = None
    if args.reference_file is not None:
        reference_solution = fem.Function(solution_function_space())
        try:
            reference_array = np.load(args.reference_file, allow_pickle=False)
        except (OSError, ValueError) as error:
            parser.error(f"could not load reference file: {error}")
        if reference_array.shape != reference_solution.x.array.shape:
            parser.error(
                "reference file has shape "
                f"{reference_array.shape}, expected {reference_solution.x.array.shape}"
            )
        reference_solution.x.array[:] = reference_array
        reference_solution.x.scatter_forward()
    else:
        if args.reference_steps < 1:
            parser.error("--reference-steps must be a positive integer")
        reference_solution, ref_energy, ref_mass, ref_tvals = solve_chns_sdc(
            args.reference_steps, args.sweeps, args.endtime, args.relax
        )
        np.save(
            OUTPUT_DIR / f"solution_ref_{COLLOCATION_SCHEME}_{correction_sweeps}sweeps_{args.reference_steps}steps_{t_end}t_P2.npy",
            reference_solution.x.array,
        )

    for num_time_steps in args.steps:
        dt = args.endtime / num_time_steps

        sol, energy_vals, mass_vals, t_vals = solve_chns_sdc(num_time_steps, args.sweeps, args.endtime, args.relax)

        phi = sol.sub(0)
        phi_reference = reference_solution.sub(0)

        phi_space, phi_dofs = phi.function_space.collapse()
        _, phi_reference_dofs = phi_reference.function_space.collapse()
        phi_array = np.asarray(sol.x.array[phi_dofs])
        phi_reference_array = np.asarray(reference_solution.x.array[phi_reference_dofs])

        phi_difference = fem.Function(phi_space)
        phi_difference.x.array[:] = phi_array - phi_reference_array
        phi_difference.x.scatter_forward()

        L2error = np.sqrt(fem.assemble_scalar(fem.form(phi_difference**2 * ufl.dx)))
        dt_values.append(dt)
        L2errors.append(L2error)

        energy_error = np.abs(E(sol) - E(reference_solution))
        energy_errors.append(energy_error)

        print(f"steps={num_time_steps:4d}  dt={dt:.6e}  L2err={L2error:.6e}  E_err={energy_error:.6e}")

    if len(L2errors) > 1:
        print(f"Observed orders in phi for {N_sweeps} corr. sweeps:")
        for i in range(len(L2errors) - 1):
            order = np.log(L2errors[i] / L2errors[i + 1]) / np.log(dt_values[i] / dt_values[i + 1])
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")

        print(f"Observed orders in energy for {N_sweeps} corr. sweeps:")
        for i in range(len(energy_errors) - 1):
            order = np.log(energy_errors[i] / energy_errors[i + 1]) / np.log(dt_values[i] / dt_values[i + 1])
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")

    np.savetxt(OUTPUT_DIR / f"L2err_{file_tag}.txt", np.array(L2errors))

    np.savetxt(
        OUTPUT_DIR / f"energy_{file_tag}_{timesteps}steps_{t_end}t_end_Rel{relStatus}.txt",
        np.column_stack((t_vals, energy_vals)),
    )
    np.savetxt(
        OUTPUT_DIR / f"mass_{file_tag}_{timesteps}steps_{t_end}t_end_Rel{relStatus}.txt",
        np.column_stack((t_vals, mass_vals)),
    )


if __name__ == "__main__":
    main()