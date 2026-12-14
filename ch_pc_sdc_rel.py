from mpi4py import MPI
import argparse
import numpy as np
from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem, plot
from dolfinx.fem.petsc import NonlinearProblem
from basix.ufl import element, mixed_element
import ufl
from ufl import grad, inner, div, nabla_grad, dot, outer, sym
from collocationNodes import compute_A_from_nodes
import scipy as sp
import pyvista
import pyvistaqt
from pathlib import Path


eps = 0.05
m0 = 1e-2

n = 32 # Mesh resolution
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(n, n),
    cell_type=mesh.CellType.triangle,
)


# SDC nodes
# Radau IIA
#c_nodes, colScheme = np.array([1/3, 1.0]),                                              "3Radau" 
#c_nodes, colScheme = np.array([(4-np.sqrt(6))/10, (4+np.sqrt(6))/10, 1.0]),            "5Radau"
c_nodes, colScheme = np.array([0.0885879595, 0.4094668644, 0.7876594618, 1.0]),      "7Radau"

# Lobatto IIIA
#c_nodes, colScheme = np.array([0.0, 1.0]),                                             "2Lobatto"
#c_nodes, colScheme = np.array([0.0, 1/2, 1.0]),                                        "4Lobatto"
#c_nodes, colScheme = np.array([0.0, (1-np.sqrt(1/5))/2, (1+np.sqrt(1/5))/2, 1.0]),     "6Lobatto"

# Integration matrix A[i, j] = ∫_0^{c_i} L_j(s) ds
Q = compute_A_from_nodes(c_nodes, nquad=8)
b_weights = Q[-1]   # weights for right-node schemes
M = len(c_nodes)
dc_IE = np.diff(np.insert(c_nodes, 0, 0))
dc_EE = np.append(np.diff(c_nodes), 0)

# Precondtioner matrix Q_Delta

# 'Standard' choices
#Q_Delta, precon = np.zeros((M,M)), "Picard"                          # No preconditioner ("Picard" in Bolten 2026)
#Q_Delta, precon = np.eye(M), "Identity"                                # Identity
#Q_Delta, precon = np.diag(c_nodes), "IEpar"                         # Implicit Euler (parallel)
#Q_Delta, precon = np.tril(np.tile(dc_IE, (M,1))), "IE"           # Implicit Euler
#Q_Delta, precon = np.tril(np.tile(dc_EE, (M,1)), k=-1), "EE"     # Explicit Euler
#Q_Delta, precon = np.diag(np.diag(Q)), "Qdiag"                      # Diagonal of Q as preconditioner
Q_Delta, precon = sp.linalg.lu(Q.T)[-1].T, "LU"                  # LU preconditioner

# Spectral radius minimizing (taken from Caklovic 2025 Appendix A)
#Q_Delta, precon = np.diag([0.17534868, 0.0619158, 0.1381934, 0.19617814]), "MIN"          # MIN  (Speck 2018) for order 7 Radau IIA
#Q_Delta, precon = np.diag([0.31987868, 0.08887606, 0.18123663, 0.23273925]), "MIN3"        # MIN3 (Speck 2024) for order 7 Radau IIA
#Q_Delta, precon = np.diag(c_nodes/M), "MIN-SR-NS"                                               # MIN-SR-NS
#Q_Delta, precon = np.diag([0.05363588, 0.18297728, 0.31493338, 0.38516736]), "MIN-SR-S"        # MIN-SR-S for order 7 Radau IIA
# MIN-SR-FLEX ?


# Free Energy Functional
def E(y):
    phi_g, mu_g = y.sub(0), y.sub(1)
    doublewell = (1/4)*(phi_g**4 - 2*phi_g**2 + 1)
    return fem.assemble_scalar(fem.form((doublewell/eps + (eps/2)*inner(grad(phi_g), grad(phi_g)))*ufl.dx))

# Energy Dissipation Rate
def dEdt(y):
    phi_g, mu_g = y.sub(0), y.sub(1)
    return fem.assemble_scalar(fem.form((-eps*m0*inner(grad(mu_g), grad(mu_g)))*ufl.dx))

# Free Energy gamma function
def make_E_func(y_new, y_old):
    y_gamma = fem.Function(y_new.function_space)
    phi_g, mu_g  = y_gamma.sub(0), y_gamma.sub(1)

    y_old_arr = y_old.x.array.copy()
    y_new_arr = y_new.x.array.copy()

    def E_func(gamma: float) -> float:
        y_gamma.x.array[:] = y_old_arr + gamma * (y_new_arr - y_old_arr)
        doublewell = (1/4) * (phi_g**4 - 2*phi_g**2 + 1)
        energy_density = (doublewell/eps + (eps/2)*ufl.inner(ufl.grad(phi_g), ufl.grad(phi_g)))
        E_form = fem.form(energy_density * ufl.dx)
        return fem.assemble_scalar(E_form)

    return E_func



# Function space CH
P1 = element("Lagrange", msh.basix_cell(), 1)
P2 = element("Lagrange", msh.basix_cell(), 2)
P3 = element("Lagrange", msh.basix_cell(), 3)
P4 = element("Lagrange", msh.basix_cell(), 4)
P5 = element("Lagrange", msh.basix_cell(), 5)
P6 = element("Lagrange", msh.basix_cell(), 6)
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



# Initial conditions

# White noise (between -0.5 and 0.5)
#rng = np.random.default_rng(42)
#phi0 = fem.Function(V_phi)
#phi0.interpolate(lambda x: rng.random(x.shape[1]).clip(-0.5,0.5))

# Sinodal surface
#phi0 = fem.Function(V_phi)
#phi0.interpolate(lambda x: np.cos(np.pi * x[0]) * np.cos(np.pi * x[1]))

# Swiss cross

# params
a_v = 0.13   # vertical half-width
a_h = 0.13   # horizontal half-width
l_v = 0.38   # vertical half-length
l_h = 0.38   # horizontal half-length
phi_in = 1.0
phi_out = -1.0

def swiss(x):
    X, Y = x[0], x[1]

    chi_v = 0.5 * (np.tanh((a_v - np.abs(X - 0.5)) / eps) + 1.0)
    chi_v *= 0.5 * (np.tanh((l_v - np.abs(Y - 0.5)) / eps) + 1.0)
    chi_h = 0.5 * (np.tanh((a_h - np.abs(Y - 0.5)) / eps) + 1.0)
    chi_h *= 0.5 * (np.tanh((l_h - np.abs(X - 0.5)) / eps) + 1.0)

    chi_cross = 1.0 - (1.0 - chi_v) * (1.0 - chi_h)
    return phi_out + (phi_in - phi_out) * chi_cross

phi0 = fem.Function(V_phi)
phi0.interpolate(swiss)





def solve_ch_sdc(num_time_steps: int, sweeps: int, relax: bool, plotting: bool):
    start_time = MPI.Wtime()
    dt = 1 / num_time_steps
    t = 0.0
    total_snes_iterations = 0
    total_rhs_evaluations = 0

    F_0 = (phi - phi0)*v*ufl.dx + (muI * w) * ufl.dx - (phi**3 - phi)*w/eps * ufl.dx - eps*ufl.dot(ufl.grad(phi), ufl.grad(w)) * ufl.dx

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
            "snes_max_it": 100,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
        },
    )

    xi0_problem_nonlinear.solve()
    total_snes_iterations += xi0_problem_nonlinear.solver.getIterationNumber()
    total_rhs_evaluations += xi0_problem_nonlinear.solver.getFunctionEvaluations()
    xi.x.array[:] = xi0_problem_nonlinear.u.x.array
    xi.x.scatter_forward()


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
    F_stage_prev = [-m0*eps * ufl.dot(ufl.grad(muI_s_prev[j]), ufl.grad(v)) * ufl.dx for j in range(M)]

    # Time-/stage-/sweep-dependent coefficients as Constants
    alpha_dt = fem.Constant(msh, ScalarType(0.0))
    gamma_mu = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    delta_F = [fem.Constant(msh, ScalarType(0.0)) for _ in range(M)]
    
    RHS_pc_imp = sum(m0*eps * gamma_mu[j] * ufl.dot(ufl.grad(muI_s_curr[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    #RHS_pc_exp = sum(gamma_mu[j] * ufl.dot(ufl.grad(-phi_s_curr[j]), ufl.grad(v)) * ufl.dx for j in range(M))
    RHS_quad = sum(delta_F[j] * F_stage_prev[j] for j in range(M))
    RHS = RHS_pc_imp + RHS_quad

    F_phi = ((phi - phi_old)*v + alpha_dt * m0*eps * ufl.dot(ufl.grad(muI), ufl.grad(v)))*ufl.dx
    F_mu = (muI*w - (phi**3 - phi)*w/eps - eps*ufl.dot(ufl.grad(phi), ufl.grad(w))) * ufl.dx
    F = F_phi + F_mu - RHS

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

    energy_vals = []
    mass_vals = []
    times = []
    
    energy_vals.append(E(xi))
    mass_vals.append(fem.assemble_scalar(fem.form(phi*ufl.dx)))
    times.append(t)


    # Plotting
    if plotting:
        cells, types, x = plot.vtk_mesh(V_phi)
        grid = pyvista.UnstructuredGrid(cells, types, x)
        grid.point_data["phi"] = xi.x.array[dofs_phi].real
        grid.set_active_scalars("phi")
        initial_grid = grid.copy(deep=True)

        scalar_bar_args = {
            "title": r"$\phi$",
            "label_font_size": 26,
            "title_font_size": 30,
            "vertical": False,
            "position_x": 0.25,
            "position_y": 0.06,
            "width": 0.50,
            "height": 0.08,
        }
        p = pyvistaqt.BackgroundPlotter(
            title=f"CH Phase Plot: {colScheme}",
            auto_update=True,
            window_size=(1200, 1000),
        )
        p.add_mesh(grid, cmap="RdBu_r", clim=[-1, 1], scalar_bar_args=scalar_bar_args)
        p.view_xy(negative = True)
        p.add_text(f"time: {t}", font_size=12, name="timelabel")
        output_dir.mkdir(parents=True, exist_ok=True)

        initial_plotter = pyvista.Plotter(
            off_screen=True,
            window_size=(1200, 1000),
        )
        initial_plotter.add_mesh(
            grid,
            cmap="RdBu_r",
            clim=[-1, 1],
            scalar_bar_args=scalar_bar_args,
        )
        initial_plotter.view_xy(negative=True)
        initial_plotter.screenshot(
            str(output_dir / "initial_condition.png"),
            scale=2,
        )
        initial_plotter.close()


    for _ in range(num_time_steps):
        # Update 'old' solution (fromprevious timestep)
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

                # Reset all coefficients to zero
                for j in range(M):
                    gamma_mu[j].value = ScalarType(0.0)
                    delta_F[j].value = ScalarType(0.0)
                
                if k > 0:
                    # Applying Preconditioner Q_Delta
                    alpha_dt.value = ScalarType(dt * Q_Delta[m, m])
                    for j in range(m):
                        gamma_mu[j].value = ScalarType(dt * (-Q_Delta[m, j]))

                    # SDC correction: dt * ∑_j qms_delta[m,j] * F_stage_prev[j]
                    for j in range(M):
                        delta_F[j].value = ScalarType(dt * (Q[m, j] - Q_Delta[m, j]))

                problem.solve()
                total_snes_iterations += problem.solver.getIterationNumber()
                total_rhs_evaluations += problem.solver.getFunctionEvaluations()
                xi_new[m].x.array[:] = problem.u.x.array
                xi_new[m].x.scatter_forward()

            # Update xi_stages at the end of sweep
            for j in range(M):
                xi_stages[j].x.array[:] = xi_new[j].x.array
                xi_stages[j].x.scatter_forward()

        # After SDC solution, but before updating the value, perform the relaxation method:
        if relax:
            E_func = make_E_func(xi_new[-1], xi_old) # E_func(gamma) = E(xi_old) + gamma*(xi_new[-1] - xi_old)
            E_star = E(xi_old) + dt*sum(b_weights[i]*dEdt(xi_new[i]) for i in range(M))
            #E_star = E(xi_old) + dt*fem.assemble_scalar(fem.form((-eps*m0*inner(grad(xi_new[0].sub(1)+xi_new[1].sub(1)), grad(xi_new[0].sub(1)+xi_new[1].sub(1))))*ufl.dx))/4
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
        #if relax:
            #print(E(xi), E(xi_old) + gamma*(E_star - E(xi_old))) # check if solution energy is 'correct'
        mass_vals.append(fem.assemble_scalar(fem.form(phi*ufl.dx)))

        # Updating plotting
        if plotting:
            p.add_text(f"time: {t:.2e}", font_size=12, name="timelabel")
            grid.point_data["phi"] = xi.x.array[dofs_phi].real
            p.app.processEvents()

    if plotting and num_time_steps == ref_timesteps:
        final_plotter = pyvista.Plotter(
            off_screen=True,
            shape=(1, 2),
            window_size=(2400, 1200),
        )
        final_plotter.subplot(0, 0)
        final_plotter.add_mesh(
            initial_grid,
            cmap="RdBu_r",
            clim=[-1, 1],
            show_scalar_bar=False,
        )
        final_plotter.view_xy(negative=True)
        final_plotter.add_text("Initial condition", font_size=28)

        final_plotter.subplot(0, 1)
        final_plotter.add_mesh(
            grid,
            cmap="RdBu_r",
            clim=[-1, 1],
            show_scalar_bar=False,
        )
        final_plotter.view_xy(negative=True)
        final_plotter.add_text("Final state, t = 1", font_size=28)
        final_plotter.add_scalar_bar(
            title=r"$\phi$",
            vertical=True,
            title_font_size=42,
            label_font_size=36,
            position_x=0.86,
            position_y=0.15,
            width=0.08,
            height=0.70,
        )
        final_plotter.screenshot(
            str(output_dir / "initial_final_reference_comparison.png"),
            scale=2,
        )
        final_plotter.close()


    phi_h = fem.Function(V_phi)
    phi_h.x.array[:] = xi.x.array[dofs_phi]
    phi_h.x.scatter_forward()

    wall_clock_time = MPI.COMM_WORLD.allreduce(
        MPI.Wtime() - start_time, op=MPI.MAX
    )
    cost = total_rhs_evaluations + 2*total_snes_iterations

    return phi_h, np.array(energy_vals), np.array(mass_vals), np.array(times), cost


K_sweeps = 2                                    # number of SDC correction sweeps
timesteps = [1,2,4,8,16,32,64,128]       # add/remove powers of 2 to this list for longer/shorter convergence tests
ref_timesteps = 64
relaxation = False
plotting = True

# Output file params
output_dir = Path("output/relaxation_data")
file_tag = f"CH_{colScheme}_{K_sweeps}sweeps"

def main() -> None:
    parser = argparse.ArgumentParser(description="Time-convergence study for the biharmonic SDC test.")
    parser.add_argument("--sweeps", type=int, default=K_sweeps+1, help="Number of SDC sweeps per time step.")
    parser.add_argument("--steps", type=int, nargs="+", default=timesteps, help="Number of time steps to test.",)
    parser.add_argument("--relax", type=bool, default=relaxation, help="Whether or not to apply relaxation.")
    parser.add_argument("--plotting", type=bool, default=plotting, help="Whether or not to plot phase-field.")
    args = parser.parse_args()

    dt_values = []
    L2errors = []
    energy_errors = []
    costs = []

    # Reference solution
    phi_ref, energies_ref, masses_ref, times_ref, cost_ref = solve_ch_sdc(ref_timesteps, 7, False, True)

    for num_time_steps in args.steps:
        dt = 1 / num_time_steps


        # Compute solution
        phi, energies, masses, times, cost = solve_ch_sdc(num_time_steps, args.sweeps, args.relax, args.plotting)

        if relaxation:
            global m0
            m0 *= times[-1]
            phi_ref, energies_ref, masses_ref, times_ref, cost_ref = solve_ch_sdc(ref_timesteps, 7, False, True)
            m0 = 1e-2

        
        # Compute errors
        L2error = np.sqrt(fem.assemble_scalar(fem.form((phi - phi_ref)**2 * ufl.dx))) # Richardson convergence
        dt_values.append(dt)
        L2errors.append(L2error)
        costs.append(cost)

        energy_error = np.abs(energies[-1] - energies_ref[-1])
        energy_errors.append(energy_error)

        print(f"steps={num_time_steps:4d}  dt={dt:.6e}  L2err={L2error:.6e}  E_err={energy_error:.6e}")


    # Print convergence rates
    if len(L2errors) > 1:
        print(f"Observed orders for {K_sweeps} corr. sweeps:")
        for i in range(len(L2errors) - 1):
            order = np.log(L2errors[i] / L2errors[i + 1]) / np.log(dt_values[i] / dt_values[i + 1])
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")

        print(f"Observed orders in energy for {K_sweeps} corr. sweeps:")
        for i in range(len(energy_errors) - 1):
            order = np.log(energy_errors[i] / energy_errors[i + 1]) / np.log(dt_values[i] / dt_values[i + 1])
            print(f"  {args.steps[i]} -> {args.steps[i + 1]} : {order:.4f}")

    
    # Save data
    np.savetxt(output_dir / f"L2err_{file_tag}_{precon}_{m0}m0_{relaxation}Rel_{ref_timesteps}refSteps.txt", np.array(L2errors))
    np.savetxt(output_dir / f"energyerr_{file_tag}_{timesteps}steps_{precon}_{m0}m0_{relaxation}Rel.txt", np.array(energy_errors))
    np.savetxt(output_dir / f"energy_{file_tag}_{timesteps}steps_{precon}_{m0}m0_{relaxation}Rel.txt", np.column_stack((times, energies)),)
    np.savetxt(output_dir / f"mass_{file_tag}_{timesteps}steps_{precon}_{m0}m0_{relaxation}Rel.txt", np.column_stack((times, masses)),)
    np.savetxt(output_dir / f"cost_{file_tag}_{timesteps}steps_{precon}_{m0}m0_{relaxation}Rel.txt", np.array(costs))

    np.savetxt(output_dir / f"energy_{file_tag}_{ref_timesteps}steps_{precon}_{m0}m0_{relaxation}Rel_REF.txt", np.column_stack((times_ref, energies_ref)),)
    np.savetxt(output_dir / f"mass_{file_tag}_{ref_timesteps}steps_{precon}_{m0}m0_{relaxation}Rel_REF.txt", np.column_stack((times_ref, masses_ref)),)

if __name__ == "__main__":
    main()