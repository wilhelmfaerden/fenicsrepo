# Fix MPI/OFI finalization errors on macOS
import os

os.environ["FI_PROVIDER"] = "tcp"
os.environ["MPICH_OFI_STARTUP_CONNECT"] = "0"


from mpi4py import MPI
import numpy as np
import matplotlib.pyplot as plt


from petsc4py.PETSc import ScalarType
from dolfinx import mesh, fem, plot, io, la

from basix.ufl import element, mixed_element


from dolfinx.fem.petsc import NonlinearProblem

import ufl
from ufl import grad, inner, dx
import time

import pyvista
import pyvistaqt


# Mesh
msh = mesh.create_rectangle(
    comm=MPI.COMM_WORLD,
    points=((0.0, 0.0), (1.0, 1.0)),
    n=(512, 512),
    cell_type=mesh.CellType.triangle,
)

dt = 0.05
num_time_steps = 30
t = 0
eps = 0.01
m = 1

# Function space
P1 = element("Lagrange", msh.basix_cell(), 1)

V = fem.functionspace(msh, mixed_element([P1,P1]))

v, w = ufl.TestFunction(V)

u = fem.Function(V)
u_old = fem.Function(V)
phi, mu = ufl.split(u)
phi_old, mu_old = ufl.split(u_old)

def doublewell(p):
    return 1/4*(1-p**2)**2

def doublewell_prime(p):
    return -(1-p**2)*p

def doublewell_prime_con(p):
    return p**3

def doublewell_prime_exp(p):
    return -p

def implicit_euler():
    F_phi = (ufl.inner(phi, v)  + m*dt * ufl.inner(ufl.grad(mu), ufl.grad(v)) - ufl.inner(phi_old, v))*ufl.dx
    F_mu = (ufl.inner(mu, w) - ufl.inner(doublewell_prime(phi), w) - (eps**2)*ufl.inner(ufl.grad(phi), grad(w)))*ufl.dx
    return F_phi, F_mu, "Implicit Euler"

def nonlin_convex_split():
    F_phi = (ufl.inner(phi, v)  + m*dt * ufl.inner(ufl.grad(mu), ufl.grad(v)) - ufl.inner(phi_old, v))*ufl.dx
    F_mu = (ufl.inner(mu, w) - ufl.inner(doublewell_prime_con(phi) + doublewell_prime_exp(phi_old), w) - (eps**2)*ufl.inner(ufl.grad(phi), grad(w)))*ufl.dx
    return F_phi, F_mu, "Nonlinear Convex Split"

def lin_convex_split():
    F_phi = (ufl.inner(phi, v)  + m*dt * ufl.inner(ufl.grad(mu), ufl.grad(v)) - ufl.inner(phi_old, v))*ufl.dx
    F_mu = (ufl.inner(mu, w) - ufl.inner(2*phi + (phi_old)**3 - 3*phi_old, w) - (eps**2)*ufl.inner(ufl.grad(phi), grad(w)))*ufl.dx
    return F_phi, F_mu, "Linear Convex Split"

rng = np.random.default_rng(42)
u.sub(0).interpolate(lambda x: rng.random(x.shape[1]).clip(-0.5,0.5))
u.x.scatter_forward()

# Variational form
F_phi, F_mu, scheme = nonlin_convex_split()

F = F_phi + F_mu

# Problem
problem = NonlinearProblem(
    F,
    u,
    petsc_options_prefix="ch_",
    petsc_options={
        "snes_type": "newtonls",
        "snes_linesearch_type": "none",
        "snes_stol": 1e-3,
        "snes_atol": 0,
        "snes_rtol": 0,
        "snes_max_it": 100,
        "snes_monitor": None,
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        #"pc_factor_zero_pivot": 1.0e-12,
        "ksp_error_if_not_converged": True,
    },
)


# plotting
V_phi, dofs = V.sub(0).collapse()

cells, types, x = plot.vtk_mesh(V_phi)
grid = pyvista.UnstructuredGrid(cells, types, x)
grid.point_data["phi"] = u.x.array[dofs].real
grid.set_active_scalars("phi")

p = pyvistaqt.BackgroundPlotter(title=f"CH Phase Plot: {scheme}", auto_update=True)
p.add_mesh(grid, cmap="RdBu_r", clim=[-1, 1], scalar_bar_args={"title": f"$\phi$", "label_font_size": 22, "title_font_size": 28, "vertical": True, "position_x": 0.80, "position_y": 0.15, "height": 0.70})
p.view_xy(negative = True)
p.add_text(f"time: {t}", font_size=12, name="timelabel")


energies = []
for i in range(num_time_steps):
    t += dt  # Update the time constant
    u_old.x.array[:] = u.x.array
    u_old.x.scatter_forward()
    u = problem.solve()
    u.x.scatter_forward() 
    # Add scalar data to grid
    p.add_text(f"time: {t:.2e}", font_size=12, name="timelabel")
    grid.point_data["phi"] = u.x.array[dofs].real
    p.app.processEvents()
    # time.sleep(0.1)

    if i > 0:
        E = fem.assemble_scalar(fem.form((doublewell(phi) + ((eps**2)/2)*ufl.inner(ufl.grad(phi),ufl.grad(phi)))*ufl.dx))
        energies.append(E)

p.save_graphic("output/ch_plot.pdf", raster=False)


# Latex rendering
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
})

t_vals = np.arange(dt, dt * num_time_steps, dt)
fig, ax = plt.subplots()
ax.plot(t_vals, energies)
ax.grid(True)
ax.set_xlim(0, dt*num_time_steps)
ax.set_ylim(np.min(energies)*0.9, np.max(energies))

ax.set_xlabel(r"$t$", fontsize=14)
ax.set_ylabel(r"$\mathcal{E}(t)$", fontsize=14, rotation=0, labelpad=16)
ax.set_title(f"CH Free Energy: {scheme}", fontsize=16)
ax.tick_params(axis="both", labelsize=12)

fig.tight_layout()
fig.savefig("output/ch_energy.pdf", dpi=200)
plt.show()