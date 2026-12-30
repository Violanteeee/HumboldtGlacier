"""
DA5001 Numerical Analysis II, project:
the Shallow Shelf Approximation (SSA) on Humboldt Glacier, north-west Greenland.

Template script. The parts marked TODO are left for you:
    TODO 1  the Dirichlet condition (measured velocity on the boundary with label 2)
    TODO 2  the linear problem with constant viscosity eta_0     (Task 6)
    TODO 3  the Picard iteration for Glen's flow law               (Task 7)
With the TODO parts empty, the script still runs and shows the measured velocity.

Units: m, yr, MPa. See the project description for the equations and the data.

Run with:   conda activate fenicsx-env
            python3 humboldt_ssa_template.py
            (humboldt_data.npz and the mesh files in the same folder)
"""

import numpy as np

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------
mesh_file = "humboldt_medium.xdmf"   # or humboldt_coarse.xdmf, humboldt_fine.xdmf

eta_0 = 4.0              # constant viscosity for Task 6 [MPa yr]
A_ice = 20.0             # rate factor [MPa^-3 yr^-1]
n_glen = 3.0
rho_i_g = 910 * 9.81e-6  # density of ice * g   [MPa/m]
rho_w_g = 1028 * 9.81e-6 # density of sea water * g
reg = 1e-10              # the small number epsilon in the viscosity
change_tol = 1e-5        # stopping tolerance for the Picard iteration
maxiter = 100

FRONT, OTHER = 1, 2      # boundary labels: 1 = calving front, 2 = the rest

# ----------------------------------------------------------------------
# Data: gridded fields, and a function that evaluates them at any points
# ----------------------------------------------------------------------
data = np.load("humboldt_data.npz")


def sample(name, x):
    """Bilinear interpolation of the gridded field `name` at the points x (rows: x, y, ...)."""
    gx, gy, field = data["x"], data["y"], data[name]
    fx = np.clip((x[0] - gx[0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001)
    fy = np.clip((x[1] - gy[0]) / (gy[1] - gy[0]), 0, len(gy) - 1.001)
    i, j = fx.astype(int), fy.astype(int)
    a, b = fx - i, fy - j
    return ((1 - a) * (1 - b) * field[j, i] + a * (1 - b) * field[j, i + 1]
            + (1 - a) * b * field[j + 1, i] + a * b * field[j + 1, i + 1])


# ----------------------------------------------------------------------
# Mesh: read the finished mesh and its boundary labels
# ----------------------------------------------------------------------
from mpi4py import MPI
import ufl
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem

with io.XDMFFile(MPI.COMM_WORLD, mesh_file, "r") as xdmf:
    mesh = xdmf.read_mesh(name="mesh")
    mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
    boundaries = xdmf.read_meshtags(mesh, name="boundaries")

V = fem.functionspace(mesh, ("Lagrange", 1, (2,)))   # velocity: u_x and u_y in every node
Q = fem.functionspace(mesh, ("Lagrange", 1))         # thickness, surface, ...: one number in every node
print("Number of unknowns:", 2 * V.dofmap.index_map.size_global)

H = fem.Function(Q)
s = fem.Function(Q)
bed = fem.Function(Q)
beta = fem.Function(Q)
u_obs = fem.Function(V)
H.interpolate(lambda x: sample("thickness", x))
s.interpolate(lambda x: sample("surface", x))
bed.interpolate(lambda x: sample("bed", x))
beta.interpolate(lambda x: sample("friction", x))
u_obs.interpolate(lambda x: np.vstack((sample("vx", x), sample("vy", x))))

# ----------------------------------------------------------------------
# TODO 1: Dirichlet condition u = u_obs on the boundary with label OTHER.
# Hint: fem.locate_dofs_topological and fem.dirichletbc.
# ----------------------------------------------------------------------
fdim = mesh.topology.dim - 1 #mesh is two dimensional so boundary is 1D

#locating boundary facets with label other which is 2
boundary_facets=boundaries.indices[boundaries.values == OTHER]

#finding degrees of freedom of velocity in the facets
boundary_degrees=fem.locate_dofs_topological(V,fdim,boundary_facets)

#setting measured velocity on boundary
bc=fem.dirichletbc(u_obs, boundary_degrees)
bcs = [bc]

# ----------------------------------------------------------------------
# Tools for the weak form
# ----------------------------------------------------------------------
dx = ufl.dx(domain=mesh)
ds = ufl.Measure("ds", domain=mesh, subdomain_data=boundaries)   # ds(FRONT): calving front
normal = ufl.FacetNormal(mesh)
depth = ufl.max_value(-bed, 0.0)         # depth of the bed below sea level

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
uh = fem.Function(V)                     # the computed velocity

# Components and derivatives in UFL: u[0] is u_x, u[1] is u_y,
# u[0].dx(0) is du_x/dx, u[0].dx(1) is du_x/dy, and so on.

# ----------------------------------------------------------------------
# TODO 2 (Task 6): the linear problem with constant viscosity eta_0.
# Write the bilinear form a and the linear form L from your weak form, and solve
#     LinearProblem(a, L, bcs=bcs, u=uh, petsc_options_prefix="ssa_",
#                   petsc_options={"ksp_type": "preonly", "pc_type": "lu"}).solve()
# ----------------------------------------------------------------------

#strain rate tensors
eps_u=ufl.sym(ufl.grad(u)) #by doing gradient of velocity vector we get matrix, and take its symmetric part
eps_v=ufl.sym(ufl.grad(v)) #same for test function

#bilinear form
a = (2.0 * eta_0 * H * (ufl.inner(eps_u, eps_v) + ufl.div(u) * ufl.div(v)) + beta * ufl.dot(u, v)) * dx

#calving front pressure
pressure = 0.5 * rho_i_g * H**2 - 0.5 * rho_w_g * depth**2

#linear form
L=(-rho_i_g * H * ufl.dot(ufl.grad(s), v) * dx+ pressure * ufl.dot(normal, v) * ds(FRONT))

#linear system solving
problem=LinearProblem(a, L, bcs=bcs, u=uh, petsc_options_prefix="ssa_", petsc_options={"ksp_type": "preonly", "pc_type": "lu"})

problem.solve()

uh_task6 = uh.x.array.copy() #saving task 6 results before overriding with task 7 (we need it for task 8)

# ----------------------------------------------------------------------
# TODO 3 (Task 7): Picard iteration for Glen's flow law.
# Start from the measured velocity, evaluate the viscosity at the previous
# iterate, solve the linear problem, and repeat until the relative change
# is below change_tol (or maxiter iterations). Print the relative change.
# ----------------------------------------------------------------------

u_k = fem.Function(V)
u_k.x.array[:] = u_obs.x.array  # start from u^0 = u_obs

#strain rate of the previous iterate u_k
eps_uk = ufl.sym(ufl.grad(u_k))
eps_xx = eps_uk[0, 0]
eps_yy = eps_uk[1, 1]
eps_xy = eps_uk[0, 1]

#effective strain rate squared & glen's flow law viscosity
eps_e2 = eps_xx**2 + eps_yy**2 + eps_xx * eps_yy + eps_xy**2
eta = 0.5 * A_ice**(-1.0 / n_glen) * (eps_e2 + reg)**((1.0 - n_glen) / (2.0 * n_glen))

#bilinear form with nonlinear viscosity evaluated at u_k
eps_u = ufl.sym(ufl.grad(u))
eps_v = ufl.sym(ufl.grad(v))
a = (2.0 * eta * H * (ufl.inner(eps_u, eps_v) + ufl.div(u) * ufl.div(v)) + beta * ufl.dot(u, v)) * dx

problem_picard = LinearProblem(
    a, L, bcs=bcs, u=uh,
    petsc_options_prefix="ssa_picard_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
)

rel_changes = []
for k in range(maxiter):
    problem_picard.solve()
    diff_norm = np.linalg.norm(uh.x.array - u_k.x.array)
    u_norm = np.linalg.norm(uh.x.array)
    rel_change = diff_norm / u_norm
    rel_changes.append(rel_change)

    print (f"Iter {k + 1:2d}: rel_change = {rel_change:.3e}")

    u_k.x.array[:] = uh.x.array
    if rel_change < change_tol:
        print (f"Converged in {k + 1} iterations.")
        print(f"Final relative change: {rel_change:.6e}")
        break

#plotting picard iteration convergence 

plt.figure(figsize=(7, 5))

plt.semilogy(
    range(1, len(rel_changes) + 1),
    rel_changes,
    marker="o"
)

plt.axhline(
    change_tol,
    linestyle="--",
    label="Tolerance = 1e-5"
)

plt.xlabel("Iteration")
plt.ylabel("Relative change")
plt.title("Picard iteration convergence")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("task7_convergence.png", dpi=300)
plt.show()

# ----------------------------------------------------------------------
# Compare with the measurements. For P1 the unknowns are the values in the mesh nodes.
# ----------------------------------------------------------------------
xy = V.tabulate_dof_coordinates()[:, :2]
triangles = np.asarray(V.dofmap.list).reshape(-1, 3)
triangulation = Triangulation(xy[:, 0] / 1000, xy[:, 1] / 1000, triangles)   # km
U = uh.x.array.reshape(-1, 2)
U_obs = u_obs.x.array.reshape(-1, 2)
speed = np.sqrt(U[:, 0] ** 2 + U[:, 1] ** 2)
speed_obs = np.sqrt(U_obs[:, 0] ** 2 + U_obs[:, 1] ** 2)
print(f"Largest speed: computed {speed.max():.0f} m/yr, measured {speed_obs.max():.0f} m/yr")
print(f"Relative difference between computed and measured velocity: "
      f"{np.linalg.norm(U - U_obs) / np.linalg.norm(U_obs):.2f}")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes[0, 0].triplot(triangulation, color="0.3", linewidth=0.3)
axes[0, 0].set_title(f"The mesh: {len(triangles)} triangles, {len(xy)} nodes")
top = np.percentile(speed_obs, 99.5)
for ax, values, title in ((axes[0, 1], speed, "Computed speed [m/yr]"),
                          (axes[1, 0], speed_obs, "Measured speed [m/yr]")):
    image = ax.tripcolor(triangulation, values, shading="gouraud", cmap="viridis", vmin=0, vmax=top)
    fig.colorbar(image, ax=ax, shrink=0.8, extend="max")
    ax.set_title(title)
image = axes[1, 1].tripcolor(triangulation, speed - speed_obs, shading="gouraud",
                             cmap="RdBu_r", vmin=-100, vmax=100)
fig.colorbar(image, ax=axes[1, 1], shrink=0.8, extend="both")
axes[1, 1].set_title("Computed minus measured speed [m/yr]")
for ax in axes.ravel():
    ax.set_aspect("equal")
    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
fig.tight_layout()
fig.savefig("task7_results.png", dpi=300, bbox_inches="tight")
plt.show()
