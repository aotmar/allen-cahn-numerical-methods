# Problem is now defined in 2D, where we have the problem 
# -Δu=f on Ω, 
# u = g on Γ_D, 
# n⋅∇u = h on Γ_N
# where Ω is a 2D domain, Γ_D is the Dirichlet boundary, and Γ_N is the Neumann boundary. 
# The exact solution is not known in general, so we will just visualize the solution.
# I plan on making the domain Ω = [0, 1]², and I will do this with triangular elements
# I will use \Gamma_D be the line along the x-axis, and \Gamma_N be the rest of the boundary.

# The VF is: Find u in V_0 such that ∫_Ω ∇u⋅∇v dΩ = ∫_Ω f v dΩ + ∫_Γ_N h v dS, 
# for all v∈V_0

# I plan on defining functions for each process, as this will make error analysis easier and inputting data will be easier. 
# This is also more professional.

# Importing of Required Libraries
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library
from dolfinx import default_scalar_type # Dolphinx recognised default scalar type
from dolfinx.fem.petsc import LinearProblem as LP# Linear Problem Solver
import matplotlib.pyplot as plt # Plotting Library
import ufl # To define Trial and Test Functions for Variational Forms
import numpy as np # Required for float64 and various other features
import pyvista as pv
pv.OFF_SCREEN = True # Since Linux doesn't have a display GUI, will need to save plots as PDFs

from dolfinx import plot

# Reference Tri-Element Mesh
def domain(Nx, Ny):
    omega = mesh.create_rectangle(
        MPI.COMM_WORLD, 
        [[0.0, 0.0], [1.0, 1.0]],           # Corners of the Rectangle (basically just \Omega = [0, 1]^2)
        [Nx, Ny],                           # Splitting the X and Y components in half, making \Omega split into 4 sub-squares
        cell_type=mesh.CellType.triangle    # Splitting each subsquares into 2 triangles, making a total of 8 triangles in the mesh
    )
    return omega

# Function Space
def V_space(omega, p):
    V = fe.functionspace(omega, ("Lagrange", p))
    return V

def fdim(omega):
    tdim = omega.topology.dim
    fdim = tdim - 1
    return fdim

# Dirichlet Boundary Conditions
def dirichlet_boundary(x, neumann_on=True):
    if neumann_on:
        return np.isclose(x[1], 0)  # y=0 only
# on ∂Ω
    else:
        on_x0 = np.isclose(x[0], 0) 
        on_x1 = np.isclose(x[0], 1)
        on_y0 = np.isclose(x[1], 0)
        on_y1 = np.isclose(x[1], 1)
        return on_x0 | on_x1 | on_y0 | on_y1

def boundary_dofs(V, dirichlet_boundary):
    boundary_dofs = fe.locate_dofs_geometrical(V, dirichlet_boundary)
    return boundary_dofs # Boundary DOFs for Dirichlet Boundary Conditions

def bc(uD, boundary_dofs):
    bc = fe.dirichletbc(uD, boundary_dofs)
    return bc # Boundary Conditions for Dirichlet Boundary Conditions

# Neumann Boundary Conditions along y=1, x=0 and x=1
def neumann_boundary(x):
    return (
        np.isclose(x[0],0) # line at x=0
        |
        np.isclose(x[1],1)
        |
        np.isclose(x[0],1)
    )

def facets_N(omega, fdim, neumann_boundary):
    facets_N = mesh.locate_entities_boundary(omega, fdim, neumann_boundary)
    return facets_N

def facet_tags(omega, fdim, facets_N, marker=1):
    values = np.full_like(facets_N, marker, dtype=np.int32)
    sorted_facets = np.argsort(facets_N)
    facet_tags = mesh.meshtags(omega, fdim, facets_N[sorted_facets], values[sorted_facets])
    return facet_tags

# Neumann Surface Measure (dS)
def ds(omega, facet_tags, marker=1):
    ds = ufl.Measure("ds", domain=omega, subdomain_data=facet_tags, subdomain_id=marker)
    return ds

# Forcing term
def f_function(V, f_expr):
    f_ = fe.Function(V)
    f_.interpolate(f_expr)
    return f_

# Defining the Variational Form
def variational_form(V, f, h, ds):
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx
    if ds is not None:
        L += h * v * ds
    return a, L

def solution(a, L, bc):
    problem = LP(a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="poisson")
    uh = problem.solve()
    return uh

def gradient_space(omega, p):
    W = fe.functionspace(omega, ("DG", max(p - 1, 0), (omega.geometry.dim,)))
    return W

def compute_gradient(V, W, uh):
    grad_u = fe.Function(W)
    grad_expr = fe.Expression(-ufl.grad(uh), W.element.interpolation_points)
    grad_u.interpolate(grad_expr)
    return grad_u

def plot_solution(V, uh, filename, warp=False):
    topology, cell_types, geometry = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)
    grid.point_data["u"] = uh.x.array.real
    grid.set_active_scalars("u")

    plotter = pv.Plotter(off_screen=True)
    if warp:
        warped = grid.warp_by_scalar("u")
        plotter.add_mesh(warped, show_edges=True, cmap="viridis")
    else:
        plotter.add_mesh(grid, show_edges=False, cmap="viridis")
    plotter.view_xy()
    plotter.add_title("Poisson Solution in 2D: u(x,y)", font_size = 14)
    plotter.show_bounds(
        xtitle="x", ytitle="y",
        grid=False, location="outer",
        font_size=10
    )
    plotter.save_graphic(filename)

def plot_gradient(W, grad_u, filename, scale=0.03, n_arrows_per_side=50, clip_percentile=95):
    topology, cell_types, geometry = plot.vtk_mesh(W)
    grid = pv.UnstructuredGrid(topology, cell_types, geometry)

    values = grad_u.x.array.real.reshape(-1, 2)
    vectors = np.zeros((values.shape[0], 3))
    vectors[:, :2] = values
    magnitudes = np.linalg.norm(vectors, axis=1)

    grid.point_data["E"] = vectors           # keep un-normalized here; normalize after probing
    grid.point_data["E_mag"] = magnitudes
    grid.set_active_vectors("E")
    grid.set_active_scalars("E_mag")

    # Build a uniform lattice of sample points over [0,1]x[0,1]
    xs = np.linspace(0, 1, n_arrows_per_side)
    ys = np.linspace(0, 1, n_arrows_per_side)
    xx, yy = np.meshgrid(xs, ys)
    sample_points = pv.PolyData(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)]))

    # Interpolate the field onto that lattice
    sampled = sample_points.sample(grid)

    # Normalize direction at the sampled points only
    svecs = sampled["E"]
    smags = np.linalg.norm(svecs, axis=1)
    safe = np.where(smags > 1e-12, smags, 1.0)
    sampled["E_unit"] = svecs / safe[:, None]
    sampled["E_mag"] = smags
    sampled.set_active_vectors("E_unit")

    glyphs = sampled.glyph(orient="E_unit", scale=False, factor=scale)

    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(grid, scalars="E_mag", cmap="viridis", opacity=0.6,
                      clim=[0, np.percentile(magnitudes, clip_percentile)],
                      scalar_bar_args={"title": "|E|"})
    plotter.add_mesh(glyphs, color="black")
    plotter.view_xy()
    plotter.screenshot(filename)

def delta_approx(x, x0, epsilon):
    r2 = (x[0] - x0[0])**2 + (x[1] - x0[1])**2
    return (1.0 / (2 * np.pi * epsilon**2)) * np.exp(-r2 / (2 * epsilon**2))


# Data for FE space construction
Nx = 200  # X Nodes
Ny = 200  # Y Nodes
p = 3    # Lagrange Polynomial Order

#Turning on Neumann BCs
neumann_on=False
f = lambda x: 50.0*np.sin(np.pi*x[0])
g = lambda x: np.exp(x[0])-1
h = lambda x: np.full_like(x[0], 0.0)

omega = domain(Nx, Ny)
V = V_space(omega, p)

f_fe = f_function(V, f)
g_fe = f_function(V, g)
h_fe = f_function(V, h)

fdimm = fdim(omega)
dirichlet_fn = lambda x: dirichlet_boundary(x, neumann_on)
boundary_dofs_V = boundary_dofs(V, dirichlet_fn)
bc_g = bc(g_fe, boundary_dofs_V)
if neumann_on:
    dS = ds(omega, facet_tags(omega, fdimm, facets_N(omega, fdimm, neumann_boundary), 1), 1)
else:
    dS = None

Var_Form = variational_form(V, f_fe, h_fe, dS)
a, L = Var_Form

uh = solution(a, L, bc_g)

plot_solution(V, uh, "poisson_2D.pdf", False)

W = gradient_space(omega, p)
grad_u = compute_gradient(V, W, uh)
plot_gradient(W, grad_u, "gradient_2D.png", scale = 0.03)

# We can create the manufactured solution to -Δu=f in Ω=[0,1]². 
# Setting u(x,y)=sin(πx)sin(πy), we get f(x,y)=2π²sin(πx)sin(πy). 
# This satisfies u=0 on ∂Ω and the Poisson Problem. 
# We can use this for error analysis

def poisson_fem_error(Nx, Ny, p):
    neumann_on=False
    omega = domain(Nx, Ny)
    x = ufl.SpatialCoordinate(omega)
    V = V_space(omega, p)
    f = lambda x: 2*np.pi**2 * np.sin(np.pi*x[0])*np.sin(np.pi*x[1])
    f_fe = f_function(V, f)
    h = lambda x: np.full_like(x[0], 0.0)
    h_fe = f_function(V, h)
    g = lambda x: np.full_like(x[0], 0.0)
    g_fe = f_function(V, g)

    u_exact_ufl = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])

    fdimm = fdim(omega)
    dirichlet_fn = lambda x: dirichlet_boundary(x, neumann_on)
    boundary_dofs_V = boundary_dofs(V, dirichlet_fn)
    bc_g = bc(g_fe, boundary_dofs_V)
    if neumann_on:
        dS = ds(omega, facet_tags(omega, fdimm, facets_N(omega, fdimm, neumann_boundary), 1), 1)
    else:
        dS = None

    Var_Form = variational_form(V, f_fe, h_fe, dS)
    a, L = Var_Form

    uh = solution(a, L, bc_g)

    L2_error = fe.assemble_scalar(fe.form((uh - u_exact_ufl)**2 * ufl.dx))
    L2_error = np.sqrt(L2_error)

    H1_error = fe.assemble_scalar(fe.form(ufl.dot(ufl.grad(uh)-ufl.grad(u_exact_ufl),ufl.grad(uh)-ufl.grad(u_exact_ufl)) * ufl.dx))
    H1_error = np.sqrt(H1_error)

    return L2_error, H1_error

print(poisson_fem_error(10, 10, 1))

N_values = [5, 10, 20, 40, 80, 160, 320, 640]
h_values = np.array([np.sqrt(2)/N for N in N_values])
poisson_errors = np.array([poisson_fem_error(N, N, 2) for N in N_values])

log_h = np.log10(h_values)
log_errors = np.log10(poisson_errors)
log_L2 = log_errors[:,0]
log_H1 = log_errors[:,1]

p_L2, log_C_L2 = np.polyfit(log_h, log_L2, 1)
p_H1, log_C_H1 = np.polyfit(log_h, log_H1, 1)

print("L2 Error convergence has the fit ||u-u_h|| = ", 10**log_C_L2, "* h ^ ", p_L2)
print("H1 Error convergence has the fit ||u-u_h|| = ", 10**log_C_H1, "* h ^ ", p_H1)


plt.figure()
plt.loglog(h_values, poisson_errors[:,0], 'o-', label='L2 Error')
plt.loglog(h_values, poisson_errors[:,1], 's-', label='H1 Error')
plt.xlabel('Mesh Size (h)')
plt.ylabel('Error')
plt.title('Error Analysis for 2D Poisson Problem')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig("poisson_error_analysis_2D.pdf")
plt.show()