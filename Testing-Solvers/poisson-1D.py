#Poisson Problem Solver Example - 1D FEM with dirichlet boundary conditions

# Problem: - (d^2/dx^2)u = f, 0 < x < 1, u(a) = ua, u(b) = ub, f = 1

# Importing of Required Libraries
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library
from dolfinx import default_scalar_type # Dolphinx recognised default scalar type
from dolfinx.fem.petsc import LinearProblem as LP# Linear Problem Solver
import matplotlib.pyplot as plt # Plotting Library
import ufl # To define Trial and Test Functions and Variational Forms
import numpy as np # Required for float64 and various other features

# Data
a = 0.0
b = 1.0
ua = 0.0
ub = 0.0
N = 5 # Number of Elements in the Mesh
p = 2 # Degree of the Lagrange Polynomials

# For f=1, u(0) = u(1) = 0, the exact solution is u(x) = x(1-x)/2, so we can compare the FEM solution with the exact solution.


# Create mesh and define function space
domain = mesh.create_interval(MPI.COMM_WORLD, N, [a, b], np.float64, gdim=1) # Our Domain \Omega = [a, b] as a Discrete Mesh
f = fe.Constant(domain, default_scalar_type(1.0)) # Defining f as a constant function on \omega
V = fe.functionspace(domain, ("Lagrange", p)) # Hilbert Space of Lagrange Polynomials of degree p

# Dirichlet Boundary Conditions
uD = fe.Function(V) # Defining u is an element of V
uD.interpolate(lambda x: ua + (ub - ua) * (x[0] - a) / (b - a)) # Interpolating the Dirichlet Boundary Conditions

# Mesh Domains
tdim = domain.topology.dim
fdim = tdim - 1

# Determining the Connectivity of the Mesh
domain.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)

# Implementation of Boundary DOFs
boundary_dofs = fe.locate_dofs_topological(V, fdim, boundary_facets)
bc = fe.dirichletbc(uD, boundary_dofs)

# Symbolic Test and Trial Functions
u = ufl.TrialFunction(V) # Trial Function u \in V
v = ufl.TestFunction(V) # Test Function v \in V

# Bilinear and Linear Forms
# For our problem, we have the bilinear form a(u,v) = (du/dx, dv/dx)_2 and the linear form L(v) = (f, v)_2
a_form = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx # Bilinear Form
L_form = f * v * ufl.dx # Linear Form

# Solving the Linear Problem
problem = LP(a_form, L_form, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="poisson"
) # Linear Problem
uh = problem.solve() # Solving the Linear Problem

# Plotting the Solution
x = V.tabulate_dof_coordinates() # Coordinates of the DOFs, so we can use higher order polynomials for plotting
idx = np.argsort(x[:,0]) # Sorting the DOFs based on their x-coordinates
x = x[idx]
y = uh.x.array[idx]
x_sol = np.linspace(a, b, 1000) # For plotting the exact solution
y_sol = x_sol * (1 - x_sol) / 2 # Exact Solution

plt.figure() # Creating a new figure
plt.plot(x_sol, y_sol, "-", label="Exact Solution") # Plotting the Exact Solution
plt.plot(x[:,0], y, "o-",  label="FEM Solution (N={}, p={})".format(N, p)) # Plotting the FEM Solution
plt.xlabel("x") # x-axis label
plt.xlim(a, b) # x-axis limits
plt.ylabel("uh(x)") # y-axis label
plt.ylim(min(y_sol), 0.14) # y-axis limits
plt.title("1D Poisson Problem Solution") # Title of the Plot
plt.legend()
plt.show()
plt.savefig("poisson_solution.pdf") # Saving the figure as a PDF file


# Error Analysis function
def poisson_fem_error(N, p):
    domain = mesh.create_interval(MPI.COMM_WORLD, N, [a, b], np.float64, gdim=1)
    V = fe.functionspace(domain, ("Lagrange", p))
    f = fe.Constant(domain, default_scalar_type(1.0))

    uD = fe.Function(V)
    uD.interpolate(lambda x: ua + (ub - ua) * (x[0] - a) / (b - a))

    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    boundary_facets = mesh.exterior_facet_indices(domain.topology)

    boundary_dofs = fe.locate_dofs_topological(V, fdim, boundary_facets)
    bc = fe.dirichletbc(uD, boundary_dofs)

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    a_form = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L_form = f * v * ufl.dx

    problem = LP(a_form, L_form, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="poisson")
    uh = problem.solve()

    x = ufl.SpatialCoordinate(domain)

    u_exact = (ua + (ub-ua) * (x[0] - a) / (b - a)) + (1/2) * x[0] * (1 - x[0])  # Exact solution

    L2_error = fe.assemble_scalar(fe.form((uh - u_exact)**2 * ufl.dx))
    L2_error = np.sqrt(L2_error)

    H1_error = fe.assemble_scalar(fe.form(ufl.dot(ufl.grad(uh)-ufl.grad(u_exact),ufl.grad(uh)-ufl.grad(u_exact)) * ufl.dx))
    H1_error = np.sqrt(H1_error)

    return L2_error, H1_error

N_values = [10, 20, 40, 80, 160, 320, 640, 1280, 2000]
poisson_errors = np.array([poisson_fem_error(N, 1) for N in N_values])

plt.figure()
plt.loglog(N_values, poisson_errors[:,0], 'o-', label='L2 Error')
plt.loglog(N_values, poisson_errors[:,1], 's-', label='H1 Error')
plt.xlabel('Number of Elements (N)')
plt.ylabel('Error')
plt.title('Error Analysis for 1D Poisson Problem')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig("poisson_error_analysis.pdf")
plt.show()