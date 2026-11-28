# The new problem is one fairly similar to the Poisson problem, but with an added time component, 
# aka d/dt(u)-Δu = f(t,x,y) in Ω × I
# Where Ω⊂R^2 and I=[t_i,t_f]. 
# We have the boundary conditions:
# u=g on Γ_D × I (Dirichlet BC) and
# n⋅∇u = h on Γ_n × I (Neumann BC) 
# and the Initial Condition:
# u(0,x,y) = u⁰(x,y) ∀x∈Ω

# The specific purpose is error-estimation in time for the heat equation, so I will use a manufactured solution to do so.
# An easy domain is Ω = [0,1]², and a manufactured solution is u(t,x,y) = sin(t) * sin(πx) * sin(πy), which has the source term f(t,x,y) = (cos(t) + 2π²sin(t)) * sin(πx) * sin(πy)
# This gives Γ_N=∅ and Γ_D=∂Ω, and the initial condition u⁰(x,y) = 0. The Dirichlet BC is g(t,x,y) = 0, and the Neumann BC is h(t,x,y) = 0.

# Relevant imports
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library
from dolfinx import default_scalar_type # Dolphinx recognised default scalar type
from dolfinx import io
from dolfinx.fem.petsc import (
    assemble_vector,
    assemble_matrix,
    create_vector,
    apply_lifting,
    set_bc,
)
from dolfinx.fem.petsc import LinearProblem as LP# Linear Problem Solver
import matplotlib.pyplot as plt # Plotting Library
import ufl # To define Trial and Test Functions for Variational Forms
import numpy as np # Required for float64 and various other features
import pyvista as pv
pv.OFF_SCREEN = True # Since Linux doesn't have a display GUI, will need to save plots as PDFs
import matplotlib.pyplot as plt
from petsc4py import PETSc

from dolfinx import plot

# Since our equation is linear in time, it doesnt matter what starting time we have, so I'll set t_i=0 and t_f=T s.t. I=[0,T]
# Reference Tri-Element Mesh
def domain(Nx, Ny):
    omega = mesh.create_rectangle(
        MPI.COMM_WORLD, 
        [[0.0, 0.0], [1.0, 1.0]],           # Corners of the Rectangle (just saying Ω = [0, 1]²)
        [Nx, Ny],                           # Splitting the X and Y components in half, making Ω split into N² sub-squares
        cell_type=mesh.CellType.triangle    # Splitting each subsquares into 2 triangles, making a total of 2*N² triangles in the mesh
    )
    return omega

# Function Space
def V_space(omega, p):
    V = fe.functionspace(omega, ("Lagrange", p))
    return V

def fdimm(omega):
    tdim = omega.topology.dim
    fdim = tdim - 1
    return fdim

# Interpolant of a function
def f_function(V, f_expr):
    f_ = fe.Function(V)
    f_.interpolate(f_expr)
    return f_

def dirichlet_bounary(x):
    on_x0 = np.isclose(x[0], 0) 
    on_x1 = np.isclose(x[0], 1)
    on_y0 = np.isclose(x[1], 0)
    on_y1 = np.isclose(x[1], 1)
    return on_x0 | on_x1 | on_y0 | on_y1   

def boundary_dofs(V, dirichlet_boundary):
    boundary_dofs = fe.locate_dofs_geometrical(V, dirichlet_boundary)
    return boundary_dofs 

def bc(uD, boundary_dofs):
    bc = fe.dirichletbc(uD, boundary_dofs)
    return bc

def manufactured_prob(t):
    f = lambda x: (np.cos(t) + 2*np.pi**2*np.sin(t)) * np.sin(np.pi*x[0]) * np.sin(np.pi*x[1])
    u_ex = lambda x: np.sin(t) * np.sin(np.pi*x[0]) * np.sin(np.pi*x[1])
    return f, u_ex

def error_values(Nx, Ny, p, t, T, dt):
    num_steps = int(round((T-t)/dt)) # Number of time steps rounded up to the nearest integer (wont matter for small dt)
    omega = domain(Nx,Ny) # Ω=[0,1]²
    V = V_space(omega, p) # V_h ⊂ H¹(Ω)
    V1 = V_space(omega, 1) # V_h at degree 1 for xdmf output (since higher degree functions are not supported by xdmf). Doesn't affect error-computation.
    uh_out = fe.Function(V1)

    f_n, u0 = manufactured_prob(t)
    f_n1 = manufactured_prob(t+dt)[0] # f at t'=t+dt
    uh = f_function(V, u0) # interpolant of initial condition
    un = f_function(V, u0) # duplicate for linear form
    u_ex_fe = f_function(V, u0) # duplicate for error formulation
    f_fe_n = f_function(V, f_n) # interpolant of source term
    f_fe_n1 = f_function(V, f_n1) # duplicate for linear form

    g = lambda x: np.full_like(x[0], 0.0)
    g_fe = f_function(V, g) # interpolant of Dirichlet BC values

    fdim = fdimm(omega)
    dirichlet_fn = lambda x: dirichlet_bounary(x)
    boundary_dofs_V = boundary_dofs(V, dirichlet_fn)
    bc_g = bc(g_fe, boundary_dofs_V)

    xdmf = io.XDMFFile(omega.comm, "diffusion.xdmf", "w")
    xdmf.write_mesh(omega)
    uh_out.interpolate(uh)
    xdmf.write_function(uh_out, t)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    if Scheme == "BE":
        a = u * v * ufl.dx + dt * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = (un + dt * f_fe_n1) * v * ufl.dx
        bilinear_form = fe.form(a)
        linear_form = fe.form(L)
    if Scheme == "FE":
        a = u * v * ufl.dx
        L = ((un + dt * f_fe_n) * v - dt * ufl.dot(ufl.grad(un), ufl.grad(v))) * ufl.dx
        bilinear_form = fe.form(a)
        linear_form = fe.form(L)
    if Scheme == "CN":
        a = u * v * ufl.dx + 0.5 * dt * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = ((un + 0.5 * dt * f_fe_n1 + 0.5 * dt * f_fe_n) * v - 0.5 * dt * ufl.dot(ufl.grad(un), ufl.grad(v))) * ufl.dx
        bilinear_form = fe.form(a)
        linear_form = fe.form(L)

    A = assemble_matrix(bilinear_form, bcs = [bc_g])
    A.assemble()
    b = create_vector(fe.extract_function_spaces(linear_form))
    solver = PETSc.KSP().create(omega.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    error_form = fe.form(ufl.inner(uh - u_ex_fe, uh - u_ex_fe) * ufl.dx) # Symbollic form used later to compute the L² error at every time-step
    h1_error_form = fe.form(ufl.inner(ufl.grad(uh - u_ex_fe), ufl.grad(uh - u_ex_fe)) * ufl.dx)\

    l2_errors = [] # Will be filled later at every time-step
    h1_errors = []
    max_l2_error = 0.0 # Will be updated at every time-step
    max_h1_error = 0.0

    for i in range(num_steps):
        f_n = manufactured_prob(t)[0] # f at t'=t

        t += dt

        f_n1, u_ex = manufactured_prob(t)
        f_fe_n.interpolate(f_n) # Updating f_fe_n with the new source term at time t'=t
        f_fe_n1.interpolate(f_n1) # Updating f_fe_n1 with the new source term at time t'=t+dt
        u_ex_fe.interpolate(u_ex) # Updating u_ex_fe with the new exact solution at time t'=t+dt

        # Update the right hand side reusing the initial vector
        with b.localForm() as loc_b:
            loc_b.set(0)
        assemble_vector(b, linear_form)

        # Apply Dirichlet boundary condition to the vector
        apply_lifting(b, [bilinear_form], [[bc_g]])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b, [bc_g])

        # Solve linear problem
        solver.solve(b, uh.x.petsc_vec)
        uh.x.scatter_forward()

        # Update solution at previous time step (u_n)
        un.x.array[:] = uh.x.array

        # L² Error Computation
        error_local = fe.assemble_scalar(error_form)
        error_global = omega.comm.allreduce(error_local, op=MPI.SUM)
        l2_error = np.sqrt(error_global)
        l2_errors.append(l2_error)
        max_l2_error = max(max_l2_error, l2_error)

        # H¹ Error Computation
        h1_error_local = fe.assemble_scalar(h1_error_form)
        h1_error_global = omega.comm.allreduce(h1_error_local, op=MPI.SUM)
        h1_error = np.sqrt(l2_error**2 + h1_error_global)
        h1_errors.append(h1_error)
        max_h1_error = max(max_h1_error, h1_error)

        # Write solution to file
        uh_out.interpolate(uh)
        xdmf.write_function(uh_out, t)

    xdmf.close()
    A.destroy()
    b.destroy()
    solver.destroy()
    return max_l2_error, max_h1_error

# Scheme setter. "CN" = Crank-Nicholson scheme. "FE" = Forward-Euler Scheme. "BE" = Backwards-Euler Scheme
Scheme = "BE"

# Time-step refinement study
Nx, Ny, p = 64, 64, 2
t, T = 0.0, 20.0

mult = 16

dt_vals = np.array([2**(n/mult) for n in range(5*mult, -4*mult, -1)])
errors = np.array([error_values(Nx, Ny, p, t, T, dt) for dt in dt_vals])
l2_errors_vals, h1_error_vals = errors[:,0], errors[:,1]

if Scheme == "BE":
    plt.figure()
    plt.loglog(dt_vals, l2_errors_vals, marker='None', label='L² Error')
    plt.loglog(dt_vals, h1_error_vals, marker='None', label='H¹ Error')
    plt.title('Time-step Refinement Study for Backward Euler Method')
    plt.xlabel('Time Step Size (dt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('heat_time_refinement_BE.pdf')

if Scheme == "FE":
    plt.figure()
    plt.loglog(dt_vals, l2_errors_vals, marker='None', label='L² Error')
    plt.loglog(dt_vals, h1_error_vals, marker='None', label='H¹ Error')
    plt.title('Time-step Refinement Study for Forward Euler Method')
    plt.xlabel('Time Step Size (Δt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('heat_time_refinement_FE.pdf')

if Scheme == "CN":
    plt.figure()
    plt.loglog(dt_vals, l2_errors_vals, marker='None', label='L² Error')
    plt.loglog(dt_vals, h1_error_vals, marker='None', label='H¹ Error')
    plt.title('Time-step Refinement Study for Crank-Nicolson Method')
    plt.xlabel('Time Step Size (dt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('heat_time_refinement_CN.pdf')
plt.show()

l2_fit = np.polyfit(np.log10(dt_vals), np.log10(l2_errors_vals), 1)
h1_fit = np.polyfit(np.log10(dt_vals), np.log10(h1_error_vals), 1)
print("L2 error fit: ||e||≈", 10**l2_fit[1], "× Δt ^", l2_fit[0])
print("H1 error fit: ||e||≈", 10**h1_fit[1], "× Δt ^", h1_fit[0])