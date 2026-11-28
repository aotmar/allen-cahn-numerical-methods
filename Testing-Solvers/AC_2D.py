# I will begin testing certain schemes used for the allen-cahn equation. The specific purpose of this document is to check errors, not plotting solutions, however I will do this later, as I do want some visualisations.
# The Allen-Cahn Equation is of the form ∂_t - ϵ² Δu + u³ - u = for x ∈ D ⊂ R^d and t ∈ I = [0,T]
# With homogeneous Neumann BCs n⋅∇u=0 for x ∈ ∂D and t ∈ I (Zero Flux condition)
# And the Initial Condition u(x, t=0) = u₀(x) for x ∈ D
# I will explore many methods of linearisation for a time-discrete version, such as IMEX and others.
# I will also use a manufactured solution on the domain D=[0,1]² of u(x,y,t)=Asin(t)cos(πx)cos(πy), as this maintains the 0 initial condition and has zero flux. Instead of calculating f by hand, I will use sympy to calculate it symbolically
# In the manufactured solution, I will also test different values of the parameter A to see how this behaves with the cubic potential. I will also not set κ and ϵ to be 1, as I want to play around with those later.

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
import sympy as sp # For calculating f(x,y,t)

from dolfinx import plot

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

As, xs, ys, ts, eps= sp.symbols('A x y t epsilon', real=True)
u_ex = As * sp.sin(ts) * sp.cos(sp.pi * xs) * sp.cos(sp.pi * ys)
lap_u = sp.diff(u_ex, xs, 2) + sp.diff(u_ex, ys, 2)
dudt = sp.diff(u_ex, ts)
f_expr = sp.simplify(dudt - eps**2 * lap_u + (u_ex**3 - u_ex))

f_num = sp.lambdify((xs, ys, ts, As, eps), f_expr, 'numpy')
u_num = sp.lambdify((xs, ys, ts, As), u_ex, 'numpy')

def manufactured_prob(t, A, eps):
    f = lambda pt: f_num(pt[0], pt[1], t, A, eps)
    u = lambda pt: u_num(pt[0], pt[1], t, A)
    return f, u

def error_values(Nx, Ny, p, t, T, dt, A, eps):
    num_steps = int(round((T-t)/dt)) # Number of time steps rounded to the nearest integer (wont matter for small dt)
    omega = domain(Nx,Ny) # D=[0,1]²
    V = V_space(omega, p) # V_h ⊂ H¹(D)
    V1 = V_space(omega, 1) # V_h at degree 1 for xdmf output (since higher degree functions are not supported by xdmf). Doesn't affect error-computation, but may affect plotting later on.
    uh_out = fe.Function(V1)

    f_n, u0 = manufactured_prob(t, A, eps)
    f_n1 = manufactured_prob(t+dt, A, eps)[0] # f at t'=t+dt
    uh = f_function(V, u0) # interpolant of initial condition
    un = f_function(V, u0) # duplicate for linear form
    u_ex_fe = f_function(V, u0) # duplicate for error formulation
    f_fe_n = f_function(V, f_n) # interpolant of source term
    f_fe_n1 = f_function(V, f_n1) # duplicate for linear form

    xdmf = io.XDMFFile(omega.comm, "diffusion.xdmf", "w")
    xdmf.write_mesh(omega)
    uh_out.interpolate(uh)
    xdmf.write_function(uh_out, t)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    if Scheme == "FE":
        a = u * v * ufl.dx
        L = ((un + dt * f_fe_n - dt * (un**3 - un)) * v - eps**2 * dt * ufl.dot(ufl.grad(un), ufl.grad(v))) * ufl.dx
        bilinear_form = fe.form(a)
        linear_form = fe.form(L)

    if Scheme == "IMEX":
        a = u * v * ufl.dx + eps**2 * dt * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
        L = (un + dt * f_fe_n1 - dt * (un**3 - un)) * v * ufl.dx
        bilinear_form = fe.form(a)
        linear_form = fe.form(L)

        

    Amat = assemble_matrix(bilinear_form)
    Amat.assemble()
    b = create_vector(fe.extract_function_spaces(linear_form))
    solver = PETSc.KSP().create(omega.comm)
    solver.setOperators(Amat)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)

    l2_error_form = fe.form(ufl.inner(uh - u_ex_fe, uh - u_ex_fe) * ufl.dx) # Symbollic form used later to compute the L² error at every time-step
    h1_error_form = fe.form(ufl.inner(ufl.grad(uh - u_ex_fe), ufl.grad(uh - u_ex_fe)) * ufl.dx)


    l2_errors = [] # Will be filled later at every time-step
    h1_errors = []
    max_l2_error = 0.0 # Will be updated at every time-step
    max_h1_error = 0.0

    if Energy_Calc == 1:
        energy = fe.form(((eps**2 / 2) * ufl.inner(ufl.grad(uh), ufl.grad(uh)) + (uh**2 - 1)**2) * ufl.dx) # Gritzburg-Landau Energy Calculation
        energies = []
        time_energies = []


    for i in range(num_steps):
        f_n = manufactured_prob(t, A, eps)[0]

        t += dt

        f_n1, u_ex = manufactured_prob(t, A, eps)
        f_fe_n.interpolate(f_n) # Updating f_fe_n with the new source term at time t'=t
        f_fe_n1.interpolate(f_n1) # Updating f_fe_n1 with the new source term at time t'=t+dt
        u_ex_fe.interpolate(u_ex) # Updating u_ex_fe with the new exact solution at time t'=t+dt

        with b.localForm() as loc_b:
            loc_b.set(0)
        assemble_vector(b, linear_form)
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

        solver.solve(b, uh.x.petsc_vec)
        uh.x.scatter_forward()

        un.x.array[:] = uh.x.array

        # L² Error Computation
        l2_error_local = fe.assemble_scalar(l2_error_form)
        l2_error_global = omega.comm.allreduce(l2_error_local, op=MPI.SUM)
        l2_error = np.sqrt(l2_error_global)
        l2_errors.append(l2_error)
        max_l2_error = max(max_l2_error, l2_error)

        # H¹ Error Computation
        h1_error_local = fe.assemble_scalar(h1_error_form)
        h1_error_global = omega.comm.allreduce(h1_error_local, op=MPI.SUM)
        h1_error = np.sqrt(l2_error**2 + h1_error_global)
        h1_errors.append(h1_error)
        max_h1_error = max(max_h1_error, h1_error)

        # Energy Computation
        if Energy_Calc == 1:
            energy_local = fe.assemble_scalar(energy)
            energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
            energies.append(energy_global)
            time_energies.append(t)

        uh_out.interpolate(uh)
        xdmf.write_function(uh_out, t)

    xdmf.close()
    Amat.destroy()
    b.destroy()
    solver.destroy()
    if Energy_Calc == 1:
        return max_l2_error, max_h1_error, energies, time_energies
    else:
        return max_l2_error, max_h1_error

# Scheme Setter. "FE" = Forward Euler. "IMEX" = Implicit Explicit. "LSCN" = Linearised Stable Crank-Nicholson.
Scheme = "IMEX"
Energy_Calc = 0
A = 0.5
epsilon = 0.1

Nx, Ny,  p = 32, 32, 2
t, T = 0.0, 2.0

mult = 16

dt_vals = np.array([2**(n/mult) for n in range(-3*mult, -6*mult, -1)])
errors = np.array([error_values(Nx, Ny, p, t, T, dt, A, epsilon) for dt in dt_vals])
l2_errors_vals, h1_error_vals = errors[:,0], errors[:,1]

if Scheme == "FE":
    plt.figure()
    plt.loglog(dt_vals, l2_errors_vals, marker='None', label='L² Error')
    plt.loglog(dt_vals, h1_error_vals, marker='None', label='H¹ Error')
    plt.title('Time-step Refinement Study for Forward Euler Method')
    plt.xlabel('Time Step Size (Δt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('AC_time_FE.pdf')

if Scheme == "IMEX":
    plt.figure()
    plt.loglog(dt_vals, l2_errors_vals, marker='None', label='L² Error')
    plt.loglog(dt_vals, h1_error_vals, marker='None', label='H¹ Error')
    plt.title('Time-step Refinement Study for IMEX')
    plt.xlabel('Time Step Size (dt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig('AC_time_IMEX.pdf')
plt.show()


l2_fit = np.polyfit(np.log10(dt_vals), np.log10(l2_errors_vals), 1)
h1_fit = np.polyfit(np.log10(dt_vals), np.log10(h1_error_vals), 1)
if Scheme == "IMEX":
    print("For IMEX, L2 Error Fit: ||uh-u|| =", 10**l2_fit[1], "x (Δt) ^", l2_fit[0])
    print("For IMEX, H1 Error Fit: ||uh-u|| =", 10**h1_fit[1], "x (Δt) ^", h1_fit[0])




if Energy_Calc == 1:
    Nx, Ny,  p = 64, 64, 2
    t, T = 0.0, 1.0
    dt = 0.01
    l2_error, h1_error, energy_vals, time_vals = error_values(Nx, Ny, p, t, T, dt, A, epsilon)

    if Scheme == "FE":
        plt.figure()
        plt.plot(time_vals, energy_vals, marker='None', label='Energy')
        plt.title('Energy at Different Time Values for Allen-Cahn Equation using Forward Euler Method')
        plt.xlabel('Time (t)')
        plt.ylabel('Energy (Ε)')
        plt.legend()
        plt.savefig('AC_Energy_Fe.pdf')

    if Scheme == "IMEX":
        plt.figure()
        plt.plot(time_vals, energy_vals, marker='None', label='Energy')
        plt.title('Energy at Different Time Values for Allen-Cahn Equation using IMEX')
        plt.xlabel('Time (t)')
        plt.ylabel('Energy (Ε)')
        plt.legend()
        plt.savefig('AC_Energy_IMEX.pdf')

    plt.show()