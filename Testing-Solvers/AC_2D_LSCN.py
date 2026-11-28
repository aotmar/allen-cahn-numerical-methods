# I will begin testing the Linearised Stable Crank-Nicholson Scheme explained in my logbook.
# The Allen-Cahn Equation is of the form ∂_t - ϵ² Δu + u³ - u = f for x ∈ D ⊂ R^d and t ∈ I = [0,T]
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
pv.OFF_SCREEN = True # Since Linux doesn't have a display GUI, will need to save plots as .pdf/.gif
import matplotlib.pyplot as plt
from petsc4py import PETSc
import sympy as sp # For calculating f(x,y,t)

from dolfinx import plot
from tqdm import tqdm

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

def error_values(Nx, Ny, p, t, T, dt, A, eps, kap):
    num_steps = int(round((T-t)/dt)) # Number of time steps rounded to the nearest integer (wont matter for small dt)
    omega = domain(Nx,Ny) # D=[0,1]²
    dx = ufl.Measure("dx", domain=omega)
    V = V_space(omega, p) # V_h ⊂ H¹(D)
    V1 = V_space(omega, 1) # V_h at degree 1 for xdmf output (since higher degree functions are not supported by xdmf). Doesn't affect error-computation, but may affect plotting later on.
    uh_out = fe.Function(V1)

    f_n, u0 = manufactured_prob(t, A, eps) # Extracting initial condition
    f_n1 = manufactured_prob(t+dt, A, eps)[0] # f at t'=t+dt
    uh = f_function(V, u0) # interpolant of initial condition
    un = f_function(V, u0) # duplicate for linear form
    u_tilde = f_function(V, u0) # For storing results from predictor step
    u_ex_fe = f_function(V, u0) # duplicate for error formulation
    f_fe_n = f_function(V, f_n) # interpolant of f at t
    f_fe_n1 = f_function(V, f_n1) # interpolant of f at t+dt

    xdmf = io.XDMFFile(omega.comm, "ac_2d_lscn.xdmf", "w")
    xdmf.write_mesh(omega)
    uh_out.interpolate(uh)
    xdmf.write_function(uh_out, t)

    # Determining ̃u^{n+1} (Predictor Step using modified IMEX approach)
    u_trial1, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    fkappa_un = (1+kap) * un - un**3  # f_κ(u^n)

    a1 = ((1 + kap*dt) * u_trial1 * v * dx
            + eps**2 * dt * ufl.dot(ufl.grad(u_trial1), ufl.grad(v)) * dx)
    L1 = (un * v * dx
          + dt * (fkappa_un + f_fe_n1) * v * dx)

    bilinear_form1 = fe.form(a1)
    linear_form1 = fe.form(L1)
    A1mat = assemble_matrix(bilinear_form1)
    A1mat.assemble()
    b1 = create_vector(fe.extract_function_spaces(linear_form1))
    solver1 = PETSc.KSP().create(omega.comm)
    solver1.setOperators(A1mat)
    solver1.setType(PETSc.KSP.Type.PREONLY)
    solver1.getPC().setType(PETSc.PC.Type.LU)

    # Determining u^{n+1}
    u_trial2, v2 = ufl.TrialFunction(V), ufl.TestFunction(V)
    un12 = (u_tilde+un)/2
    fkappa_CN = (1 + kap) * un12 - un12**3  # f_κ((ũ^{n+1}+u^n)/2)

    a2 = ((1 + 0.5*kap*dt) * u_trial2 * v2 * dx
      + 0.5 * eps**2 * dt * ufl.dot(ufl.grad(u_trial2), ufl.grad(v2)) * dx)
    L2 = ((1 - 0.5*kap*dt) * un * v2 * dx
      - 0.5 * eps**2 * dt * ufl.dot(ufl.grad(un), ufl.grad(v2)) * dx
      + dt * ((f_fe_n1 + f_fe_n) / 2 + fkappa_CN) * v2 * dx)

    bilinear_form2 = fe.form(a2)
    linear_form2 = fe.form(L2)
    A2mat = assemble_matrix(bilinear_form2)
    A2mat.assemble()
    b2 = create_vector(fe.extract_function_spaces(linear_form2))
    solver2 = PETSc.KSP().create(omega.comm)
    solver2.setOperators(A2mat)
    solver2.setType(PETSc.KSP.Type.PREONLY)
    solver2.getPC().setType(PETSc.PC.Type.LU)


    l2_error_form = fe.form(ufl.inner(uh - u_ex_fe, uh - u_ex_fe) * dx) # Symbollic form used later to compute the L² error at every time-step
    h1_error_form = fe.form(ufl.inner(ufl.grad(uh - u_ex_fe), ufl.grad(uh - u_ex_fe)) * dx)



    l2_error, h1_error = [], []
    max_l2_error, max_h1_error = 0.0, 0.0 # Will be updated at every time-step
    h=1/np.sqrt(Nx**2+Ny**2)

    for i in tqdm(range(num_steps), desc=f"Processing for h={round(h, 4)}", colour="cyan", ncols=80, unit="item", ascii=True,  smoothing=0.3):
        g_n = manufactured_prob(t, A, eps)[0]

        t += dt

        g_n1, u_ex = manufactured_prob(t, A, eps)
        f_fe_n.interpolate(f_n) # Updating f_fe_n with the new source term at time t'=t
        f_fe_n1.interpolate(f_n1) # Updating f_fe_n1 with the new source term at time t'=t+dt
        u_ex_fe.interpolate(u_ex) # Updating u_ex_fe with the new exact solution at time t'=t+dt

        with b1.localForm() as loc_b1:
            loc_b1.set(0)
        assemble_vector(b1, linear_form1)
        b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        solver1.solve(b1, u_tilde.x.petsc_vec)
        u_tilde.x.scatter_forward()

        # --- Stage 2 solve: get u^{n+1}, using u_tilde from stage 1 ---
        with b2.localForm() as loc_b2:
            loc_b2.set(0)
        assemble_vector(b2, linear_form2)
        b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        solver2.solve(b2, uh.x.petsc_vec)
        uh.x.scatter_forward()

        un.x.array[:] = uh.x.array


        # L² Error Computation
        l2_error_local = fe.assemble_scalar(l2_error_form)
        l2_error_global = omega.comm.allreduce(l2_error_local, op=MPI.SUM)
        l2_error_ = np.sqrt(l2_error_global)
        l2_error.append(l2_error_)
        max_l2_error = max(max_l2_error, l2_error_)

        # H¹ Error Computation
        h1_error_local = fe.assemble_scalar(h1_error_form)
        h1_error_global = omega.comm.allreduce(h1_error_local, op=MPI.SUM)
        h1_error_ = np.sqrt(l2_error_**2 + h1_error_global)
        h1_error.append(h1_error_)
        max_h1_error = max(max_h1_error, h1_error_)

        uh_out.interpolate(uh)
        xdmf.write_function(uh_out, t)

    xdmf.close()
    A1mat.destroy()
    b1.destroy()
    A2mat.destroy()
    b2.destroy()
    solver1.destroy()
    solver2.destroy()

    return max_l2_error, max_h1_error

A = 0.1
epsilon = 0.05
kappa = 2

p=6
t, T = 0.0, 0.2

dt=0.00005
N_vals = np.array([2**n for n in range(1,6)])
h_vals = 1/np.sqrt(2*N_vals**2)

errors = np.array([error_values(N, N, p, t, T, dt, A, epsilon, kappa) for N in N_vals])
l2_error_vals, h1_error_vals = errors[:,0], errors[:,1]

plt.figure()
plt.loglog(h_vals, l2_error_vals, marker="o", label="L2 Error")
plt.loglog(h_vals, h1_error_vals, marker="o", label="H1 Error")
plt.title(f'Mesh Refinement Study for LSCN Scheme for p={p}')
plt.xlabel('Mesh Size (h)')
plt.ylabel('Error')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig(f'AC_mesh_LSCN_{p}.pdf')

l2_fit = np.polyfit(np.log10(h_vals), np.log10(l2_error_vals), 1)
h1_fit = np.polyfit(np.log10(h_vals), np.log10(h1_error_vals), 1)
print("L2 Fit: ||u-uh|| =", round(10**l2_fit[1], 3), "x h ^", round(l2_fit[0],3))
print("H1 Fit: ||u-uh|| =", round(10**h1_fit[1], 3), "x h ^", round(h1_fit[0],3))