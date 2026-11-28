# I will begin testing the Non-Linear Crank-Nicholson Scheme explained in my logbook.
# The Allen-Cahn Equation is of the form ∂_t - ϵ² Δu + u³ - u = f for x ∈ D ⊂ R^d and t ∈ I = [0,T]
# With homogeneous Neumann BCs n⋅∇u=0 for x ∈ ∂D and t ∈ I (Zero Flux condition)
# And the Initial Condition u(x, t=0) = u₀(x) for x ∈ D
# I will also use a manufactured solution on the domain D=[0,1]² of u(x,y,t)=sin(t)cos(πx)cos(πy), as this maintains the 0 initial condition and has zero flux. 
# Instead of calculating f by hand, I will use sympy to calculate it symbolically

# Relevant imports
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library
from dolfinx import io

# For the Solver of the Non-Linear Crank Nicholson Scheme
from dolfinx.fem.petsc import NonlinearProblem

import matplotlib.pyplot as plt # Plotting Library
import ufl # To define Trial and Test Functions for Variational Forms
import numpy as np # Required for float64 and various other features
import matplotlib.pyplot as plt
from petsc4py import PETSc
import sympy as sp # For calculating f(x,y,t)

from tqdm import tqdm

import os # For File and Directory Manipulations, since code produces output files

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

xs, ys, ts, eps= sp.symbols('x y t epsilon', real=True)
u_ex = sp.sin(ts) * sp.cos(sp.pi * xs) * sp.cos(sp.pi * ys)
lap_u = sp.diff(u_ex, xs, 2) + sp.diff(u_ex, ys, 2)
dudt = sp.diff(u_ex, ts)
f_expr = sp.simplify(dudt - eps**2 * lap_u + (u_ex**3 - u_ex))

f_num = sp.lambdify((xs, ys, ts, eps), f_expr, 'numpy')
u_num = sp.lambdify((xs, ys, ts), u_ex, 'numpy')

def manufactured_prob(t, eps):
    f = lambda pt: f_num(pt[0], pt[1], t, eps)
    u = lambda pt: u_num(pt[0], pt[1], t)
    return f, u

def error_values(Nx, Ny, p, t, T, dt, eps, conv_flag=False):
    num_steps = int(round((T-t)/dt)) # Number of time steps rounded to the nearest integer (wont matter for small dt)
    omega = domain(Nx,Ny) # D=[0,1]²
    dx = ufl.Measure("dx", domain=omega)
    V = V_space(omega, p) # V_h ⊂ H¹(D)
    V1 = V_space(omega, 1) # V_h at degree 1 for xdmf output (since higher degree functions are not supported by xdmf). Doesn't affect error-computation, but may affect plotting later on.
    uh_out = fe.Function(V1)

    f_n, u0 = manufactured_prob(t, eps) # Extracting initial condition
    f_n1 = manufactured_prob(t+dt, eps)[0] # f at t'=t+dt
    uh = f_function(V, u0) # u^{n+1} during for loop
    un = f_function(V, u0) # u^n during for loop
    u_ex_fe = f_function(V, u0) # duplicate for error formulation
    f_fe_n = f_function(V, f_n) # interpolant of f at t
    f_fe_n1 = f_function(V, f_n1) # interpolant of f at t+dt

    xdmf = io.XDMFFile(omega.comm, f"{OUTPUT_DIR}/ac_2d_ncln.xdmf", "w")
    xdmf.write_mesh(omega)
    uh_out.interpolate(uh)
    xdmf.write_function(uh_out, t)

    v = ufl.TestFunction(V) # test function
    um = (un + uh) / 2 # u^{n+1/2} = (u^{n+1} + u^n)/2

    # F(u, v) = ∫_Ω ((u^{n+1} - u^n)/Δt) v dx - ∫_Ω (f^{n+1} + f^n)/2 v dx + ∫_Ω (((u^{n+1} + u^n)/2)^3 - (u^{n+1} + u^n)/2) v dx + ϵ² ∫_Ω ∇((u^{n+1} + u^n)/2) ⋅ ∇v dx = 0
    F = (((uh - un) / dt - (f_fe_n1 + f_fe_n) / 2 + ((um)**3 - um)) * v * dx + eps**2 * ufl.inner(ufl.grad(um), ufl.grad(v)) * dx)

    l2_error_form = fe.form(ufl.inner(uh - u_ex_fe, uh - u_ex_fe) * dx) # Symbollic form used later to compute the L² error at every time-step
    h1_error_form = fe.form(ufl.inner(ufl.grad(uh - u_ex_fe), ufl.grad(uh - u_ex_fe)) * dx)
    l2_rel_form = fe.form(ufl.inner(u_ex_fe, u_ex_fe) * dx)
    h1_rel_form = fe.form(ufl.inner(ufl.grad(u_ex_fe), ufl.grad(u_ex_fe)) * dx)

    petsc_opts = {
        "snes_type": "newtonls",
        "snes_rtol": 1e-10,
        "snes_atol": 1e-11,
        "snes_max_it": 50,
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    if conv_flag:
        petsc_opts["snes_monitor"] = None
        num_iter_arr = []

    problem = NonlinearProblem(F, uh, petsc_options_prefix="nlcn_", petsc_options=petsc_opts) # No BC statement, since FEniCSx assumes homegeneous Neumann BCs naturally.
    
    l2_error, h1_error, rel_l2_error, rel_h1_error = [], [], [], []
    max_l2_error, max_h1_error, max_l2_rel, max_h1_rel = 0.0, 0.0, 0.0, 0.0 # Will be updated at every time-step

    for i in tqdm(range(num_steps), desc="Processing", colour="cyan", ncols=100, unit="item", ascii=True,  smoothing=0.3):
        f_n = manufactured_prob(t, eps)[0]

        t += dt

        f_n1, u_ex = manufactured_prob(t, eps)
        f_fe_n.interpolate(f_n) # Updating f_fe_n with the new source term at time t'=t
        f_fe_n1.interpolate(f_n1) # Updating f_fe_n1 with the new source term at time t'=t+dt
        u_ex_fe.interpolate(u_ex) # Updating u_ex_fe with the new exact solution at time t'=t+dt

        problem.solve()
        assert problem.solver.getConvergedReason() > 0, f"Newton/SNES failed to converge at step {i}"
        uh.x.scatter_forward()

        un.x.array[:] = uh.x.array

        if conv_flag:
            num_iter = problem.solver.getIterationNumber()
            num_iter_arr.append(num_iter)

        # L² Error Computation
        l2_error_local = fe.assemble_scalar(l2_error_form)
        l2_error_global = omega.comm.allreduce(l2_error_local, op=MPI.SUM)
        l2_error_ = np.sqrt(l2_error_global)
        l2_error.append(l2_error_)
        max_l2_error = max(max_l2_error, l2_error_)
        l2_sol_local = fe.assemble_scalar(l2_rel_form)
        l2_sol_global = omega.comm.allreduce(l2_sol_local, op=MPI.SUM)
        l2_rel_ = np.sqrt(l2_sol_global)
        rel_l2_error.append(l2_error_/l2_rel_)
        max_l2_rel = max(max_l2_rel, l2_error_/l2_rel_)

        # H¹ Error Computation
        h1_error_local = fe.assemble_scalar(h1_error_form)
        h1_error_global = omega.comm.allreduce(h1_error_local, op=MPI.SUM)
        h1_error_ = np.sqrt(h1_error_global)
        h1_error.append(h1_error_)
        max_h1_error = max(max_h1_error, h1_error_)
        h1_sol_local = fe.assemble_scalar(h1_rel_form)
        h1_sol_global = omega.comm.allreduce(h1_sol_local, op=MPI.SUM)
        h1_rel_ = np.sqrt(l2_sol_global + h1_sol_global)
        rel_h1_error.append(h1_error_/h1_rel_)
        max_l2_rel = max(max_h1_rel, h1_error_/h1_rel_)

        uh_out.interpolate(uh)
        xdmf.write_function(uh_out, t)
    
    
    xdmf.close()

    if conv_flag:
        num_iter_arr = np.array(num_iter_arr)
        num_iter_avg = np.mean(num_iter_arr)
        print(f"Converged after an average of {num_iter_avg} iterations")
    return max_l2_error, max_h1_error, max_l2_rel, max_h1_rel

epsilon = 0.01

# Flags, all False by default
Check_convergence = False # To check convergence
h_refinement_study = True # For mesh refinement
time_step_refinement_study = True # For time-step refinement

if Check_convergence:
    Nx, Ny, p = 16, 16, 1
    t, T = 0.0, 1.0
    dt = 0.01
    error_test = error_values(Nx, Ny, p, t, T, dt, epsilon, Check_convergence)
    print("L2 Error = ", error_test[0], "H1 Error = ", error_test[1]) # Print the L2 and H1 Errors for Nx=8, p=2


if h_refinement_study:
    Nx_vals = np.array([n for n in range(10, 40)]) # Nodes
    Ny_vals = Nx_vals
    h_vals = 1/Nx_vals # Finding h-values via h = Δx / Nx
    p = 2 # Polynomial Degree
    t, T = 0.0, 1.0
    dt = 0.01
    error_conv = np.array([error_values(Nx, Ny, p, t, T, dt, epsilon) for Nx, Ny in zip(Nx_vals, Ny_vals)]) # Array to compute the errors for a variety of Nx values
    l2_error_vals, h1_error_vals = error_conv[:, 0], error_conv[:,1] # Seperate the two arrays for plotting

    l2_fit = np.polyfit(np.log10(h_vals), np.log10(l2_error_vals), 1)
    l2_fit_arr = 10**l2_fit[1] * h_vals**l2_fit[0]
    h1_fit = np.polyfit(np.log10(h_vals), np.log10(h1_error_vals), 1)
    h1_fit_arr = 10**h1_fit[1] * h_vals ** h1_fit[0]
    print("L2 Fit: ||u-uh|| =", 10**l2_fit[1], "x h ^", l2_fit[0])
    print("H1 Fit: ||u-uh|| =", 10**h1_fit[1], "x h ^", h1_fit[0])


    # Plotting
    plt.figure()
    plt.loglog(h_vals, l2_error_vals, marker="None", color="C0", label="L2 Error") # Log-Log Plot of the L2 Error
    plt.loglog(h_vals, l2_fit_arr, linestyle="--", color="C0", label=f"L2 Exponent: {round(l2_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.loglog(h_vals, h1_error_vals, marker="None", color="C1", label="H1 Error") # Log-Log Plot of the L2 Error
    plt.loglog(h_vals, h1_fit_arr, linestyle="--", color="C1", label=f"H1 Exponent: {round(h1_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.title(f'Mesh Refinement Study for NLCN Scheme for p={p}')
    plt.xlabel('Mesh Size (h)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(f"{OUTPUT_DIR}/AC_h_NLCN.pdf")



if time_step_refinement_study:
    Nx, Ny,  p = 100, 100, 1
    t, T = 0.0, 1.0

    mult = 8

    dt_vals = np.array([10**(n/mult) for n in range(-1*mult, 0*mult, 1)])
    errors = np.array([error_values(Nx, Ny, p, t, T, dt, epsilon) for dt in dt_vals])
    l2_error_vals, h1_error_vals = errors[:,0], errors[:,1]

    l2_fit = np.polyfit(np.log10(dt_vals), np.log10(l2_error_vals), 1)
    h1_fit = np.polyfit(np.log10(dt_vals), np.log10(h1_error_vals), 1)
    l2_fit_arr = 10**l2_fit[1] * dt_vals**l2_fit[0]
    h1_fit_arr = 10**h1_fit[1] * dt_vals**h1_fit[0]
    print("L2 Fit: ||u-uh|| =", 10**l2_fit[1], "x Δt ^", l2_fit[0])
    print("H1 Fit: ||u-uh|| =", 10**h1_fit[1], "x Δt ^", h1_fit[0])

    plt.figure()
    plt.loglog(dt_vals, l2_error_vals, marker="None", color="C0", label="L2 Error")
    plt.loglog(dt_vals, l2_fit_arr, linestyle="--", color="C0", label=f"L2 Fit: {round(l2_fit[0], ndigits=2)}")
    plt.loglog(dt_vals, h1_error_vals, marker="None", color="C1", label="H1 Error")
    plt.loglog(dt_vals, h1_fit_arr, linestyle="--", color="C1", label=f"H1 Fit: {round(h1_fit[0], ndigits=2)}")
    plt.title('Time-step Refinement Study for NLCN Scheme')
    plt.xlabel('Time Step Size (Δt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(f"{OUTPUT_DIR}/AC_time_NLCN.pdf")