#================================================================================================
# I will be doing refinement studies in this code.
# The manufactured solution is u(t,x) = sin(t)cos(πx), D = [0,1], I=[0,4], 
# Forcing term: g = ∂u/∂t - ϵ²∂²u/∂x² + u³ - u, which is calculated via sympy.
#================================================================================================

# Relevent Imports
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library

# For the Linear Solver of the Linear Stabalised Crank-Nicolson Scheme
from dolfinx.fem.petsc import (
    assemble_vector,
    assemble_matrix,
    create_vector,
    apply_lifting,
    set_bc,
)

# Plotting Library
import matplotlib.pyplot as plt

import ufl # Symbolic Integration Program
import numpy as np
from petsc4py import PETSc
import sympy as sp # For calculating the forcing term symbolically
from tqdm import tqdm

import os # For File and Directory Manipulations, since code produces output files

OUTPUT_DIR = "outputs_refinement"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def domain(N):
    omega = mesh.create_interval(
        MPI.COMM_WORLD, 
        N, # Splitting our Domain into N + 1 Evenly Spaced Intervals
        [0.0, 1.0] # Our Domain
    )
    return omega

def V_space(D, p):
    V = fe.functionspace(D, ("Lagrange", p))
    return V

def f_function(V, f_expr):
    f_ = fe.Function(V)
    f_.interpolate(f_expr)
    return f_

# Symbolic Computation of the forcing term
xs, ts, epss = sp.symbols('x t ϵ', real=True)
u_ex = sp.sin(ts) * sp.cos(sp.pi * xs)
du_dx = sp.diff(u_ex, xs) # ∂u/∂x
d2u_dx2 = sp.diff(du_dx, xs) # ∂²u/∂x²
du_dt = sp.diff(u_ex, ts) # ∂u/∂t

g_ex = du_dt - epss ** 2 * d2u_dx2 + u_ex ** 3 - u_ex # g = ∂u/∂t - ϵ² ∂²u/∂x² + u³ - u

u_num = sp.lambdify((xs, ts), u_ex, 'numpy')
g_num = sp.lambdify((xs, ts, epss), g_ex, 'numpy')

def functions(t, ϵ):
    u_ = lambda pt: u_num(pt[0], t)
    g_ = lambda pt: g_num(pt[0], t, ϵ)
    return u_, g_

def solution(t, T, dt, N, p, ϵ, κ):
    # Initial Set-Up for the Solver
    num_steps = round((T - t) / dt)
    D = domain(N) # D = [0,1]
    V = V_space(D, p)
    dx = ufl.Measure("dx", domain=D) # Measure for non-linear problem, which FEniCSx decides.
    # Measure for error computation. Quadratures based measures converge quickly for smooth functions like sin and cos, so a degree ≥ 8 will most likely converge. 
    # Since the FEM solution has degree p, a quadrature of degree max(8, p) will also converge
    dx_err = ufl.Measure("dx", domain=D, metadata={'quadrature_degree': max(8, p)}) 

    dt_c  = fe.Constant(D, PETSc.ScalarType(dt))
    κ_c = fe.Constant(D, PETSc.ScalarType(κ))
    ϵ_c = fe.Constant(D, PETSc.ScalarType(ϵ))

    u_0, g_n = functions(t, ϵ)
    g_n1 = functions(t + dt, ϵ)[1]

    uh = f_function(V, u_0)
    un = f_function(V, u_0)
    u_tild = f_function(V, u_0)
    x = ufl.SpatialCoordinate(D)
    t_c = fe.Constant(D, PETSc.ScalarType(t))
    u_ex_fe = ufl.sin(t_c) * ufl.cos(ufl.pi * x[0])

    g_n_fe = f_function(V, g_n)
    g_n1_fe = f_function(V, g_n1)

    v = ufl.TestFunction(V)

    fkappa_un = (1 + κ_c) * un - un**3  # f_κ(u^n)
    u_trial1 = ufl.TrialFunction(V)
    
    a1 = ((1 + κ_c * dt_c) * u_trial1 * v * dx
                + ϵ_c ** 2 * dt * ufl.dot(ufl.grad(u_trial1), ufl.grad(v)) * dx)
    L1 = (un * v * dx
              + dt_c * (fkappa_un + g_n1_fe) * v * dx)

    bilinear_form1 = fe.form(a1)
    linear_form1 = fe.form(L1)
    A1mat = assemble_matrix(bilinear_form1)
    A1mat.assemble()
    b1 = create_vector(fe.extract_function_spaces(linear_form1))
    solver1 = PETSc.KSP().create(D.comm)
    solver1.setOperators(A1mat)
    solver1.setType(PETSc.KSP.Type.PREONLY)
    solver1.getPC().setType(PETSc.PC.Type.LU)

    # Determining u^{n+1}
    u_trial2, v2 = ufl.TrialFunction(V), ufl.TestFunction(V)
    u_mtild = (u_tild + un)/2
    fkappa_CN = (1 + κ_c) * u_mtild - u_mtild**3  # f_κ((ũ^{n+1}+u^n)/2)

    a2 = ((1 + 0.5 * κ_c * dt_c) * u_trial2 * v2 * dx
      + 0.5 * ϵ_c ** 2 * dt_c * ufl.dot(ufl.grad(u_trial2), ufl.grad(v2)) * dx)
    L2 = ((1 - 0.5 * κ_c *dt_c) * un * v2 * dx
      - 0.5 * ϵ_c ** 2 * dt_c * ufl.dot(ufl.grad(un), ufl.grad(v2)) * dx
      + dt_c * ((g_n1_fe + g_n_fe) / 2 + fkappa_CN) * v2 * dx)

    bilinear_form2 = fe.form(a2)
    linear_form2 = fe.form(L2)
    A2mat = assemble_matrix(bilinear_form2)
    A2mat.assemble()
    b2 = create_vector(fe.extract_function_spaces(linear_form2))
    solver2 = PETSc.KSP().create(D.comm)
    solver2.setOperators(A2mat)
    solver2.setType(PETSc.KSP.Type.PREONLY)
    solver2.getPC().setType(PETSc.PC.Type.LU)

    l2_error_form = fe.form(ufl.inner(uh - u_ex_fe, uh - u_ex_fe) * dx_err) # Symbollic form used later to compute the L² error at every time-step
    h1_error_form = fe.form(ufl.inner(ufl.grad(uh - u_ex_fe), ufl.grad(uh - u_ex_fe)) * dx_err) # Symbollic form used to later compute the H¹ seminorm, which when added to the L² norm will reproduce the H¹ norm.

    l2_error, h1_error = [], []
    max_l2_error, max_h1_error = 0.0, 0.0 # Will be updated at every time-step

    for i in tqdm(range(num_steps), desc="Processing", colour="cyan", ncols=100, unit="item", ascii=True,  smoothing=0.3):
        g_n = functions(t, ϵ)[1]
        g_n_fe.interpolate(g_n)

        t += dt

        t_c.value = t

        g_n1 = functions(t, ϵ)[1]
        g_n1_fe.interpolate(g_n1)

        with b1.localForm() as loc_b1:
            loc_b1.set(0)
        assemble_vector(b1, linear_form1)
        b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        solver1.solve(b1, u_tild.x.petsc_vec)
        u_tild.x.scatter_forward()
        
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
        l2_error_global = D.comm.allreduce(l2_error_local, op=MPI.SUM)
        l2_error_ = np.sqrt(l2_error_global)
        l2_error.append(l2_error_)
        max_l2_error = max(max_l2_error, l2_error_)

        # H¹ Error Computation
        h1_error_local = fe.assemble_scalar(h1_error_form)
        h1_error_global = D.comm.allreduce(h1_error_local, op=MPI.SUM)
        h1_error_ = np.sqrt(h1_error_global + l2_error_ ** 2)
        h1_error.append(h1_error_)
        max_h1_error = max(max_h1_error, h1_error_)

    return max_l2_error, max_h1_error

# Flags:
h_refinement_study = False
dt_refinement_study = True

if h_refinement_study:
    N_vals = np.array([2, 4, 8, 16, 32, 64])
    h_vals = 1 / (N_vals)

    κ = 2

    p = 3
    T = 1
    ϵ = 0.2
    dt = 0.0001

    results = np.array([solution(0, T, dt, N, p, ϵ, κ) for N in N_vals])

    l2_errors, h1_errors = results[:, 0], results[:, 1]

    l2_fit = np.polyfit(np.log10(h_vals), np.log10(l2_errors), 1)
    h1_fit = np.polyfit(np.log10(h_vals), np.log10(h1_errors), 1)
    l2_fit_arr = 10 ** l2_fit[1] * h_vals ** l2_fit[0]
    h1_fit_arr = 10 ** h1_fit[1] * h_vals ** h1_fit[0]

    print(f"L2 Fit: ||u-uh|| = {10**l2_fit[1]:.2e} × h ^ {l2_fit[0]:.2e}")
    print(f"H1 Fit: ||u-uh|| = {10**h1_fit[1]:.2e} × h ^ {h1_fit[0]:.2e}")

    # Plotting
    plt.figure()
    plt.loglog(h_vals, l2_errors, marker="o", color="C0", label="L2 Error") # Log-Log Plot of the L2 Error
    plt.loglog(h_vals, l2_fit_arr, linestyle="--", color="C0", label=f"L2 Exponent: {round(l2_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.loglog(h_vals, h1_errors, marker="o", color="C1", label="H1 Error") # Log-Log Plot of the L2 Error
    plt.loglog(h_vals, h1_fit_arr, linestyle="--", color="C1", label=f"H1 Exponent: {round(h1_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.title(f'Mesh Refinement Study for LSCN Scheme for p={p}')
    plt.xlabel('Mesh Size (h)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(f"{OUTPUT_DIR}/AC_h_LSCN_{p}.pdf")

if dt_refinement_study:
    dt_vals = np.array([2**(-n) for n in range(1, 10)])

    κ = 2

    N = 256
    p = 3
    T = 1
    ϵ = 0.2

    results = np.array([solution(0, T, dt, N, p, ϵ, κ) for dt in dt_vals])

    l2_errors, h1_errors = results[:, 0], results[:, 1]

    l2_fit = np.polyfit(np.log10(dt_vals), np.log10(l2_errors), 1)
    h1_fit = np.polyfit(np.log10(dt_vals), np.log10(h1_errors), 1)
    l2_fit_arr = 10 ** l2_fit[1] * dt_vals ** l2_fit[0]
    h1_fit_arr = 10 ** h1_fit[1] * dt_vals ** h1_fit[0]

    print(f"L2 Fit: ||u-uh|| = {10**l2_fit[1]:.2e} × (Δt) ^ {l2_fit[0]:.2e}")
    print(f"H1 Fit: ||u-uh|| = {10**h1_fit[1]:.2e} × (Δt) ^ {h1_fit[0]:.2e}")

    # Plotting
    plt.figure()
    plt.loglog(dt_vals, l2_errors, marker="o", color="C0", label="L2 Error") # Log-Log Plot of the L2 Error
    plt.loglog(dt_vals, l2_fit_arr, linestyle="--", color="C0", label=f"L2 Exponent: {round(l2_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.loglog(dt_vals, h1_errors, marker="o", color="C1", label="H1 Error") # Log-Log Plot of the L2 Error
    plt.loglog(dt_vals, h1_fit_arr, linestyle="--", color="C1", label=f"H1 Exponent: {round(h1_fit[0], ndigits=2)}") # Log-Log Plot of the L2 Fit
    plt.title(f'Time-Step Refinement Study for LSCN Scheme')
    plt.xlabel('Time-Step Size (Δt)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(f"{OUTPUT_DIR}/AC_dt_LSCN.pdf")
    