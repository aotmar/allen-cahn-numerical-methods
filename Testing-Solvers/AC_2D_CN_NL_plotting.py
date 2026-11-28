#================================================================================================
# I will be plotting a numerical solution of the Allen-Cahn Equation over D=[0,1]².
# The Initial Condition is u⁰(x) = A * cos(πx) * cos(πy), which satisfies the homogeneous Neumann BCs
# We have ||u⁰||_∞ = A, which I will experiment what happens if A<1 or A>1.
# PDE: ∂u/∂t - ϵ²Δu + u³ - u = 0
#================================================================================================


# Relevant imports
from mpi4py import MPI  # Multiple Processors Library
from dolfinx import mesh # Mesh Geometry Library
from dolfinx import fem as fe # FEM Library
from dolfinx import io

# For the Solver of the Non-Linear Crank Nicholson Scheme
from dolfinx.fem.petsc import NonlinearProblem

import matplotlib.pyplot as plt # Plotting Library
import matplotlib.animation as anime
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
        [[0.0, 0.0], [1.0, 1.0]],           # Corners of the Rectangle (just saying D = [0, 1]²)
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

xs, ys, As = sp.symbols('x y A', real=True)
u_init = As * sp.cos(sp.pi * xs) * sp.cos(sp.pi * ys)
u_init_num = sp.lambdify((xs, ys, As), u_init, 'numpy')

def initial_cond(A):
    u_0 = lambda pt: u_init_num(pt[0], pt[1], A)
    return u_0

def solution(Nx, Ny, p, t, T, dt, eps, A, plot=False, frame_stride=1):
    num_steps = round((T - t) / dt)
    omega = domain(Nx, Ny)
    dx_lump = ufl.Measure("dx", domain=omega,
                      metadata={"quadrature_rule": "vertex", "quadrature_degree": 1})
    V = V_space(omega, p)

    u_0 = initial_cond(A)
    uh = f_function(V, u_0) # Unknown, will become u^{n+1}
    un = f_function(V, u_0) # Known, will become u^n
    
    u_half = (uh + un) / 2
    f_uhalf = u_half ** 3 - u_half

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = (((uh - un) / dt + f_uhalf) * v + eps ** 2 * ufl.inner(ufl.grad(u_half), ufl.grad(v))) * dx_lump

    petsc_opts = {
            "snes_type": "newtonls",
            "snes_rtol": 1e-10,
            "snes_atol": 1e-11,
            "snes_max_it": 50,
            "ksp_type": "preonly",
            "pc_type": "lu",
        }

    problem = NonlinearProblem(F, uh, petsc_options_prefix="nlcn_", petsc_options=petsc_opts) # No BC statement, since FEniCSx assumes homegeneous Neumann BCs naturally.

    energy_form = fe.form((eps**2 / 2 * ufl.inner(ufl.grad(uh), ufl.grad(uh)) + 0.25*(uh**2 - 1)**2) * dx_lump) 

    l_inf, energy, time = [], [], [] 

    energy_local = fe.assemble_scalar(energy_form)
    energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
    energy.append(energy_global)
    l_inf.append(A)
    time.append(t)

    plot_frames = []

    if plot:
        x_coords = omega.geometry.x[:, 0]
        y_coords = omega.geometry.x[:, 1]



    for i in tqdm(range(num_steps), desc="Processing", colour="cyan", ncols=100, unit="item", ascii=True,  smoothing=0.3):

        t += dt
        time.append(t)

        problem.solve()
        assert problem.solver.getConvergedReason() > 0, f"Newton/SNES failed to converge at step {i}"
        uh.x.scatter_forward()
        
        un.x.array[:] = uh.x.array

        energy_local = fe.assemble_scalar(energy_form)
        energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
        energy.append(energy_global)

        linf_local = np.max(np.abs(uh.x.array))
        linf_global = omega.comm.allreduce(linf_local, op=MPI.MAX)
        l_inf.append(linf_global)

    frames = round((num_steps + 1) / frame_stride)
    time_steps = np.linspace(0, T, frames)

    return l_inf, energy, time

ϵ = 0.1

dt = 3
Nx, Ny,  p = 100, 100, 1
t, T = 0.0, 40

A = 0.1


results = [solution(Nx, Ny, p, t, T, dt, epsilon, A) for epsilon in epsilon_vals]
l_inf = np.array([r[0] for r in results])
energy = np.array([r[1] for r in results])
time = np.array([r[2] for r in results])
time = time[0,:]
dE_dt = np.gradient(energy, time, axis=1)  

plt.figure(1)
for i in range(np.size(epsilon_vals)):
    eps_val = epsilon_vals[i]
    plt.plot(time, l_inf[i, :], ls="-", label=f"ϵ = {eps_val}")

plt.title(f"L^∞ Norm of u_h in Time for dt={dt} with A={A}")
plt.xlabel("Time")
plt.ylabel("L^∞ Norm of u_h")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('inf_norm_NLCN.pdf')

plt.figure(2)
for i in range(np.size(epsilon_vals)):
    eps_val = epsilon_vals[i]
    plt.plot(time, energy[i, :], ls="-", label=f"ϵ = {eps_val}")

plt.title(f"Energy of our Solution in Time for dt={dt} with A={A}")
plt.xlabel("Time")
plt.ylabel("Energy of u_h")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('energy_NLCN.pdf')

plt.figure(3)
plt.plot(time, dE_dt, ls="-", label=f"ϵ = {ϵ}")
plt.title(f"Rate of Change of Energy of our Solution in Time for dt={dt} with A={A}")
plt.xlabel("Time")
plt.ylabel("dE/dt")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('d_energy_NLCN.pdf') 