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

import matplotlib
matplotlib.use("Agg")                      
import matplotlib.tri as mtri
from matplotlib import animation

import ufl # To define Trial and Test Functions for Variational Forms
import numpy as np # Required for float64 and various other features
import matplotlib.pyplot as plt
from petsc4py import PETSc
import sympy as sp # For calculating f(x,y,t)

from tqdm import tqdm

import os # For File and Directory Manipulations, since code produces output files

OUTPUT_DIR = "outputs_animation"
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

class HeatmapRecorder:
    """Streams heatmap frames of a P_p Lagrange function on a 2D triangle mesh
    to a GIF/MP4, keeping every `stride`-th time step. Serial runs only."""

    def __init__(self, V, path, stride=20, vmin=-1.0, vmax=1.0,
                 fps=15, dpi=100, writer="pillow", cmap="viridis"):
        assert V.mesh.comm.size == 1, "HeatmapRecorder only supports serial runs"
        self.stride, self.vmin, self.vmax, self.cmap = stride, vmin, vmax, cmap

        coords = V.tabulate_dof_coordinates()[:, :2]
        # In dolfinx/basix ordering, the first 3 dofs of each triangle are the
        # vertex dofs for any degree p, so this works for P1, P2, ...
        tris = V.dofmap.list[:, :3]
        self.triang = mtri.Triangulation(coords[:, 0], coords[:, 1], tris)

        self.fig, self.ax = plt.subplots(figsize=(5.2, 4.6))
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x"); self.ax.set_ylabel("y")
        sm = plt.cm.ScalarMappable(cmap=cmap,
                                   norm=plt.Normalize(vmin=vmin, vmax=vmax))
        self.fig.colorbar(sm, ax=self.ax, label="u")   # fixed colour scale
        self.coll = None

        if writer == "ffmpeg":
            self.writer = animation.FFMpegWriter(fps=fps)
        else:
            self.writer = animation.PillowWriter(fps=fps)
        self.writer.setup(self.fig, path, dpi=dpi)
        self.n_frames = 0

    def record(self, step, t, values, last=False, label=""):
        if not (step % self.stride == 0 or last):
            return
        if self.coll is not None:
            self.coll.remove()
        self.coll = self.ax.tripcolor(
            self.triang, np.asarray(values), shading="gouraud",
            cmap=self.cmap, vmin=self.vmin, vmax=self.vmax)
        self.ax.set_title(f"t = {t:.3f}  {label}")
        self.writer.grab_frame()
        self.n_frames += 1

    def close(self):
        self.writer.finish()
        plt.close(self.fig)

def solution(Nx, Ny, p, t, T, dt, eps, A, anim_path=None, stride=20):
    num_steps = round((T - t) / dt)
    omega = domain(Nx, Ny)
    dx = ufl.Measure("dx", domain=omega)
    V = V_space(omega, p)

    u_0 = initial_cond(A)
    uh = f_function(V, u_0) # Unknown, will become u^{n+1}
    un = f_function(V, u_0) # Known, will become u^n
    
    u_half = (uh + un) / 2
    f_uhalf = u_half ** 3 - u_half

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    F = (((uh - un) / dt + f_uhalf) * v + eps ** 2 * ufl.inner(ufl.grad(u_half), ufl.grad(v))) * dx

    petsc_opts = {
            "snes_type": "newtonls",
            "snes_rtol": 1e-10,
            "snes_atol": 1e-11,
            "snes_max_it": 50,
            "ksp_type": "preonly",
            "pc_type": "lu",
        }

    problem = NonlinearProblem(F, uh, petsc_options_prefix="nlcn_", petsc_options=petsc_opts) # No BC statement, since FEniCSx assumes homegeneous Neumann BCs naturally.

    rec = None
    if anim_path is not None:
        lim = max(1.0, A)                       # colour range covers the initial data
        rec = HeatmapRecorder(V, anim_path, stride=stride, vmin=-lim, vmax=lim)
        rec.record(0, t, uh.x.array, label=f"(ε = {eps})")

    energy_form = fe.form((eps**2 / 2 * ufl.inner(ufl.grad(uh), ufl.grad(uh)) + 0.25*(uh**2 - 1)**2) * dx) 

    l_inf, energy, time = [], [], [] 

    energy_local = fe.assemble_scalar(energy_form)
    energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
    energy.append(energy_global)
    l_inf.append(A)
    time.append(t)

    for i in tqdm(range(num_steps), desc="Processing", colour="cyan", ncols=100, unit="item", ascii=True,  smoothing=0.3):

        t += dt
        time.append(t)

        problem.solve()
        assert problem.solver.getConvergedReason() > 0, f"Newton/SNES failed to converge at step {i}"
        uh.x.scatter_forward()

        if rec is not None:
            rec.record(i + 1, t, uh.x.array,
                       last=(i == num_steps - 1), label=f"(ε = {eps})")
        
        un.x.array[:] = uh.x.array

        energy_local = fe.assemble_scalar(energy_form)
        energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
        energy.append(energy_global)

        linf_local = np.max(np.abs(uh.x.array))
        linf_global = omega.comm.allreduce(linf_local, op=MPI.MAX)
        l_inf.append(linf_global)

    if rec is not None:
        rec.close()
        print(f"Wrote {rec.n_frames} frames to {anim_path}")

    return l_inf, energy, time

epsilon = 0.01
epsilon_vals = [epsilon]

α = 0.2

dt = 0.1
p = 1

N = round(np.sqrt(2) / (α * epsilon ** (1/p)) - 1)
print("N =", N)
N = 200
t, T = 0.0, 100

A = 0.1


results = [solution(N, N, p, t, T, dt, epsilon, A,
                    anim_path=f"{OUTPUT_DIR}/allen_cahn_eps{epsilon}_A{A}.gif",
                    stride=5)
           for epsilon in epsilon_vals]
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
for i in range(np.size(epsilon_vals)):
    eps_val = epsilon_vals[i]
    plt.plot(time, dE_dt[i,:], ls="-", label=f"ϵ = {eps_val}")
plt.title(f"Rate of Change of Energy of our Solution in Time for dt={dt} with A={A}")
plt.xlabel("Time")
plt.ylabel("dE/dt")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('d_energy_NLCN.pdf') 