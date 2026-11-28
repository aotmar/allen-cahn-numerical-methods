# I will begin testing the Linearised Stable Crank-Nicholson Scheme explained in my logbook.
# The Allen-Cahn Equation is of the form ∂_t - ϵ² Δu + u³ - u = 0 for x ∈ D ⊂ R^d and t ∈ I = [0,T]
# With homogeneous Neumann BCs n⋅∇u=0 for x ∈ ∂D and t ∈ I (Zero Flux condition)
# And the Initial Condition u(x, t=0) = u₀(x) for x ∈ D
# The idea is to begin modelling the allen-cahn equation with 0 forcing, and testing the energy principle and MBP.
# For testing MBP, I will set u⁰(x,y)=Acos(πx)cos(πy), as this satisfies the homogeneous Neumann BCs.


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

def init_cond(A):
    u_ = lambda pt: A*np.cos(np.pi*pt[0])*np.cos(np.pi*pt[1])
    return u_

def calculations(Nx, Ny, p, t, T, dt, A, eps, kap):
    num_steps = int(round((T-t)/dt)) # Number of time steps rounded to the nearest integer (wont matter for small dt)
    omega = domain(Nx,Ny) # D=[0,1]²
    dx = ufl.Measure("dx", domain=omega)
    V = V_space(omega, p) # V_h ⊂ H¹(D)
    V1 = V_space(omega, 1) # V_h at degree 1 for xdmf output (since higher degree functions are not supported by xdmf). Doesn't affect error-computation, but may affect plotting later on.
    uh_out = fe.Function(V1)

    u0 = init_cond(A)
    uh = f_function(V, u0) # interpolant of initial condition
    un = f_function(V, u0) # duplicate for linear form
    u_tilde = f_function(V, u0) # For storing results from predictor step
    u_ex_fe = f_function(V, u0) # duplicate for error formulation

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
          + dt * (fkappa_un) * v * dx)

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
      + dt * (fkappa_CN) * v2 * dx)

    bilinear_form2 = fe.form(a2)
    linear_form2 = fe.form(L2)
    A2mat = assemble_matrix(bilinear_form2)
    A2mat.assemble()
    b2 = create_vector(fe.extract_function_spaces(linear_form2))
    solver2 = PETSc.KSP().create(omega.comm)
    solver2.setOperators(A2mat)
    solver2.setType(PETSc.KSP.Type.PREONLY)
    solver2.getPC().setType(PETSc.PC.Type.LU)

    energy_form = fe.form((eps**2 / 2 * ufl.inner(ufl.grad(uh), ufl.grad(uh)) + 0.25*(uh**2 - 1)**2) * dx)

    l_infs, energies, times = [], [], []

    for i in tqdm(range(num_steps), desc=f"Processing for A={A}", colour="cyan", ncols=80, unit="item", ascii=True,  smoothing=0.3):
        t += dt
        times.append(t)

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


        # Energy Computation
        energy_local = fe.assemble_scalar(energy_form)
        energy_global = omega.comm.allreduce(energy_local, op=MPI.SUM)
        energies.append(energy_global)

        # Max Value Computation
        linf_local = np.max(np.abs(uh.x.array))
        linf_global = omega.comm.allreduce(linf_local, op=MPI.MAX)
        l_infs.append(linf_global)
        

        uh_out.interpolate(uh)
        xdmf.write_function(uh_out, t)

    xdmf.close()
    A1mat.destroy()
    b1.destroy()
    A2mat.destroy()
    b2.destroy()
    solver1.destroy()
    solver2.destroy()

    return l_infs, energies, times

epsilon = 0.5
kappa = 2

Nx, Ny,  p = 32, 32, 2
t, T = 0.0, 2.0
dt_max = 1 / (kappa/2 + 2*epsilon**2*np.sqrt(Nx**2+Ny**2))
dt = min(0.0005, 0.8*dt_max)

A_vals = np.array([0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0])

results = [calculations(Nx, Ny, p, t, T, dt, A, epsilon, max(3*A**2 - 1, 2.0)) for A in A_vals]
l_inf = np.array([r[0] for r in results])
energy = np.array([r[1] for r in results])
time = np.array([r[2] for r in results])
time = time[0, :]   

plt.figure(1)
for i in range(np.size(A_vals)):
    a_val = A_vals[i]
    plt.plot(time, l_inf[i, :], ls="-", label=f"A = {a_val}")

plt.title(f"L^∞ Norm of u_h in Time for dt={dt} with ϵ={epsilon}")
plt.xlabel("Time")
plt.ylabel("L^∞ Norm of u_h")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('inf_norm_LSCN.pdf')

plt.figure(2)
for i in range(np.size(A_vals)):
    a_val = A_vals[i]
    plt.plot(time, energy[i, :], ls="-", label=f"A = {a_val}")

plt.title(f"Energy of our Solution in Time for dt={dt} with ϵ={epsilon}")
plt.xlabel("Time")
plt.ylabel("Energy of u_h")
plt.legend()
plt.grid(True, which="both", ls="--")
plt.savefig('energy_LSCN.pdf')