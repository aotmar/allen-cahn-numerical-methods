# We have the PDE -∇⋅(q(u)∇u) = f(x), x∈D⊂R^d with q(u)=1+u² and u = u_D on ∂D.
# The goal is to test a non-linear Poisson solver based on the FEniCSx Tutorial website @ 
# https://jsdokken.com/dolfinx-tutorial/chapter2/nonlinpoisson.html

# The domain we set the problem for is D=[0,1]
# We will use a manufactured solution of the form u(x) = sin(πx) s.t. u_D=0
# We will use Sympy to calculate f(x) symbolically, and then use FEniCSx to solve the PDE numerically and compare the results.

import ufl # To define Trial and Test Functions for Variational Forms
import sympy as sp # For Symbolic Computations
import numpy as np # For Array Manipulations
import matplotlib.pyplot as plt # For Plotting Solutions and Error Convergence
from mpi4py import MPI # For Parallel Computing

from dolfinx import mesh, fem # For Mesh Generation and Finite Element Method
from dolfinx.fem.petsc import NonlinearProblem # For the Solver of the Non-Linear Poisson Problem

import os # For File and Directory Manipulations, since code produces output files

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def domain(Nx): # Function to create the Mesh for the Domain Ω=[0,1] with Nx sub-intervals
    omega = mesh.create_interval(
        MPI.COMM_WORLD,
        Nx,                     # Splitting the interval into Nx sub-intervals 
        [0.0, 1.0]              # Corners of the Interval (just saying Ω = [0, 1])   
        )
    return omega

def V_space(omega, p): # Function to create the Function Space V for the Mesh Ω with Lagrangian Polynomial of degree p
    V = fem.functionspace(omega, ("Lagrange", p)) # Lagrangian Polynomial of degree p
    return V

def fdimm(omega): # Function to get the Facet Dimension of the Mesh (for 1D, fdim=0)
    tdim = omega.topology.dim
    fdim = tdim - 1
    return fdim

def f_function(V, f_expr): # Function to interpolate a symbolic expression to a FEniCSx Function
    f_ = fem.Function(V)
    f_.interpolate(f_expr)
    return f_

# Symbolic Computation of the Forcing Term
xs = sp.symbols('x', real=True) 
u_ex = sp.sin(sp.pi * xs) # Definition of u(x)=sin(πx)
du_dx = sp.diff(u_ex, xs)
q_ex = 1 + u_ex**2 # q(u) = 1 + u²
f_ex = -sp.diff(q_ex * du_dx, xs) # f(x) = -∇⋅(q(u)∇u) in 1D

f_num = sp.lambdify(xs, f_ex, 'numpy') # Lambdify the symbolic expression to a numerical function for evaluation
u_num = sp.lambdify(xs, u_ex, 'numpy') # Lambdify the symbolic expression to a numerical function for evaluation

f_expr = lambda x: f_num(x[0])
u_expr = lambda x: u_num(x[0])

def error_comp(Nx, p, plot=False):
    omega = domain(Nx) # Create the Mesh for the Domain Ω=[0,1] with Nx sub-intervals
    V = V_space(omega, p) # Create the Function Space V for the Mesh Ω with Lagrangian Polynomial of degree p
    f_fe = f_function(V, f_expr) # Interpolate the Forcing Term f(x) to a FEniCSx Function
    u_ex_fe = f_function(V, u_expr) # Interpolate the Exact Solution u(x) to a FEniCSx Function

    u_D = f_function(V, u_expr) # Interpolate the Exact solution to obtain the Dirichlet BC
    fdim = fdimm(omega) # Get the Facet Dimension of the Mesh (for 1D, fdim=0)
    boundary_facets = mesh.locate_entities_boundary( # Locate the Boundary Facets of the Mesh Ω
    omega, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    bc = fem.dirichletbc(u_D, fem.locate_dofs_topological(V, fdim, boundary_facets))   # Create the Dirichlet Boundary Condition for the Non-Linear Poisson Problem  

    u = fem.Function(V) # Define the Trial Function
    v = ufl.TestFunction(V) # Define the Test Function

    # F(u,v) = ∫_Ω (1 + u²)∇u⋅∇v dx - ∫_Ω f v dx = 0
    F = ufl.inner((1 + u**2) * ufl.grad(u), ufl.grad(v)) * ufl.dx - f_fe * v * ufl.dx 
    # PETSc Options for the Non-Linear Poisson Problem,
    # Lifted from the FEniCSx Tutorial website @ https://jsdokken.com/dolfinx-tutorial/chapter2/nonlinpoisson_code.html
    petsc_options = { 
        "snes_type": "newtonls",
        "snes_linesearch_type": "none", 
        "snes_atol": 1e-6,
        "snes_rtol": 1e-6,
        "snes_monitor": None,
        "ksp_error_if_not_converged": True,
        "ksp_type": "gmres",
        "ksp_rtol": 1e-8,
        "ksp_monitor": None,
        "pc_type": "hypre",
        "pc_hypre_type": "boomeramg",
        "pc_hypre_boomeramg_max_iter": 1,
        "pc_hypre_boomeramg_cycle_type": "v",
    }

    # Create the Non-Linear Poisson Problem
    problem = NonlinearProblem( 
        F, # Variational Form
        u, # Trial Function
        bcs=[bc], # Dirichlet Boundary Condition
        petsc_options=petsc_options, # PETSc Options for the Non-Linear Poisson Problem
        petsc_options_prefix="nonlinear_poisson" # Prefix for the PETSc Options for the Non-Linear Poisson Problem
    )

    u_sol = problem.solve() # Solve the Non-Linear Poisson Problem using the Newton's Method with Line Search
    converged = problem.solver.getConvergedReason() # Get the Converged Reason for the Non-Linear Poisson Problem
    num_iter = problem.solver.getIterationNumber() # Get the Number of Iterations for the Non-Linear Poisson Problem
    assert converged > 0, f"Nonlinear solver did not converge, got {converged} as the converged reason."
    print(f"Nonlinear solver converged after {num_iter} iterations with reason {converged}.")
    error_L2_local = fem.assemble_scalar(fem.form(ufl.inner(u - u_ex_fe, u - u_ex_fe) * ufl.dx)) # Compute the L2 Error for the Non-Linear Poisson Problem
    error_L2 = np.sqrt(omega.comm.allreduce(error_L2_local, op=MPI.SUM)) # Evaluate Globally the L2 Error for the Non-Linear Poisson Problem
    error_H1_local = fem.assemble_scalar(fem.form(ufl.inner(ufl.grad(u - u_ex_fe), ufl.grad(u - u_ex_fe)) * ufl.dx)) # Compute the H1 Error for the Non-Linear Poisson Problem
    error_H1 = np.sqrt(error_L2**2 + omega.comm.allreduce(error_H1_local, op=MPI.SUM)) # Evaluate Globally the H1 Error for the Non-Linear Poisson Problem

    # Plotting the Numerical and Exact Solutions
    if plot:
        # Obtain the x-coordinates of the DoFs for plotting the numerical solution
        x=V.tabulate_dof_coordinates() # Obtaining each DoF's x-coordinate for plotting the numerical solution
        x=x[:,0] # Since the mesh is 1D, we only need the x-coordinate for plotting the numerical solution

        # Sort the x-coordinates for plotting the numerical solution    
        idx = np.argsort(x) 
        x = x[idx]

        # Evaluate the numerical solution at the DoFs for plotting
        u_sol_array = u_sol.x.array[idx]

        # Array of the exact solution over [0,1] for plotting
        x_plot = np.linspace(0, 1, 100)
        u_plot = u_num(x_plot)

        # Plotting
        plt.figure(figsize=(8, 6))
        plt.plot(x_plot, u_plot, label="Exact Solution", color="blue") # Exact Solution
        plt.plot(x, u_sol_array, label="FEniCSx Solution", color="red", linestyle="--") # FEniCSx Solution
        plt.title(f"Non-Linear Poisson Problem") # Title
        plt.xlabel("x")
        plt.ylabel("u(x)")
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(OUTPUT_DIR, "Poisson_Nonlinear.pdf"))
        print(x)
    return error_L2, error_H1


# Flags to control the execution of plotting and mesh refinement study, Set by Default to False
Plotting_Flag = False # Set to True to plot the numerical and exact solutions, False to skip plotting
Refinement_Study_Flag = False # Set to True to perform a mesh refinement study, False to skip the study


if Plotting_Flag:
    # Plot for Nx=8, p=1
    error_test = error_comp(8, 1, plot=True)
    print("L2 Error = ", error_test[0], "H1 Error = ", error_test[1]) # Print the L2 and H1 Errors for Nx=8, p=1

if Refinement_Study_Flag:
    # Mesh Refinement Study for the Non-Linear Poisson Problem
    N_vals = np.array([2**n for n in range(2, 7)]) # Nodes
    h_vals = 1/N_vals # Finding h-values via h = Δx / Nx
    p = 3 # Polynomial Degree
    error_conv = np.array([error_comp(N, p) for N in N_vals]) # Array to compute the errors for a variety of Nx values
    l2_error_vals, h1_error_vals = error_conv[:, 0], error_conv[:, 1] # Seperate the two arrays for plotting

    # Plotting
    plt.figure()
    plt.loglog(h_vals, l2_error_vals, marker="o", label="L2 Error") # Log-Log Plot of the L2 Error
    plt.loglog(h_vals, h1_error_vals, marker="o", label="H1 Error") # Log-Log Plot of the H1 Error
    plt.title(f'Mesh Refinement Study for Non-Linear Poisson Problem for p={p}')
    plt.xlabel('Mesh Size (h)')
    plt.ylabel('Error')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(os.path.join(OUTPUT_DIR, f"Poisson_Nonlinear_mesh_{p}.pdf"))

    # Scheme-fitting for the L2 and H1 Error Convergence Rates
    log_h = np.log10(h_vals)
    l2_log = np.log10(l2_error_vals)
    h1_log = np.log10(h1_error_vals)
    l2_fit = np.polyfit(log_h, l2_log, 1)
    h1_fit = np.polyfit(log_h, h1_log, 1)
    print("L2 Fit: ||u-uh|| =", round(10**l2_fit[1], 3), "x h ^", round(l2_fit[0],3))
    print("H1 Fit: ||u-uh||_H1 =", round(10**h1_fit[1], 3), "x h ^", round(h1_fit[0],3))