# Adaptive Numerical Methods for the Allen–Cahn Equation

Research code developed during MTH3000 (Mathematics Research Project Level 3) at Monash University, under the supervision of Dr Ngan Le, in Semester 2, 2026.

This project investigates finite element approximations of the Allen–Cahn equation, with emphasis on energy dissipation, adaptive time-stepping, numerical accuracy and the maximum bound principle. The objective is to connect mathematical analysis with computational experiments and assess when numerical solutions preserve the properties of the continuous equation.

## Mathematical formulation

The deterministic Allen–Cahn equation considered in this project is

$$
\frac{\partial u}{\partial t}=\varepsilon^2\Delta u-(u^3-u),
$$

where $u$ is the phase field and $\varepsilon>0$ controls the characteristic interface width. A forced formulation additionally includes a term $g(x,t)$ on the right-hand side, which can be used to construct manufactured solutions for numerical verification.

For homogeneous Neumann boundary conditions, the unforced equation is associated with the energy functional

$$
E(u)=\int_\Omega \left(\frac{\varepsilon^2}{2}|\nabla u|^2+\frac14(u^2-1)^2\right)\,dx.
$$

For sufficiently regular solutions, this energy satisfies

$$
\frac{dE}{dt}=-\int_\Omega |u_t|^2\,dx\leq 0.
$$

Another important property is the maximum bound principle (MBP): under suitable initial and boundary conditions, an initially bounded phase field with values in $[-1,1]$ remains in that interval. A numerical approximation need not automatically preserve either property.

## Numerical approach

The spatial discretisation uses the finite element method, with weak formulations expressed in UFL and discrete systems assembled and solved through FEniCSx and PETSc. Time discretisation includes a semi-implicit treatment of the Allen–Cahn equation and adaptive time-stepping experiments.

The mathematical analysis investigates discrete energy inequalities, stability and the existence and uniqueness of discrete solutions. Computational experiments complement this analysis by examining numerical errors and the preservation of theoretical solution properties.

## Numerical experiments

| Experiment | Purpose |
| --- | --- |
| Manufactured solutions | Compare numerical approximations with prescribed analytical solutions. |
| Convergence analysis | Investigate the behaviour of numerical error under discretisation refinement. |
| Energy evolution | Examine whether discrete solutions exhibit the expected energy dissipation. |
| Adaptive time-stepping | Investigate variable time-step selection during phase-field evolution. |
| Maximum bound principle | Examine violations of the expected solution bounds as spatial resolution varies. |

### Adaptive time-stepping

The two-dimensional adaptive time-stepping experiment uses an initial phase field with nodal values sampled from $[-0.9,0.9]$ and an interface parameter $\varepsilon=0.005$. The experiment investigates the behaviour of the adaptive scheme during the evolution of the phase field.

### Maximum bound principle

The spatial-resolution experiment considers the unit square $\Omega=[0,1]^2$ with initial condition

$$
u_0(x,y)=0.9\cos(\pi x)\cos(\pi y).
$$

Numerical solutions are examined for excursions outside $[-1,1]$ as mesh resolution and the interface parameter vary. This experiment illustrates the importance of resolving thin interfaces and distinguishing numerical solvability from preservation of mathematical properties. Observed violations are specific to the discretisations and parameters investigated, rather than a universal threshold for all finite element schemes.

## Software and dependencies

- Python
- FEniCSx / DOLFINx
- UFL
- PETSc / petsc4py
- MPI / mpi4py
- NumPy
- Matplotlib
- PyVista (visualisation)
- Docker (recommended execution environment)

## Running the code

A convenient way to obtain a compatible scientific computing environment is the official DOLFINx Docker image. With Docker installed, clone or download this repository, open a terminal in its root directory and run:

```bash
docker pull dolfinx/dolfinx:stable
docker run --rm -it --mount "type=bind,source=${PWD},target=/workspace" -w /workspace dolfinx/dolfinx:stable
```

Inside the container, verify the Python environment:

```bash
python3 -c "import dolfinx, ufl, numpy; from mpi4py import MPI; print(dolfinx.__version__)"
```

List the available Python scripts:

```bash
find . -type f -name '*.py'
```

Run the desired experiment using its actual relative path:

```bash
python3 path/to/experiment.py
```

The final command is illustrative: substitute the filename of the experiment you wish to run. Experiment parameters, including mesh resolution, interface width and time-step settings, should be checked in the corresponding script before execution. Start with modest mesh sizes and short simulation times when testing the environment.

The `stable` Docker tag changes over time; compatibility with older research scripts may require the original DOLFINx version or minor API adjustments. Interactive visualisation may also require additional display configuration when running inside Docker.

## Project status

This repository contains academic research code written to investigate mathematical questions and conduct numerical experiments, rather than a general-purpose production PDE solver. The code reflects the exploratory nature of the project; individual experiments may use different parameter choices and implementations.

The associated mathematical research report received a mark of 88/100.

## References and acknowledgements

- Allen, S. M. and Cahn, J. W. (1979). *A microscopic theory for antiphase boundary motion and its application to antiphase domain coarsening*. Acta Metallurgica, 27(6), 1085–1095.
- [FEniCS Project](https://fenicsproject.org/)
- [DOLFINx documentation](https://docs.fenicsproject.org/dolfinx/main/python/)
- [PETSc documentation](https://petsc.org/release/)

Developed by Adam Otmar as part of an undergraduate mathematics research project at Monash University. Acknowledgement is given to Dr Ngan Le for research supervision and guidance.
