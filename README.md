# pSierra: 3D Finite Element Structural Simulation Engine

`pSierra` is a high-performance 3D Finite Element Method (FEM) simulation engine in modern Python (3.12+), designed for structural mechanics, biomechanical simulation, medical digital twins, and real-time model order reduction.

---

## Key Capabilities

- **3D Solid Elements**: 4-node constant-strain tetrahedral elements (`Tet4`) supporting both small-strain infinitesimal elasticity and large-strain Total Lagrangian kinematics.
- **Constitutive Material Models**:
  - Linear isotropic elasticity ([`Hookean`](src/psierra/material/hookean.py), Saint Venant-Kirchhoff).
  - Compressible hyperelasticity ([`NeoHookean`](src/psierra/material/neohookean.py)) with logarithmic volume penalty resisting element inversion.
- **Structural Solvers**:
  - **Linear Static**: Sparse direct factorization with PARDISO (SuperLU where it is not available).
  - **Linear Dynamic**: Implicit Newmark-$\beta$ with Rayleigh proportional damping.
  - **Nonlinear Static**: Incremental Newton-Raphson with backtracking line search.
  - **Nonlinear Dynamic**: Finite-deformation implicit dynamic integration.
- **Contact**: smooth contact potentials solved by an incremental-potential Newton method. Deformable and self-contact use the IPC log barrier with the improved max approximator (Li et al. 2020, 2023); rigid obstacles (plane, sphere, capsule, cylinder, mesh) use a barrier or penalty potential; every Newton step is limited by continuous collision detection; friction is lagged smoothed Coulomb. Details and limitations: [`docs/12`](docs/12_contact_mechanics_contracts_and_baselines.md).
- **High-Performance Sparse Assembly**: Triplet Coordinate (COO) collection converted to Compressed Sparse Column (CSC) matrix format.
- **Boundary Conditions & Body Loads**: Multi-DOF Dirichlet managers, static condensation of non-homogeneous support movements, reaction force recovery, and consistent mass-matrix based gravity loads.
- **Data Exchange**: ParaView Data (`.pvd`) XML collections and unstructured VTK (`.vtu`) export.

---

## Quick Start

### Installation & Environment

This repository uses `uv` for Python 3.12+ environment and dependency management:

```bash
# Clone the repository
git clone https://github.com/tanadul-s/project-sierra.git
cd project-sierra/psierra

# Run test suite
uv run pytest -n auto
```

On Linux and Windows (x86-64) this installs Intel MKL for the PARDISO solver: a 220 MB download, about 740 MB on disk. On other platforms the package uses SuperLU, which is much slower for large models ([details](docs/06_solvers_and_analysis_pipelines.md)).

---

## Running Simulations

The demonstration suite in [`examples/`](examples/) is categorized into clear engineering disciplines:

```bash
# Linear static beam bending & shell coupling
python examples/02_linear_static/0201_beam.py
python examples/02_linear_static/0202_plate.py

# Linear dynamic transient vibration with Rayleigh damping
python examples/03_linear_dynamic/0301_beam.py

# Nonlinear static large deflection (Saint Venant-Kirchhoff, Total/Updated Lagrangian, Corotational)
python examples/04_nonlinear_static/0401_beam.py
python examples/04_nonlinear_static/0402_brain.py
python examples/04_nonlinear_static/0403_brain_tumor.py  # one material per region

# Nonlinear dynamic transient vibration & brain shift
python examples/05_nonlinear_dynamic/0501_beam.py
python examples/05_nonlinear_dynamic/0502_brain.py

# Matrix-free dynamic relaxation & quasi-static viscoelastic relaxation
python examples/06_dynamic_relaxation/0601_beam.py
python examples/07_quasi_static/0701_beam.py

# Contact (IPC barrier / penalty potentials): beam on a floor, self-contact, Hertz, friction
python examples/08_contact/0801_beam_floor_barrier.py
python examples/08_contact/0802_cuboid_self_contact.py
python examples/08_contact/0803_bunny_self_contact.py
python examples/08_contact/0804_hertz_sphere_contact.py
python examples/08_contact/0805_frictional_stick_slip.py
python examples/08_contact/0806_ironing_large_strain.py

# POD-Galerkin ROM & ECSW hyper-reduction
python examples/09_mor/0901_beam_reduced.py
python examples/09_mor/0904_brain_hyperreduced.py
python examples/09_mor/0905_beam_hyperreduced_contact.py

# Variational shape sensing & inverse parameter identification
python examples/10_inverse/1001_beam_shape_sensing.py
python examples/10_inverse/1004_brain_param_identification.py

# Real-time interactive physics & clinical digital twin
python examples/11_interactive/1101_beam.py --headless
python examples/11_interactive/1103_brain_twin.py --headless
```

---

## Theoretical Documentation

To learn FEM step by step through this package, start with the course: [Lesson 00, the whole journey](course/00_the_whole_journey.md). The chapters below are the reference.

Comprehensive mathematical derivations, algorithmic notes, and 1:1 code implementation maps are available in [`docs/`](docs/):

1. [**01. Continuum Mechanics & Constitutive Models**](docs/01_continuum_mechanics_and_materials.md): Kinematics, strain measures, stress tensors, Hookean and hyperelastic models, and 4th-order tangents.
2. [**02. Linear Tetrahedra (`Tet4`)**](docs/02_solid_continua_linear_tet4.md): Virtual work, shape function gradients, $\boldsymbol{B}_L$ and $\boldsymbol{B}_{NL}$, material and geometric stiffness, and consistent mass.
3. [**03. Quadratic Tetrahedra (`Tet10`) & Simplex Quadrature**](docs/03_solid_continua_quadratic_tet10_and_quadrature.md)
4. [**04. Shell Elements (`Shell3`, `Shell6`)**](docs/04_structural_shells_thin_and_thick.md)
5. [**05. System Assembly, Boundary Conditions & Domain Coupling**](docs/05_system_assembly_boundaries_and_domain_coupling.md): COO/CSC sparsity, Dirichlet condensation, support reactions, gravity loads, and how contact plugs into the global system.
6. [**06. Solvers & Analysis Pipelines**](docs/06_solvers_and_analysis_pipelines.md): sparse direct solver (PARDISO), generalized-$\alpha$, Newton-Raphson with Armijo line search on the incremental potential, backward-Euler dynamics with contact, and ParaView PVD exchange.
7. [**07. Simulation Tutorials & Verification**](docs/07_simulation_tutorials_and_verification.md)
8. [**08. Model Order Reduction (POD-Galerkin)**](docs/08_model_order_reduction_pod_galerkin.md)
9. [**09. ECSW Hyper-Reduction**](docs/09_energy_conserving_hyper_reduction_ecsw.md)
10. [**10. Inverse FEM & Parameter Identification**](docs/10_inverse_fem_and_parameter_identification.md)
11. [**11. Biomechanical Continua & Dynamic Relaxation**](docs/11_biomechanical_continua_and_dynamic_relaxation.md)
12. [**12. Contact Mechanics**](docs/12_contact_mechanics_contracts_and_baselines.md): IPC barrier with the improved max approximator for deformable and self-contact, rigid obstacles with barrier or penalty potentials, additive CCD, lagged smoothed-Coulomb friction, the incremental-potential Newton solver, reduced penalty contact, and Hertz/friction verification.
13. [**13. Surface Cleaning before Volume Meshing**](docs/13_surface_cleaning_and_volume_meshing.md): isotropic remeshing, discrete curvature refinement, local repair, alpha-wrap and TetWild rescue, and `GmshMesher`.

---

## Project Rules & Workflow

For the project mission, coding standards and workflow (one engineer role plus an independent `tester`), see [`CLAUDE.md`](CLAUDE.md), or [`AGENTS.md`](AGENTS.md) for Codex.
