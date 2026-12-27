# pSierra — Project Rules (AGENTS.md)

The rules for everyone working in this repository, human or Codex. Codex loads this file automatically. Project memory (roadmap, lessons, contracts, archive) lives in `.claude/memory/` (§6); the workflow and the independent `tester` subagent (`.codex/agents/`) are described in §7. `CLAUDE.md` is the same file for Claude Code: change both together. Both tools share the memory in `.claude/memory/`.

---

## 1. Project Mission & Strategic Goals

`pSierra` is a 3D Finite Element Method (FEM) simulation engine written in modern Python. It targets general structural mechanics with a primary focus on biomechanical simulation for medical digital twins and surgical navigation (e.g., soft-tissue deformation of the brain, aortic pulsatile-driven abdominal kinematics).

Items marked *(planned)* are on the roadmap but not implemented yet; see `.claude/memory/PLAN.md`.

### Core Capabilities & Technical Scope

1. **Analysis Domains**:
   - **Structural Mechanics**: linear and nonlinear statics, quasi-statics, implicit dynamics (Newmark, generalized-α, backward Euler with contact), dynamic relaxation. Explicit transient dynamics *(planned)*.
   - **Multiphysics**: Biot poroelasticity *(planned, Loop 3 focus)*; vibro-acoustics and fluid–structure interaction *(planned)*.
2. **Kinematic Formulations**:
   - Small-strain linear elasticity.
   - Large deformation via **Total Lagrangian (TL)**, **Updated Lagrangian (UL)**, and corotational formulations.
3. **Constitutive Material Models**:
   - **Linear Elastic**: isotropic Hookean.
   - **Hyperelastic**: Neo-Hookean, Mooney-Rivlin, Yeoh, Ogden, Holzapfel–Gasser–Ogden (anisotropic).
   - **Time-Dependent**: viscoelastic (Prony series). Poroelastic and hyper-visco-poroelastic *(planned)*.
4. **Finite Element Formulations**:
   - Solids: `Tet4` (linear, TL, UL, corotational, F-bar) and `Tet10` (linear, TL, UL). Hexahedral `Hex8`/`Hex20` *(planned)*.
   - Shells: `Shell3` (linear, corotational) and `Shell6`, coupled to solids through `CoupledSolidShellDomain`.
5. **Contact Mechanics** (`psierra.contact`, contract `.claude/memory/contracts/contact.md`, theory `docs/12`):
   - Contact as a potential added to the incremental potential and minimised by a projected Newton method with a CCD-limited step.
   - IPC log barrier with the improved max approximator for deformable–deformable and self-contact; barrier or penalty potentials for rigid obstacles (tools, skull).
   - Spatial-hash broad phase, continuous collision detection, lagged smoothed Coulomb friction.
   - Compliant tool–tissue interaction (palpation, indentation, clamping).
   - History: this package was called "contact v2" during development; older logs and git history use that name.
6. **Model Order Reduction (MOR) & Hyper-Reduction (Real-Time Engine)**:
   - **Goal**: accelerate nonlinear and contact FEM to interactive and haptic rates (>30–1000 Hz) while preserving physical fidelity.
   - **Linear MOR**: POD (snapshot SVD). Modal truncation, Guyan reduction and Craig–Bampton *(planned)*.
   - **Nonlinear MOR & Hyper-Reduction**: DEIM / Q-DEIM, ECSW (including contact-aware ECSW), reduced obstacle contact. Nonlinear-manifold bases *(planned)*.
   - **Offline / Online Decoupling**: offline full-order sampling, snapshots, SVD and projection precomputation; online low-dimensional integration, boundary-condition updates and displacement reconstruction.
7. **Inverse FEM (iFEM) & Parameter Identification**:
   - **Shape sensing**: reconstruct 3D displacement and strain fields from sparse surface observations (stereovision, optical markers, ultrasound) by weighted least squares.
   - **Parameter identification**: identify tissue properties from force–displacement measurements.
   - **Stress-free reference configuration**: inverse elastostatics for pre-stressed organs (pressurized vasculature, brain under gravity).
8. **Numerical Infrastructure**:
   - Sparse COO → CSR/CSC assembly, direct and iterative sparse solvers. GPU acceleration via CuPy *(planned; `cupy-cuda12x` is a dependency but no code path uses it yet)*.
   - Rayleigh damping; Newmark-β and generalized-α time integration.
   - HDF5/XDMF output for ParaView.

---

## 2. Engineering & Code Quality Standards

### 2.1 Platform & Environment

- **OS**: Linux (Ubuntu 24.04 LTS x86_64). **Runtime**: Python 3.12+.
- **Packages**: managed with `uv` and `pyproject.toml`. Never install with bare `pip`.
  - Runtime dependencies go in `[project] dependencies`.
  - Development tools (pytest, pytest-xdist, ruff) go in `[dependency-groups] dev`; `uv sync` installs them by default.
  - Run everything through `uv run <command>`.

### 2.2 Architecture & Coding Conventions

- **Object-oriented core**: physics and simulation logic lives in cohesive domain classes with explicit lifecycles (e.g. `Tet4Linear`, `SolidDomain`, `NeoHookean`, `LinearStaticAnalysis`, `PODBasis`).
  - **Utility exception**: stateless helpers (tensor algebra, indexing, COO sparsity assembly, node selectors) in `psierra/utility/` and `psierra/boundary/selector.py` may be plain functions. All other stateful logic stays class-based.
- **Pragmatic modern Python (3.12+)**: readable and Pythonic. Avoid over-engineering, needless abstraction layers and deep inheritance; prefer composition.
- **Static typing**: annotate every parameter and return value (tests declare `-> None`). Use `dataclasses` or `pydantic` for configuration, payloads and states.
- **Mathematical kernel exception**: inside kernels, quadrature, assembly loops and reduced-order algebra, single-letter names from continuum mechanics ($K, M, C, F, B, D, u, v, a, J, V, \Phi, \Sigma$) are encouraged. Add a comment giving the physical meaning.
- **No aliases, no legacy paths**: when something is renamed or replaced, update every caller, test, example and doc in the same change. Do not keep old names, compatibility shims or flags for superseded code.
- **Formatting and linting**: `ruff` (configured in `pyproject.toml`, line length 120). Run `uv run ruff format` and `uv run ruff check` on code you change.

### 2.3 Unit System (mm–g–s)

All examples, data, and library defaults use one consistent unit system, **mm–g–s**:

| Quantity | Unit | Typical values |
| :--- | :--- | :--- |
| Length | mm | |
| Mass | g | |
| Time | s | |
| Force | g·mm/s² = µN | |
| Stress, Young's modulus | g/(mm·s²) = Pa | brain 2500–3000, silicone 21000, aluminium 70e9 |
| Density | g/mm³ | tissue 1040e-6, silicone 1100e-6, water/CSF 1000e-6 |
| Gravity | mm/s² | 9810 |
| Energy | g·mm²/s² = nJ | |

- Library code is unit-agnostic (it only needs consistency); any absolute default that depends on units must be given in mm–g–s and documented as such (e.g. `fluid_density = 1000e-6`). Prefer dimensionless defaults (contact: ρ_d, κ̂).
- Do not mix in N–mm–MPa–tonne (E = 0.0025, ρ = 1.04e-9): the tiny numbers hide factor-1000 errors.
- Print forces in µN (or convert explicitly, e.g. `* 1e-6` to N, and label it).

### 2.4 Verification Rules

These come from the contact review (`.claude/memory/OPINION.md` §9) and override any wording elsewhere that suggests otherwise:

1. **No unverified claims in docstrings.** Words like "guarantees", "exact", "conserves", "symmetric positive semi-definite" are allowed only when a test in `tests/` checks that property. Otherwise state the limitation.
2. **Finite-difference check every new kernel.** Any new gap/force/energy/tangent must have a test comparing the analytical gradient and Hessian against central differences (relative error < 1e-5 on a smooth branch).
3. **Conservation checks for contact.** Two-body and self-contact forces must pass linear- and angular-momentum balance tests, including partial-overlap and edge/vertex cases.
4. **No example-specific tuning in the library.** Library defaults must be dimensionless or scale with mesh size and material stiffness. Absolute lengths (e.g. `max(5.0, ...)` mm) and flags that exist only to make one showcase run are not allowed. If an example needs special parameters, they go in the example and the reason is written next to them.
5. **Do not hide divergence.** Do not accept residual growth in line searches, zero or clip multipliers, or loosen tolerances to make a run finish. Find and fix the cause, or report that it is unresolved. Do not reintroduce the old contact workarounds (thickness buffer, rebound relaxation, multiplier capping, orientation filtering, residual-growth line search).
6. **Report honestly.** When a run does not converge or a test fails, say so with the output. "Ran to completion" is not the same as "correct".

### 2.5 Version Control

- Never run `git commit` unless the user explicitly asks. The user stages and commits.

---

## 3. Composability & the Example Workflow

The design goal is an intuitive, straightforward code flow for both library development and user scripts.

### The Composability Chain

Every physical entity is an independent object that plugs into the next level without hidden side effects:
$$\text{Parameters} \longrightarrow \text{Material} \longrightarrow \text{Element} \longrightarrow \text{Domain} \longrightarrow \text{Analysis/Solver} \longrightarrow \text{Export}$$

1. **Parameters**: `params = IsotropicElasticParameters(...)`.
2. **Material**: `material = Hookean(params)` or `NeoHookean(params)`.
3. **Element**: `element = Tet4Linear(material)` or `Shell3Linear(material)`.
4. **Domain**: `domain = SolidDomain(mesh, material, element)` or `ShellDomain(...)`; couple with `CoupledSolidShellDomain(solid_domain, shell_domain)`.
5. **Boundary conditions & loads**: `DirichletManager`, `GravityLoad`, `NodalForce`, pressure patches.
6. **Solver**: `analysis = LinearStaticAnalysis(domain)`. Single and coupled domains go through the same `Domain` interface.

### The 6-Stage Example Script Standard

Every script in `examples/` is an executable template: a user opens it, swaps the mesh or parameters, and runs it. The reference is [`examples/02_linear_static/0201_beam.py`](examples/02_linear_static/0201_beam.py). Every script follows six stages:

- `[1/6] Loading Mesh Geometry`
- `[2/6] Configuring Material & Element Formulation`
- `[3/6] Setting Up Physical Domain`
- `[4/6] Applying Boundary Conditions & External Loads`
- `[5/6] Executing Simulation Solver`
- `[6/6] Verifying Results & State Export` (verification table, `.vtu`/`.xdmf` export)

For soft tissue and near-incompressible media, prefer distributed loads (`GravityLoad`, pressure patches) over single-node point loads, which give singular displacement fields. This includes snapshot generation for MOR.

Complex coupled multiphysics must keep this stepped workflow.

---

## 4. Educational Standards

`pSierra` is both a simulation engine and a learning platform for FEM, computational mechanics and reduced-order modelling.

1. **Textbook rigor.** Root implementations in established theory and cite it in docstrings and docs:
   - **FEM & continua**: Bathe, *Finite Element Procedures*; Zienkiewicz & Taylor, *The Finite Element Method*; Belytschko et al., *Nonlinear Finite Elements for Continua and Structures*; Bonet & Wood, *Nonlinear Continuum Mechanics for Finite Element Analysis*.
   - **Contact**: Wriggers, *Computational Contact Mechanics*; Li et al., *Incremental Potential Contact* (2020) and the improved max approximator (2023); Johnson, *Contact Mechanics* (Hertz).
   - **MOR & hyper-reduction**: Benner et al., *Model Order Reduction*; Volkwein, *Proper Orthogonal Decomposition*; Chaturantabut & Sorensen (DEIM); Farhat et al. (ECSW).
   - **Inverse FEM**: Tessler & Spangler (iFEM); Tarantola, *Inverse Problem Theory*.
2. **Acceleration notes.** When translating math into code, document the techniques used (vectorization, sparse indexing, symmetry, quadrature choices, reduced-basis projection).
3. **Further reading.** Give chapter and section references.
4. **Docstring ↔ documentation, 1:1.**
   - Every public class and kernel in `src/psierra/` has a docstring stating the governing equation, symbols with shapes and units, the acceleration technique, and references.
   - Every theory document in `docs/` uses the same symbols and equations as the docstrings and links to the implementing `file` and `ClassName.method_name`.
   - A reader can move between a docstring and its derivation in either direction.

---

## 5. Naming Conventions

### Paired antonyms

- `install` ↔ `uninstall` (never `setup` ↔ `uninstall`)
- `start` ↔ `stop`, `enable` ↔ `disable`, `connect` ↔ `disconnect`, `subscribe` ↔ `unsubscribe`
- `attach` ↔ `detach`, `load` ↔ `unload`, `set` ↔ `get`
- `project` ↔ `reconstruct` (MOR coordinate maps), `reduce` ↔ `expand` (matrices and DOFs)

### Action verbs

- `compute`: pure evaluation, no state change (`compute_stiffness_matrix()`).
- `solve`: run an iterative or numerical algorithm to equilibrium (`solve()`).
- `update`: in-place state change between iterations or steps (`update_displacement()`).

---

## 6. Repository Map, Commands & Memory

### Package map (`src/psierra/`)

`analysis/` (static, dynamic, quasi-static, dynamic relaxation; `newton.py` with `IncrementalPotentialSolver`) ·
`boundary/` (Dirichlet, loads incl. `HertzPatchLoad`, selectors) ·
`contact/` (`surface`, `distance`, `barrier`, `broadphase`, `ccd`, `friction`, `obstacle`, `model` with `SurfaceContact` / `ObstacleContact`) ·
`verification/` (Hertz analytical solutions) ·
`domain/` · `element/` · `material/` · `mesh/` · `mesher/` · `multibody/` ·
`reduction/` (POD) · `hyperreduction/` (DEIM in `deim.py`, `deim_model.py`, `snapshots.py`; ECSW in `ecsw.py`, `ecsw_model.py`; solvers in `static.py`, `dynamic.py`, `dynamic_relaxation.py`, `quasi_static.py`; reduced contact in `contact.py` and `contact_ecsw.py`) · `inverse/` (iFEM) ·
`solver/` · `damping/` · `exchange/` (HDF5/XDMF/VTK output) · `utility/`.

### Commands

- Full test suite: `uv run pytest -n auto`
- One file: `uv run pytest tests/test_<name>.py -v`
- Wall-clock tests (skipped under `-n`): `uv run pytest -m timing`
- Run an example: `uv run python examples/<group>/<script>.py` (most accept `--help`; interactive ones accept `--headless`)
- Run listed examples: `./scripts/run_examples.sh` (reads `scripts/examples.txt`)
- Format and lint: `uv run ruff format`, `uv run ruff check`

### Project memory (`.claude/memory/`)

- [`.claude/memory/OPINION.md`](.claude/memory/OPINION.md): lessons, decisions, numerical pitfalls.
- [`.claude/memory/PLAN.md`](.claude/memory/PLAN.md): open work and roadmap.
- [`.claude/memory/contracts/`](.claude/memory/contracts/): technical contracts; source docstrings cite their sections.
- [`.claude/memory/archive/`](.claude/memory/archive/): completed plans, kept for reference.

Read OPINION and PLAN before starting a milestone; update them when it is done. Keep entries short and factual. A log entry is not evidence: only claims backed by a test in `tests/` count.

---

## 7. Workflow & Roles

There are two roles. The main session is the **engineer**: it designs, implements and documents, in direct discussion with the user. The **`tester`** is a separate subagent ([`.codex/agents/tester.toml`](.codex/agents/tester.toml)). It stays separate because an author who misreads an equation tends to write a test with the same misreading; a fresh context does not inherit it.

```text
contract ──> user approval ──> code & examples ──> tester ──> fixes ──> docs
engineer                       engineer            subagent   engineer  engineer
```

| Role | Writes | Does not write |
| :--- | :--- | :--- |
| engineer (main session) | contracts, `src/psierra/`, `examples/`, `docs/`, project memory | the independent tests of its own code, where the tester is required (§7.3) |
| `tester` (subagent) | `tests/` | `src/psierra/`, `examples/`, `docs/` |

Small changes (typos, docs, plots, example parameters, refactors covered by existing tests) skip the contract and the tester.

### 7.1 Contract

A new feature, physics kernel or large refactor starts with a contract in `.claude/memory/contracts/<feature>.md` and a one-line entry in PLAN. Implementation starts only when the user says so. The contract states:

1. Target modules, checked against the actual package layout.
2. Governing equations and formulation, with references.
3. Data models and typed class interfaces: array shapes, units, exceptions raised.
4. Edge cases: inverted elements (J ≤ 0), singular systems, degenerate facets, rank-deficient bases, contact feature switches (face/edge/vertex), partial overlaps, deep penetration.
5. Verification targets: finite-difference checks, patch tests and rigid-body invariance, momentum balance, analytical benchmarks. Each tolerance has a justification.

### 7.2 Implementation

- Do not change a public signature agreed in the contract without saying why.
- Check every new energy, force and tangent against central differences in a scratch script before calling the tester. Force and tangent must come from the same definition of the gap or energy.
- `compute_*` methods do not change history state (friction anchors, lagged quantities). State changes happen in explicit `update_*` or `commit_*` calls. The one exception is the trial state of a constitutive update (`compute_stress_and_tangent`), which `commit_state` accepts or `revert_state` discards.
- Never allocate dense `n_dofs × n_dofs` matrices for global operators.
- Do not silence numerical warnings or swallow exceptions.
- Run every example you touch and report whether it converged.

### 7.3 Independent tests

The `tester` is **required** for new physics kernels (energy, force, tangent, gap, material law), for solver, time-integration and material-history changes, for reduced models, and for bug fixes whose correctness matters. The engineer starts it without asking the user first.

- Start it with a fresh context, never as a fork of the author's session.
- Give it the contract (or, for a bug fix, the governing equations and the intended behaviour), the list of changed files and the public interface. Do not give it your derivation, your expected numbers, your own check scripts, or the places where you believe the code is right.
- Fix what it reports in `src/psierra/`. Do not edit, loosen or delete its tests to make them pass. If a test itself is wrong, send the reason back to the tester; if you still disagree, ask the user.
- After fixes, let the tester check them again.

### 7.4 Documentation

Write or update `docs/` last, after the tester's findings are fixed, because they change what the docs must say. Each feature document has:

1. The derivation: strong form → weak form → discretization → linearization, then contact, reduction or inverse formulation where relevant.
2. Algorithmic notes.
3. A code map table: concept | formula | source file | class/method.
4. A walkthrough of the matching example, with results from a real run.
5. References with chapter and section.

Document what the code does, not what it should do. If the code differs from the textbook, or a claim has no test, say so in the document and report it to the user. Keep the learning path in `docs/` free of forward dependencies, and keep `docs/README.md` and the docs list in `README.md` in sync with the files.
