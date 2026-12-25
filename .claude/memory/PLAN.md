# pSierra Roadmap (Loop 3: Robust Contact & Multiphysics)

Open work only. Project rules are in `CLAUDE.md`; lessons are in `OPINION.md`. Completed loops are in [`archive/`](archive/).

## 1. Done

- **Loop 1** ([archive](archive/PLAN_LOOP1.md)): linear FEM core (Tet4, sparse assembly, Rayleigh damping); nonlinear continua (Tet10, Shell3, Shell6; TL, UL, corotational; Neo-Hookean, Yeoh, Mooney-Rivlin; generalized-α); POD-Galerkin ROM and ECSW; inverse FEM (shape sensing, parameter identification, stress-free configuration).
- **Loop 2** ([archive](archive/PLAN_LOOP2.md)): `Tet4Fbar`, viscoelasticity, HDF5 output and checkpoints, dynamic relaxation, hydrostatic CSF load; DEIM and contact-aware ECSW; Ogden and HGO materials; sensor fusion and interactive brain-shift examples. Its contact work was later replaced (see below).
- **Loop 3, Phase 1 — contact rewrite** (signed off 2026-12-02; contract [`contracts/contact.md`](contracts/contact.md), theory `docs/12`): the old penalty/augmented-Lagrangian/mortar stack was deleted after an audit found its main claims false (OPINION §9). Replaced by IPC barrier and penalty obstacle potentials, CCD, `IncrementalPotentialSolver`, backward Euler dynamics, lagged smoothed friction, and `ReducedObstacleContact`. Reduced contact passes the 10 % full-order gate in 0905, 0906, 1102, 1104. Units unified to mm–g–s.
- **Cleanup** (2026-12-05): "contact v2" naming removed; ruff formatting and linting adopted; agent rules unified in `CLAUDE.md`.
- **Loop 3, Phase 2 — meshers and surface checks** (2026-12-21): `TetWildMesher` (dirty surfaces), `GmshMesher` (one clean closed surface; keeps its triangles, reproducible; `embedded_regions=True` turns nested parts such as a tumor into tagged regions with a shared interface), `SurfaceReport` (closed, oriented, self-intersections, smallest altitude / h̄; example 0106).

## 2. Phase 2 — real time, meshing, flagship

- [ ] **Real-time reduced contact** (benchmark: `1102 --headless`, 24 ms per DR iteration on 2026-12-10, 14 ms with one BLAS thread; a load step takes 5–50 iterations; target < 33 ms per frame):
  - ECSW loop: done 2026-12-10. Batched kernels for `Shell3Corotational`, `Tet4TotalLagrangian` and `NeoHookean` (other elements still loop). 1102: 146 → 10 ms per evaluation, 6 ms with one BLAS thread. Next: run BLAS single-threaded online, and evaluate forces only (dynamic relaxation discards the element and contact stiffness).
  - The full-order assembly still loops over elements in Python; the same batched kernels would speed up snapshot generation and the gate runs.
  - Contact query: done 2026-12-10. `ObstacleContact.update_candidates` skips vertices that cannot have reached the obstacle (φ is 1-Lipschitz; same candidate set as the full query). 1102: skull contact 229 → 8 ms per call, iteration 416 → 177 ms, of which the ECSW loop is 92 %. A signed-distance grid is not needed; sampling surface vertices only if contact becomes dominant again.
  - Interactive loop: warm start from the previous frame and a fixed small iteration budget per frame. Re-run the 10 % gate after each change.
- [ ] **Patient mesh pipeline**: Slicer STL → clean → `GmshMesher`, without manual MeshLab work.
  - [x] **Surface cleaning** (contract [`contracts/surface_cleaning.md`](contracts/surface_cleaning.md), approved 2026-12-21, done 2026-12-23). `pymeshlab` is a main dependency since 2026-12-21. Phases (contract §6):
    - [x] 1. `GmshMesher`: Netgen by default with fallback; `read_step`: size from curvature (`elements_per_circle`), options restored in an open gmsh session. Implemented 2026-12-22.
    - [x] 2. `SurfaceCleaner`: clean, remesh, check, local repair. Done 2026-12-22 (`mesher/clean.py`, 55 tests in `test_mesher_clean.py`). Raw MR brain (L 3.5, features 30°): 0 repairs, p99 0.29 mm, 6.5 s; CT skull (L 3): 2 repairs, p99 0.80 mm (1.6 mm before patch-only repair); MR skull: 0 repairs, p99 0.33 mm.
    - [x] 3. Refinement from curvature; rescue by wrapping or TetWild. Done 2026-12-23 (`mesher/curvature.py`, `mesher/clean.py`; `test_mesher_curvature.py`, `test_mesher_clean.py`). MR brain n=12: p99 0.255 mm, gmsh worst 0.138 (0.235 without refinement).
    - [x] 4. Example `0107_surface_cleaning.py` and `docs/13`. Done 2026-12-23. Example: brain 0 repairs p99 0.29 mm, CT skull 2 repairs p99 0.80 mm, both to positive tets, 31 s. The TetWild rescue runs up to 3 times: the first attempt failed in 4 of 80 measured runs. If retry warnings become frequent, look at the repair instead of raising the limit.
  - [ ] Brain–skull clearance check. `mrbraintumor1` overlaps by about 2 mm; this comes from the segmentation.
  - [ ] Mesh manifest: source, cleaning steps, tool versions, settings.
  - [ ] Booleans for several bodies (e.g. abdomen and aorta).
  - Data note: `mrbraintumor1` `brain.stl` and `brain_remeshed.stl` contain the lesion surface as a nested, outward-wound component.
- [ ] **One material per region** (contract [`contracts/region_materials.md`](contracts/region_materials.md), approved 2026-12-21, phases 1 and 2 done): `SolidDomain(mesh, material={0: brain, 1: tumor}, element={0: ..., 1: ...})`. Phases (contract §6):
  - [x] 1. Three existing bugs fixed (contract §4.2; `tests/test_region_materials_phase1.py`, 66 tests, 47 fail on the old code): F-bar tangent and linear stiffness in `CoupledSolidShellDomain`; viscoelastic stress output (element index, and one extra Δt of relaxation after the commit); stale geometry in `Tet4Fbar`. Done 2026-12-25.
  - [x] 2. Core: `VolumetricMesh.regions`, `SolidDomain`, `Tet4Fbar`, coupled domain, history and checkpoints (`tests/test_region_materials_phase2.py`, 205 tests). `docs/05` §1.3 and `docs/11` §2.2 written. Done 2026-12-25.
  - [ ] 3. ECSW, DEIM, contact-aware ECSW, stress-free solver. Until then they raise `ValueError` for several regions; replace `TestPhase3Consumers`.
  - [ ] 4. Example `0403_brain_tumor.py`. Needs tumor stiffness and density with a source (D5, from the user).
- [ ] **CPU low-latency execution**: optimise dense Cholesky / BLAS inner loops for online ROM and hyper-reduced models; profile toward < 15 µs response (> 1000 Hz) for haptic and visual streaming.
- [ ] **Flagship simulation** `1401_neurosurgical_digital_twin_complete.py`: patient MRI brain with segmented tumor (needs one material per region), falx cerebri membrane (`Shell3`), CSF drainage, tool indentation, sensor fusion (optical + iUS), real-time shape sensing.

## 3. Phase 3 — Biot poroelasticity

Chosen over vibro-acoustics: brain tissue is ~80 % fluid, and brain shift, edema and tumor mass effect are driven by pore-pressure dissipation. It continues the CSF drainage modelling and fits the existing implicit Newton solvers. Vibro-acoustics (ultrasound, elastography) needs very fine meshes for acoustic wavelengths and serves imaging more than navigation; deferred.

Governing equations (Biot 1941): $\nabla \cdot \boldsymbol{\sigma} + \rho \boldsymbol{g} = \mathbf{0}$, $\frac{1}{M} \dot{p} + \alpha \nabla \cdot \dot{\boldsymbol{u}} - \nabla \cdot (\frac{k}{\mu_f} \nabla p) = q$, effective stress $\boldsymbol{\sigma} = \boldsymbol{\sigma}_{\text{eff}}(\boldsymbol{C}) - \alpha p \boldsymbol{I}$.

- [ ] **Taylor–Hood element `Tet10Tet4Poroelastic`**: quadratic displacement on 10 nodes, linear pressure on 4 vertices; satisfies the LBB condition in the undrained limit ($k \to 0$).
- [ ] **Poro-visco-hyperelastic skeleton**: couple with Neo-Hookean, Ogden and viscoelastic solids.
- [ ] **Monolithic two-field Newton solver** for
  $\begin{bmatrix} \boldsymbol{K}_{uu} & \boldsymbol{K}_{up} \\ \boldsymbol{K}_{pu} & \boldsymbol{K}_{pp} \end{bmatrix} \begin{bmatrix} \Delta \boldsymbol{u} \\ \Delta \boldsymbol{p} \end{bmatrix} = -\begin{bmatrix} \boldsymbol{R}_u \\ \boldsymbol{R}_p \end{bmatrix}$.
- [ ] **Benchmark**: craniotomy CSF drainage with pore-pressure drop and parenchymal consolidation.

## 4. Open research items (contact)

### 4.1 Energy-consistent contact dynamics (noted 2026-11-29)

Contact dynamics use backward Euler (contract §3.3, decision D2): stable and never adds energy, but numerically dissipative (an elastic block dropped on a plane loses most of its rebound energy). Newmark β = 1/4 was rejected: it gains energy at stiff barrier impacts (max drift 970 %, 230 %, 120 %, 14 % at dt = 2e-3, 1e-3, 5e-4, 2.5e-4; no-contact free fall conserves to 3e-13).

To research (keep the incremental-potential structure if possible):

- Laursen & Love (2002), *Improved implicit integrators for transient impact problems — geometric admissibility within the conserving framework* (velocity update).
- Laursen & Chawla (1997), *Design of energy conserving algorithms for frictionless dynamic contact problems*.
- Discrete-gradient / energy–momentum treatment of the barrier (Gonzalez 1996; Simo & Tarnow 1992), and whether it can be written as a minimisation compatible with CCD.
- Gate: drop-test total energy drift < 1 % through impact and rebound, plus the existing momentum and non-penetration checks.

### 4.2 Newton acceptance and dynamic relaxation (noted 2026-11-29)

- **Energy-only line-search acceptance** (documented exception to CLAUDE.md §2.4 rule 5, `analysis/newton.py`): accepted steps may raise the residual (1.13×, 1.89× measured). Revisit with combined energy + residual criteria, trust-region Newton, or per-element PSD projection, and measure the effect on robustness.
- **Dynamic relaxation with barrier contact does not converge** (contract Phase 3 status). Candidates: adaptive fictitious mass with damping retuned to the stiffened spectrum, or Newton instead of DR for contact.

### 4.3 Viscoelasticity and stress output

Fixed 2026-12-25 (`tests/test_material_history_and_fbar_stress.py`, 134 tests): `Tet10` history per quadrature point; `Tet4Fbar` stress consistent with its force; `Viscoelastic(deviatoric_only=True)`; `StressFreeConfigurationSolver` works on copies and raises when a forward solve fails (it reported convergence); reactions and stresses after static and quasi-static runs belong to the last accepted step.

Fixed 2026-12-25 (`tests/test_viscoelastic_dynamics.py`): generalized-α committed the viscoelastic history at the midpoint, so the reported stress lagged by α_f Δt (first order). It is now committed at $t_{n+1}$ (second order); `0501 --material viscoelastic` moves by 0.01 mm. Fixed with it: an initial strain acts at once (Δt = 0) instead of being spread over the first step; Rayleigh damping uses the instantaneous stiffness; a raised force error restores the history; `InteractiveDynamicSimulation.reset()` clears the history and its linear mode rejects viscoelastic materials; the linear stiffness of `Tet4Fbar` no longer uses or changes the history.

Fixed 2026-12-25, second round (`tests/test_quasi_static_time_and_multibody_history.py`): `QuasiStaticAnalysis` ends at `initial_time` + duration (it stopped early with `initial_time` > 0 or after a cutback, and overshot when steps grew, always with `converged=True`); `MultiBodySystem` forwards time step, commit, revert, reset and history; a checkpoint must hold exactly the history the materials expect; the `.vtu` of `CoupledSolidShellDomain` carries the solid cell data; `ShellDomain` refuses materials with history.

Open:

- [ ] **`MultiBodySystem.to_pyvista` with unlike bodies** (found 2026-12-25): arrays that not every body has are dropped from the merged grid (velocity if only one body moves, stresses and `Region` next to a body without them), and `include_stresses` raises `TypeError` with a `ShellDomain` body, also through the `pvd` writer. (Merging of coincident nodes of touching bodies: fixed 2026-12-25, `tests/test_multibody.py`.)
- [ ] **The reduced dynamic solver** (`hyperreduction/dynamic.py`) never passes the time step to the material or commits its history, so a viscoelastic model responds elastically without a warning. A fix must evaluate the midpoint force with (1 − α_f) Δt and commit at $t_{n+1}$, as `NonlinearDynamicAnalysis` does.
- [ ] **ECSW and DEIM with viscoelastic materials** are untested. Training passes no element index, so it now raises once a time step is set (before, every element used the history of element 0).
- [ ] **`mesh.surface` of a Tet10 mesh** has three-node triangles, so `Shell6` cannot be built from it (IndexError). A six-node skin has to be made by hand.

### 4.4 Code quality backlog

- [ ] 110 remaining `ruff check` findings (2026-12-05): unused variables (mostly plot handles in examples), `zip()` without `strict=`, semicolon statements. Fix by hand; do not use `--unsafe-fixes` blindly.
