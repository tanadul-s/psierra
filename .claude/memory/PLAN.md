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
  - The full-order assembly still loops over elements in Python: see *Batched full-order assembly* below.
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
- [x] **One material per region** (contract [`contracts/region_materials.md`](contracts/region_materials.md), approved 2026-12-21, phases 1–4 done): `SolidDomain(mesh, material={0: brain, 1: tumor}, element={0: ..., 1: ...})`. Phases (contract §6):
  - [x] 1. Three existing bugs fixed (contract §4.2; `tests/test_region_materials_phase1.py`, 66 tests, 47 fail on the old code): F-bar tangent and linear stiffness in `CoupledSolidShellDomain`; viscoelastic stress output (element index, and one extra Δt of relaxation after the commit); stale geometry in `Tet4Fbar`. Done 2026-12-25.
  - [x] 2. Core: `VolumetricMesh.regions`, `SolidDomain`, `Tet4Fbar`, coupled domain, history and checkpoints (`tests/test_region_materials_phase2.py`, 205 tests). `docs/05` §1.3 and `docs/11` §2.2 written. Done 2026-12-25.
  - [x] 3. ECSW, DEIM, contact-aware ECSW, stress-free solver (`tests/test_region_materials_phase3.py`). Also: `HyperReducedDynamicSolver` follows the viscoelastic history; `Tet4Fbar` is refused by the reduced models (it was silently wrong); `SolidDomain.copy()`. Done 2026-12-25.
  - [x] 4. Example `0403_brain_tumor.py`, `docs/05` §1.3, `docs/07` §2.8. Tumor 3x as stiff as the brain, same density (D5). Done 2026-12-25.
  - [x] Examples that reported a stopped or unconverged solve as a result now raise: `0402`, `0701`, `0702` (checked the first step only), `0903`, `1006`. Fixed 2026-12-25.
- [ ] **Batched full-order assembly** (contract [`contracts/batched_assembly.md`](contracts/batched_assembly.md), approved 2026-12-26, phases 1 and 2 done; the user starts phase 3). On the 90 586-element brain: internal force 6.5 → 0.08 s, tangent 6.8 → 0.41 s, whole `0402` solve with one load step 107.7 → 28.4 s, viscoelastic `0702` 302 → 54 s, same results. Phases (contract §6):
  - [x] 1. Solid: kernels for `Tet4TotalLagrangian` and `Tet4Linear`, `SolidDomain`, vectorized `NeoHookean` and `Hookean`. Done 2026-12-26 (`tests/test_batched_assembly_solid.py`, 297 tests).
  - [x] 2. Shell and viscoelastic: `ShellDomain`, `CoupledSolidShellDomain`, vectorized `Viscoelastic`. Done 2026-12-26 (`tests/test_batched_assembly_shell_viscoelastic.py`, 274 tests). Shell force of the brain skin 3.7 → 0.07 s.
  - [ ] 3. ECSW training and element stresses.
  - [ ] 4. Docs: `docs/05`, `docs/02`, and `docs/09` §3.1 (still names `NeoHookean` as the only vectorized material).
- [x] **`Shell3` signs**: fixed 2026-12-26 in the element kernel and in `_compute_batch_local_stiffness`. The DKT entries of w had the wrong sign (th_x, th_y counted against the right-hand rule) and the drilling row had dN/dx and dN/dy swapped. A rigid rotation cost energy and the nodal moments did not balance the forces. The large-deflection cantilever (P L²/EI = 1) now gives w/L = 0.3018 (exact 0.3017); the old corotational shell diverged in the first load step. `0202` unchanged, `0203` sag 25.30 → 25.40 mm. Tests: `tests/test_element_shell3_equilibrium.py` (194; 132 fail on the old element).
  - [x] Saved reduced models of 0906, 1102 and 1104 rebuilt and replaced 2026-12-26. The old ones held the old rotation sign and were 1.4–2.4 % too stiff with the corrected element; the new ones agree with the results from before the fix to 0.1 % (gravity, all elements). `fom_probe_gate.npz` was removed: the next `--verify` recomputes it, and the gate has not been run with the new models yet. Unused data in `data/*/mor/` was removed; examples 1002, 1004, 1103 and the tests read the folders that 0902 and 0904 write (`0902_brain_reduced`, `0904_brain_hyperreduced`).
  - Element selection (ECSW) error seen in this check: 0906 with skull contact and probe gives 4.04 mm with all elements before and after the fix, but 4.02 mm (old selection) and 3.92 mm (new selection, -3 %) with about 700 elements, although both were trained to 2 %. The training states contain no skull contact.
- [ ] **Thin corotational shells in `NonlinearStaticAnalysis`** (found 2026-12-26): on the same cantilever, residual backtracking (no shell energy, tangent without geometric stiffness) needs about 83 iterations per small load step and fails at larger ones (reported as not converged); plain Newton needs about 9.
- [ ] **Linear solver** (after batched assembly, needs its own contract): SuperLU will then take about 90 % of a static solve. Symmetric ordering: 4.6 instead of 6.8 s per factorization on the brain, but restricted pivoting needs tests with contact matrices (contract `batched_assembly.md` §8).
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

Fixed 2026-12-25, second round (`tests/test_quasi_static_time_and_multibody_history.py`): `QuasiStaticAnalysis` ends at `initial_time` + duration (it stopped early with `initial_time` > 0 or after a cutback, and overshot when steps grew, always with `converged=True`); `MultiBodySystem` forwards time step, commit, revert, reset and history; a checkpoint must hold exactly the history the materials expect; the `.vtu` of `CoupledSolidShellDomain` carries the solid cell data; `ShellDomain` refuses materials with history. Export of `MultiBodySystem` (`tests/test_multibody.py`): touching bodies keep their nodes, fields that only some bodies have are kept (NaN / −1 elsewhere), and the `pvd` and `xdmf` writers take nodal velocities from `Domain.velocity`, so shells and solid-shell models work; XDMF refuses solid and shell bodies together.

Fixed 2026-12-25, reduced models (`tests/test_hyperreduction_prescribed_motion_and_history.py`): prescribed non-zero displacements now move the elements of ECSW and DEIM models (before, only a constant linear load: 6–27 % error for elastic, up to 95 % for viscoelastic materials), and the static and quasi-static solvers ramp them with the load; the reduced static and dynamic relaxation solvers commit the viscoelastic history; a failed static or quasi-static step restores the last converged state; the velocity predictor of the reduced dynamic solver matches its acceleration predictor (with damping the first iterate was far off, 3.6 instead of 0.21 mm in a test, and could invert elements). With a complete basis all reduced solvers reproduce the full-order ones.

Fixed 2026-12-25, solvers (`tests/test_solver_roundoff_and_force_scale.py`): the surface output of `ReducedLinearModel` includes prescribed displacements; the static Newton solver no longer rejects good steps when the energy decrease is below the roundoff of the energy, which is now measured (74 of 240 runs with small loads or tight tolerances failed before, some at `nr_tol=1e-6`; none now); without an external load the tolerance of the nonlinear dynamic solvers and the steady-state tests are relative to the forces in the body instead of 1 µN.

Fixed 2026-12-25, `InteractiveDynamicSimulation` (`tests/test_interactive_dynamic_start.py`): the linear mode ignored prescribed non-zero displacements (error 89 % in u); the nonlinear mode computed the initial acceleration from the linear stiffness of the free DOFs (18 % with a moved boundary, 5–6 % for a body that starts deformed); the strain energy left out the prescribed part and could be negative; a viscoelastic energy was relaxed one step too far; `reset()` kept the last harmonic force. A step whose correction would invert an element or increase the residual is solved again with full Newton and internal steps from dt/4 to dt/64 (before, the body could freeze out of balance: 3 mm pull on a 30 mm bar, dt = 0.03 s); only if that fails is it given up, with a warning and a count. A load set before the first step now enters the initial acceleration (1.3 % in u). Both modes now equal `LinearDynamicAnalysis` and `NonlinearDynamicAnalysis`.

Open:

- [ ] **`InteractiveDynamicSimulation`, viscoelastic body, sudden 3 mm boundary jump at large dt** (0.03 s with spectral radius 0.5, 0.1 s with 0; default real-time settings, 30 mm bar) still runs away and ends in rejected steps, with a warning (2 strict `xfail`s). Use a smaller dt.
- [ ] **Real-time settings (one modified-Newton iteration) lag the converged solution** in large bending: up to 14 mm of 290 mm in `1101 --nonlinear`. Without damping they can also gain energy. By design; more iterations or `modified_newton=False` reduce it.
- [ ] **Static force scale includes reactions** (`newton.py` step 5, older): a stiff prescribed body strained by 1e-3 next to loaded brain leaves an error of 4.4e-3 at `nr_tol=1e-6`, reported as converged. Tighten `nr_tol` in such models. The dynamic solvers use the free DOFs only.
- [ ] **Barrier contact from a start with a far too small gap**: the large first residual sets the force scale, so one solve gives a contact force 2 % off at 1 mm/s² and useless at 1e-6 mm/s² (older). A second solve from the result is right.
- [ ] **ECSW training ignores the history of viscoelastic materials** (contract non-goal): it uses the instantaneous elastic force and raises once a time step was set on the material, so train on a new domain. The online models and the reduced dynamic solver follow the history since 2026-12-25 (`tests/test_region_materials_phase3.py`: with a complete basis they reproduce the full-order run).
- [ ] **`Tet4Fbar` in ECSW and DEIM** raises `ValueError` since 2026-12-25. Supporting it needs the J of the neighbouring elements online and a cubature for the averaged pressure term.
- [ ] **`mesh.surface` of a Tet10 mesh** has three-node triangles, so `Shell6` cannot be built from it (IndexError). A six-node skin has to be made by hand.

### 4.4 Code quality backlog

- [ ] 110 remaining `ruff check` findings (2026-12-05): unused variables (mostly plot handles in examples), `zip()` without `strict=`, semicolon statements. Fix by hand; do not use `--unsafe-fixes` blindly.
