# pSierra Plan: Loop 3 Archive (finished work)

> Entries moved from [`PLAN.md`](../PLAN.md) on 2026-12-27. Reference only; open work and the meaning of Loop, Task and Step are in PLAN. The texts are unchanged and still say "phase" for a step. "Contract §…" refers to a contract that was deleted when its task was done; git has it (commit bd28fd6).

## Tasks 3.1 and 3.2, and cleanup

- **Task 3.1 (was Loop 3, Phase 1) — contact rewrite** (signed off 2026-12-02; contract [`contracts/contact.md`](../contracts/contact.md), theory `docs/12`): the old penalty/augmented-Lagrangian/mortar stack was deleted after an audit found its main claims false (OPINION §9). Replaced by IPC barrier and penalty obstacle potentials, CCD, `IncrementalPotentialSolver`, backward Euler dynamics, lagged smoothed friction, and `ReducedObstacleContact`. Reduced contact passes the 10 % full-order gate in 0905, 0906, 1102, 1104. Units unified to mm–g–s.
- **Cleanup** (2026-12-05): "contact v2" naming removed; ruff formatting and linting adopted; agent rules unified in `CLAUDE.md`.
- **Task 3.2 (was part of Loop 3, Phase 2) — meshers and surface checks** (2026-12-21): `TetWildMesher` (dirty surfaces), `GmshMesher` (one clean closed surface; keeps its triangles, reproducible; `embedded_regions=True` turns nested parts such as a tumor into tagged regions with a shared interface), `SurfaceReport` (closed, oriented, self-intersections, smallest altitude / h̄; example 0106).

## Task 3.7 Real-time reduced contact: finished parts

- ECSW loop: done 2026-12-10. Batched kernels for `Shell3Corotational`, `Tet4TotalLagrangian` and `NeoHookean` (other elements still loop). 1102: 146 → 10 ms per evaluation, 6 ms with one BLAS thread. Next: run BLAS single-threaded online, and evaluate forces only (dynamic relaxation discards the element and contact stiffness).
- Contact query: done 2026-12-10. `ObstacleContact.update_candidates` skips vertices that cannot have reached the obstacle (φ is 1-Lipschitz; same candidate set as the full query). 1102: skull contact 229 → 8 ms per call, iteration 416 → 177 ms, of which the ECSW loop is 92 %. A signed-distance grid is not needed; sampling surface vertices only if contact becomes dominant again.

## Task 3.3 Surface cleaning

- [x] **Surface cleaning** (`docs/13`; approved 2026-12-21, done 2026-12-23). `pymeshlab` is a main dependency since 2026-12-21. Phases (contract §6):
  - [x] 1. `GmshMesher`: Netgen by default with fallback; `read_step`: size from curvature (`elements_per_circle`), options restored in an open gmsh session. Implemented 2026-12-22.
  - [x] 2. `SurfaceCleaner`: clean, remesh, check, local repair. Done 2026-12-22 (`mesher/clean.py`, 55 tests in `test_mesher_clean.py`). Raw MR brain (L 3.5, features 30°): 0 repairs, p99 0.29 mm, 6.5 s; CT skull (L 3): 2 repairs, p99 0.80 mm (1.6 mm before patch-only repair); MR skull: 0 repairs, p99 0.33 mm.
  - [x] 3. Refinement from curvature; rescue by wrapping or TetWild. Done 2026-12-23 (`mesher/curvature.py`, `mesher/clean.py`; `test_mesher_curvature.py`, `test_mesher_clean.py`). MR brain n=12: p99 0.255 mm, gmsh worst 0.138 (0.235 without refinement).
  - [x] 4. Example `0107_surface_cleaning.py` and `docs/13`. Done 2026-12-23. Example: brain 0 repairs p99 0.29 mm, CT skull 2 repairs p99 0.80 mm, both to positive tets, 31 s. The TetWild rescue runs up to 3 times: the first attempt failed in 4 of 80 measured runs. If retry warnings become frequent, look at the repair instead of raising the limit.

## Task 3.4 One material per region

- [x] **One material per region** (`docs/05` §1.3; approved 2026-12-21, phases 1–4 done): `SolidDomain(mesh, material={0: brain, 1: tumor}, element={0: ..., 1: ...})`. Phases (contract §6):
  - [x] 1. Three existing bugs fixed (contract §4.2; `tests/test_region_materials_phase1.py`, 66 tests, 47 fail on the old code): F-bar tangent and linear stiffness in `CoupledSolidShellDomain`; viscoelastic stress output (element index, and one extra Δt of relaxation after the commit); stale geometry in `Tet4Fbar`. Done 2026-12-25.
  - [x] 2. Core: `VolumetricMesh.regions`, `SolidDomain`, `Tet4Fbar`, coupled domain, history and checkpoints (`tests/test_region_materials_phase2.py`, 205 tests). `docs/05` §1.3 and `docs/11` §2.2 written. Done 2026-12-25.
  - [x] 3. ECSW, DEIM, contact-aware ECSW, stress-free solver (`tests/test_region_materials_phase3.py`). Also: `HyperReducedDynamicSolver` follows the viscoelastic history; `Tet4Fbar` is refused by the reduced models (it was silently wrong); `SolidDomain.copy()`. Done 2026-12-25.
  - [x] 4. Example `0403_brain_tumor.py`, `docs/05` §1.3, `docs/07` §2.8. Tumor 3x as stiff as the brain, same density (D5). Done 2026-12-25.
  - [x] Examples that reported a stopped or unconverged solve as a result now raise: `0402`, `0701`, `0702` (checked the first step only), `0903`, `1006`. Fixed 2026-12-25.

## Task 3.5 Batched assembly

- [x] 1. Solid: kernels for `Tet4TotalLagrangian` and `Tet4Linear`, `SolidDomain`, vectorized `NeoHookean` and `Hookean`. Done 2026-12-26 (`tests/test_batched_assembly_solid.py`, 297 tests).
- [x] 2. Shell and viscoelastic: `ShellDomain`, `CoupledSolidShellDomain`, vectorized `Viscoelastic`. Done 2026-12-26 (`tests/test_batched_assembly_shell_viscoelastic.py`, 274 tests). Shell force of the brain skin 3.7 → 0.07 s.
- [x] 3. ECSW training (`hyperreduction/training.py`) and element stresses. Done 2026-12-27 (`tests/test_batched_assembly_training_stresses.py`, 194 tests). Training on the coupled brain with 30 snapshots: about 5 min → 6 s.
- [x] 4. Docs: `docs/05` §1.4 (blocks), `docs/02` §4.4 and §5 (force without B, batched kernels), `docs/09` §1.4 and §3. Done 2026-12-27.

## Task 3.6 Linear solver

SuperLU took about 90 % of a static brain solve. PARDISO replaced it: 6.0 → 0.22 s per factorization, `0402` 635 → 29 s together with Task 3.5 (`docs/06` §1.4; approved, done 2026-12-27).

- [x] 1. `DirectSolver` with PARDISO and SuperLU, `Factorization`, Newton regularizes a singular matrix (`tests/test_solver_direct.py`, `tests/test_newton_singular.py`). `FactorizedSolver` removed.
- [x] 2. Dynamics, shape sensing, `basis.py` (one factorization for all contact modes, errors no longer hidden), seven examples (`tests/test_solver_call_sites.py`). Same results as before to 3e-13.
- [x] 3. Docs.
- [x] Decided during the work (user): second check for stiff-on-soft models; pivot check and symmetry limit kept; `factorize` uses SuperLU below 2000 unknowns (linear `1101`: 9 300 Hz, 11 700 before the checks); `FullOrderShapeSensingSolver` solves on `free_dofs` and refuses undetermined rigid motions; `InteractiveDynamicSimulation.step` refuses a load that is not finite.

## Fixes between tasks: `Shell3` signs

- [x] **`Shell3` signs**: fixed 2026-12-26 in the element kernel and in `_compute_batch_local_stiffness`. The DKT entries of w had the wrong sign (th_x, th_y counted against the right-hand rule) and the drilling row had dN/dx and dN/dy swapped. A rigid rotation cost energy and the nodal moments did not balance the forces. The large-deflection cantilever (P L²/EI = 1) now gives w/L = 0.3018 (exact 0.3017); the old corotational shell diverged in the first load step. `0202` unchanged, `0203` sag 25.30 → 25.40 mm. Tests: `tests/test_element_shell3_equilibrium.py` (194; 132 fail on the old element).
  - [x] Saved reduced models of 0906, 1102 and 1104 rebuilt and replaced 2026-12-26. The old ones held the old rotation sign and were 1.4–2.4 % too stiff with the corrected element; the new ones agree with the results from before the fix to 0.1 % (gravity, all elements). `fom_probe_gate.npz` was removed: the next `--verify` recomputes it, and the gate has not been run with the new models yet. Unused data in `data/*/mor/` was removed; examples 1002, 1004, 1103 and the tests read the folders that 0902 and 0904 write (`0902_brain_reduced`, `0904_brain_hyperreduced`).
  - Element selection (ECSW) error seen in this check: 0906 with skull contact and probe gives 4.04 mm with all elements before and after the fix, but 4.02 mm (old selection) and 3.92 mm (new selection, -3 %) with about 700 elements, although both were trained to 2 %. The training states contain no skull contact.

## Fixes between tasks: viscoelasticity, stress output and solvers

Fixed 2026-12-25 (`tests/test_material_history_and_fbar_stress.py`, 134 tests): `Tet10` history per quadrature point; `Tet4Fbar` stress consistent with its force; `Viscoelastic(deviatoric_only=True)`; `StressFreeConfigurationSolver` works on copies and raises when a forward solve fails (it reported convergence); reactions and stresses after static and quasi-static runs belong to the last accepted step.

Fixed 2026-12-25 (`tests/test_viscoelastic_dynamics.py`): generalized-α committed the viscoelastic history at the midpoint, so the reported stress lagged by α_f Δt (first order). It is now committed at $t_{n+1}$ (second order); `0501 --material viscoelastic` moves by 0.01 mm. Fixed with it: an initial strain acts at once (Δt = 0) instead of being spread over the first step; Rayleigh damping uses the instantaneous stiffness; a raised force error restores the history; `InteractiveDynamicSimulation.reset()` clears the history and its linear mode rejects viscoelastic materials; the linear stiffness of `Tet4Fbar` no longer uses or changes the history.

Fixed 2026-12-25, second round (`tests/test_quasi_static_time_and_multibody_history.py`): `QuasiStaticAnalysis` ends at `initial_time` + duration (it stopped early with `initial_time` > 0 or after a cutback, and overshot when steps grew, always with `converged=True`); `MultiBodySystem` forwards time step, commit, revert, reset and history; a checkpoint must hold exactly the history the materials expect; the `.vtu` of `CoupledSolidShellDomain` carries the solid cell data; `ShellDomain` refuses materials with history. Export of `MultiBodySystem` (`tests/test_multibody.py`): touching bodies keep their nodes, fields that only some bodies have are kept (NaN / −1 elsewhere), and the `pvd` and `xdmf` writers take nodal velocities from `Domain.velocity`, so shells and solid-shell models work; XDMF refuses solid and shell bodies together.

Fixed 2026-12-25, reduced models (`tests/test_hyperreduction_prescribed_motion_and_history.py`): prescribed non-zero displacements now move the elements of ECSW and DEIM models (before, only a constant linear load: 6–27 % error for elastic, up to 95 % for viscoelastic materials), and the static and quasi-static solvers ramp them with the load; the reduced static and dynamic relaxation solvers commit the viscoelastic history; a failed static or quasi-static step restores the last converged state; the velocity predictor of the reduced dynamic solver matches its acceleration predictor (with damping the first iterate was far off, 3.6 instead of 0.21 mm in a test, and could invert elements). With a complete basis all reduced solvers reproduce the full-order ones.

Fixed 2026-12-25, solvers (`tests/test_solver_roundoff_and_force_scale.py`): the surface output of `ReducedLinearModel` includes prescribed displacements; the static Newton solver no longer rejects good steps when the energy decrease is below the roundoff of the energy, which is now measured (74 of 240 runs with small loads or tight tolerances failed before, some at `nr_tol=1e-6`; none now); without an external load the tolerance of the nonlinear dynamic solvers and the steady-state tests are relative to the forces in the body instead of 1 µN.

Fixed 2026-12-25, `InteractiveDynamicSimulation` (`tests/test_interactive_dynamic_start.py`): the linear mode ignored prescribed non-zero displacements (error 89 % in u); the nonlinear mode computed the initial acceleration from the linear stiffness of the free DOFs (18 % with a moved boundary, 5–6 % for a body that starts deformed); the strain energy left out the prescribed part and could be negative; a viscoelastic energy was relaxed one step too far; `reset()` kept the last harmonic force. A step whose correction would invert an element or increase the residual is solved again with full Newton and internal steps from dt/4 to dt/64 (before, the body could freeze out of balance: 3 mm pull on a 30 mm bar, dt = 0.03 s); only if that fails is it given up, with a warning and a count. A load set before the first step now enters the initial acceleration (1.3 % in u). Both modes now equal `LinearDynamicAnalysis` and `NonlinearDynamicAnalysis`.
