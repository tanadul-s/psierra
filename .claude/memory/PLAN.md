# pSierra Roadmap (Loop 3: Robust Contact & Multiphysics)

Open work only. Rules are in `CLAUDE.md`, lessons in `OPINION.md`, finished work in [`archive/`](archive/).

## 1. Done

- **Loop 1** ([archive](archive/PLAN_LOOP1.md)): linear and nonlinear FEM core, POD and ECSW, inverse FEM.
- **Loop 2** ([archive](archive/PLAN_LOOP2.md)): F-bar, viscoelasticity, output and checkpoints, dynamic relaxation, DEIM, interactive brain shift.
- **Loop 3 so far** ([archive](archive/PLAN_LOOP3.md)): contact rewrite, meshers and surface checks, surface cleaning, one material per region, batched assembly phases 1 to 3, `Shell3` signs, viscoelastic history and solver fixes.

## 2. Phase 2 — real time, meshing, flagship

- [ ] **Real-time reduced contact** (benchmark: `1102 --headless`, 24 ms per DR iteration on 2026-12-10, 14 ms with one BLAS thread; a load step takes 5–50 iterations; target < 33 ms per frame):
  - Now (1102): about 6 ms per ECSW evaluation with one BLAS thread, 8 ms per skull contact call. Finished parts are in the archive.
  - Next: run BLAS single-threaded online, and evaluate forces only (dynamic relaxation discards the element and contact stiffness).
  - Interactive loop: warm start from the previous frame and a fixed small iteration budget per frame. Re-run the 10 % gate after each change.
  - [ ] Run the `--verify` gate of 0906, 1102 and 1104 with the reduced models rebuilt on 2026-12-26; `fom_probe_gate.npz` was removed and is recomputed (one 1104 position takes 1.5–1.8 h).
  - [ ] ECSW element selection in 0906 with skull contact and probe: 3.92 mm instead of 4.04 mm (−3 %) although trained to 2 %. The training states contain no skull contact.
- [ ] **Patient mesh pipeline**: Slicer STL → clean → `GmshMesher`, without manual MeshLab work.
  - [x] Surface cleaning (contract [`contracts/surface_cleaning.md`](contracts/surface_cleaning.md)). If TetWild retry warnings become frequent, look at the repair instead of raising the limit.
  - [ ] Brain–skull clearance check. `mrbraintumor1` overlaps by about 2 mm; this comes from the segmentation.
  - [ ] Mesh manifest: source, cleaning steps, tool versions, settings.
  - [ ] Booleans for several bodies (e.g. abdomen and aorta).
  - Data note: `mrbraintumor1` `brain.stl` and `brain_remeshed.stl` contain the lesion surface as a nested, outward-wound component.
- [ ] **Batched full-order assembly** (contract [`contracts/batched_assembly.md`](contracts/batched_assembly.md), approved 2026-12-26, phases 1 to 3 done; the user starts phase 4). On the 90 586-element brain: internal force 6.5 → 0.08 s, tangent 6.8 → 0.41 s, whole `0402` solve with one load step 107.7 → 28.4 s, viscoelastic `0702` 302 → 54 s, ECSW training 22.6 → 0.54 s for 2 snapshots, same results. Phases (contract §6):
  - [ ] 4. Docs: `docs/05`, `docs/02`, and `docs/09` §3.1 (still names `NeoHookean` as the only vectorized material).
- [ ] **Thin corotational shells in `NonlinearStaticAnalysis`** (found 2026-12-26): on the large-deflection cantilever of `tests/test_element_shell3_equilibrium.py`, residual backtracking (no shell energy, tangent without geometric stiffness) needs about 83 iterations per small load step and fails at larger ones (reported as not converged); plain Newton needs about 9.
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

Open:

- [ ] **`InteractiveDynamicSimulation`, viscoelastic body, sudden 3 mm boundary jump at large dt** (0.03 s with spectral radius 0.5, 0.1 s with 0; default real-time settings, 30 mm bar) still runs away and ends in rejected steps, with a warning (2 strict `xfail`s). Use a smaller dt.
- [ ] **Real-time settings (one modified-Newton iteration) lag the converged solution** in large bending: up to 14 mm of 290 mm in `1101 --nonlinear`. Without damping they can also gain energy. By design; more iterations or `modified_newton=False` reduce it.
- [ ] **Static force scale includes reactions** (`newton.py` step 5, older): a stiff prescribed body strained by 1e-3 next to loaded brain leaves an error of 4.4e-3 at `nr_tol=1e-6`, reported as converged. Tighten `nr_tol` in such models. The dynamic solvers use the free DOFs only.
- [ ] **Barrier contact from a start with a far too small gap**: the large first residual sets the force scale, so one solve gives a contact force 2 % off at 1 mm/s² and useless at 1e-6 mm/s² (older). A second solve from the result is right.
- [ ] **ECSW training ignores the history of viscoelastic materials** (contract non-goal): it uses the instantaneous elastic force and raises once a time step was set on the material, so train on a new domain. The online models and the reduced dynamic solver follow the history since 2026-12-25 (`tests/test_region_materials_phase3.py`: with a complete basis they reproduce the full-order run).
- [ ] **ECSW training does not always refuse a viscoelastic material with a time step** (found 2026-12-27, older): `Tet4Linear` trains with the relaxed stiffness, and a mesh of one element trains and writes the trial history. The `ValueError` only comes from the missing element index. Option: check `material.dt` in the training.
- [ ] **HGO with `tension_only=True` at rest** (found 2026-12-27, older): the tangent jumps at E = 0, so round-off decides which fibers are active in K_e(0) (up to 1.8 % per element). It affects the ECSW stiffness rows. Options: accept it, or define the state at E = 0 in `hgo.py`, which changes the material law.
- [ ] **`Tet4Fbar` in ECSW and DEIM** raises `ValueError` since 2026-12-25. Supporting it needs the J of the neighbouring elements online and a cubature for the averaged pressure term.
- [ ] **`mesh.surface` of a Tet10 mesh** has three-node triangles, so `Shell6` cannot be built from it (IndexError). A six-node skin has to be made by hand.

### 4.4 Docs and course (user decision 2026-12-27: two separate things, CLAUDE.md §4)

- [ ] `course/`: lessons that teach FEM through the package. Lesson 00 is the sample; the user judges its style before more lessons are written. On hold until the current development loop is finished (user, 2026-12-27).
- [ ] `docs/` stays the reference and usage guide. Remove or test unsupported claims, e.g. `docs/05` §1.2 (facet tractions "cancel out identically": for Tet4 only the nodal forces balance) and `docs/09` §2.1 (reduced solve "in nanoseconds", r ≈ 5, while the brain models use r ≥ 100).

### 4.5 Code quality backlog

- [ ] 110 remaining `ruff check` findings (2026-12-05): unused variables (mostly plot handles in examples), `zip()` without `strict=`, semicolon statements. Fix by hand; do not use `--unsafe-fixes` blindly.
