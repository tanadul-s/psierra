# pSierra Plan

What is open, and where we are. Rules are in `CLAUDE.md`, lessons in `OPINION.md`, finished work in [`archive/`](archive/).

## 1. Where we are

> **Loop 3 → Task 3.7 Real-time reduced contact → Step 1 (accuracy gate) finished 2026-12-27: 0906 fails, 1102 and 1104 pass.** Waiting for the user's decision on 0906 (§4, 3.7).
>
> Finished last: Task 3.6 Linear solver (2026-12-27).

## 2. How the work is organized

| Level | Meaning | Example |
|---|---|---|
| **Loop** | A large goal, over weeks | Loop 3 |
| **Task** | One feature, large refactor or investigation in a loop. Numbered loop.task; the number never changes and says nothing about the order | Task 3.5 Batched assembly |
| **Step** | A part of a task that is finished, tested and committed on its own | Task 3.5, Step 2 (shells) |

Say "Task 3.7, Step 1". "Phase" is no longer used, because it meant a task in one place and a step in another. Older texts and commits still have it: "Loop 3, Phase 1" is Task 3.1, "Phase 2" is Tasks 3.2 to 3.11, "Phase 3" is Task 4.1; "batched assembly phase 3" or "contract phase 3" is a step.

A task goes through: **contract** (only for a new feature, kernel or large refactor) → **approval** → **start signal** → for each step: code, tests, fixes → **docs** → **delete the contract** → **archive**.

## 3. Loops

| Loop | Goal | Status |
|---|---|---|
| 1 | Linear and nonlinear FEM core, POD and ECSW, inverse FEM | done ([archive](archive/PLAN_LOOP1.md)) |
| 2 | F-bar, viscoelasticity, output and checkpoints, dynamic relaxation, DEIM, interactive brain shift | done ([archive](archive/PLAN_LOOP2.md)) |
| **3** | Robust contact, patient meshes, real-time speed | **in progress** (finished tasks: [archive](archive/PLAN_LOOP3.md)) |
| 4 | Multiphysics: Biot poroelasticity | not started |

## 4. Tasks of Loop 3

Contracts exist only since Loop 3 (first one on 2026-11-28). "–" means that the task had none. A contract is deleted when its task is done (CLAUDE.md §6); git keeps it.

| Task | Status | Contract |
|---|---|---|
| 3.1 Contact rewrite | done 2026-12-02 | [contact](contracts/contact.md), until Task 3.12 |
| 3.2 Meshers and surface checks | done 2026-12-21 | – |
| 3.3 Surface cleaning | done 2026-12-23 | deleted, see `docs/13` |
| 3.4 One material per region | done 2026-12-25 | deleted, see `docs/05` §1.3 |
| 3.5 Batched assembly | done 2026-12-27 | deleted, see `docs/05` §1.4 |
| 3.6 Linear solver | done 2026-12-27 | deleted, see `docs/06` §1.4 |
| 3.7 Real-time reduced contact | partly done | – |
| 3.8 Patient mesh pipeline | open | – |
| 3.9 Thin corotational shells in static analysis | open | – |
| 3.10 Low latency on the CPU | open | – |
| 3.11 Flagship simulation | open | – |
| 3.12 Remove the contact contract | open | – |

Larger bug fixes made between the tasks (`Shell3` signs, viscoelastic history, solvers) are in the archive. The order of the remaining tasks is not decided.

### 3.7 Real-time reduced contact

Benchmark: `1102 --headless`, 24 ms per DR iteration on 2026-12-10, 14 ms with one BLAS thread; a load step takes 5–50 iterations. Target: < 33 ms per frame.

- Now (1102): about 6 ms per ECSW evaluation with one BLAS thread, 8 ms per skull contact call. Finished parts are in the archive.
- Next: run BLAS single-threaded online, and evaluate forces only (dynamic relaxation discards the element and contact stiffness).
- Interactive loop: warm start from the previous frame and a fixed small iteration budget per frame. Re-run the 10 % gate after each change.
- [x] Step 1, gate of the reduced models rebuilt on 2026-12-26 (run 2026-12-27; worst error in peak displacement / force): 1102 pass (-8.1 / +8.0 %), 1104 pass (-6.0 / +4.4 %), **0906 FAIL (-11.4 / +9.7 %)** at vertex (-10.5, 71.2, -23.4). All reduced solves converged. With all elements at weight 1 all three pass (0906 and 1102: -5.8 / +6.0 %, 1104: -6.1 / +6.6 %), so the 0906 failure comes from the ECSW element selection. With PARDISO a full-order position takes 22–25 s (0906) and 61–78 s (1104).
- [ ] Decide how to repair the 0906 element selection. Also open: the gate does not check `last_converged` of the reduced solver, and has no skull contact.
- [ ] Problem: ECSW element selection in 0906 with skull contact and probe: 3.92 mm instead of 4.04 mm (−3 %) although trained to 2 %. The training states contain no skull contact.

### 3.8 Patient mesh pipeline

Slicer STL → clean → `GmshMesher`, without manual MeshLab work. Cleaning is done (Task 3.3); if TetWild retry warnings become frequent, look at the repair instead of raising the limit.

- [ ] Brain–skull clearance check. `mrbraintumor1` overlaps by about 2 mm; this comes from the segmentation.
- [ ] Mesh manifest: source, cleaning steps, tool versions, settings.
- [ ] Booleans for several bodies (e.g. abdomen and aorta).
- Data note: `mrbraintumor1` `brain.stl` and `brain_remeshed.stl` contain the lesion surface as a nested, outward-wound component.

### 3.9 Thin corotational shells in `NonlinearStaticAnalysis`

Found 2026-12-26. On the large-deflection cantilever of `tests/test_element_shell3_equilibrium.py`, residual backtracking (no shell energy, tangent without geometric stiffness) needs about 83 iterations per small load step and fails at larger ones (reported as not converged); plain Newton needs about 9.

### 3.10 Low latency on the CPU

Optimise dense Cholesky / BLAS inner loops for online ROM and hyper-reduced models; profile toward < 15 µs response (> 1000 Hz) for haptic and visual streaming.

- Baseline of the full-order linear model (2026-12-27, `1101 --headless`, 771 DOFs): 9 300 Hz, about 105 µs per step, of which about 17 µs are the checks of `DirectSolver`.
- MKL threads keep spinning after a PARDISO call and slow the next steps down; avoid PARDISO and threaded BLAS inside the online loop.

### 3.11 Flagship simulation

`1401_neurosurgical_digital_twin_complete.py`: patient MRI brain with segmented tumor, falx cerebri membrane (`Shell3`), CSF drainage, tool indentation, sensor fusion (optical + iUS), real-time shape sensing.

### 3.12 Remove the contact contract

`contracts/contact.md` is finished, but the contact code, examples 08, 09 and 11, and tests cite its sections. Move what `docs/12` does not have there, point every citation to `docs/12`, then delete the contract.

## 5. Tasks of Loop 4

Starts after Loop 3.

| Task | Status | Contract |
|---|---|---|
| 4.1 Biot poroelasticity | open | needed |

### 4.1 Biot poroelasticity

Chosen over vibro-acoustics: brain tissue is ~80 % fluid, and brain shift, edema and tumor mass effect are driven by pore-pressure dissipation. It continues the CSF drainage modelling and fits the existing implicit Newton solvers. Vibro-acoustics (ultrasound, elastography) needs very fine meshes for acoustic wavelengths and serves imaging more than navigation; deferred.

Governing equations (Biot 1941): $\nabla \cdot \boldsymbol{\sigma} + \rho \boldsymbol{g} = \mathbf{0}$, $\frac{1}{M} \dot{p} + \alpha \nabla \cdot \dot{\boldsymbol{u}} - \nabla \cdot (\frac{k}{\mu_f} \nabla p) = q$, effective stress $\boldsymbol{\sigma} = \boldsymbol{\sigma}_{\text{eff}}(\boldsymbol{C}) - \alpha p \boldsymbol{I}$.

- [ ] **Taylor–Hood element `Tet10Tet4Poroelastic`**: quadratic displacement on 10 nodes, linear pressure on 4 vertices; satisfies the LBB condition in the undrained limit ($k \to 0$).
- [ ] **Poro-visco-hyperelastic skeleton**: couple with Neo-Hookean, Ogden and viscoelastic solids.
- [ ] **Monolithic two-field Newton solver** for
  $\begin{bmatrix} \boldsymbol{K}_{uu} & \boldsymbol{K}_{up} \\ \boldsymbol{K}_{pu} & \boldsymbol{K}_{pp} \end{bmatrix} \begin{bmatrix} \Delta \boldsymbol{u} \\ \Delta \boldsymbol{p} \end{bmatrix} = -\begin{bmatrix} \boldsymbol{R}_u \\ \boldsymbol{R}_p \end{bmatrix}$.
- [ ] **Benchmark**: craniotomy CSF drainage with pore-pressure drop and parenchymal consolidation.

## 6. Known problems

Not assigned to a task. The numbers are cited in tests and in OPINION, so they do not change.

- **P1. The energy line search accepts steps that raise the residual** (noted 2026-11-29; documented exception to CLAUDE.md §2.4 rule 5, `analysis/newton.py`): 1.13×, 1.89× measured. Revisit with combined energy + residual criteria, trust-region Newton, or per-element PSD projection, and measure the effect on robustness.
- **P2. Dynamic relaxation with barrier contact does not converge** (noted 2026-11-29; contact contract, Phase 3 status). Candidates: adaptive fictitious mass with damping retuned to the stiffened spectrum, or Newton instead of DR for contact.
- **P3. Contact dynamics lose energy** (noted 2026-11-29). They use backward Euler (contact contract §3.3, decision D2): stable and never adds energy, but numerically dissipative (an elastic block dropped on a plane loses most of its rebound energy). Newmark β = 1/4 was rejected: it gains energy at stiff barrier impacts (max drift 970 %, 230 %, 120 %, 14 % at dt = 2e-3, 1e-3, 5e-4, 2.5e-4; no-contact free fall conserves to 3e-13).

  To research (keep the incremental-potential structure if possible):

  - Laursen & Love (2002), *Improved implicit integrators for transient impact problems — geometric admissibility within the conserving framework* (velocity update).
  - Laursen & Chawla (1997), *Design of energy conserving algorithms for frictionless dynamic contact problems*.
  - Discrete-gradient / energy–momentum treatment of the barrier (Gonzalez 1996; Simo & Tarnow 1992), and whether it can be written as a minimisation compatible with CCD.
  - Gate: drop-test total energy drift < 1 % through impact and rebound, plus the existing momentum and non-penetration checks.
- **P4. `InteractiveDynamicSimulation`, viscoelastic body, sudden 3 mm boundary jump at large dt** (0.03 s with spectral radius 0.5, 0.1 s with 0; default real-time settings, 30 mm bar) still runs away and ends in rejected steps, with a warning (2 strict `xfail`s). Use a smaller dt.
- **P5. Real-time settings (one modified-Newton iteration) lag the converged solution** in large bending: up to 14 mm of 290 mm in `1101 --nonlinear`. Without damping they can also gain energy. By design; more iterations or `modified_newton=False` reduce it.
- **P6. Static force scale includes reactions** (`newton.py` step 5, older): a stiff prescribed body strained by 1e-3 next to loaded brain leaves an error of 4.4e-3 at `nr_tol=1e-6`, reported as converged. Tighten `nr_tol` in such models. The dynamic solvers use the free DOFs only.
- **P7. Barrier contact from a start with a far too small gap**: the large first residual sets the force scale, so one solve gives a contact force 2 % off at 1 mm/s² and useless at 1e-6 mm/s² (older). A second solve from the result is right.
- **P8. ECSW training ignores the history of viscoelastic materials** (contract non-goal): it uses the instantaneous elastic force and raises once a time step was set on the material, so train on a new domain. The online models and the reduced dynamic solver follow the history since 2026-12-25 (`tests/test_region_materials_phase3.py`: with a complete basis they reproduce the full-order run).
- **P9. `Tet4Fbar` in ECSW and DEIM** raises `ValueError` since 2026-12-25. Supporting it needs the J of the neighbouring elements online and a cubature for the averaged pressure term.
- **P10. `mesh.surface` of a Tet10 mesh** has three-node triangles, so `Shell6` cannot be built from it (IndexError). A six-node skin has to be made by hand.
- **P11. Limits of `DirectSolver`** (2026-12-27, `docs/06` §1.4). A soft column under a much stiffer body is refused as badly conditioned from about 4 times as long as wide (aluminium on brain); this can matter for a thin tissue bridge under a tool. A singular matrix with a balanced load is not always detected, by SuperLU hardly ever. Tangents of elements stretched about 140 times exceed the symmetry limit, so such interactive steps are rejected instead of recovered.
- **P12. The rigid-motion check of `FullOrderShapeSensingSolver`** (2026-12-27) covers only motions of the whole body: with two separate bodies and sensors on one of them, the other one is undetermined and nothing is reported.

## 7. Other open work

- [ ] **`course/`**: lessons that teach FEM through the package. Lesson 00 is the sample; the user judges its style before more lessons are written. On hold until Loop 3 is finished (user, 2026-12-27).
- [ ] `docs/` stays the reference and usage guide. Remove or test unsupported claims, e.g. `docs/05` §1.2 (facet tractions "cancel out identically": for Tet4 only the nodal forces balance) and `docs/09` §2.1 (reduced solve "in nanoseconds", r ≈ 5, while the brain models use r ≥ 100).
- [ ] After Task 3.6, optional: contact and assembly are now the largest cost of 0804 and 0806, measure them next. Keeping the symbolic analysis while the sparsity pattern stays the same saves about 0.07 of 0.22 s per brain factorization. A METIS ordering (`pymetis`) makes the SuperLU fallback about 4 times faster on the brain, if ARM computers become a target; its symmetric mode needs tests with contact matrices.
- [ ] 105 remaining `ruff check` findings (2026-12-27): unused variables (mostly plot handles in examples), `zip()` without `strict=`, semicolon statements. Fix by hand; do not use `--unsafe-fixes` blindly.
