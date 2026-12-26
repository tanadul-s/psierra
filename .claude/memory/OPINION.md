# OPINION.md: Collective Agent Memory

> **Purpose**: Fast memory for agents. Keep it short, plain, crisp, and high-signal. Read before coding; update after solving tricky problems.

---

## 1. Rules

Project rules (code style, roles, units, verification rules, example layout) are in `CLAUDE.md`. This file keeps lessons and decisions only.

---

## 2. Test Suite Architecture & Validation Criteria

- **Structure**: Tiered testing in `tests/`:
  1. *Fast Analytical Unit Tests*: Procedural micro-meshes (1-element patch tests, unit cubes, rigid rotations) running in $< 2$ seconds.
  2. *Integration Benchmarks*: End-to-end tests using `data/beam1/mesh/beam1.vtk` verifying static deflection and dynamic damping.
- **Tolerances**:
  - Patch tests & rigid body invariance: machine precision ($< 10^{-10}$).
  - Tangent stiffness consistency ($\frac{\partial f_{int}}{\partial u}$ vs $K_{tan}$ via finite difference): $< 10^{-5}$.
  - Analytical cantilever deflection: within discretization error ($< 5\%$).

---

## 3. FEM & Kinematics Consensus

- **3D Elements**: Tet4 shear-locks in bending and volumetric-locks near incompressibility; use Tet10 or `Tet4Fbar` for soft tissue (see §8).
- **Large strain**: Use Total Lagrangian (TL) for hyperelastic materials.
- **Symmetry**: Always exploit and preserve symmetry in $K$ and $M$ matrices.
- **Element = energy + exact derivatives (2026-12-02).** Two 0401 failures that looked like solver problems were element tangents that were not the derivative of the force: `Tet4Corotational` used the warped $R K_0 R^T$ (2–11 % off; 7/20 steps), and `Tet4Fbar` had a force that was the gradient of nothing (0/20). Both are now potentials with FD-verified gradient and Hessian (CR: polar-decomposition derivative; F-bar: $\Pi = \sum V_e \Psi(\bar F_e)$ with nodal $\bar J$ coupling via sparse $M = CW$). Both converge 20/20 in 3–7 iterations. Before blaming Newton, FD-check the element at the failing state.
- **SVK is not a large-compression material.** Its uniaxial stress peaks at stretch $1/\sqrt 3$; the 0401 beam has a genuine limit point near 74 % load (elements at the clamp corner reach stretch 0.20, $\lambda_{min}(K_{ff})$ falls toward 0; independent of step count). Report it, do not "fix" it in the solver.
- **Several materials in one mesh (decided 2026-12-21, implemented 2026-12-25; contract `region_materials.md`)**: one element object per region, each with its own material. A composite material that selects by element index was rejected: the material methods for density, energy and small-strain stiffness take no index, so every element class would change. `Tet4Fbar` averages J inside each region only, because J may jump at a material interface.
- **Three bugs the full suite did not catch (measured 2026-12-21, fixed 2026-12-25; contract `region_materials.md` §4.2, `test_region_materials_phase1.py`)**, and what they teach:
  - *Do not copy an assembly loop.* `CoupledSolidShellDomain` had its own solid loops for K and the tangent, which missed the F-bar coupling: tangent error 2.47 against finite differences. FD-check every domain and element combination, not only the element.
  - *An optional index must not default to 0.* `Viscoelastic.compute_stress_and_tangent` uses the history of element 0 when `elem_index` is missing. Stress output and `Tet10` were wrong for that reason. It now raises when there is more than one choice.
  - *A constitutive update is not a stress query.* Output is written after `commit_state`; calling the update again starts a new step and relaxes the stress by one more Δt (17 % in a test). Use `Material.compute_stress` for output and `NewtonResult.internal_force` for reactions; after any other evaluation following a commit, call `revert_state`.
  - *Do not key a cache on object identity when the object can change.* `Tet4Fbar` checked only `self._mesh is mesh`, so it kept old geometry after `mesh.nodes` was replaced (stiffness 50 % wrong). Compare the coordinates, and mark the cache valid only after the rebuild has succeeded.
- **History in generalized-α (2026-12-25)**: advance the history by (1 − α_f) Δt for the midpoint force and commit it at $t_{n+1}$ with the full Δt. The old scheme (full Δt, committed at the midpoint) was consistent from midpoint to midpoint, so the motion was second order, but the reported stress was first order. To measure the order, resolve the elastic vibrations first; otherwise their error hides the material's.
- **F-bar stress (2026-12-25)**: the stress that balances the F-bar force has the deviator of the material law at F̄, but a nodally averaged pressure. Reporting the law at F̄ leaves nodal forces 10 % off; at F, 18 %.
- **`deviatoric_only` does not keep the mean Cauchy stress elastic (2026-12-25)**: old branch stresses are trace-free for the old C, not the current one (about 1 % of the mean stress at displacement gradients of 0.2). This is a property of the Simo/Holzapfel form in S, not a bug. The first docstring claimed otherwise; an independent test caught it.
- **Check `converged` of every inner solve.** A failed forward solve returns the last accepted displacement. In `StressFreeConfigurationSolver` that was u = 0, so the residual was 0 and the scan itself was returned as the stress-free shape.

---

## 4. Contact Mechanics (rewrite, Nov–Dec 2026)

Contract: `.claude/memory/contracts/contact.md`. Theory: `docs/12`. The old stack (RigidContact/DeformableContact/SelfContact/MortarContact, `psierra.collision`, augmented Lagrangian, mortar) was deleted; see §9.

- **Formulation**: contact is a potential added to the incremental potential, minimised by `IncrementalPotentialSolver` (`analysis/newton.py`) with an energy line search and a CCD-limited step. Deformable/self contact: IPC barrier (`SurfaceContact`), d̂ = ρ_d h̄ (default ρ_d = 0.1), κ scaled with E and h̄. Rigid obstacles: `ObstacleContact` (barrier or `potential="penalty"`, k_n = κ̂ E / h̄). Friction: lagged smoothed Coulomb. Defaults are dimensionless (ρ_d, κ̂).
- **Improved max approximator (Li et al. 2023)** needs every face altitude > d̂. A single sliver face breaks it (bunny: altitude 0.87 d̂ → example uses ρ_d = 0.08). Check the smallest altitude / h̄ of a surface before choosing ρ_d.
- **Crossing tests need exact signs for coplanar pairs**: with plain float64 signs, `SurfaceContact` reported false crossings on 16 of 30 rotated boxes (fixed 2026-12-21, `contact/intersection.py`). Do not replace it with a tolerance-free float test.
- **PSD projection per point, not per term**: per-term projection drops the negative improved-max terms (curvature 1.84× too large) and stalled Newton on the folding cuboid. `SurfaceContact._point_projected_hessian` projects the summed Hessian of each point (bucketed batched `eigh`).
- **Dynamics**: backward Euler. Newmark β = 1/4 gains energy at stiff barrier impacts (up to 970 % drift); backward Euler is stable but dissipative (open: PLAN §4.1).
- **Known open issues**: energy-only line-search acceptance can raise the residual (1.13×, 1.89× measured; documented exception); dynamic relaxation does not converge with barrier contact (PLAN §4.2); 0804 Hertz (Tet10 default): force from δ +4.9 %, contact radius +0.7 %; Tet4 (`--order 1`) is ~25 % stiff (+27 % force).
- **Nondeterministic meshes break reproducibility**: fTetWild (pytetwild) gives different meshes run to run even with one thread; 0806 converged 5/11 or 11/11 depending on the run. Benchmarks use structured or stored meshes. `GmshMesher` (one thread, fixed seed) gives the same mesh in repeated runs (tested), but needs a clean closed surface.

## 5. Model Order Reduction (MOR) Consensus

- **Goal**: Real-time simulation (>30–1000 Hz) for surgical digital twins (brain, aorta, liver).
- **Linear ROM**: Snapshot POD with SVD. Keep enough modes to reach 99.9% energy.
- **Hyper-reduction for non-linear FEM**:
  - Full-mesh integration ruins online speed in non-linear ROM.
  - Use **DEIM** (Discrete Empirical Interpolation Method) for fast point evaluation.
  - Use **ECSW** (Energy-Conserving Sampling and Weighting) for stable, energy-preserving element-level hyper-reduction.
- **Prescribed motion in a nonlinear reduced model (2026-12-25)**: −K_fp u_p is the lifting of a *linear* model. A nonlinear one must put u_p into the element displacements, with the basis rows at prescribed DOFs set to zero in the model, the training and the contact alike.
- **Element-wise hyper-reduction needs f_e(u_e) (2026-12-25)**: `Tet4Fbar` couples neighbours through J̄, so ECSW with every element at weight 1 was 34 % off in the force and nothing warned. Check each element and model combination with a complete rule (all elements at weight 1, or all DOFs sampled) against the full assembly before looking at cubature or basis errors; with a complete basis the dynamic solver can be compared with the full-order run in the same way.
- **Reduced contact (contract Phase 5)**: `ReducedObstacleContact` evaluates the full-order penalty obstacle potential on the reconstructed surface x_s = X_s + Φ_s u_r + u_p,s. Zero Φ rows at prescribed DOFs (otherwise prescribed motion is counted twice). Penalty only: a barrier needs a CCD line search the reduced solvers do not have.
- **Penalty contact with a thin obstacle (2026-12-10)**: φ is measured to the nearest surface, so a vertex deeper than half the wall thickness is pushed out of the far side, and φ > 0 there hides it from `max_penetration`. In 1102 (7 mm skull, k_n = E/h̄) this happened at roll −85°: 3.5 mm deep, then 543 brain vertices outside the skull, staying out on the way back. Fix in 1102: move the obstacle's outer wall 30 mm outward (inner wall unchanged) and use 10× skull stiffness, because at 1× the brain's weight alone gives 3–4 mm. Remaining penetration ≤ 2.3 mm; relaxation iterations in the headless run rise from 10.8 to 17.4 per step. 0906 had the same fault (dynamic jump to a lateral pose: up to 308 vertices through) and got both fixes: 0 through. 1104 (up to 186 through, upright) only got the 10× stiffness: at most 1 vertex through (2 after the r = 120 retraining); its skull base is too irregular to separate inner and outer wall, and backing made no difference. Side effect found and fixed: the backing stretched 263 rim faces to 32 mm, and `MeshObstacle` sized every closest-face search by the largest face (5.5× slower); faces are now grouped by size.
- **ECSW training snapshots need equal weight (2026-12-10)**: `ECSWOptimizer` bounds the total error, so large-force snapshots dominate. In 0906 the 8 gravity poses were 98 % of the total and the probe patches 5–7 % off each; adding the missing lateral poses then failed the gate (+18 %). With `ECSWTrainingMatrix.build(normalize_snapshots=True)` the worst gate error falls with the tolerance (13 / 10 / 7 % at 0.05 / 0.03 / 0.02). 1102 and 1104 retrained the same way: worst gate error 8.7 → 6.5 % and 6.1 → 4.9 %.
- **A gate pass can hide cancelling errors (2026-12-10)**: 1104 passed at r = 100 only because ECSW errors offset a basis that is 3–7 % too stiff. With accurate cubature it failed at every tolerance. To separate the two, run the gate with all elements at weight 1 (about 4 min for 1104), and check that the gate error shrinks as the ECSW tolerance tightens. Fix: r = 120.
- **Check that training poses change the load (2026-12-10)**: 0906 trained its side tilts as roll, which in its `xyz` convention turns the head about gravity, so they repeated supine. The basis missed 27 % of the linear response to sideways gravity; lateral peak displacement was 10.3 mm instead of 6.9 mm (1102: 7.0 mm).
- **No uniform intracranial pressure load (2026-12-10)**: the scanned shape is already in equilibrium with the mean pressure, and the pressure variation with depth is the buoyancy. 0906 applied one with the wrong sign and, after the unit change, 10⁶ too small; removed.
- **Training for contact**: never single-node point forces (they give spike modes). Use probe-sized Hertz pressure patches (`HertzPatchLoad`) at many positions; 4 mm patches on a mesh with h̄ = 3.6 mm also gave spike modes (6 and 8 mm are fine). POD on unit-norm snapshots (gravity and probe snapshots differ in magnitude). Mode check: reject a mode if peak/p99 > 5 and peak > 2× its largest surface neighbour.
- **A moving local indentation compresses poorly**: on the brain, 29 modes missed the peak by ~30 % even though the training snapshots contained it. r = 100 was needed (best-fit peak error ≤ 1.3 %).
- **ECSW settings matter as much as the basis**: with unscaled snapshots, tolerance 0.02 left +10–12 % peak error and 0.01 passed (equal weights allow 0.02, see above); 0.005 exceeds the SciPy NNLS iteration limit. 1104 failed the gate with 20 ECSW training snapshots (+14.6 % u, −12.4 % F) and passed with 30 (≤ 6.1 %). Do not cut ECSW snapshots to save time.
- **Gate every reduced contact model** against nonlinear full-order solves at 3 untrained probe positions, |error| ≤ 10 % in peak displacement and force. Cache full-order results (u and F/E, keyed by mesh, depth, moduli) and save after each position: one 1104 position (182k DOFs) takes 1.5–1.8 h. Passed (2026-12-10): 0905, 0906, 1102, 1104 (worst 5.1, 6.9, 6.5, 4.9 %).
- **Real-time status** (2026-12-10, 1102 headless): 416 → 24 ms per DR iteration from skipping far vertices in the skull query and batching the ECSW elements; 14 ms with `OPENBLAS_NUM_THREADS=1` (threading costs more than it saves on these small matrices). The iteration count per step (5–50) is now the limit.
- **Batched kernels and inheritance**: a subclass that overrides only the element kernel (`Tet4Fbar`) inherits a batched kernel of another formulation; `has_batch_kernel` (`element/base.py`) guards against it. The tester found the same trap for overridden helpers, mixins, diamond inheritance and material laws; all go through `utility/inheritance.py`. A check that is too strict is silent as well: it falls back to the loop with right results, so test which elements use which kernel, and measure times on the final code. Cached stiffness must follow parameter changes (identification examples modify the material).
- **Check that a benchmark exercises what it claims**: the 1102 headless probe never touched the brain, because gravity sag moved the cortex out of its path. Report skull and probe forces separately.

---

## 6. Inverse FEM (iFEM) & Parameter Identification

- No lessons recorded yet. Scope is in `CLAUDE.md` §1; theory in `docs/10`.

---

## 7. Hardware & Performance Notes

- **Sparse matrices**: Use `scipy.sparse.coo_matrix` for assembly, then convert to `csr_matrix` for solves.
- **Vectorization**: Avoid Python `for` loops over elements. Vectorize with NumPy broadcasting.
- **GPU**: `cupy-cuda12x` is a dependency, but no code path uses CuPy yet (2026-12-05).

---

## 8. Known Pitfalls & Cautions

- Inverted tetrahedral elements cause $\det(J) \le 0$; check Jacobian determinant before assembly.
- Unconstrained Dirichlet boundaries lead to singular stiffness matrices; always verify rigid body constraints.
- In nearly incompressible materials ($\nu \to 0.5$), standard Tet4 locks (18 % of the Tet10 sag at $\nu = 0.499$ on beam1); `Tet4Fbar` gives 78 % (docs/11 §5). The rest of the gap is Tet4 bending stiffness.
- **Wall-clock asserts** in tests are marked `@pytest.mark.timing` and skipped under `pytest -n` (conftest); run them with `uv run pytest -m timing`.
- **Canonical Voigt Ordering**: `psierra` explicitly uses `(xx, yy, zz, xy, yz, zx)` via `VOIGT_MAP_3D`. Do not confuse with Abaqus/ANSYS `(xx, yy, zz, yz, xz, xy)` ordering.
- **Floating-point Rigid Modes**: For high stiffness ($E \sim 10^{11}$ Pa), unconstrained zero eigenvalues from `eigvalsh(K)` evaluate to $\sim 10^{-5}$, which is exact IEEE 754 float64 machine epsilon ($\sim 10^{-16}$) relative to $\|K\|$. Always check relative to $\|K\|$.
- **Roundoff of the strain energy** (2026-12-25): it scales with modulus × volume, not with |Π| (measured 4e-13 to 4e-12 nJ where 64 eps·max(|Π|, 1) gave 1.4e-14). An energy line search near the solution must know it, or it rejects good Newton steps. The internal force has a similar floor that does not shrink with u, because strains come from I + ∇u. A residual below such a floor is not proof of convergence: also require a negligible Newton correction, or slow stiff bodies stay frozen and slender ones unbent.
- **Tumor stiffness** (2026-12-25): 3x the brain, not 10x (contract `region_materials.md` D5). A stiff inclusion mostly changes its own strain; the peak displacement hardly moves and can even rise, so compare strain and tumor displacement (example 0403). Eshelby's sphere formula is a quick check of the strain ratio.
- **Batched assembly, decisions** (2026-12-26, contract `batched_assembly.md`): element loops cost more than the linear solver on the brain (72 of 108 s in forces and tangents). Batch in blocks of about 1024 elements (151 ms, against 240 ms for all 90 586 at once). Do not cache reference gradients: recomputing takes 10 ms, and stale geometry was a real bug in `Tet4Fbar`. A force evaluation must also write the trial history of viscoelastic materials. Tet4 gradients from edge cross products are slightly more accurate than the 4×4 inverse, but differ in the last digit: an exact before/after comparison across two kernels then shows any state that was not restored (here the time step after a failed reduced step).
- **Shell signs** (2026-12-26): `Shell3` had the bending rotations against the right-hand rule for months. Flat plates in linear analysis, eigenvalue counts and symmetry checks do not reveal it. What does: unit-size rigid rotations with a relative tolerance, moment balance of the element force, and a large-deflection benchmark. Tests with tiny rotations and absolute tolerances pass for any element. Constraints on shells need `dofs_per_node=6`; the default 3 silently clamps other DOFs.
- **Examples are tested too** (2026-12-26): `tests/` runs several example scripts headless. After changing an example, run its test; the convergence check in 1006 broke its smoke test unnoticed for one commit.
- **Units**: mm–g–s everywhere (CLAUDE.md §2.3). The N–mm–MPa example 1102 once received a 2e4 force meant for µN–mm–Pa and zeroed every patch; F/E-based caches avoid such errors.
- **Reaction Equilibrium**: Support reactions $R_p = K_{pf} u_f + K_{pp} u_p - F_p$ balance applied loads: $\sum R_p + \sum F_{ext} = 0$.
- **gmsh settings that are easy to get wrong (2026-12-21, `mesher/gmsh.py`)**: HXT (`Mesh.Algorithm3D` = 10) gave better worst elements than the default Delaunay on the patient surfaces. HXT silently ignores `Mesh.OptimizeNetgen`; call `gmsh.model.mesh.optimize("Netgen")`. Set `Mesh.Renumber` = 0, or the surface nodes lose their input order.
- **pymeshlab traps (measured in trial scripts, 2026-12-21; contract `surface_cleaning.md` §3.1)**: `selectedonly=True` in isotropic remeshing stays on for later calls in the same process, so the next call silently does nothing; pass every argument explicitly. A mesh from `current_mesh()` is invalid once its `MeshSet` is gone (Python crashes). `adaptive=True` had no effect. `meshing_close_holes(maxholesize=n)` closes holes with fewer than n edges (2026-12-22). Count holes before remeshing: remeshing the rim at L changed a 22-edge hole to 17 edges (tested in `test_mesher_clean.py`). Isotropic remeshing reprojects onto the mesh it is given, not the original input: selected-only refinement of the L mesh left refined nodes exactly on its facets (sphere median κR 1.40), and whole-surface remeshing in each repair accumulated drift (CT skull p99 1.6 mm vs 0.80 mm with patch-only repair). Remesh from the cleaned input, repair patches only (2026-12-23).
- **Repairing dirty surfaces (trials, same contract §3)**: deleting faulty triangles with one ring, closing the holes and remeshing fixed the CT skull and a damaged lesion without a rescue. Keeping feature edges (30°) also keeps slivers on segmented bone. Alpha wrapping and the TetWild boundary lose nested parts (the tumor); wrapping also enters holes wider than alpha. TriWild is a 2D mesher and cannot take a 3D surface. A wrap that enters an open surface returns a closed thin shell that passes every `SurfaceReport` check and lies on the input (small distances): on the lesion with three 6 mm holes, 514 mm³ instead of 14706 mm³. `SurfaceCleaner` refuses rescued bodies with 3|V|/A < L (2026-12-23).

---

## 9. Old contact stack (Loop 3 Milestones 1.0–1.5): superseded

The penalty/augmented-Lagrangian/mortar stack (`boundary/{contact,mortar,friction}.py`, `psierra.collision`, `contact/{data,law,assembly,geometry,scaling}.py`) was deleted in the contact rewrite (Nov 2026). Its milestone log was removed from this file (see git history up to commit c4e27d6) because several of its claims were checked and found false:

- mortar momentum balance "< 1e-12": the master received 7–122 % of the slave force on partial facet overlaps;
- smoothed normals "fixed": ~8 % gradient error against finite differences remained;
- friction with augmented Lagrangian: committing λ_T = f_T without moving the anchor doubled the stick force each augmentation;
- thickness buffer, rebound relaxation, multiplier capping, orientation filtering and residual-growth line search were workarounds that masked instability.
Lesson: a log entry is not evidence. Only claims backed by a test in `tests/` count.
