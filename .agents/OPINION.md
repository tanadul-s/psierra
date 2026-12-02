# OPINION.md: Collective Agent Memory

> **Purpose**: Fast memory for agents. Keep it short, plain, crisp, and high-signal. Read before coding; update after solving tricky problems.

---

## 1. Architecture & Workflow Rules (Agreed)
- **Code style**: Pure OOP for all core physics entities (`Tet4`, `MaterialBase`, `SolidDomain`, `SolverBase`). Python 3.12+. Strict types everywhere (`dataclass`, `pydantic`).
- **Utility functions**: Stateless, widely reused helper functions in `psierra/utility/` (`tensor.py`, `assembly.py`, `indexing.py`) and `psierra/boundary/selector.py` remain as functional helpers for developer ergonomics across analysis classes.
- **Math kernel exception**: Single-letter variables (`K`, `M`, `C`, `F`, `B`, `D`, `u`, `v`, `a`) are allowed inside inner numerical loops to match textbook equations.
- **4-Role Division**:
  - `manager`: Writes technical contract and API specs.
  - `developer`: Writes production code in `src/psierra/` **AND** runnable scripts in `examples/`. Does not write tests.
  - `tester`: Writes adversarial unit and benchmark tests in `tests/`.
  - `teacher`: Writes LaTeX theory docs, algorithmic acceleration notes, and textbook citations.
- **Docstring-Document 1:1 Synchronization**: Developer embeds governing equations, physical definitions, and numerical notes in code docstrings. Teacher mirrors these exact equations, symbols, and terminology in documentation, linking directly to code methods. Every part must have matched explanations between docstring and document.
- **"Lego-Brick" Composability & Example Blueprint**: Pure plug-and-play composability (`Parameters` $\to$ `Material` $\to$ `Element` $\to$ `Domain` $\to$ `Solver`). Every script in `examples/` must follow the 6-stage lifecycle modeled after `0202_gravity_beam.py`. Examples serve as direct executable blueprints where users can simply substitute their mesh or adjust parameters to run their own simulations. Coupled and multiphysics domains must strictly retain this exact simplicity.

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
- **3D Elements**: Linear `Tet4` first. **Immediate Phase 2 priority is `Tet10` (quadratic tetrahedral)** to eliminate artificial shear locking on complex anatomical geometries (brain, soft tissue).
- **Large strain**: Use Total Lagrangian (TL) for hyperelastic materials.
- **Hyperelasticity**: Start with Neo-Hookean, then Mooney-Rivlin, Ogden, Yeoh.
- **Symmetry**: Always exploit and preserve symmetry in $K$ and $M$ matrices.
- **Element = energy + exact derivatives (2026-12-02).** Two 0401 failures that looked like solver problems were element tangents that were not the derivative of the force: `Tet4Corotational` used the warped $R K_0 R^T$ (2–11 % off; 7/20 steps), and `Tet4Fbar` had a force that was the gradient of nothing (0/20). Both are now potentials with FD-verified gradient and Hessian (CR: polar-decomposition derivative; F-bar: $\Pi = \sum V_e \Psi(\bar F_e)$ with nodal $\bar J$ coupling via sparse $M = CW$). Both converge 20/20 in 3–7 iterations. Before blaming Newton, FD-check the element at the failing state.
- **SVK is not a large-compression material.** Its uniaxial stress peaks at stretch $1/\sqrt 3$; the 0401 beam has a genuine limit point near 74 % load (elements at the clamp corner reach stretch 0.20, $\lambda_{min}(K_{ff})$ falls toward 0; independent of step count). Report it, do not "fix" it in the solver.

---

## 4. Contact Mechanics (contact v2, Nov–Dec 2026)
Contract: `.agents/contracts/contact_v2.md`. Theory: `docs/12`. The old stack (RigidContact/DeformableContact/SelfContact/MortarContact, `psierra.collision`, augmented Lagrangian, mortar) was deleted; see §9.
- **Formulation**: contact is a potential added to the incremental potential, minimised by `IncrementalPotentialSolver` (`analysis/newton.py`) with an energy line search and a CCD-limited step. Deformable/self contact: IPC barrier (`SurfaceContact`), d̂ = ρ_d h̄ (default ρ_d = 0.1), κ scaled with E and h̄. Rigid obstacles: `ObstacleContact` (barrier or `potential="penalty"`, k_n = κ̂ E / h̄). Friction: lagged smoothed Coulomb. Defaults are dimensionless (ρ_d, κ̂).
- **Improved max approximator (Li et al. 2023)** needs every face altitude > d̂. A single sliver face breaks it (bunny: altitude 0.87 d̂ → example uses ρ_d = 0.08). Check the smallest altitude / h̄ of a surface before choosing ρ_d.
- **PSD projection per point, not per term**: per-term projection drops the negative improved-max terms (curvature 1.84× too large) and stalled Newton on the folding cuboid. `SurfaceContact._point_projected_hessian` projects the summed Hessian of each point (bucketed batched `eigh`).
- **Dynamics**: backward Euler. Newmark β = 1/4 gains energy at stiff barrier impacts (up to 970 % drift); backward Euler is stable but dissipative (open: PLAN §2.5).
- **Known open issues**: energy-only line-search acceptance can raise the residual (1.13×, 1.89× measured; documented exception); dynamic relaxation does not converge with barrier contact (PLAN §2.6); 0805 Hertz (Tet10 default): force from δ +4.9 %, contact radius +0.7 %; Tet4 (`--order 1`) is ~25 % stiff (+27 % force).
- **Nondeterministic meshes break reproducibility**: fTetWild (pytetwild) gives different meshes run to run even with one thread; 0807 converged 5/11 or 11/11 depending on the run. Benchmarks use structured or stored meshes.

## 5. Model Order Reduction (MOR) Consensus
- **Goal**: Real-time simulation (>30–1000 Hz) for surgical digital twins (brain, aorta, liver).
- **Linear ROM**: Snapshot POD with SVD. Keep enough modes to reach 99.9% energy.
- **Hyper-reduction for non-linear FEM**:
  - Full-mesh integration ruins online speed in non-linear ROM.
  - Use **DEIM** (Discrete Empirical Interpolation Method) for fast point evaluation.
  - Use **ECSW** (Energy-Conserving Sampling and Weighting) for stable, energy-preserving element-level hyper-reduction.
- **Reduced contact (contact v2 Phase 5)**: `ReducedObstacleContact` evaluates the full-order penalty obstacle potential on the reconstructed surface x_s = X_s + Φ_s u_r + u_p,s. Zero Φ rows at prescribed DOFs (otherwise prescribed motion is counted twice). Penalty only: a barrier needs a CCD line search the reduced solvers do not have.
- **Training for contact**: never single-node point forces (they give spike modes). Use probe-sized Hertz pressure patches (`HertzPatchLoad`) at many positions; 4 mm patches on a mesh with h̄ = 3.6 mm also gave spike modes (6 and 8 mm are fine). POD on unit-norm snapshots (gravity and probe snapshots differ in magnitude). Mode check: reject a mode if peak/p99 > 5 and peak > 2× its largest surface neighbour.
- **A moving local indentation compresses poorly**: on the brain, 29 modes missed the peak by ~30 % even though the training snapshots contained it. r = 100 was needed (best-fit peak error ≤ 1.3 %).
- **ECSW settings matter as much as the basis**: tolerance 0.02 left +10–12 % peak error, 0.01 passes, 0.005 exceeds the SciPy NNLS iteration limit. 1104 failed the gate with 20 ECSW training snapshots (+14.6 % u, −12.4 % F) and passed with 30 (≤ 6.1 %). Do not cut ECSW snapshots to save time.
- **Gate every reduced contact model** against nonlinear full-order solves at 3 untrained probe positions, |error| ≤ 10 % in peak displacement and force. Cache full-order results (u and F/E, keyed by mesh, depth, moduli) and save after each position: one 1104 position (182k DOFs) takes 1.5–1.8 h. Passed (2026-12-02): 0905, 0906, 1102, 1104 (worst 5.1, 3.9, 8.7, 6.1 %).
- **Not real time yet**: 0906 takes 3.7 s per step. Cost is the Python per-element ECSW loop and the full-surface obstacle query (30k-vertex skull), not the r × r solve.

---

## 6. Inverse FEM (iFEM) & Parameter Identification
- **Inverse shape sensing**: Reconstruct 3D volume deformations from sparse surface measurements (optical tracking, stereovision, ultrasound) via weighted least-squares without knowing applied forces.
- **Parameter estimation**: Adjoint-based optimization to calibrate patient-specific tissue stiffness from clinical force-indentation data.
- **Stress-free geometry**: Inverse elastostatics to estimate the zero-pressure reference geometry from clinical scans of pre-stressed organs.

---

## 7. Hardware & Performance Notes
- **Platform**: Ubuntu 24.04 LTS (x86_64), Python 3.12, managed with `uv`.
- **Sparse matrices**: Use `scipy.sparse.coo_matrix` for assembly, then convert to `csr_matrix` for solves.
- **Vectorization**: Avoid Python `for` loops over elements. Vectorize with NumPy broadcasting.
- **GPU**: CuPy (`cupy-cuda12x`) for large system solves and projection algebra.

---

## 8. Known Pitfalls & Cautions
- Inverted tetrahedral elements cause $\det(J) \le 0$; check Jacobian determinant before assembly.
- Unconstrained Dirichlet boundaries lead to singular stiffness matrices; always verify rigid body constraints.
- In nearly incompressible materials ($\nu \to 0.5$), standard Tet4 locks (18 % of the Tet10 sag at $\nu = 0.499$ on beam1); `Tet4Fbar` gives 78 % (docs/11 §5). The rest of the gap is Tet4 bending stiffness.
- **Wall-clock asserts** in tests are marked `@pytest.mark.timing` and skipped under `pytest -n` (conftest); run them with `uv run pytest -m timing`.
- **Canonical Voigt Ordering**: `psierra` explicitly uses `(xx, yy, zz, xy, yz, zx)` via `VOIGT_MAP_3D`. Do not confuse with Abaqus/ANSYS `(xx, yy, zz, yz, xz, xy)` ordering.
- **Floating-point Rigid Modes**: For high stiffness ($E \sim 10^{11}$ Pa), unconstrained zero eigenvalues from `eigvalsh(K)` evaluate to $\sim 10^{-5}$, which is exact IEEE 754 float64 machine epsilon ($\sim 10^{-16}$) relative to $\|K\|$. Always check relative to $\|K\|$.
- **Units**: mm–g–s everywhere (AGENTS.md §2.2a). The N–mm–MPa example 1102 once received a 2e4 force meant for µN–mm–Pa and zeroed every patch; F/E-based caches avoid such errors.
- **Reaction Equilibrium**: Support reactions $R_p = K_{pf} u_f + K_{pp} u_p - F_p$ balance applied loads: $\sum R_p + \sum F_{ext} = 0$.

---

## 9. Old contact stack (Loop 3 Milestones 1.0–1.5): superseded
The penalty/augmented-Lagrangian/mortar stack (`boundary/{contact,mortar,friction}.py`, `psierra.collision`, `contact/{data,law,assembly,geometry,scaling}.py`) was deleted in contact v2 (Nov 2026). Its milestone log was removed from this file (see git history up to commit c4e27d6) because several of its claims were checked and found false:
- mortar momentum balance "< 1e-12": the master received 7–122 % of the slave force on partial facet overlaps;
- smoothed normals "fixed": ~8 % gradient error against finite differences remained;
- friction with augmented Lagrangian: committing λ_T = f_T without moving the anchor doubled the stick force each augmentation;
- thickness buffer, rebound relaxation, multiplier capping, orientation filtering and residual-growth line search were workarounds that masked instability.
Lesson: a log entry is not evidence. Only claims backed by a test in `tests/` count.
