# Contract: Contact Mechanics (clean rewrite, called "contact v2" during development)

Status: **COMPLETE** (Phases 1–6 signed off: 3 and 4 on 2026-11-30, 5 and 6 on 2026-12-02)
Implemented in `src/psierra/contact/` (merged; the development branch `contact-rewrite` no longer exists). This file is the specification of the current code; source docstrings cite its sections.
Backward compatibility: **none**. Old classes, flags, tests, and docs are deleted, not aliased.

---

## 0. Goals and non-goals

**Goals**
1. One mathematically consistent contact model for deformable–deformable and self-contact, robust under large deformation of soft tissue.
2. A simple, correct obstacle contact for rigid tools and the skull.
3. One interface used by every analysis (static, quasi-static, dynamic, dynamic relaxation, reduced model).
4. Every kernel verified by finite differences, momentum balance, and an analytical benchmark before it is used by a solver.
5. No example-specific defaults. All defaults are dimensionless or scale with mesh size and stiffness.

**Non-goals (this contract)**
- Mortar contact. Removed; may be rebuilt later (Popp-style) only if a benchmark needs exact patch-test accuracy.
- Augmented Lagrangian / Uzawa. Removed; the barrier does not need it.
- Generalized-α for contact dynamics. Contact dynamics use backward Euler (decision D2, §3.3; the original Newmark β = 1/4 plan was rejected).
- GPU kernels. Code stays NumPy-vectorized and CuPy-friendly, but no CuPy path.

---

## 1. Formulation

### 1.1 Notation and units
| Symbol | Meaning | Units |
|---|---|---|
| x | current nodal coordinates (contact vertices) | L |
| d | unsigned distance between two primitives | L |
| d̂ | barrier activation distance | L |
| A_k | area weight of contact pair k | L² |
| κ | barrier stiffness | F/L³ |
| E_c | contact potential | F·L |
| f_c = −∇E_c | contact force | F |
| μ | Coulomb coefficient | – |
| ε_u | friction smoothing displacement | L |

### 1.2 Primitive distances (`contact/distance.py`)
Surface = triangles; candidate primitive pairs are:
- **point–triangle (PT)**: vertex p, triangle (t0, t1, t2)
- **edge–edge (EE)**: edges (a0, a1), (b0, b1)

Each pair is classified by its closest features into one of PP, PE, PT (for point–triangle) or PP, PE, EE (for edge–edge), and the distance is evaluated on that branch. All functions work on **squared distance** s = d² (smooth where d is not) and return value, gradient (w.r.t. the 12 local coordinates), and Hessian (12×12).

Edge–edge pairs use the standard parallel-edge mollifier on ‖(a1−a0)×(b1−b0)‖² with threshold ε_× = 10⁻³ ‖a1−a0‖² ‖b1−b0‖² (reference configuration), so the potential stays C¹ when edges become parallel.

The existing face/edge/vertex kernel in `collision/triangle.py` (verified: FD error 3×10⁻¹¹ without smoothed normals) is the starting point for PT and is moved here; the smoothed-normal branch is deleted.

### 1.3 Barrier potential (`contact/barrier.py`)
On squared distance with ŝ = d̂²:

b(s) = −(s − ŝ)² ln(s / ŝ) for 0 < s < ŝ, and 0 for s ≥ ŝ.

b is C² at s = ŝ and → ∞ as s → 0, so surfaces never interpenetrate as long as every step keeps s > 0 (guaranteed by §1.5).

Contact potential: E_c(x) = κ Σ_k A_k m_k(x) b(s_k(x)) / d̂²

- m_k = edge–edge mollifier (1 for PT pairs).
- Division by d̂² makes b dimensionally L² → κ A b/d̂² has units F·L with κ in F/L³.
- **Stiffness:** κ = κ̂ · E_ref / d̂, with dimensionless κ̂ (default 1.0) and E_ref the larger Young's modulus of the two bodies. The resulting contact pressure scale is ≈ κ̂·E_ref, independent of mesh and units.
- **Area weights:** A_v = (1/3) Σ incident triangle areas for a vertex, A_e = (1/3) Σ incident triangle areas for an edge (reference configuration). PT pairs use A_v of the point, EE pairs use A_e of the first edge, each halved because every pair is counted from both sides.
- **Default d̂:** d̂ = ρ_d · h̄, with h̄ the mean reference surface edge length and ρ_d = 0.1 (dimensionless, user-settable).

Hessian: per-pair 12×12 Hessians are projected to positive semi-definite (eigenvalue clamping) before assembly, so the Newton system stays SPD when the bulk tangent is SPD.

### 1.3a Amendment (approved 2026-11-29): improved max approximator
**Problem.** The §1.3 sum over all candidate pairs counts the same feature several times: a point at fixed gap above a flat mesh gets 2× the force above an edge, 6× above a vertex (point–triangle terms alone; 87× measured with the edge–edge terms), and a spurious tangential force near edges on a frictionless plane (strict xfail `test_flat_contact_force_is_independent_of_lateral_position`). Li et al. (2023, *Convergent IPC*, §9.2.1) identify the same defect of direct summation in IPC (2020) and show it does not vanish under refinement at fixed d̂/h.

**Proposal** (Li et al. 2023, §4.1–4.3; ipctk `use_area_weighting` + `IMPROVED_MAX_APPROX`). Replace the pair sum by

E_c = κ/d̂² · [ α Σ_x (A_x/2) Ψ_s(x) + (1 − α) Σ_e (A_e/2) Ψ_w(e) ],  α = 1/2,

Ψ_s(x) = Σ_{t ∌ x} b(s(x,t)) − Σ_{e ∈ E_int, e ∌ x} b(s(x,e)) + Σ_{y ∈ V_int, y ≠ x} b(s(x,y)),

Ψ_w(e) = Σ_{e′ ∩ e = ∅} m(e,e′) b(s(e,e′)) − Σ_{y ∉ e} (ρ(y) − 1) b(s(y,e)),

with E_int the edges shared by two faces, V_int the vertices not on a boundary, ρ(y) the number of edges incident to y, b, κ, d̂, A_x, A_e as in §1.3. Ψ_s approximates max_t b(s(x,t)) by inclusion–exclusion over the triangles, edges and vertices near x. On a flat surface it equals the barrier of the plane distance exactly.

**Evidence** (prototype, point term only, flat 8×8 grid, gap 0.03, d̂ = 0.111): normal force relative to a face centre 1.000 at an edge midpoint, grid vertex, near an edge and near a vertex (direct sum: 2.0, 6.0, 1.7, 2.9); tangential force 0 (direct sum: up to 1.29); energy constant along a line through edge and vertex regions. Near a boundary edge or vertex of an open surface the same restriction to E_int / V_int gives exactly one barrier as well.

**Implementation impact.** New point–edge and point–point pair kernels (value, gradient, Hessian; FD-tested); vertex–edge and vertex–vertex candidates derived from the PT and EE candidates (a feature within d̂ of x belongs to a candidate triangle or edge); negative-weight terms (PE in Ψ_s, (ρ−1)-weighted PE in Ψ_w). Linear and angular momentum still hold (every term depends only on relative positions).

**Caveats (from the paper).** (i) Ψ_s ≥ 0 and the approximation is tight only for an "acceptable" d̂: each connected component of the boundary inside the d̂-ball around x contains at most one vertex (§4.4, Def. 1); with ρ_d = 0.1 this holds on reasonable meshes but must hold at every step. (ii) In concave regions the approximation error is the sum of differences between triangle and adjacent-edge barriers (§4.5). (iii) The paper does not claim C¹ smoothness of Ψ_s across edges and vertices; we must test it (FD across branch boundaries). (iv) With negative-weight terms, per-term PSD projection is no longer the projection of the per-vertex sum; the Newton matrix stays PSD but is a coarser approximation of the true Hessian. (v) Li et al. §8.2 report contact-pressure oscillations with Newmark (β = 1/4, γ = 1/2) at small d̂ (relevant to D2).

**Decision after approval (2026-11-29, user: "do both").** A check on two parallel sheets showed the edge term over-counts: an edge lying above a flat sheet gets one barrier per crossed sheet edge (central-patch energy / one-barrier value: P_s = 1.000 at every lateral offset; P_w = 1.0, 2.33, 2.33, 2.0, 2.0 at offsets (0,0), (½,0), (½,½), (0.33,0.17), (0.21,0.73); α = ½ blend 1.5–1.7). The error is geometric and does not vanish under refinement. Implemented as `SurfaceContact(point_fraction=α)`:
- α = 1 (default): Ψ_s only. Flat contact uniform, no tangential force. Edge–edge candidates still bound the step (CCD), so edges cannot cross, but exert no force; crossed edges with no vertex within d̂ of the other surface (sharp coarse features) may stall Newton. A crossed-boxes test is to be added once the solver exists (Phase 3).
- α = ½: the paper's blend, repels crossed edges, non-uniform flat contact as measured above.
- No edge–edge mollifier (Li et al. 2023, §4.3 uses plain b(e, e′)); `EdgeEdgeMollifier` stays in `distance.py` but the surface model does not use it.
- Ψ_s exclusions use the closed star St(x) (faces at x, their edges and vertices), so self-contact with a short edge (< d̂) next to x does not create point–point or point–edge terms inside x's own star. This does not make short edges safe: point–triangle terms to faces one ring outside St(x) still give an undeformed flat sheet energy and in-plane forces when an edge is shorter than d̂ (tester, 2026-11-29: E_c = 0.174, forces up to 2.3 at α = 1; strict xfail). Requires an acceptable d̂ (caveat i). `SurfaceContact.update_candidates` warns once per instance when a candidate face has an altitude below d̂ at the current state (a sufficient indicator of an unacceptable d̂, not a full test of Def. 1).
- Tester findings (2026-11-29): Ψ_s is C¹ along probe paths (gradient Lipschitz, not C²); exact on convex ridges; concave crease over-estimate 0.5–54 % (θ 5–30°, g 0.3–0.7 d̂). For α < 1 the energy is not differentiable at exactly parallel overlapping edges (no mollifier; FD error 3.3e-2 on the aligned patch). Ψ_w per edge over a flat sheet is 1–3 barriers by edge direction and offset.
- Vertex quadrature error at the rim of a finite contact patch remains (e.g. a 4×4 sheet on a grid: force 0.78–1.0 of the aligned value as the rim crosses lower vertex rows; tangential force 0). It is O(h) at the patch boundary, not the duplicate-counting defect.
- `ContactDiagnostics.total_normal_force` is the signed sum of −∂E_k/∂d_k (correction terms count negatively).

**Alternative not yet evaluated.** Huang et al., *Geometric Contact Potential* (arXiv 2402.00719), designed to converge under refinement without refining d̂. Not read in detail.

### 1.4 Obstacle potential (`contact/obstacle.py`)
Rigid obstacles provide a signed distance φ(x) with exact ∇φ and ∇²φ:
`PlaneObstacle`, `SphereObstacle`, `CapsuleObstacle` (probe: sphere tip + shaft as one capsule), `CylinderObstacle` (infinite or capped), `MeshObstacle` (closest-point Euclidean distance on triangles with angle-weighted pseudonormal sign; exact for a closed, consistently oriented surface, which is auto-reoriented per connected component by nesting depth (even depth outward, odd depth inward, so hollow-shell cavities work; components must not intersect); for an open surface the face winding defines the free side).

Two potentials, chosen per obstacle contact:
- `"barrier"` (default for full-order): E = κ Σ_i A_i b(φ_i²)/d̂² for φ_i > 0; requires φ_i > 0 at the start.
- `"penalty"` (for the reduced model and for starts that are already in contact): E = ½ k_n Σ_i A_i ⟨−φ_i⟩², with k_n = κ̂ · E_ref / h̄ (F/L³). Force −∇E = k_n A_i ⟨−φ_i⟩ ∇φ_i. No positive-gap force.

Obstacles may move between steps (`set_pose`), never inside a Newton solve.

### 1.5 Continuous collision detection (`contact/ccd.py`)
`compute_max_step(x, dx) → α ∈ (0, 1]`: largest step such that no primitive pair reaches distance ≤ (1 − η)·d_current along x + t·dx, t ∈ [0, α], with η = 0.9 (keeps 10% of the current distance).

- Surface pairs: additive CCD (Li et al. 2021) for PT and EE, conservative by construction.
- Obstacles: analytic for plane/sphere/capsule/cylinder; conservative advancement using |∇φ| = 1 for `MeshObstacle`.
- Penalty obstacles do not restrict the step.

### 1.6 Friction (`contact/friction.py`)
Lagged, smoothed Coulomb friction (variational):

E_f(x) = μ Σ_k λ_k f₀(‖T_kᵀ (x − x^n)‖)

- λ_k = normal force magnitude of pair k and T_k = its tangent basis, both **frozen** (lagged) from the start of the lagging iteration.
- f₀ is the C² smoothed integral of the Coulomb law (f₂ = f₁' is continuous at ε_u): f₁(y) = 2y/ε_u − y²/ε_u² for y < ε_u, else 1; f₀' = f₁.
- Statics/quasi-statics: ε_u = ρ_f · h̄ with ρ_f = 10⁻³ (dimensionless) by default. Dynamics (user decision 2026-11-29, as IPC): ε_u = ε_v · Δt with the slip-rate threshold ε_v [L/T] given by the user (`friction_smoothing_velocity`, required for frictional dynamics; no absolute default per rule 4). Measured: incline sliding a = 1.6077 / 1.6272 at Δt = 2e-3 / 1e-3 over t ∈ [0.05, 0.2] (was 1.650 / 2.065 with ε_u = ρ_f h̄); the remaining Δt dependence at small Δt comes from contact chatter (normal force 0–2.8 mg cos θ at Δt = 5e-4), not from the smoothing.
- Outer loop: solve with fixed λ, T; update λ, T; repeat until ‖Δλ‖/‖λ‖ < tol_f (default 10⁻³) or max 5 iterations. No stick/slip state machine, no anchors.

---

## 2. Data structures and interfaces

### 2.1 `ContactSurface` (`contact/surface.py`)
```python
@dataclass(frozen=True)
class ContactSurface:
    """Triangulated boundary of one body, mapped into global degrees of freedom."""

    body_index: int
    vertex_ids: np.ndarray  # (n_v,) node indices within the body's mesh
    faces: np.ndarray  # (n_f, 3) indices into vertex_ids, outward winding
    edges: np.ndarray  # (n_e, 2) indices into vertex_ids, unique
    vertex_dofs: np.ndarray  # (n_v, 3) global translational DOF indices
    vertex_areas: np.ndarray  # (n_v,) A_v, reference configuration [L^2]
    edge_areas: np.ndarray  # (n_e,) A_e, reference configuration [L^2]
    mean_edge_length: float  # h̄ [L]

    @classmethod
    def from_domain(cls, domain: Domain, body_index: int = 0, dof_offset: int = 0) -> ContactSurface: ...
```
- Works for `SolidDomain` (3 DOFs/node) and `ShellDomain` (6 DOFs/node; contact uses translations only).
- Rejects degenerate faces and inconsistent orientation with `ValueError`.
- `MultiBodySystem` builds one surface per body with the correct DOF offsets.

### 2.2 `ContactPotential` protocol (`contact/model.py`)
Every contact object implements exactly this; analyses use nothing else.
```python
class ContactPotential(Protocol):
    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None:
        """Rebuild candidate pairs for state x (and the swept path x→x+dx when given). Mutates cache."""

    def compute_energy(self, x: np.ndarray) -> float: ...
    def compute_gradient(self, x: np.ndarray) -> np.ndarray:  # (n_dofs,), f_c = -gradient
        ...
    def compute_hessian(self, x: np.ndarray, project: bool = True) -> spsp.csr_matrix:  # (n_dofs, n_dofs); PSD-projected, exact if project=False
        ...
    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float: ...
    def compute_min_distance(self, x: np.ndarray) -> float: ...
    def update_lagged_state(self, x: np.ndarray) -> None:  # friction λ, T, x^n
        ...
    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics: ...
```
Rules:
- `compute_*` methods are pure: same x and same cached candidates → identical result, no state change.
- `x` is the global stacked nodal coordinate array `(n_nodes_total, 3)`; DOF mapping comes from `ContactSurface.vertex_dofs`.
- Candidate set is fixed between `update_candidates` calls. Analyses call `update_candidates(x, dx)` once per Newton iteration, before the line search, with the search direction dx, so the candidate set covers every trial state.
- `ObstacleContact.update_candidates` may skip distance queries only when the 1-Lipschitz bound proves the vertex inactive; the candidate set must equal that of a full query (`tests/test_contact_candidate_skipping.py`). Obstacle shapes are fixed after construction; only poses change.

### 2.3 Concrete classes
```python
class SurfaceContact:  # deformable–deformable and self-contact, barrier potential
    def __init__(
        self,
        surfaces: Sequence[ContactSurface],
        *,
        self_contact: bool,
        dhat_ratio: float = 0.1,
        stiffness_ratio: float = 1.0,
        friction: float = 0.0,
        friction_smoothing_ratio: float = 1e-3,
        youngs_modulus: float,
    ) -> None: ...


class ObstacleContact:  # deformable vs rigid obstacles
    def __init__(
        self,
        surface: ContactSurface,
        obstacles: Sequence[Obstacle],
        *,
        potential: Literal["barrier", "penalty"] = "barrier",
        dhat_ratio: float = 0.1,
        stiffness_ratio: float = 1.0,
        friction: float = 0.0,
        friction_smoothing_ratio: float = 1e-3,
        youngs_modulus: float,
    ) -> None: ...
```
- Self-contact pair exclusion is purely topological: a PT pair is excluded when the point is a vertex of the triangle, an EE pair when the edges share a vertex. No normal thresholds, exclusion rings, reference-configuration filters, or thickness buffers.
- `youngs_modulus` is explicit (E_ref). A helper may read it from a domain's material, but it is never guessed.

### 2.4 Broad phase (`contact/broadphase.py`)
```python
class BroadPhase(Protocol):
    def find_candidates(self, x: np.ndarray, dx: np.ndarray | None, inflation: float) -> CandidatePairs: ...
```
- First implementation: vectorized uniform spatial hash (NumPy), cell size = max(δ, mean box extent) per query (δ = d̂); handles both static (inflated by d̂) and swept (x → x+dx) boxes. Hash entries grow as (box extent / cell)³.
- Must return a **superset** of all pairs with distance < d̂ (static) or that can come within d̂ along the sweep. Tested against brute force.
- A BVH implementation can replace it later behind the same protocol if profiling shows a need.

### 2.5 Diagnostics
```python
@dataclass(frozen=True)
class ContactDiagnostics:
    n_candidates: int
    n_active: int  # pairs with d < d̂ (barrier) or φ < 0 (penalty)
    min_distance: float  # [L]
    max_penetration: float  # [L], penalty obstacles only (barrier: always 0)
    energy: float  # [F·L]
    total_normal_force: float  # [F]
    total_friction_force: float  # [F]
```

---

## 3. Solver integration

### 3.1 Prerequisite: strain energy (decision D1)
An energy line search needs Π_int(u). Currently `SolidDomain.compute_strain_energy` is linear (½uᵀKu) and hyperelastic materials/elements and shells have none.

**Proposal:** add `compute_strain_energy()` to every material (Ψ(F)), every element formulation (Σ_gp Ψ w_gp J₀), and `SolidDomain` / `ShellDomain` / `CoupledSolidShellDomain` / `MultiBodySystem`, each verified by FD (∇Π_int = f_int to < 10⁻⁶ relative).

**Fallback** for any domain without a strain energy: residual-norm backtracking, still capped by `compute_max_step`.

### 3.2 Newton step with contact (all implicit analyses)
Per iteration:
1. Assemble R = f_ext − f_int − ∇E_c(x) (plus inertia in dynamics) and K = K_int + ∇²E_c (+ M/(β Δt²)), with the **exact** contact Hessian (amendment 2026-12-07, below).
2. Solve K Δu = R. If the solve fails or Δu is not a descent direction (Rᵀ Δu ≤ 0), reassemble K with the PSD-projected contact Hessian (§1.3a, per-point) and solve again (τI regularization as before). Predictor iterations (prescribed increments) use the projected K.
3. `contact.update_candidates(x, Δx)`.
4. α₀ = min(1, `contact.compute_max_step(x, Δx)`).
5. Backtracking line search from α₀ (factor 0.5, Armijo c₁ = 10⁻⁴) on the total potential Π (or ‖R‖ fallback). **No acceptance of residual growth.** If the line search fails, the step fails (cutback in time/load, then error).
6. Convergence: ‖R_free‖ ≤ tol_r · max(‖f_ext‖, ‖f_int‖, ‖f_c‖) **and** ‖Δu‖_∞ ≤ tol_u · h̄.

Friction lagging wraps the Newton solve (§1.6).

**Amendment (approved 2026-12-07, user): exact contact Hessian first, projected fallback.** Problem: near d̂ the barrier term b′∇²s (b′ < 0) makes E_c concave in some directions; the per-point PSD projection turns that negative curvature positive and Newton steps become too short. Measured on `0801 --floor deformable --analysis static` (gravity, 50 steps): along the Newton direction dᵀK_proj d / FD = 5.95 (contact part +1.47e-3 projected vs −3.1e-4 exact, bulk 6.75e-4, total exact 3.6e-4), α = 1 every iteration, linear convergence at rate 0.83, step 12 failed (40 iterations). With the exact contact Hessian first: 50/50 steps, ≤ 9 iterations per step; the other three 0801 cases converge too. Implementation: `ContactPotential.compute_hessian(x, project=True)` (also `LaggedFriction.compute_hessian`), `IncrementalPotential.compute_hessian(u, project)`, `NewtonSettings.exact_contact_hessian = True`, `NewtonResult.hessian_history` ('exact' / 'projected' per iteration). Dynamic relaxation (Gerschgorin bound) and `ReducedObstacleContact` keep the projected matrix. Limitations: only descent along Δu is checked, not positive definiteness of K_ff (as for K_int without contact), so Newton may stop at a stationary point that is not a minimum where E_c is concave; the known exact-Hessian defect at exact feature ties (§4 Phase 4 note (b)) now enters the Newton matrix (the gradient is unaffected, so a wrong matrix only costs iterations or triggers the fallback). Background: projecting only where needed follows the idea of trust-region eigenvalue filtering (Chen et al. 2024).
Trust rule (added after the slit-closure regression, 21 iterations at one step because the exact Hessian is wrong at exact feature ties): the exact direction is accepted only if its full CCD-limited step α₀ passes the line-search test; otherwise the iteration is redone from the same u with the projected matrix (slit 4/6/9/4 vs projected-only 4/7/11/9). Tests: `tests/test_contact_exact_hessian.py` (tester, 124 cases: FD of the exact Hessian for all surface/obstacle/friction cases, `project=True` bitwise unchanged, symmetry, translation/rotation identities, fallback and trust rule, predictor 'projected', same minimum as projected-only to 5e-12, quadratic order 1.9, rate predicted by the curvature ratio 3.76 → 0.734 measured 0.7345). Examples (2026-12-07): 0801 4/4 converge (199/233/192/220 iterations); 0802, 0803 (25/25, 119 iterations), 0804 (F +4.91 %, a +0.70 %), 0805 (decel −0.12 %), 0806 (11/11, |F_x|/F_z 0.238; same value with projected-only, 712 → 206 iterations) unchanged physics. **Decided 2026-12-07 (user, option A):** `test_gate_no_accepted_non_predictor_step_grows_residual[two_blocks]` is a strict xfail under the energy-mode exception of 2026-11-29: one exact full step (α = 1) lowers Π but ‖g_f‖ grows ×1.92 (5.385 → 10.36); the run converges [8, 4, 4] vs projected-only [8, 8, 9]. Rejected alternative (B): also fall back to the projected matrix when an exact step raises ‖g_f‖. Not tested: dynamics with exact-first, shell DOFs, α = ½ in the solver, iterative linear solvers on an indefinite K.

### 3.3 Dynamics (decision D2, revised 2026-11-29: backward Euler incremental potential)
Contact dynamics use the backward Euler incremental potential (implemented in `NonlinearDynamicAnalysis.solve`):

Π_n(u) = 1/(2Δt²) (u − ũ)ᵀ M (u − ũ) + 1/(2Δt) (u − u_n)ᵀ C (u − u_n) + Π_int(u) − f_extᵀ u + E_c(x(u)) + E_f(x(u)),
ũ = u_n + Δt v_n,   v_{n+1} = (u − u_n)/Δt,   a_{n+1} = (v_{n+1} − v_n)/Δt.

(The original Newmark β = 1/4 form was rejected because it gains energy at stiff barrier impacts; see the Phase 3 decision.) `NonlinearDynamicAnalysis` keeps generalized-α for problems **without** contact. Contact velocity damping (`c_damping`) is removed; physical damping comes from Rayleigh damping.

### 3.4 Dynamic relaxation
Uses −∇E_c as the contact force. Each pseudo-step is capped by `compute_max_step`. The fictitious mass uses a Gerschgorin bound on K_int + ∇²E_c, recomputed when the candidate set changes.

### 3.5 Reduced model (`hyperreduction/contact.py`, rebuilt)
`ReducedObstacleContact(model, obstacle_contact)` with `potential="penalty"` only:
f_r = −Φ_sᵀ ∇E, K_r = Φ_sᵀ ∇²E Φ_s on the reconstructed surface. No Uzawa, no multipliers.
Example training (Phase 5) must use physical contact snapshots (distributed probe loads or full-order contact solves at many probe positions), never single-node point forces.

---

## 4. Deletions

Deleted when their replacement lands (phase in brackets). No aliases, no compatibility shims.

| Path | Phase |
|---|---|
| `analysis/augmentation.py` | 3 |
| `analysis/line_search.py` (`ContactAwareLineSearch`) — replaced by the line search in §3.2 | 3 |
| AL/rebound/multiplier parameters in all analyses (`al_*`, `rebound_relaxation`, etc.) | 3 |
| `boundary/contact.py`, `boundary/mortar.py`, `boundary/friction.py` | 4 |
| `collision/` (whole package): `triangle.py` → moved into `contact/distance.py`; `shapes.py` → `contact/obstacle.py`; `ccd.py`, `detector.py`, `raytrace.py`, `manifold.py`, `mortar.py` deleted | 4 |
| `contact/{data,law,assembly,geometry,scaling}.py` (old internal layers) | 4 |
| `contact/hertz.py` → moved to `tests/` (or `psierra/verification/`) as analytical reference | 4 |
| `multibody/system.py`: `add_contact_pair`, `add_mortar_contact`, `add_self_contact` → replaced by `add_contact(SurfaceContact | ObstacleContact)` | 4 |
| `hyperreduction/contact.py` (old Uzawa version) | 5 |
| `examples/08_contact/0802_beam_floor_mortar.py` | 4 |
| Old contact tests (35 files, ~14.5k lines; list in Appendix A) | 4 |
| `docs/12_contact_mechanics_contracts_and_baselines.md` → rewritten | 6 |
| `.claude/memory/OPINION.md` §4.1 and §9 → replaced by a short v2 summary | 6 |

`inverse/observation.py` switches its import to `contact/distance.py` in Phase 1.

**Between Phase 3 and Phase 4 the old contact classes no longer work with the analyses.** Examples in `08_contact`, `09_mor/0905–0906` and `11_interactive` are broken on the branch until ported.

---

## 5. Phases and exit gates

Each phase ends with a report and **stops for user review** before the next one starts.

### Phase 1 — Geometry kernels
Status (2026-11-28): implemented; three `tester` review rounds, gate judged met by `tester`. Fixed: near-parallel EE branch switch, multi-component mesh orientation (now pseudonormal containment per component, bounding-box pruned), ill-conditioned 2×2 normal equations (dual-basis kernel), thin-triangle region test, orientation memory, zero-thickness sheets/folds rejected with ValueError. 223 tests pass; 1 strict xfail documents the thin-triangle (a_rel ~1e-9) input-conditioning limit. Known: 1e-6 accuracy needs a_rel ≳ 5e-6 at h = 0.1 L (Phase 2 surface builder should warn below ~1e-6). Awaiting user sign-off.
Build: `distance.py` (PT, EE, all sub-branches, mollifier), `barrier.py`, `obstacle.py` (all obstacle types), the friction smoothing functions f₀/f₁, and the `inverse/observation.py` import.
Gate (tests written by `tester`):
- FD gradient and Hessian vs. analytical, relative error < 10⁻⁶, on randomized configurations covering every branch (PP/PE/PT/EE, parallel edges, near-zero distance).
- Translation and rotation invariance of distances (implies momentum balance of pair forces).
- Barrier: b, b′, b″ continuous at s = ŝ; b → ∞ as s → 0.
- Obstacles: φ, ∇φ, ∇²φ by FD; sign correctness inside/outside, including near mesh edges and vertices.

### Phase 2 — Surfaces, broad phase, CCD, contact models
Status (2026-11-29): implemented, awaiting `tester` gate review. Interface amendments made during implementation:
- `ContactSurface` also stores `vertex_nodes` (rows of the global stacked `x`) and `reference_positions`; `from_domain` takes `node_offset` besides `dof_offset`; `from_arrays(...)` builds a surface from raw arrays. Quadratic (6-node) surface triangles are split into 4 linear triangles.
- `SurfaceContact` / `ObstacleContact` take `n_dofs` (total global DOFs; shells have 6 DOFs per node, so it cannot be derived from `x`) and `eta` (CCD fraction, default 0.9).
- EE weights: each unordered edge pair appears once with weight (A_a + A_b)/2, which equals the "first edge, halved, counted from both sides" rule of §1.3.
- CCD (§1.5) is conservative advancement with the additive-CCD Lipschitz bound l_p of Li et al. (2021), stepping by 0.99 (d − g)/l_p so that d ≥ (1 − η) d(0) holds on the whole interval (not only at the end); planes use the closed form, other obstacles the same advancement on φ.
- Friction (`friction > 0`) raises `NotImplementedError` until Phase 3.
- Review fixes (2026-11-29): `VolumetricMesh.surface` maps surface points to volume nodes by exact coordinate match (Tet10 was wrong); `SurfaceContact.update_candidates` raises `ValueError` on edge–triangle crossings; an open `MeshObstacle` is two-sided for the barrier (requires |φ| > 0, CCD on |φ|); `ContactSurface` warns for a_rel < 1e-6; CCD adds a separating-axis bound (surface pairs) and a tangent-plane bound (convex obstacles), so pure sliding gets α = 1.
- **Resolved (2026-11-29, §1.3a):** flat-contact non-uniformity of the original §1.3 pair sum (87× force above a vertex vs a face centroid, tangential force on a frictionless plane). Fixed by the improved max approximator at the default α = 1; checked by `test_point_term_over_flat_patch_is_one_barrier`, `test_total_force_on_probe_vertex_is_position_independent`, `test_sheet_on_sheet_central_patch_is_uniform` (`tests/test_contact_improved_max.py`) and `test_flat_contact_point_block_is_one_barrier` (`tests/test_contact_point_hessian.py`). With α < 1 the edge term Ψ_w is still 1–3 barriers per edge over a flat sheet (strict xfail `test_edge_term_over_flat_sheet_is_one_barrier`).
- D7 check: skull from `data/mrbraintumor1/mesh/skull.vtk` must be extracted from the TETRA cells only (the file also stores the boundary triangles, so `extract_surface` doubles every face). That surface is closed and single-component; 330 of 6144 brain surface vertices start inside the bone (median 0.6 mm, max 2.0 mm, 8 patches), decimated skull similar. **D7 decided (2026-11-29): the skull uses `potential="penalty"`; the probe keeps the barrier.**
Build: `surface.py`, `broadphase.py`, `ccd.py`, `model.py` (`SurfaceContact`, `ObstacleContact`), `ContactDiagnostics`.
Gate:
- Broad phase ⊇ brute force on randomized meshes (static and swept).
- CCD: randomized adversarial trajectories; the returned step never yields an intersection or a distance below (1 − η)·d.
- Assembled energy/gradient/Hessian vs. FD on a two-body and a self-contact patch.
- Linear and angular momentum: Σ f_c = 0 and Σ x × f_c = 0 to < 10⁻¹⁰ relative.
- PSD: assembled contact Hessian has no eigenvalue below −10⁻¹⁰·‖H‖.
- `compute_*` purity: repeated calls give bitwise-identical results.

### Phase 3 — Solver integration
Status (2026-11-29): implemented; two `tester` review rounds; all user decisions taken (below); full suite 1629 passed, 18 xfailed, 0 failed. Fixed after review: Newton roundoff floor (per free row, no false convergence with a stiff far-moved body), Tet10 surface (float32 points), DR crash, static friction smoothing restored after dynamics (`set_time_step(None)`). **Signed off by the user 2026-11-30.** Interface amendments:
- Strain energy (D1): `Material.compute_strain_energy(F)` (Hookean = Saint Venant–Kirchhoff, NeoHookean, Mooney–Rivlin, Yeoh, Ogden, HGO), `Element.compute_strain_energy(X, u, elem_index=None)`, `Domain.compute_strain_energy()` (Solid, Shell, CoupledSolidShell, MultiBodySystem). FD-checked (author's script, all element × material pairs < 1e-9). **No energy** (NotImplementedError → residual backtracking): `Tet4Fbar` (force freezes the patch J̄), `Shell3Corotational` (edge frame + additive rotation vectors; FD mismatch 0.3–12 %), `Viscoelastic`. The brain models (solid + Shell3Corotational) therefore use residual backtracking.
- `analysis/newton.py`: `IncrementalPotential` (Π = Π_int + ½uᵀAu − ℓᵀu + ΣE_c) and `IncrementalPotentialSolver` (§3.2). Additions to §3.2: prescribed increments enter the Newton direction (d_p = target − u_p) and are applied by CCD-limited predictor steps without Armijo (Π is not a merit function while constraints move); non-descent directions are regularized (τI, ×10, 5 tries) before failing; convergence scale uses full-vector norms plus the first-iteration residual (displacement control / unloading); within the roundoff of Π (measured since 2026-12-25, `measure_energy_roundoff`; the former limit 64 eps·max(|Π|, 1) was 30–300× too small) a trial is accepted only if ‖g_f‖ decreases, (1 − c₁α).
- Friction (§1.6): `LaggedFriction` in `contact/friction.py`; per lagged term u = P(Σ w_i x_i − r^n) with lagged closest-point weights w, projector P = I − nnᵀ, signed λ (correction terms negative). Protocol change: `update_lagged_state(x, x_start=None) -> float` (x_start sets the slip anchor x^n; returns ‖Δf_n‖/‖f_n‖ of the normal contact force vector). `solve_lagged` runs the loop (tol 10⁻³, ≤ 5 solves) and reports `friction_lag_converged`. Limitation: obstacle friction measures slip in the world frame (an obstacle moved by `set_pose` does not drag in stick).
- Analyses: Nonlinear static, quasi-static, Newmark dynamics with contact (requires spectral_radius = 1; uses α_m = α_f = 0), dynamic relaxation (CCD-capped pseudo-steps with velocity reset, Gerschgorin mass from K_int + ∇²E_c recomputed on candidate-count change, no Underwood interpolation with contact). Generalized-α without contact keeps its scheme but now uses strict residual Armijo backtracking (the deleted `ContactAwareLineSearch` accepted up to 1.5× residual growth). Removed parameters: `al_max_iterations`, `al_gap_tol`, `al_tol`, `rebound_relaxation`, `line_search`; result field `al_iterations_history` removed. `augmentation.py` and `line_search.py` deleted.
- **Decided 2026-11-29 (user): energy-only acceptance is a documented exception to rule 5.** In energy mode the line search accepts by the Armijo decrease of Π alone (as IPC); accepted steps may raise ‖g_f‖ (tester: up to 1.13× block starting outside d̂, 1.89× drop test, 0 cases in the other benchmarks). Residual mode (domains without energy) never accepts growth. To be checked and possibly revised in a later development loop (PLAN.md §2.5).
- **Decided 2026-11-29 (user): dynamic relaxation with contact is a known limitation.** It no longer crashes (inadmissible states are halved towards the last admissible one, velocity reset; Gerschgorin mass recomputed every pseudo-step), but it does not converge on a block pressed onto a plane (tester: relative residual 3.7 / 35 for start gaps 0.03 / 0.08 after 6000 pseudo-steps, 71 / 2.0 after 20000, no convergence trend; about half the steps CCD-capped; for the 0.08 start the block ends outside d̂ with zero contact force under a downward load). Use `NonlinearStaticAnalysis` (Newton) for static contact.
- **Decided 2026-11-29 (user): friction angular momentum.** Friction forces act at the two closest points, a gap d < d̂ apart, so they form a couple: |Σ x × f| ≤ d̂ · F_f (measured 0.52 d̂ F_f). Accepted (IPC has the same property); tested as a bound.
- **Decided 2026-11-29 (user): contact dynamics use backward Euler** (as IPC), for simplicity: Π_n(u) = 1/(2Δt²)(u − ũ)ᵀM(u − ũ) + 1/(2Δt)(u − u_n)ᵀC(u − u_n) + Π_int − f_extᵀu + E_c + E_f, ũ = u_n + Δt v_n. Gate changed to "total energy never increases through impact and rebound" (measured: largest per-step change −1.7e-2·E₀ at dt = 2e-3, −1.1e-3·E₀ at 5e-4). Future work (noted for the next development loop): energy-consistent contact time integration, e.g. the Laursen–Love velocity update and discrete-gradient (energy–momentum) treatment of the barrier. Background for the decision — Elastic block dropped on a plane (3×3×3 Tet4 NeoHookean, E = 10⁴, frictionless, undamped): Newmark β = ¼ gains energy at impact — max drift 970 %, 230 %, 120 %, 14 % at dt = 2e-3, 1e-3, 5e-4, 2.5e-4 (no-contact free fall: 3e-13, so the integrator is correct; known trapezoidal-rule instability with stiff contact, Laursen & Chawla 1997). Implicit Euler / BDF2 never gain energy but dissipate strongly. The gate "drift < 1 %" is not met by any of the three.
- **Decided 2026-11-29 (user): stick creep accepted and documented** (bound f1⁻¹(r)·ε_u per step; reduce `friction_smoothing_ratio` for tighter stick). Background — With the slip anchored at the start of each step, holding a tangential load ratio r = |f_t|/(μλ) < 1 needs a slip y with f1(y) = r every step, i.e. creep ≈ f1⁻¹(r)·ε_u per step (measured: incline θ = 20°, μ = 0.5, r = 0.73: 2.4e-4 per step = 0.48 ε_u). Sliding (θ = 35°): acceleration 1.662 vs analytical 1.609 (3.3 %).
Build: strain energy (D1), Newton line search §3.2, Newmark incremental potential §3.3, dynamic relaxation §3.4, friction lagging. Delete `augmentation.py`, `line_search.py`, AL parameters.
Gate:
- ∇Π_int = f_int by FD for every material/element used in examples.
- Hertz sphere-on-block (static): contact radius and force within 5% of analytical as d̂ → 0 (convergence trend shown for 3 values of ρ_d). Result (tester, Tet10, h = a/4): F +14.2 / +7.0 / +4.9 %, a +3.2 / +1.3 / +0.7 % at ρ_d = 0.01 / 0.003 / 0.001; met at 0.001 with little margin (same-mesh penalty limit: F +3.8 %).
- Elastic block dropped on a plane (dynamic, frictionless, no damping): total energy drift < 1% through impact and rebound.
- Block sliding on an incline: sticks for tan θ < μ, slides with the correct acceleration for tan θ > μ.
- No step anywhere accepted with residual growth.

### Phase 4 — Full-order examples and cleanup
Status (2026-11-30): **signed off by the user 2026-11-30.** Ported with default contact parameters (exceptions stated in each script): `0804` (Tet10 F +4.91 %, a +0.70 %; needs ρ_d = 0.001, written reason), `0801` (4 cases converge), `0805` (rewritten as sliding-to-stop vs a = μg: decel −0.12 %, stop time +0.26 %; needs ε_v, written reason), `0806` (converges; |F_x|/F_z = 0.247 for μ = 0.25), `0803` (converges 25/25; warns: d̂ not acceptable near one sliver face, altitude 0.87 d̂). `contact/hertz.py` moved to `psierra/verification/hertz.py`.
**Decided 2026-11-30 (user): per-point PSD projection** of the summed point terms (`SurfaceContact._point_projected_hessian`), replacing per-term projection (caveat iv). Reason: per-term projection drops the negative-weight corrections; on the cuboid slit closure dᵀKd was 1.84× the FD curvature along the Newton direction, Newton converged linearly and step 9 failed. Now `0802` converges all 16 steps (≤ 13 iterations), `0803` 193 → 144 total iterations, `0801` deformable 137/109 → 82/57. Tester (independent): matches an FD-based per-point reference to < 1e-5, symmetric PSD majorant of ∇²E, curvature 1.03–1.37× FD at α = 1 (per-term 1.6–12.7×); contact suite 1221 passed, 23 xfailed, 0 failed. Open (strict xfails): (a) α < 1: Ψ_w corrections are grouped with the point y, not their edge, so the matrix stays coarse (rel. error ~3); tester prototype of per-edge grouping gives 0.05–0.22. (b) Pre-existing: exact Hessian wrong laterally at exact feature ties (point above a vertex / edge midpoint): `PointTriangleDistance` closed face test vs `PointEdgeDistance` t ≤ 0 pick inconsistent branches (distance.py:351, :555); gradient unaffected. `0803` uses ρ_d = 0.08 (sliver face altitude 0.87 × 0.1 h̄, written reason).
**Decided 2026-11-30 (user):** (1) brain–skull full-order port moved to Phase 5 (a full-order brain–skull contact run took > 2 h; `1102`/`1104` have no full-order contact path, only the reduced one). (2) Delete only what nothing else uses; the rest goes in Phase 5. Deleted: `boundary/{contact,mortar,friction}.py`, `collision/{ccd,mortar,triangle}.py`, `contact/{data,law,assembly,geometry,scaling}.py`, `examples/08_contact/0802_beam_floor_mortar.py`, `MultiBodySystem.add_contact_pair/add_mortar_contact/add_self_contact` (now `add_contact(SurfaceContact | ObstacleContact)`, checks `n_dofs`). Kept for Phase 5 (used by `hyperreduction/contact.py`, `contact_ecsw.py`, `0905`, `0906`, `1102`, `1104` and `test_hyperreduction_*contact*`): `collision/{shapes,detector,raytrace,manifold}.py`. Old docs references remain for Phase 6.
Port one at a time, each with default contact parameters: `0804` Hertz → `0801` beam–floor → `0805` stick-slip → `0806` ironing → `0802` cuboid self-contact → `0803` bunny self-contact → brain–skull (`11_interactive` full-order path). Delete everything listed for Phase 4.
Gate: each example converges with default parameters, prints min distance / force / iterations, and has no contact flags without a written reason. Full test suite passes.

### Phase 5 — Reduced model
Status (2026-11-30): in progress.
- `hyperreduction/contact.py` rebuilt: `ReducedObstacleContact(model, obstacle_contact)` (penalty only, no multipliers/damping), uses a compact copy of the full-order penalty `ObstacleContact` (shared obstacles, same k_n); basis rows at prescribed DOFs zeroed (tester finding). Reduced solvers: Uzawa hooks removed; reduced DR mass uses `compute_stiffness_bound()`. Tester (independent): equal to the projected full-order contact to round-off (6 obstacle types, prescribed values, shell DOFs), K symmetric PSD, exact vs FD for flat obstacles; for curved obstacles K over-estimates by the clamped k A φ∇²φ term (relative error √2t/√(1+2t²), t = δ/(R−δ); strict xfail, a library property of the penalty Hessian, `contact/model.py:964`). Old `test_hyperreduction_*contact*` ported/rewritten (Uzawa, toggles and smoke tests deleted); contact-aware ECSW tests now train on full-order penalty solves.
- `0905` rewritten: probe indentation of a 40 × 40 × 200 mm cantilever (5400 Tet4); training = 51 full-order penalty probe solves × 3 increments (153 snapshots, every 10 mm in z: a 30 mm grid left +13–15 % force error between training points, ~13 mm contact patch radius); basis 13 POD + 6 contact compliance modes (with 10 compliance modes the last are single-node spikes, peak/p99 7.1, peak/neighbour 2.8); ECSW 184/5400 elements. Gate met: untrained probes (5, 85), (−7, 145), (3, 175): peak |u| +2.1/+1.6/+0.5 %, force +5.1/+0.3/+0.3 %; worst mode peak/p99 4.0, no single-node spike (criterion: peak/p99 > 5 and peak > 2× its largest surface neighbour). **Decided 2026-11-30 (user):** brain models (`0906`, `1102`, `1104`) train on linear solves with distributed, probe-sized pressure patches at many positions (plus gravity/CSF cases); gate = 3 nonlinear full-order penalty probe solves at untrained positions. If that gate fails, train on full-order contact solves instead. Ported (2026-11-30): `0906`, `1102`, `1104` use `ReducedObstacleContact` (skull `MeshObstacle` from the bone tetrahedra, probe `SphereObstacle`, penalty, default parameters), `HertzPatchLoad` training (new in `boundary/load.py`: Hertz pressure patch with exact resultant; 6 and 8 mm patches, 4 mm patches gave single-node spike modes on h̄ = 3.6 mm), POD on unit-norm snapshots (energy 0.999; 0.9999 adds a spike mode), `--verify` gate + mode check. Data findings: mrbraintumor1 brain and skull overlap by up to 2.0 mm at 330 surface vertices (VTK-confirmed) → inner bone surface offset 2.2 mm in the examples (documented); ctbrain1 has no overlap (offset 0; its thin skull would break under an offset). `skull.vtk` surfaces must be taken from the bone tetrahedra only (full surface is non-manifold). Full order ~4.5–6 min per probe increment on mrbraintumor1 (73k DOFs); ctbrain1 has 182k DOFs. `collision/` deleted (nothing imports it); `psierra` re-exports the v2 contact classes. Brain gate history (`0906`, mrbraintumor1, untrained probe vertices fixed from a 40-patch reference layout, 3 mm depth, full order cached as u and F/E so 0906 (Pa) and 1102 (MPa) share it): 40 patches / 29 modes / 25 ECSW elements → peak u +18/+24/−13 %, F −31/−14/+10 % (FAIL); diagnosis: best fit of the full-order solution in that basis misses the peak by ~30 %, but the full set of 120-patch linear snapshots reproduces it to ≤ 0.7 % → POD truncation (a moving local indentation compresses poorly), not the training data. **Decided 2026-11-30 (user): larger global basis.** 120 patches (6/8 mm; 4 mm patches add spike modes at r ≥ 100), r = 100 (best-fit peak error ≤ 1.3 %), ECSW on 30 representative snapshots (dense training matrix memory), no element cap: tolerance 0.02 (265 elements) → peak u +10/+10/+12 %, F −6/−5/−9 % (FAIL); tolerance 0.01 (555 elements) → **peak u +3.9/+1.4/−2.5 %, F +0.7/+3.7/+1.5 % (PASS)**, no single-node modes. 0.005 exceeds the SciPy NNLS iteration limit in `ECSWOptimizer`. `1102` (same brain, same training, 19 head poses, ECSW 0.01 → 547 elements): **peak u +8.7/+2.5/−1.1 %, F −1.8/+1.9/+3.3 % (PASS, thin margin at the first position)**, no single-node modes. `1104` (ctbrain1, 182.5k DOFs; full-order gate 1.5–1.8 h per position, 4.6 h total, cached in `data/ctbrain1/mor/fom_probe_gate.npz`, saved per position): with 20 ECSW snapshots (399 of 274,894 elements) → peak u +0.1/+14.6/+5.8 %, F −0.2/−2.4/−12.4 % (FAIL); with 30 ECSW snapshots (the default, as in 0906/1102; 518 elements, r = 100, 259 snapshots, ECSW tolerance 0.01) → **peak u +2.7/+6.1/−3.1 %, F −0.3/−4.8/+0.2 % (PASS, 2026-12-02)**, no single-node modes. Lesson: 30 representative ECSW snapshots are required; do not reduce them to save time. The 30-snapshot training is the default cache `data/ctbrain1/mor/1104_ctbrain_contact`. All four reduced contact examples (0905, 0906, 1102, 1104) pass the 10 % gate; the full-order fallback was not needed. Headless online runs (2026-11-30): `0906` 50/50 dynamic steps (405 Newton iterations), max penalty penetration 2.98 mm, 3.7 s per step with a shared CPU; `1102` 49/50 load steps relaxed to 1e-3 within 50 DR steps (1 not). Not real time (Python cubature loop + full-surface skull query). **Decided 2026-12-02 (user): one unit system, mm–g–s** (CLAUDE.md §2.3); 1102, 1104, 0402, 0804, 0806 converted, `fluid_density` default now 1000e-6 g/mm³. Earlier note: Unit bug found and fixed: 1102/1104 use N–mm–MPa (0906 µN–mm–Pa); patch force is now F = 0.3 E a². Open: online solve ~450 ms per probe position (3 increments, ~10 Newton iterations each), dominated by the per-element Python loop of `HyperReducedECSWModel.compute_forces_and_stiffness` (~8 ms per evaluation for ~100–200 elements), not by contact; not real time.
Includes (moved from Phase 4): full-order brain–skull reference run, and deletion of `collision/` and the old `hyperreduction/contact.py` / `contact_ecsw.py`.
Rebuild `hyperreduction/contact.py` (§3.5); regenerate training for `0905`, `0906`, `1102`, `1104` with physical probe snapshots; retrain ECSW.
Gate: no mode with peak/99th-percentile surface amplitude > 5 caused by a single node; probe indentation at 3 untrained locations within 10% of the full-order solution in peak displacement and force.

### Phase 6 — Documentation and memory
`teacher` rewrites `docs/12`, updates `docs/05`, `06`, `11`, `README.md`; update `.claude/memory/OPINION.md` and `.claude/memory/PLAN.md`.
Gate: every equation in the docs links to the method that implements it and matches its docstring.

---

## 6. Decisions (all resolved)

| ID | Question | Proposal |
|---|---|---|
| D1 | Add nonlinear strain energy to all materials/elements/domains (needed for the energy line search)? | **Yes** (agreed 2026-11-28), in Phase 3. |
| D2 | Contact dynamics time integration | **Revised 2026-11-29: backward Euler** (Newmark β = 1/4 gains energy at stiff impacts: 14–970 % drift measured). Energy-consistent schemes (Laursen–Love, discrete gradient) are future research. Generalized-α kept without contact. |
| D3 | Barrier implemented in-house (not `ipctk`)? | **Yes** (agreed). |
| D4 | Default d̂ = 0.1 · mean surface edge length? Gives a visible gap up to d̂ (≈0.36 mm on the 1102 brain mesh). | **Yes** (agreed 2026-11-28); smaller for benchmarks needing precision. |
| D5 | Remove contact velocity damping (`c_damping`) entirely? | **Yes** (agreed 2026-11-28); Rayleigh damping covers physical dissipation. |
| D6 | Move Hertz analytical solutions out of the library into the test/verification code? | **Yes** (agreed 2026-11-28); they are reference data, not simulation features. |
| D7 | Brain–skull: if the brain and the decimated skull already intersect at the start, use `potential="penalty"` for the skull, or fix the mesh so the barrier can be used? | **Penalty** (agreed 2026-11-29): 330/6144 brain surface vertices start inside the bone (≤ 2.0 mm). |

---

## Appendix A — old tests deleted in Phase 4 (done)
Historical: the old-stack tests removed in Phase 4. The current contact tests were later renamed to `tests/test_contact_*.py`; this list does not refer to them.

All files in `tests/` matching any of: `test_contact_*`, `test_collision_*`, `test_mortar_*`, `test_self_contact*`, `test_deformable_contact*`, `test_friction_*`, `test_pole_pad_contact.py`, `test_analysis_augmentation.py`, `test_analysis_line_search_and_relaxation.py` (relaxation parts re-tested in Phase 3), `test_hyperreduction_contact*.py` and `test_hyperreduction_brain_shift_shell_contact.py` (Phase 5).

## References
- Li, M., Ferguson, Z., Schneider, T., et al. (2020). Incremental Potential Contact. *ACM TOG* 39(4).
- Li, M., Kaufman, D. M., Jiang, C. (2021). Codimensional Incremental Potential Contact (additive CCD). *ACM TOG* 40(4).
- Wriggers, P. *Computational Contact Mechanics*, 2nd ed., chs. 4–6, 10.
- Kane, C., Marsden, J., Ortiz, M., West, M. (2000). Variational integrators and the Newmark algorithm. *IJNME* 49.
- Johnson, K. L. *Contact Mechanics*, ch. 4 (Hertz).
