# 12. Contact Mechanics: Barrier and Penalty Potentials, Incremental-Potential Solver, Reduced Contact

This chapter documents the contact stack that replaced the earlier node-to-segment / mortar / augmented-Lagrangian implementation. It follows the usual chain (strong form, potential form, discretization, linearization, solver, reduction, verification) and every equation is tied to the method that implements it. Symbols match the docstrings in `src/psierra/contact/`, `src/psierra/analysis/newton.py` and `src/psierra/hyperreduction/contact.py`.

**Unit system.** mm–g–s throughout (CLAUDE.md §2.3): length mm, force µN (g·mm/s²), stress and Young's modulus Pa (g/(mm·s²)), energy nJ. The contact library is unit-agnostic; its defaults are dimensionless.

**Prerequisites.** [05](05_system_assembly_boundaries_and_domain_coupling.md) (assembly, DOF numbering), [06](06_solvers_and_analysis_pipelines.md) (Newton–Raphson, time integration), [08](08_model_order_reduction_pod_galerkin.md) and [09](09_energy_conserving_hyper_reduction_ecsw.md) (POD, ECSW).

---

## 0. History: why the old stack was replaced

The previous stack (`RigidContact`, `DeformableContact`, `SelfContact`, `MortarContact`, the `psierra.collision` package, augmented Lagrangian / Uzawa multipliers, rebound relaxation, contact-aware line search) was deleted, not aliased. The review recorded in `.claude/memory/contracts/contact.md` found that several of its documented properties were not true (mortar momentum balance on partial overlaps, smoothed-normal gradients, friction anchors under augmentation), and that the line search and multiplier clipping masked instabilities instead of removing them. The rewrite has one rule: each kernel is a **smooth potential** with analytical gradient and Hessian that is checked against finite differences, and the solver minimizes a **merit function** (the incremental potential) so that line-search acceptance has a mathematical meaning.

---

## 1. Mathematical foundations

### 1.1 Strong form (Signorini and Coulomb)

For two bodies (or one body in self-contact) with potential contact surface $\Gamma_c$, normal gap $g_N$ and contact traction $\boldsymbol{t}_c = p_N \boldsymbol{n} + \boldsymbol{t}_T$:

$$g_N \ge 0, \qquad p_N \ge 0, \qquad p_N\, g_N = 0, \qquad \|\boldsymbol{t}_T\| \le \mu\, p_N$$

(Wriggers, *Computational Contact Mechanics*, ch. 4 for the normal law and ch. 5 for friction; Laursen, *Computational Contact and Impact Mechanics*, chs. 2–3.) This is a non-smooth inequality system.

### 1.2 Potential form (regularized contact)

The contact model replaces the inequalities by a smooth contact energy $E_c(\boldsymbol{x})$ of the current contact-vertex coordinates $\boldsymbol{x}$, so that equilibrium is the stationarity of a total potential

$$\Pi(\boldsymbol{u}) = \Pi_{\text{int}}(\boldsymbol{u}) - \boldsymbol{f}_{\text{ext}}^T \boldsymbol{u} + E_c(\boldsymbol{x}(\boldsymbol{u})) + E_f(\boldsymbol{x}(\boldsymbol{u})),
\qquad \nabla \Pi = \boldsymbol{f}_{\text{int}} - \boldsymbol{f}_{\text{ext}} + \nabla E_c + \nabla E_f = \boldsymbol{0}.$$

The contact force is $\boldsymbol{f}_c = -\nabla E_c$ and the Newton matrix is $\boldsymbol{K} = \boldsymbol{K}_{\text{int}} + \nabla^2 E_c + \nabla^2 E_f$. Two regularizations are provided:

- **Barrier** (IPC, Li et al. 2020): $E_c \to \infty$ as the gap closes, so admissible states keep a positive distance. A discrete Newton step can still jump over the barrier, so every step is limited by continuous collision detection (§4). The barrier contributes only for distances below an activation distance $\hat d$; the surfaces therefore stay at a small gap of order $\hat d$ (a modelling error, see §9.3).
- **Penalty** ($E_c = \tfrac12 k_n \sum A_i \langle -\phi_i\rangle^2$, Wriggers §6.2): allows penetration, no step limit. Used for rigid obstacles in the reduced model and for starts that already overlap (§5, §8).

Source: [`ContactPotential`](../src/psierra/contact/model.py#L86) (the protocol every analysis uses), [`IncrementalPotential`](../src/psierra/analysis/newton.py#L119).

### 1.3 Notation

| Symbol | Meaning | Units |
|---|---|---|
| $\boldsymbol{x}$ | current coordinates of contact vertices | mm |
| $d$, $s = d^2$ | unsigned distance of a primitive pair, squared distance | mm, mm² |
| $\hat d$, $\hat s = \hat d^2$ | barrier activation distance, squared | mm, mm² |
| $b(s)$ | log barrier on squared distance | mm⁴ |
| $A_x, A_e$ | reference vertex / edge area weights | mm² |
| $\bar h$ | mean reference surface edge length | mm |
| $\rho_d$ | $\hat d = \rho_d \bar h$ (default 0.1) | – |
| $\hat\kappa$, $\kappa$ | dimensionless stiffness (default 1), $\kappa = \hat\kappa E_{\text{ref}}/\hat d$ | –, µN/mm³ |
| $E_{\text{ref}}$ | larger Young's modulus of the contacting bodies | Pa |
| $\phi$ | signed distance to a rigid obstacle ($>0$ outside) | mm |
| $k_n$ | penalty stiffness $\hat\kappa E_{\text{ref}}/\bar h$ | µN/mm³ |
| $\mu$, $\epsilon_u$ | Coulomb coefficient, friction smoothing distance | –, mm |
| $E_c$, $E_f$ | contact and friction potentials | nJ |

---

## 2. Geometry: surfaces, distances, broad phase

### 2.1 Contact surface (`surface.py`)

[`ContactSurface`](../src/psierra/contact/surface.py#L35) is the triangulated boundary of one body expressed on the **global** numbering: `vertex_nodes` (rows of the stacked coordinate array $\boldsymbol{x}$ of shape `(n_nodes_total, 3)`), `vertex_dofs` (three translational DOFs per vertex; shells use their first three of six), `faces`, unique sorted `edges`. Reference-configuration weights:

$$A_v = \tfrac13 \sum_{f \ni v} |f|, \qquad A_e = \tfrac13 \sum_{f \ni e} |f|, \qquad \bar h = \operatorname{mean}_e \|X_{e_1} - X_{e_0}\|$$

(assembled with `np.bincount` over the face list; no Python loop). Built by [`ContactSurface.from_arrays`](../src/psierra/contact/surface.py#L71) and [`ContactSurface.from_domain`](../src/psierra/contact/surface.py#L172) (`SolidDomain` boundary or `ShellDomain` mid-surface; quadratic 6-node triangles are split into four linear triangles so contact acts on every surface node). Rejected with `ValueError`: non-finite coordinates, degenerate triangles ($a_{\text{rel}} = 2|f|/\ell_{\max}^2 \le 10^{-12}$), edges shared by more than two faces, inconsistent orientation. Triangles with $a_{\text{rel}} < 10^{-6}$ trigger a warning because distance derivatives lose accuracy. A closed surface is re-oriented outward per connected component (shared code with `MeshObstacle`).

#### Checking a surface before meshing (`mesher/check.py`)

[`SurfaceReport.from_surface`](../src/psierra/mesher/check.py) reports problems that `ContactSurface` rejects or silently corrects, with the indices of the faulty edges and triangles. With $n(e)$ faces at edge $e$:

| Fault | Condition |
| :--- | :--- |
| open edge (hole) | $n(e) = 1$ |
| non-manifold edge | $n(e) > 2$ |
| misoriented edge | $n(e) = 2$ and both faces traverse $e$ in the same direction |
| inward component | $V_k < 0$ for an outer component |
| nested component | $V_k > 0$ for a component inside another one |
| self-intersection | two triangles share a point that is not on a common node or edge |
| thin triangle | $r_f = a_f / \bar h$ below `altitude_threshold` (default 0.1) |

$$V_k = \tfrac16 \sum_{f \in k} \boldsymbol{x}_0 \cdot (\boldsymbol{x}_1 \times \boldsymbol{x}_2), \qquad a_f = \frac{2|f|}{\ell_{\max}(f)}$$

Normals point out of the solid if $\operatorname{sign}(V_k) = (-1)^{\text{depth}}$, with depth the number of components containing $k$. A nested component with $V_k > 0$ is either a cavity wound the wrong way or an embedded region such as a tumor; geometry alone cannot tell which, so it is reported. `ContactSurface` would treat it as a cavity.

Because $\hat d = \rho_d \bar h$ and contact needs $a_f > \hat d$ (§3.3), $\min_f r_f$ is an upper bound for `dhat_ratio`. Sheets touching at a single common node and the clearance to other surfaces are **not checked**.

[`SelfIntersectionDetector`](../src/psierra/mesher/intersection.py) covers all triangle pairs with two tests. Pairs with no or one common node intersect exactly when an edge of one meets the other triangle without sharing a node with it; pairs with a common edge intersect only if they are folded flat onto each other. The edge test, [`SegmentTriangleIntersection`](../src/psierra/contact/intersection.py), is shared with `SurfaceContact` and uses signs of the signed volume

$$o(\boldsymbol{p}; \boldsymbol{q}, \boldsymbol{r}, \boldsymbol{s}) = (\boldsymbol{q}-\boldsymbol{p}) \cdot \big((\boldsymbol{r}-\boldsymbol{p}) \times (\boldsymbol{s}-\boldsymbol{p})\big)$$

evaluated in float64 and accepted only above a forward error bound; undecided pairs (mostly coplanar) are repeated in exact integer arithmetic. Candidates come from the broad phase (§2.3). References: Ericson (2005), §5.2–5.3; Shewchuk (1997).

 Example: [`0106`](../examples/01_basics/0106_surface_check.py). Reference: Botsch et al. (2010), *Polygon Mesh Processing*, ch. 1 and 8.

[`GmshMesher`](../src/psierra/mesher/gmsh.py) requires a surface that passes these checks (thin triangles only warn) and fills it with gmsh's HXT algorithm (a Delaunay method). The input triangles become the mesh boundary unchanged; this is verified after every run by comparing them with the faces that belong to exactly one tetrahedron. One thread and a fixed random seed make the mesh reproducible for a given gmsh version. The Netgen optimizer then runs by default (`optimize_netgen=True`) and its result is checked the same way; if Netgen raises or changes the surface triangles, the HXT mesh from before the optimization is returned with a warning, which is the mesh `optimize_netgen=False` gives. With `embedded_regions=True`, a nested part with $V_k > 0$ becomes its own region instead of being refused: both sides share the interface nodes and triangles, and the cell array `Region` is 0 in the body and 1, 2, … in the embedded parts. Nesting comes from [`SurfaceParts`](../src/psierra/mesher/parts.py). [`TetWildMesher`](../src/psierra/mesher/tetwild.py) accepts faulty surfaces, but rebuilds the triangles and gives a different mesh on every run. The check after Netgen covers the surface triangles only, not inverted interior elements. A raw segmentation surface that does not pass the checks is repaired by [`SurfaceCleaner`](../src/psierra/mesher/clean.py) first: [chapter 13](13_surface_cleaning_and_volume_meshing.md). Examples: [`0103`](../examples/01_basics/0103_mesh_generation.py) with `--mesher gmsh`, [`0107`](../examples/01_basics/0107_surface_cleaning.py). References: Geuzaine & Remacle (2009); Marot et al. (2019).

### 2.2 Primitive distances (`distance.py`)

Four pair types, with local coordinates $\boldsymbol{q} = [\boldsymbol{x}_0, \dots, \boldsymbol{x}_{k-1}]$: point–triangle ([`PointTriangleDistance`](../src/psierra/contact/distance.py#L277), $k=4$), edge–edge ([`EdgeEdgeDistance`](../src/psierra/contact/distance.py#L436), $k=4$), point–edge ([`PointEdgeDistance`](../src/psierra/contact/distance.py#L539), $k=3$), point–point ([`PointPointDistance`](../src/psierra/contact/distance.py#L589), $k=2$). The last two are the correction terms of the improved max approximator (§3.3). Each pair is classified into a closest-feature branch (face / edge / vertex; Ericson, *Real-Time Collision Detection*, §5.1.5 and §5.1.9) by `compute_branch`.

**One formula for all branches.** On every branch the vector between the two closest points is affine in the projection parameters $\boldsymbol{z}$ (dimension 0, 1 or 2) and linear in $\boldsymbol{q}$:

$$\boldsymbol{r}(\boldsymbol{q}, \boldsymbol{z}) = \sum_i w_i(\boldsymbol{z})\, \boldsymbol{x}_i, \qquad \boldsymbol{w}(\boldsymbol{z}) = \boldsymbol{w}_0 + \boldsymbol{W}\boldsymbol{z},$$

and $s(\boldsymbol{q}) = \min_{\boldsymbol{z}} \|\boldsymbol{r}\|^2$. With $f(\boldsymbol{q}, \boldsymbol{z}) = \|\boldsymbol{r}\|^2$ and $\boldsymbol{z}^*$ stationary (envelope theorem, implicit differentiation):

$$\nabla s = f_{q} = 2\,\boldsymbol{w} \otimes \boldsymbol{r}, \qquad
\nabla^2 s = f_{qq} - f_{qz} f_{zz}^{-1} f_{zq},$$
$$f_{qq} = 2 (\boldsymbol{w}\boldsymbol{w}^T) \otimes \boldsymbol{I}_3, \quad f_{zz} = 2\boldsymbol{D}\boldsymbol{D}^T, \quad f_{qz}[(i,a), j] = 2(W_{ij} r_a + w_i D_{ja}), \quad \boldsymbol{D}_j = \sum_i W_{ij}\boldsymbol{x}_i .$$

Implemented once in [`_AffineBranchKernel.compute`](../src/psierra/contact/distance.py#L180) and batched over all pairs (`SquaredDistance` returns value, 12-gradient, 12×12 Hessian per pair). Working on $s = d^2$ keeps the function smooth where $d$ is not. $s$ is $C^1$ across branch boundaries (distance to a convex set); the Hessian is piecewise smooth.

Documented limits of the kernel (from the module docstring): for edge pairs with $\sin^2\theta <$ `EdgeEdgeDistance.parallel_tolerance` ($10^{-20}$) the boundary branch is used even if the exact minimizer is interior, and `gradient` is then not $\mathrm{d}s/\mathrm{d}\boldsymbol{q}$; exactly parallel overlapping edges have a non-unique minimizer and $s$ is not twice differentiable there. Thin triangles ($a_{\text{rel}} \lesssim 10^{-9}$) are limited by the conditioning of the input (a strict `xfail` in the tests records this).

[`EdgeEdgeMollifier`](../src/psierra/contact/distance.py#L675) ($m(c) = (2 - c/\epsilon_\times)\,c/\epsilon_\times$ for $c<\epsilon_\times$, with $c = \|(\boldsymbol{x}_1-\boldsymbol{x}_0)\times(\boldsymbol{x}_3-\boldsymbol{x}_2)\|^2$) exists as a tested kernel but **the surface model does not use it** (Li et al. 2023, §4.3 use the plain edge–edge barrier).

### 2.3 Broad phase (`broadphase.py`)

[`SpatialHashBroadPhase.find_candidates`](../src/psierra/contact/broadphase.py#L68) returns a **superset** of the primitive pairs with distance $<\delta$ at $\boldsymbol{x}$, or that come within $\delta$ somewhere on the swept path $\boldsymbol{x} + t\,\mathrm{d}\boldsymbol{x}$, $t\in[0,1]$. Each vertex, edge and triangle gets an axis-aligned box containing it along the whole path (the hull of the boxes at $\boldsymbol{x}$ and $\boldsymbol{x}+\mathrm{d}\boldsymbol{x}$, valid because every point is a convex combination of vertices), inflated by $\delta/2$ per side; two primitives at distance $<\delta$ have overlapping boxes. Boxes are registered in a uniform hash grid (cell = max of $\delta$ and the mean box extent), pairs are formed per cell with NumPy sort/unique, duplicates and hash false positives are removed by an exact box test. Cost grows as (extent/cell)$^3$ for a very large swept box. Ericson §7.1. Tests compare against brute force (`tests/test_contact_broadphase.py`: static and swept supersets).

---

## 3. Barrier potential and surface contact

### 3.1 Barrier on squared distance (`barrier.py`)

[`BarrierPotential.compute`](../src/psierra/contact/barrier.py#L66), with $\hat s = \hat d^2$:

$$b(s) = -(s-\hat s)^2 \ln\frac{s}{\hat s}\quad (0 < s < \hat s),\qquad b = 0 \ (s \ge \hat s),$$
$$b'(s) = -2(s-\hat s)\ln\frac{s}{\hat s} - \frac{(s-\hat s)^2}{s},\qquad
b''(s) = -2\ln\frac{s}{\hat s} - \frac{4(s-\hat s)}{s} + \frac{(s-\hat s)^2}{s^2}.$$

$b, b', b''$ vanish at $s = \hat s$ ($C^2$ activation, `test_barrier_c2_at_activation`) and $b \to +\infty$ as $s \to 0^+$. $s \le 0$ raises `ValueError`. The pair energy follows from the chain rule in [`ScalarChainRule.compose`](../src/psierra/contact/barrier.py#L110) / [`BarrierPotential.compute_pair_energy`](../src/psierra/contact/barrier.py#L88):

$$e(\boldsymbol{q}) = b(s(\boldsymbol{q})), \qquad \nabla e = b'(s)\nabla s, \qquad \nabla^2 e = b''(s)\,\nabla s\,\nabla s^T + b'(s)\,\nabla^2 s .$$

A barrier alone does not prevent a discrete step from tunnelling through $s = 0$ (`test_barrier_does_not_detect_tunnelling_discrete_step`); that is the role of CCD (§4).

### 3.2 Why a plain sum over pairs is wrong

Summing $b$ over all point–triangle and edge–edge candidates counts one geometric feature several times: a point at fixed gap above a flat mesh receives 2× the force above an edge and 6× above a vertex (point–triangle terms only), plus a spurious tangential force on a frictionless plane. The defect does not vanish under refinement at fixed $\hat d/h$ (Li et al. 2023, §9.2.1). The contact model therefore uses the improved max approximator.

### 3.3 Improved max approximator (`SurfaceContact`)

[`SurfaceContact`](../src/psierra/contact/model.py#L192) implements (Li et al. 2023, §4.2–4.3):

$$E_c = \frac{\kappa}{\hat d^2}\Big[\alpha \sum_x \frac{A_x}{2}\Psi_s(x) + (1-\alpha)\sum_e \frac{A_e}{2}\Psi_w(e)\Big],$$
$$\Psi_s(x) = \sum_{t \not\ni x} b(x,t) - \sum_{e \in E_{\text{int}},\, e \not\subset \mathrm{St}(x)} b(x,e) + \sum_{y \in V_{\text{int}},\, y \notin \mathrm{St}(x)} b(x,y),$$
$$\Psi_w(e) = \sum_{e' \cap e = \emptyset} b(e,e') - \sum_{y \notin e} \big(\rho(y) - 1\big)\, b(y,e),$$

where $b(\cdot,\cdot)$ is the barrier of the squared distance of the pair, $E_{\text{int}}$ the edges shared by two faces, $V_{\text{int}}$ the vertices on no boundary edge, $\rho(y)$ the number of edges at $y$, $\mathrm{St}(x)$ the closed star of $x$ (faces at $x$ with their edges and vertices; it matters only in self-contact), and $\alpha =$ `point_fraction`.

- $\Psi_s$ approximates $\max_t b(x,t)$ by inclusion–exclusion: on a flat or locally convex patch the triangle, edge and vertex barriers that see the same closest point cancel to a single barrier (`test_point_term_over_flat_patch_is_one_barrier`, `test_total_force_on_probe_vertex_is_position_independent`).
- **Default $\alpha = 1$** (point term only). With $\alpha < 1$ the edge term over-counts flat contact (an edge above a sheet gets one barrier per crossed sheet edge, 1–3× depending on direction and offset; the $\alpha=\tfrac12$ blend measures 1.5–1.7×). At $\alpha=1$ edge–edge candidates still bound the step through CCD, so edges cannot cross, but they exert no force.
- Pair exclusion is **topological**: a point–triangle pair is dropped when the point is a vertex of the triangle, an edge–edge pair when the edges share a vertex (vertices identified by their row in $\boldsymbol{x}$). No normal thresholds, exclusion rings or thickness buffers. See [`SurfaceContact.update_candidates`](../src/psierra/contact/model.py#L359): point–triangle and edge–edge candidates come from the broad phase; point–edge and point–point correction pairs are derived from them (a feature within $\hat d$ of $x$ belongs to a candidate triangle or edge).
- **Intersecting surfaces** raise `ValueError` in [`_check_intersections`](../src/psierra/contact/model.py), tested with [`SegmentTriangleIntersection`](../src/psierra/contact/intersection.py) (signs with an error bound, exact arithmetic when undecided, see §2.1), so rounding inside a flat face is not mistaken for a crossing; a candidate pair at zero distance raises in `compute_*`.
- Evaluated by [`SurfaceContact.compute_energy`](../src/psierra/contact/model.py#L587), [`compute_gradient`](../src/psierra/contact/model.py#L594) (the force is $-\nabla(E_c+E_f)$). Pair terms are batched per pair type in [`_pair_terms`](../src/psierra/contact/model.py#L544); the global gradient uses `np.add.at`, the Hessian COO to CSR with summed duplicates ([`_Assembly`](../src/psierra/contact/model.py#L99)).

**Parameters and scaling** (dimensionless, no example-specific values in the library):

$$\hat d = \rho_d\, \bar h\ (\rho_d = 0.1), \qquad \kappa = \hat\kappa\, \frac{E_{\text{ref}}}{\hat d}\ (\hat\kappa = 1),$$

so the contact pressure scale is about $\hat\kappa E_{\text{ref}}$ independent of mesh and units (`test_uniform_rescaling_of_geometry_and_modulus`). $E_{\text{ref}}$ is passed explicitly (`youngs_modulus`), never guessed.

**Acceptable $\hat d$.** The approximation is tight only if each connected component of the boundary inside the $\hat d$-ball around $x$ contains at most one vertex (Li et al. 2023, Def. 1). This is **not checked in general**; [`_check_acceptable_dhat`](../src/psierra/contact/model.py#L389) warns once per instance when a candidate face has an altitude below $\hat d$ (a sufficient indicator only). When it fails (short edges in self-contact) an undeformed flat sheet already has spurious energy and in-plane forces (`test_flat_sheet_with_short_edges_has_no_self_contact_energy`, a strict `xfail`). In a concave crease $\Psi_s$ over-estimates the max (0.5–54 % over the angles tested). Example 0803 lowers $\rho_d$ to 0.08 for exactly this reason.

### 3.4 Newton matrix: per-point PSD projection

Used as the fallback Newton matrix (§7.2: the exact contact Hessian is tried first), by dynamic relaxation (Gerschgorin bound) and by the reduced model.

$\Psi_s$ contains correction terms with negative weight, so projecting each pair Hessian to PSD separately would discard the negative contributions and over-estimate the curvature (measured 1.84× along the Newton direction on the cuboid slit, with linear convergence and a failed step). Instead [`SurfaceContact.compute_hessian`](../src/psierra/contact/model.py#L607) sums, per point $x$, all point terms over the union of their vertices and projects that sum:

$$\boldsymbol{H}_c = \sum_x \mathcal{P}\Big(\sum_{k \ni x} \nabla^2 E_k\Big) \;[+\; \text{edge–edge terms projected one by one for } \alpha<1],\qquad \mathcal{P}(\boldsymbol{H}) = \boldsymbol{V}\max(\boldsymbol{\Lambda},0)\boldsymbol{V}^T .$$

Implementation: [`_point_projected_hessian`](../src/psierra/contact/model.py#L641) buckets points by their number of distinct vertices $m$, builds padded $(P, 3m, 3m)$ blocks with `np.add.at` and projects them with one batched `eigh` ([`_Assembly.clamp_psd`](../src/psierra/contact/model.py#L103)). Tested (`tests/test_contact_point_hessian.py`): the matrix equals an independent per-point reference, is symmetric PSD and a majorant of the exact Hessian ($\boldsymbol{K}_{\text{proj}} - \nabla^2E \succeq 0$); curvature along random directions is 1.0–1.4× of finite differences at $\alpha=1$ (per-term projection: 1.6–12.7×). Known limits (strict `xfail`s): for $\alpha<1$ the $\Psi_w$ corrections are grouped with the point instead of their edge, so the matrix is coarser (relative error ~3 versus 0.2–0.3 at $\alpha=1$); and the **exact** Hessian is wrong laterally when a point lies exactly above a vertex or an edge midpoint of the other surface (distance branches tie), while the gradient is correct.

**Verified properties** (`tests/test_contact_model.py`): gradient and Hessian equal central differences (`test_surface_gradient_and_hessian_match_finite_differences`); forces conserve linear and angular momentum, including under large rigid motion (`test_surface_forces_conserve_linear_and_angular_momentum`, `test_momentum_balance_under_large_rigid_motion`); `compute_*` methods are pure (`test_compute_methods_are_pure`).

---

## 4. Continuous collision detection (`ccd.py`)

[`SurfaceContact.compute_max_step`](../src/psierra/contact/model.py#L682) returns the largest $\alpha \in (0,1]$ such that, for every point–triangle and edge–edge candidate, the distance along the straight path $\boldsymbol{x} + t\,\mathrm{d}\boldsymbol{x}$ stays above $g = (1-\eta)\,d(0)$ for all $t\in[0,\alpha]$ ($\eta = 0.9$: a step may consume 90 % of the current distance). Point–edge and point–point terms need no bound of their own: their distance is never below that of a candidate triangle containing the feature.

Method ([`ConservativeAdvancement.compute`](../src/psierra/contact/ccd.py#L100), Li, Kaufman & Jiang 2021, §5, additive CCD). Remove the common translation (distance is translation invariant), $\boldsymbol{p}_i = \mathrm{d}\boldsymbol{x}_i - \bar{\boldsymbol{p}}$, and bound the approach speed

$$l_p = \|\boldsymbol{p}_0\| + \max_{i=1..3}\|\boldsymbol{p}_i\|\ \ (\text{point–triangle}), \qquad l_p = \max(\|\boldsymbol{p}_0\|,\|\boldsymbol{p}_1\|) + \max(\|\boldsymbol{p}_2\|,\|\boldsymbol{p}_3\|)\ \ (\text{edge–edge}),$$

so $d(t_k + \tau) \ge d(t_k) - l_p \tau$. A second bound handles sliding (separating-axis projection onto the unit direction between the closest points: pure tangential motion gives an unbounded step). The iteration is $t_{k+1} = t_k + c\,\max\!\big((d(t_k) - g)/l_p,\ \tau_{\text{axis}}\big)$ with $c = 0.99$, stopping when $t \ge 1$, when little room is left ($d - g \le 0.05\,(d(0) - g)$) or at `max_iterations`. All pairs advance together as NumPy arrays. This variant keeps $d \ge (1-\eta)d(0)$ on the **whole** interval, not only at its end, and is conservative: $\alpha$ may be smaller than the true first contact time. Entry points: [`SurfaceCCD.compute_point_triangle`](../src/psierra/contact/ccd.py#L180), [`SurfaceCCD.compute_edge_edge`](../src/psierra/contact/ccd.py#L196), [`ObstacleCCD.compute`](../src/psierra/contact/ccd.py#L224). Tests: step safe on the whole interval for adversarial paths, head-on cases not overly conservative, sliding not capped (`tests/test_contact_ccd.py`).

The Newton solver calls `update_candidates(x, dx)` with the search direction before the line search so the candidate set covers every trial state ([`IncrementalPotentialSolver._line_search`](../src/psierra/analysis/newton.py#L427)).

---

## 5. Rigid obstacles and `ObstacleContact`

### 5.1 Obstacles as signed distance fields (`obstacle.py`)

Every [`Obstacle`](../src/psierra/contact/obstacle.py#L108) returns, for query points, [`ObstacleDistance`](../src/psierra/contact/obstacle.py#L39) $= (\phi, \nabla\phi, \nabla^2\phi, \text{closest point})$ with $\phi > 0$ outside. Queries are evaluated in the local frame $\boldsymbol{y} = \boldsymbol{R}^T(\boldsymbol{x} - \boldsymbol{t})$ and mapped back, $\nabla\phi = \boldsymbol{R}\nabla_y\phi$, $\nabla^2\phi = \boldsymbol{R}\nabla_y^2\phi\boldsymbol{R}^T$ ([`compute_signed_distance`](../src/psierra/contact/obstacle.py#L137)). Distances to points, lines and circles use $\nabla\|\boldsymbol{r}\| = \boldsymbol{r}/\|\boldsymbol{r}\|$ and $\nabla^2\|\boldsymbol{r}\| = (\boldsymbol{I}-\boldsymbol{n}\boldsymbol{n}^T)/\|\boldsymbol{r}\|$.

| Obstacle | Class |
|---|---|
| half-space | [`PlaneObstacle`](../src/psierra/contact/obstacle.py#L155) |
| sphere | [`SphereObstacle`](../src/psierra/contact/obstacle.py#L171) |
| capsule (probe tip + shaft) | [`CapsuleObstacle`](../src/psierra/contact/obstacle.py#L190) |
| cylinder (infinite or capped) | [`CylinderObstacle`](../src/psierra/contact/obstacle.py#L227) |
| triangle mesh (skull) | [`MeshObstacle`](../src/psierra/contact/obstacle.py#L310) |

[`MeshObstacle`](../src/psierra/contact/obstacle.py#L310): exact Euclidean distance to the closest triangle (KD-tree for candidates), sign from the angle-weighted pseudonormal of the closest feature (Bærentzen & Aanæs 2005), correct everywhere for a closed consistently oriented surface; a closed mesh is re-oriented per connected component by nesting depth so hollow shells work (components must not touch). For an open mesh the face winding defines the free side.

**Moving obstacles.** [`Obstacle.set_pose`](../src/psierra/contact/obstacle.py#L115)$(\boldsymbol{t}, \boldsymbol{R})$ places the obstacle, $\boldsymbol{x}_{\text{world}} = \boldsymbol{R}\boldsymbol{x}_{\text{ref}} + \boldsymbol{t}$. Poses change **between** solves, never inside a Newton solve; call `update_candidates` afterwards.

**Skipping far vertices.** The distance field is 1-Lipschitz, so a vertex last queried at $\boldsymbol{y}_0$ (obstacle frame, $\boldsymbol{y} = \boldsymbol{R}^T(\boldsymbol{x} - \boldsymbol{t})$) satisfies $\varphi(\boldsymbol{y}) \ge \varphi(\boldsymbol{y}_0) - |\boldsymbol{y} - \boldsymbol{y}_0|$. [`ObstacleContact.update_candidates`](../src/psierra/contact/model.py) queries a vertex again only when this bound, less the path length $|d\boldsymbol{x}|$, no longer clears the activation threshold. The candidate set equals that of a full query (`tests/test_contact_candidate_skipping.py`). Open meshes are always queried in full, because their signed distance is not Lipschitz.

### 5.2 Obstacle potentials ([`ObstacleContact`](../src/psierra/contact/model.py#L792))

Both are evaluated per candidate vertex $i$ with area weight $A_i$ (full, not halved) in [`ObstacleContact._vertex_terms`](../src/psierra/contact/model.py#L884).

- **`potential="barrier"`** (default; requires $\phi_i>0$ at the start): with $s_i = \phi_i^2$, $\nabla s = 2\phi\nabla\phi$, $\nabla^2 s = 2\nabla\phi\nabla\phi^T + 2\phi\nabla^2\phi$,
  $$E = \frac{\kappa}{\hat d^2}\sum_i A_i\, b(\phi_i^2),\qquad \kappa = \frac{\hat\kappa E_{\text{ref}}}{\hat d}.$$
  An open `MeshObstacle` is two-sided for the barrier (requires $|\phi|>0$; CCD on $|\phi|$).
- **`potential="penalty"`** (reduced model; starts that already overlap; the skull of the brain examples):
  $$E = \tfrac12 k_n \sum_i A_i \langle -\phi_i\rangle^2,\quad k_n = \frac{\hat\kappa E_{\text{ref}}}{\bar h},\quad \nabla E = k_n A_i\,\phi_i\nabla\phi_i\ (\phi_i<0),\quad \nabla^2 E = k_n A_i\big(\nabla\phi\nabla\phi^T + \phi\nabla^2\phi\big).$$
  No force for $\phi \ge 0$; an open mesh pushes only toward its $+$normal side. No step limit (`compute_max_step` returns 1). The $\phi\nabla^2\phi$ term is negative for a convex obstacle; the per-vertex $3\times3$ Hessian is clamped to PSD by [`ObstacleContact.compute_hessian`](../src/psierra/contact/model.py#L961), which therefore **over-estimates** the exact curvature for curved obstacles (relative error $\sqrt2 t/\sqrt{1+2t^2}$ for a sphere, $t = \delta/(R-\delta)$; strict `xfail` in `tests/test_hyperreduction_reduced_contact.py`); it is exact for flat obstacles.

Tests (`tests/test_contact_model.py`): closed-form energy, finite-difference gradient and Hessian, swept-candidate superset, barrier rejects penetration while penalty accepts it, no positive-gap force for the penalty.

### 5.3 Diagnostics

[`ContactDiagnostics`](../src/psierra/contact/model.py#L62) (`n_candidates`, `n_active`, `min_distance`, `max_penetration`, `energy`, `total_normal_force`, `total_friction_force`) from [`SurfaceContact.compute_diagnostics`](../src/psierra/contact/model.py#L777) and [`ObstacleContact.compute_diagnostics`](../src/psierra/contact/model.py#L1057). For `SurfaceContact`, `total_normal_force` is the **signed** sum of $-\partial E_k/\partial d_k$ (correction terms count negatively), while `total_friction_force` sums magnitudes: their ratio is not a Coulomb check (example 0806 explains this).

---

## 6. Friction: lagged, smoothed Coulomb

Friction is a variational potential (Li et al. 2020, §5). For a pair with lagged normal force $\lambda$ [µN], tangent projector $\boldsymbol{P}=\boldsymbol{I}-\boldsymbol{n}\boldsymbol{n}^T$ and slip $\boldsymbol{u}_k = \boldsymbol{P}_k\big(\sum_i w_{ki}\boldsymbol{x}_i - \boldsymbol{r}_k^n\big)$, $y_k = \|\boldsymbol{u}_k\|$:

$$E_f = \mu \sum_k \lambda_k\, f_0(y_k),\qquad
f_0 = -\frac{y^3}{3\epsilon_u^2} + \frac{y^2}{\epsilon_u} + \frac{\epsilon_u}{3},\quad
f_1 = f_0' = -\frac{y^2}{\epsilon_u^2} + \frac{2y}{\epsilon_u},\quad
f_2 = f_1' = -\frac{2y}{\epsilon_u^2} + \frac{2}{\epsilon_u}\quad (y<\epsilon_u),$$

and $f_0 = y,\ f_1 = 1,\ f_2 = 0$ for $y \ge \epsilon_u$ ([`SmoothedCoulomb.compute`](../src/psierra/contact/friction.py#L55); $f_0$ is $C^2$ at $y=\epsilon_u$ by the docstring and `test_friction_continuity_at_eps`). The force magnitude $\mu\lambda f_1(y)$ rises smoothly to the Coulomb limit $\mu\lambda$. With $\lambda$, $\boldsymbol{P}$, $\boldsymbol{w}$ frozen, $\boldsymbol{u}_k$ is linear in $\boldsymbol{x}$ and ([`LaggedFriction.compute_gradient`](../src/psierra/contact/friction.py#L144), [`compute_hessian`](../src/psierra/contact/friction.py#L153)):

$$\nabla_{\boldsymbol{x}_i} E_f = \mu\lambda_k \tfrac{f_1}{y}\, w_{ki}\boldsymbol{u}_k,\qquad
\nabla^2_{\boldsymbol{x}_i\boldsymbol{x}_j} E_f = w_{ki}w_{kj}\boldsymbol{B}_k,\quad
\boldsymbol{B}_k = \mu\lambda_k\Big[\tfrac{f_1}{y}\boldsymbol{P}_k + c\,\boldsymbol{u}_k\boldsymbol{u}_k^T\Big],\quad c = \frac{f_2 - f_1/y}{y^2}.$$

Because $\boldsymbol{w}\boldsymbol{w}^T$ is rank-one PSD, projecting the $3\times3$ block $\boldsymbol{B}_k$ projects the whole term (one $3\times3$ `eigh` per term instead of $3k\times3k$).

**Lagging.** [`SurfaceContact.update_lagged_state`](../src/psierra/contact/model.py#L716) / [`ObstacleContact.update_lagged_state`](../src/psierra/contact/model.py#L1001) freeze $\lambda_k$ (signed), $\boldsymbol{P}_k$, the closest-point weights and the slip anchor $\boldsymbol{r}_k^n = \sum_i w_{ki}\boldsymbol{x}_i^n$ (`x_start` = state at the start of the step) and return $\|\boldsymbol{f}_n - \boldsymbol{f}_{n,\text{prev}}\|/\|\boldsymbol{f}_n\|$. [`IncrementalPotentialSolver.solve_lagged`](../src/psierra/analysis/newton.py#L356) repeats *solve, update, test* until that change is below $10^{-3}$ or 5 solves were done, and reports `friction_lag_converged`. There is no stick/slip state machine and no multiplier.

**Smoothing length.** Statics and quasi-statics: $\epsilon_u = \rho_f\bar h$, $\rho_f = 10^{-3}$. Dynamics: $\epsilon_u = \epsilon_v\Delta t$ with the slip-rate threshold $\epsilon_v$ [mm/s] given by the user (`friction_smoothing_velocity`; no absolute default, so frictional dynamics raise `ValueError` without it); [`set_time_step`](../src/psierra/contact/model.py#L712) updates it each step.

**Limits** (all stated in the docstrings): (i) *stick creep*: with the anchor at the start of each step, a contact held at tangential load ratio $r = \|\boldsymbol{f}_t\|/(\mu\lambda) < 1$ still slips $f_1^{-1}(r)\,\epsilon_u$ per step, $f_1^{-1}(r) = 1-\sqrt{1-r}$ (measured 0.48 $\epsilon_u$ at $r=0.73$); (ii) friction forces act at the two closest points, a gap $d<\hat d$ apart, so they form a couple and angular momentum holds only up to $|\sum \boldsymbol{x}\times\boldsymbol{f}| \le \hat d\,F_f$ (tested as a bound); (iii) obstacle friction measures slip in the world frame, so an obstacle moved by `set_pose` does not drag the surface in stick.

---

## 7. Solver side

### 7.1 One incremental potential for every implicit analysis

[`IncrementalPotential`](../src/psierra/analysis/newton.py#L119) represents

$$\Pi(\boldsymbol{u}) = \Pi_{\text{int}}(\boldsymbol{u}) + \tfrac12\boldsymbol{u}^T\boldsymbol{A}\boldsymbol{u} - \boldsymbol{\ell}^T\boldsymbol{u} + \sum_c E_c(\boldsymbol{x}(\boldsymbol{u})),$$

with gradient $\boldsymbol{g} = \boldsymbol{f}_{\text{int}} + \boldsymbol{A}\boldsymbol{u} - \boldsymbol{\ell} + \sum\nabla E_c$ (the negative residual) and Hessian $\boldsymbol{K} = \boldsymbol{K}_{\text{int}} + \boldsymbol{A} + \sum\nabla^2E_c$ ([`compute_energy`](../src/psierra/analysis/newton.py#L178), [`compute_gradient`](../src/psierra/analysis/newton.py#L188), [`compute_hessian`](../src/psierra/analysis/newton.py#L204)). $\Pi_{\text{int}}$ is `Domain.compute_strain_energy()` (Hookean = Saint Venant–Kirchhoff; NeoHookean, Mooney–Rivlin, Yeoh, Ogden, HGO; elements and domains sum $\Psi(\boldsymbol{F})\,w_{gp}J_0$; `tests/test_contact_strain_energy.py` checks $\nabla\Pi_{\text{int}} = \boldsymbol{f}_{\text{int}}$ by finite differences). Statics: $\boldsymbol{A}=\boldsymbol{0}$, $\boldsymbol{\ell} = \lambda\boldsymbol{f}_{\text{ext}}$ ([`NonlinearStaticAnalysis`](../src/psierra/analysis/nonlinear_static.py#L42)).

**Dynamics = backward Euler as an incremental potential.** With contact, [`NonlinearDynamicAnalysis`](../src/psierra/analysis/nonlinear_dynamic.py#L38) minimizes per step

$$\Pi_n(\boldsymbol{u}) = \frac{1}{2\Delta t^2}(\boldsymbol{u}-\tilde{\boldsymbol{u}})^T\boldsymbol{M}(\boldsymbol{u}-\tilde{\boldsymbol{u}}) + \frac{1}{2\Delta t}(\boldsymbol{u}-\boldsymbol{u}_n)^T\boldsymbol{C}(\boldsymbol{u}-\boldsymbol{u}_n) + \Pi_{\text{int}} - \boldsymbol{f}_{\text{ext}}^T\boldsymbol{u} + E_c + E_f,\qquad \tilde{\boldsymbol{u}} = \boldsymbol{u}_n + \Delta t\,\boldsymbol{v}_n,$$

i.e. $\boldsymbol{A} = \boldsymbol{M}/\Delta t^2 + \boldsymbol{C}/\Delta t$, $\boldsymbol{\ell} = \boldsymbol{f}_{\text{ext}} + \boldsymbol{M}\tilde{\boldsymbol{u}}/\Delta t^2 + \boldsymbol{C}\boldsymbol{u}_n/\Delta t$ (code: the `A` and `offset` built in `NonlinearDynamicAnalysis.solve`). Stationarity is $\boldsymbol{M}\boldsymbol{a}_{n+1} + \boldsymbol{C}\boldsymbol{v}_{n+1} + \boldsymbol{f}_{\text{int}} = \boldsymbol{f}_{\text{ext}} + \boldsymbol{f}_c$ with $\boldsymbol{v}_{n+1} = (\boldsymbol{u}-\boldsymbol{u}_n)/\Delta t$. Without contact the generalized-$\alpha$ scheme of [06](06_solvers_and_analysis_pipelines.md) is unchanged. **Why backward Euler:** for a block dropped on a plane (3×3×3 Tet4 NeoHookean, E = $10^4$ Pa, frictionless, undamped) Newmark $\beta=\tfrac14$ *gained* energy at impact (drift 970 %, 230 %, 120 %, 14 % for $\Delta t$ = 2e-3, 1e-3, 5e-4, 2.5e-4, whereas free fall without contact drifts by 3e-13: the known trapezoidal-rule instability with stiff contact, Laursen & Chawla 1997). Backward Euler never gains energy (`test_drop_on_plane_energy_never_increases`: largest per-step change −1.7e-2 $E_0$ at $\Delta t$ = 2e-3, −1.1e-3 $E_0$ at 5e-4) but it is **strongly dissipative**: impacts lose energy, and the loss shrinks only with $\Delta t$. An energy-consistent contact integrator (Laursen–Love velocity update, discrete-gradient barrier) is not implemented.

### 7.2 Newton iteration with CCD-limited energy line search

[`IncrementalPotentialSolver.solve`](../src/psierra/analysis/newton.py#L233), per iteration:

1. Assemble $\boldsymbol{g}$, $\boldsymbol{K}$. Solve $\boldsymbol{K}_{ff}\boldsymbol{d}_f = -\boldsymbol{g}_f - \boldsymbol{K}_{fp}\boldsymbol{d}_p$, where $\boldsymbol{d}_p = \boldsymbol{u}_p^{\text{target}} - \boldsymbol{u}_p$ is the prescribed increment still to apply. With contact, $\boldsymbol{K}$ first contains the **exact** contact Hessian $\nabla^2E_c$ (as $\boldsymbol{K}_{\text{int}}$ does; `compute_hessian(x, project=False)`, [`_solve_exact`](../src/psierra/analysis/newton.py)). If that solve fails or $\boldsymbol{g}_f^T\boldsymbol{d}_f \ge 0$, $\boldsymbol{K}$ is reassembled with the per-point projected contact Hessian of §3.4; predictor iterations use the projected matrix directly. Why: near $\hat d$ the term $b'\nabla^2 s$ ($b'<0$) makes $E_c$ concave in some directions, and the projection replaces that negative curvature by positive curvature, so the step is too short (example 0801, deformable floor, static gravity: $\boldsymbol{d}^T\boldsymbol{K}_{\text{proj}}\boldsymbol{d}$ = 5.95× the finite-difference curvature, linear convergence at rate 0.83, failed step; with the exact matrix every step converges in ≤ 9 iterations). Only descent along $\boldsymbol{d}$ is checked, not positive definiteness. `NewtonResult.hessian_history` records which matrix each iteration used; `NewtonSettings(exact_contact_hessian=False)` restores projected-only Newton. If the projected direction still has $\boldsymbol{g}^T\boldsymbol{d} \ge 0$, regularize $\boldsymbol{K}_{ff} + \tau\boldsymbol{I}$ ($\tau$ from $10^{-6}\max|\operatorname{diag}|$, ×10, up to 5 tries; [`_solve_descent`](../src/psierra/analysis/newton.py#L410)) before failing.
2. `contact.update_candidates(x, dx)` with the nodal motion of $\boldsymbol{d}$, so candidates cover every trial state.
3. $\alpha_0 = \min(1, \min_c \texttt{compute\_max\_step}(\boldsymbol{x},\mathrm{d}\boldsymbol{x}))$ (§4).
4. If prescribed values are still moving (predictor), take $\alpha_0$ (no Armijo: $\Pi$ is not a merit function while constraints move). Otherwise backtrack from $\alpha_0$ (factor ½) until $\Pi(\boldsymbol{u}+\alpha\boldsymbol{d}) \le \Pi(\boldsymbol{u}) + c_1\alpha\,\boldsymbol{g}^T\boldsymbol{d}$, $c_1 = 10^{-4}$ ([`_line_search`](../src/psierra/analysis/newton.py#L427)). Close to the solution the decrease of $\Pi$ is smaller than its roundoff. When a trial fails the Armijo test, that roundoff is therefore measured by evaluating $\Pi$ at four states moved by the rounding error of the nodal positions (`IncrementalPotential.measure_energy_roundoff`; it cannot be derived from $|\Pi|$, because element energies such as $\tfrac{\mu}{2}(I_1-3)$ are small differences of large terms). If the energy change is within it, the trial is accepted only if $\|\boldsymbol{g}_f(\boldsymbol{u}+\alpha\boldsymbol{d})\| \le (1 - c_1\alpha)\|\boldsymbol{g}_f(\boldsymbol{u})\|$. Domains without a strain energy (`Shell3Corotational`, `Viscoelastic`: `NotImplementedError`; `Tet4Fbar` has one since 2026-12-02) use residual backtracking $\|\boldsymbol{g}_f(\boldsymbol{u}+\alpha\boldsymbol{d})\| \le (1 - c_1\alpha)\|\boldsymbol{g}_f(\boldsymbol{u})\|$, which never accepts residual growth. The brain models (solid + `Shell3Corotational`) therefore use residual backtracking.
5. Converged when $\boldsymbol{d}_p = 0$, $\|\boldsymbol{g}_f\| \le tol_r\max(\|\boldsymbol{f}_{\text{ext}}\|,\|\boldsymbol{f}_{\text{int}}\|,\|\boldsymbol{f}_c\|,\|\boldsymbol{A}\boldsymbol{u}-\boldsymbol{A}\tilde{\boldsymbol{u}}\|)$ (norms over all DOFs; first-iteration residual included) **and** $\|\boldsymbol{d}\|_\infty \le tol_u\,\bar h$ ([`NewtonSettings`](../src/psierra/analysis/newton.py#L70) defaults: $10^{-6}$ each; the analyses pass their own `nr_tol` and `nr_displacement_tol`). A residual below the roundoff level $\varepsilon\,\|(|\boldsymbol{K}|\,(10^3|\boldsymbol{u}| + \max|\boldsymbol{x}|))_f\|$ (second term: force change when the nodal positions are rounded) also counts, but only if the remaining correction is negligible, $\|\boldsymbol{d}\|_\infty \le \max(tol_r\|\boldsymbol{u}\|_\infty, 10^3\varepsilon\max|\boldsymbol{x}|)$: a force at roundoff level can still bend a slender body.

> **Documented exception to the "no accepted residual growth" rule (user decision 2026-11-29).** In energy mode the acceptance test is the Armijo decrease of $\Pi$ **alone**, as in IPC, so an accepted step may increase $\|\boldsymbol{g}_f\|$ while $\Pi$ decreases. Measured by the tests: up to 1.13× for a block starting outside $\hat d$, 1.89× in a drop test, 1.92× for two blocks with the exact-first Newton matrix (one full step α = 1; the run then converges quadratically, user decision 2026-12-07), no case in the other benchmarks. $\Pi$ is the merit function being minimized and its decrease is guaranteed by the line search; the residual of Newton's method is not monotone for a nonconvex $\Pi$. This is to be revisited in a later development loop. Residual mode never accepts growth. `test_gate_no_accepted_non_predictor_step_grows_residual` asserts that every accepted energy step decreased $\Pi$ and that no residual growth occurs; the scenarios where growth does occur are recorded there as strict `xfail`s with the measured factors. A failed line search fails the step: the analysis restores the last accepted state (`test_failed_static_step_restores_last_accepted_state`) and may cut back.

Convergence behaviour: with the exact-first Newton matrix and the per-point projection as fallback, Newton converges quadratically on a block pressed on a plane (`test_quadratic_convergence_block_on_plane`); the slit-closure example 0802 converges in at most 13 iterations per step.

### 7.3 Multi-body systems

[`MultiBodySystem.add_contact`](../src/psierra/multibody/system.py#L228) registers a built `SurfaceContact` or `ObstacleContact` (it checks `n_dofs` against the system). The contact must already be on the global numbering: build each body's surface with `ContactSurface.from_domain(body, body_index=i, dof_offset=..., node_offset=...)`. Analyses use `system.contacts` when no `contact=` argument is given. There is no pair registry: topological exclusion and both surfaces' vertices live in one `SurfaceContact`.

### 7.4 Dynamic relaxation with contact (known limitation)

[`DynamicRelaxationAnalysis`](../src/psierra/analysis/dynamic_relaxation.py#L32) accepts contacts (force $-\nabla E_c$, each pseudo-step capped by `compute_max_step` with a velocity reset on a capped step, inadmissible states halved towards the last admissible one, Gerschgorin fictitious mass from $\boldsymbol{K}_{\text{int}} + \nabla^2E_c$ recomputed every pseudo-step in [`_compute_fictitious_diagonal_mass`](../src/psierra/analysis/dynamic_relaxation.py#L87)). **With barrier contact it does not converge** on a block pressed onto a plane: relative residual 3.7 and 35 for start gaps 0.03 and 0.08 after 6000 pseudo-steps, 71 and 2.0 after 20000, with no convergence trend and about half of the steps CCD-capped. Use `NonlinearStaticAnalysis` for static barrier contact. Dynamic relaxation of the *reduced* model with penalty contact does converge in the brain examples (§8).

---

## 8. Reduced contact model

### 8.1 Formulation ([`ReducedObstacleContact`](../src/psierra/hyperreduction/contact.py#L43))

The surface of the full-order body is reconstructed from the reduced coordinates and the full-order **penalty** obstacle potential is evaluated on it ([`reconstruct_surface_positions`](../src/psierra/hyperreduction/contact.py#L102)):

$$\boldsymbol{x}_s(\boldsymbol{u}_r) = \boldsymbol{X}_s + \boldsymbol{\Phi}_s\boldsymbol{u}_r + \boldsymbol{u}_{p,s},\qquad
\boldsymbol{f}_{r,c} = -\boldsymbol{\Phi}_s^T\nabla E(\boldsymbol{x}_s),\qquad
\boldsymbol{K}_{r,c} = \boldsymbol{\Phi}_s^T\,\nabla^2E(\boldsymbol{x}_s)\,\boldsymbol{\Phi}_s,$$

with $E = \tfrac12 k_n\sum A_i\langle-\phi_i\rangle^2$ (§5.2), $\boldsymbol{\Phi}_s$ the $3n_s\times r$ rows of the basis at the surface vertex DOFs, $\boldsymbol{u}_{p,s}$ the prescribed displacements there, $\boldsymbol{X}_s$ the reference surface positions ([`compute_reduced_forces_and_stiffness`](../src/psierra/hyperreduction/contact.py#L107)). **Rows of $\boldsymbol{\Phi}$ at prescribed DOFs are zeroed**: prescribed DOFs take $\boldsymbol{u}_p$ and no modal part (as in `model.reconstruct_displacement`), so the variations $\delta\boldsymbol{u} = \boldsymbol{\Phi}\delta\boldsymbol{u}_r$ vanish there and $\boldsymbol{f}_r$ does no work on constraints. The class holds a compact copy of the penalty `ObstacleContact` (shared obstacles, so `set_pose` moves both).

**Penalty only, and why.** A barrier needs a CCD-limited line search over the reconstructed surface; the reduced solvers (Galerkin Newton, [`HyperReducedStaticSolver`](../src/psierra/hyperreduction/static.py), explicit dynamic relaxation) do not have one, and a reduced state may place the reconstructed surface anywhere. The constructor rejects barrier potentials and friction. There are no multipliers and no contact damping.

**Dynamic-relaxation mass.** [`compute_stiffness_bound`](../src/psierra/hyperreduction/contact.py#L127) returns $\bar{\boldsymbol{K}} = k_n\sum_i A_i\,\boldsymbol{\Phi}_i^T\boldsymbol{\Phi}_i$, which dominates the reduced penalty stiffness because $\nabla\phi\nabla\phi^T \preceq \boldsymbol{I}$ ($|\nabla\phi|=1$; the $k_nA\langle-\phi\rangle\nabla^2\phi$ term is neglected, and `test_stiffness_bound_dominates_contact_stiffness` checks the dominance on its cases). The fictitious mass of reduced DR uses it.

**Tested properties** (`tests/test_hyperreduction_reduced_contact.py`): equals the projected full-order contact to round-off for six obstacle types, with prescribed values and shell DOFs (`test_matches_projected_full_order`); $\boldsymbol{K}_{r,c}$ symmetric PSD (`test_stiffness_symmetric_psd`); equals finite differences for flat obstacles and over-estimates for curved ones (the strict `xfail` of §5.2); evaluation is pure.

### 8.2 Training the contact-capable reduced model

Offline/online decoupling as in [08](08_model_order_reduction_pod_galerkin.md) and [09](09_energy_conserving_hyper_reduction_ecsw.md), with training data that is **physical contact**, never single-node point forces (these produce single-node spike modes):

- **Beam (0905):** 51 full-order penalty probe solves × 3 increments (153 snapshots, every 10 mm along the beam: a 30 mm grid left +13–15 % force error between training points). Basis = 13 POD modes + 6 contact compliance modes $\boldsymbol{K}_0^{-1}\boldsymbol{f}_c$ ([`EnrichedPODBasis`](../src/psierra/reduction/basis.py#L292)); cubature = contact-aware ECSW ([`ContactAwareECSWTrainingMatrix`](../src/psierra/hyperreduction/contact_ecsw.py#L158), [`ContactAwareECSWOptimizer`](../src/psierra/hyperreduction/contact_ecsw.py#L427), model [`ContactAwareHyperReducedModel`](../src/psierra/hyperreduction/contact_ecsw.py#L646)): 184 of 5400 elements. With 10 compliance modes the last were single-node spikes (peak/p99 7.1).
- **Brain (0906, 1102, 1104):** linear solves with distributed probe-sized Hertz pressure patches at 120 positions plus gravity/CSF poses. [`HertzPatchLoad`](../src/psierra/boundary/load.py#L511) ([`compute_nodal_pressures`](../src/psierra/boundary/load.py#L560), [`compute_force_vector`](../src/psierra/boundary/load.py#L572)) applies
  $$p(r) = p_0\sqrt{1 - r^2/a^2}\ (r<a),\quad p_0 = \frac{3F}{2\pi a^2},\quad \boldsymbol{t}(\boldsymbol{x}) = -p(r)\,\boldsymbol{n}(\boldsymbol{x})$$
  (Johnson, §4.2) on faces facing the probe within the axial band, with consistent linear-triangle nodal forces $F_i = -\boldsymbol{n}A(2p_i + p_j + p_k)/12$ scaled so the resultant along the push direction equals $F$ exactly. Patches of radius 6 and 8 mm are used; 4 mm patches (comparable to $\bar h = 3.6$ mm) produced single-node spike modes. POD is taken on **unit-norm snapshots** so gravity poses and probe patches weigh equally; POD with energy 0.999 (0.9999 adds a spike mode), $r = 100$ for the brain (a moving local indentation compresses poorly: 29 modes gave −31…+10 % force errors). ECSW (NNLS) over solid and shell elements on 30 representative snapshots, tolerance 0.01.
- **Mode spike check** ([`check_mode_spikes`](../examples/09_mor/0906_brain_hyperreduced_contact.py#L459)): a mode fails if its surface peak/99th-percentile amplitude exceeds 5 **and** the peak exceeds 2× its largest surface neighbour.

### 8.3 The 10 % full-order gate (measured)

Each reduced contact example is compared with a nonlinear full-order **penalty** probe solve at three untrained probe positions: peak displacement and total contact force must be within 10 %.

| Example | Model | Reduced model | Peak $|\boldsymbol{u}|$ error | Force error | Gate |
|---|---|---|---|---|---|
| [`0905`](../examples/09_mor/0905_beam_hyperreduced_contact.py) | 5400 Tet4 beam | 13 POD + 6 compliance modes, ECSW 184 elements | +2.1 / +1.6 / +0.5 % | +5.1 / +0.3 / +0.3 % | pass |
| [`0906`](../examples/09_mor/0906_brain_hyperreduced_contact.py) | brain 73k DOFs | r = 100, ECSW 690 elements (tol 0.02, 30 snapshots of equal weight) | −0.7 / +6.9 / −2.4 % | +3.6 / −4.2 / +1.3 % | pass |
| [`1102`](../examples/11_interactive/1102_brain.py) | same brain, 19 head poses | r = 100, ECSW 555 elements (tol 0.02, 30 snapshots of equal weight) | +6.5 / −1.2 / −0.6 % | −0.3 / +4.5 / +0.6 % | pass |
| [`1104`](../examples/11_interactive/1104_ctbrain.py) | ctbrain1, 182.5k DOFs | r = 120, 259 snapshots, ECSW 697 elements (tol 0.015, 30 snapshots of equal weight) | −0.1 / −0.1 / −2.2 % | +4.9 / +0.9 / +2.5 % | pass |

Failures on the way, kept here because they show what matters: 0906 with 40 patches / 29 modes / 25 elements gave peak +18/+24/−13 %, force −31/−14/+10 % (POD truncation, not the training data); 0906 with ECSW tolerance 0.02 (265 elements) gave peak +10/+10/+12 %, force −6/−5/−9 % (fail); **1104 with 20 ECSW snapshots (399 elements) gave peak +0.1/+14.6/+5.8 %, force −0.2/−2.4/−12.4 % (fail), and passes with 30 snapshots** (the default; do not reduce it to save time). **1104 with r = 100 and equal snapshot weights fails at every tolerance** (third position: about −11 % peak, +14 % force at 0.02–0.01). With all 274,894 elements (no ECSW) the same basis gives peak −5.8/−3.2/−7.4 %, force +6.1/+6.3/+7.2 %: the basis itself is too stiff, and the earlier pass at r = 100 with unscaled snapshots relied on ECSW errors of opposite sign. ECSW tolerance 0.005 exceeds the SciPy NNLS iteration limit in `ECSWOptimizer`. Full-order gate runs are expensive (1.5–1.8 h per position on ctbrain1; results cached).

Online behaviour on 2026-11-30, with the default skull stiffness (0906, 1102 and 1104 now use 10×, and 0906 and 1102 also back the skull on the outside, because the brain could pass through the bone in lateral poses) (0906 headless: 50/50 dynamic steps, 405 Newton iterations, maximum penalty penetration 2.98 mm; 1102: 49 of 50 load steps relaxed to $10^{-3}$ within 50 DR steps, one did not). **Not real time** (measured before the far-vertex skipping of Section 5.1 and the batched cubature kernels of [Chapter 09](09_energy_conserving_hyper_reduction_ecsw.md), Section 3; since then 1102 takes about 24 ms per relaxation iteration): a probe position costs about 450 ms (3 increments, ~10 Newton iterations each), dominated by the per-element Python loop of the ECSW evaluation (~8 ms per evaluation for 100–200 elements) and, at the time, a full-surface skull query for the brain (~150–230 ms, since removed by the far-vertex skipping of Section 5.1); the contact kernel itself is not the bottleneck. The brain examples offset the inner bone surface by 2.2 mm (mrbraintumor1: brain and skull overlap by up to 2.0 mm at 330 surface vertices, hence the penalty potential); ctbrain1 has no overlap (offset 0).

---

## 9. Verification and examples

### 9.1 Benchmarks in the library

[`HertzSphereContact`](../src/psierra/verification/hertz.py#L33) and [`HertzCylinderContact`](../src/psierra/verification/hertz.py#L195) hold the closed-form references (Johnson, *Contact Mechanics*, ch. 4; they moved out of the simulation package because they are reference data). For a rigid sphere, $E^* = [(1-\nu^2)/E]^{-1}$:

$$a = \Big(\frac{3FR^*}{4E^*}\Big)^{1/3},\quad \delta = \frac{a^2}{R^*},\quad F = \frac43 E^*\sqrt{R^*}\,\delta^{3/2},\quad p_0 = \frac{3F}{2\pi a^2},\quad p(r) = p_0\sqrt{1 - r^2/a^2}.$$

Implemented by [`HertzSphereContact.contact_radius`](../src/psierra/verification/hertz.py#L85) ($a$ from $F$), [`contact_radius_from_penetration`](../src/psierra/verification/hertz.py#L91) ($a=\sqrt{R^*\delta}$), [`penetration`](../src/psierra/verification/hertz.py#L97), [`force_from_penetration`](../src/psierra/verification/hertz.py#L104) and [`peak_pressure`](../src/psierra/verification/hertz.py#L110).

### 9.2 Examples and measured results

| Example | Setup | Result recorded in the contract / script |
|---|---|---|
| [`0801`](../examples/08_contact/0801_beam_floor_barrier.py) | silicone cantilever (E = 21 kPa, NeoHookean) sagging under gravity (static: ramped over 50 load steps; dynamic: backward Euler, 50 × 0.01 s) onto a rigid `MeshObstacle` floor or a deformable `SurfaceContact` floor, gap 30 mm; default contact parameters | 4 cases converge (2026-12-07, exact-first Newton matrix): total / max Newton iterations 199 / 10 (static rigid), 234 / 9 (static deformable; failed at step 12 with the projected matrix only), 192 / 11 (dynamic rigid), 226 / 16 (dynamic deformable); floor force 2.53–2.57e6 µN of 1.006e7 µN weight |
| [`0802`](../examples/08_contact/0802_cuboid_self_contact.py) | closing a 5 mm slit by displacement control (self-contact) | converges all 16 steps (≤ 13 iterations each); minimum distance stays > 0 |
| [`0803`](../examples/08_contact/0803_bunny_self_contact.py) | soft bunny sagging under gravity, backward Euler | converges 25/25 steps, 144 total iterations; needs $\rho_d = 0.08$ (a sliver face of altitude 0.87 × 0.1 $\bar h$ makes 0.1 not acceptable; the library warns at 0.1) |
| [`0804`](../examples/08_contact/0804_hertz_sphere_contact.py) | rigid sphere on a Tet10 quarter block vs Hertz; needs $\rho_d = 0.001$ (the barrier gap must be small against $\delta$) | tester benchmark, same mesh: force +14.2 / +7.0 / +4.9 %, radius +3.2 / +1.3 / +0.7 % at $\rho_d$ = 0.01 / 0.003 / 0.001 (same-mesh penalty limit F +3.8 %); a re-run of the script on 2026-12-02 (default Tet10, $\rho_d=0.001$, 20,577 DOFs): F = 3228 µN vs Hertz 3076.9 µN (**+4.91 %**), a = 1.007 mm vs 1.000 mm from $\delta$ (**+0.70 %**) and −0.89 % against $a(F_{FE})$, minimum sphere–surface distance 6.14e-4 mm < $\hat d$ = 6.56e-4 mm, 27 active vertices, 38 Newton iterations; Tet4 (`--order 1`) is about 25 % stiff in F |
| [`0805`](../examples/08_contact/0805_frictional_stick_slip.py) | block sliding to a stop on a plane, $\epsilon_v = 10^{-3}v_0$ | deceleration −0.12 % and stop time +0.26 % vs $a=-\mu g$ (contract); stopping distance about $v_0\Delta t/2$ short (backward Euler); after stopping the block recoils elastically about a fixed position |
| [`0806`](../examples/08_contact/0806_ironing_large_strain.py) | stiffer half-cylinder dragged over a softer slab, $\mu = 0.25$, `SurfaceContact` + lagged friction | converges 11/11 steps; mean $|F_x|/F_z = 0.238$ for $\mu = 0.25$, single sliding steps 0.19–0.28 (not exactly $\mu$: tilted normals on the curved interface, ploughing); friction work negative in every sliding step |

Friction and dynamics benchmarks (`tests/test_contact_solver_benchmarks.py`): incline sticks for $\tan\theta<\mu$ with creep within the §6 bound (θ = 20°, μ = 0.5: 2.4e-4 per step); slides with $a = 1.662$ against 1.609 analytical (3.3 %, θ = 35°); with smoothing $\epsilon_u = \epsilon_v\Delta t$, $a$ = 1.6077 / 1.6272 at $\Delta t$ = 2e-3 / 1e-3.

### 9.3 Limitations, stated plainly

- **0804 force error.** At the default setting the example reproduces the tester result (F +4.91 %, a +0.70 %; §9.2). With Tet4 (`--order 1`) the force from δ is +27 % (Tet4 is about 25 % stiff in this problem), so use Tet10 for the comparison. About 3.8 % of the +4.9 % is the discretization error of this mesh (same-mesh penalty limit), the rest is the barrier gap. The exported per-vertex "ContactPressure" is for visualization only (+7 % Tet4, +33 % Tet10 off Hertz in $p_0$) because barrier forces are lumped at vertices.
- **Barrier gap.** The barrier keeps a gap of order $\hat d$; Hertz agreement needs $\rho_d \to 0$. The library default $\rho_d = 0.1$ is for robustness, not for accuracy against analytical contact.
- **Not real time.** The reduced contact examples run at hundreds of ms per probe position (§8.3).
- **Dynamic relaxation with barrier contact does not converge** (§7.4).
- **Backward Euler is dissipative** (§7.1); energy-consistent contact time integration is not implemented.
- **Energy-only line-search acceptance** (§7.2) is a documented exception; accepted steps may raise the residual (up to 1.89× measured).
- **Improved max approximator** assumes an acceptable $\hat d$ (§3.3, not checked in general), has the open `xfail`s listed in §3.3–3.4 ($\alpha<1$ Hessian grouping; exact Hessian at exact feature ties; short-edge self-contact), and over-estimates in concave creases.
- **Friction:** stick creep, couple in angular momentum, world-frame slip for moving obstacles (§6). The reduced model has no friction.
- **Penalty Hessian for curved obstacles** over-estimates the curvature (§5.2).
- **Brain models** have no strain energy (`Shell3Corotational`), so full-order solves of those models use residual backtracking.

---

## 10. Computational and algorithmic notes

- **Vectorization.** All pair kernels, CCD and the broad phase operate on arrays of pairs; no Python loop over primitives. Surface weights use `np.bincount`; contact gradients `np.add.at`; Hessians COO to CSR with duplicate summation.
- **Sparsity of the contact Hessian.** Per-point blocks have $3m\times3m$ entries ($m$ = distinct vertices of the point's terms); only active pairs ($d<\hat d$) contribute.
- **Batched `eigh`.** PSD projection of per-point blocks and per-term friction blocks is done with `numpy.linalg.eigh` on stacked arrays.
- **Purity.** `compute_*` methods read the cached candidate set and do not mutate state, so the line search can evaluate many trial states for one candidate set.
- **GPU.** The code is NumPy-vectorized and array-API friendly but has no CuPy path.

---

## 11. Code map

| Concept | Formula | Source | Class / method |
|---|---|---|---|
| Surface, $A_v$, $A_e$, $\bar h$ | §2.1 | [`surface.py`](../src/psierra/contact/surface.py) | `ContactSurface.from_arrays`, `ContactSurface.from_domain` |
| Squared distance, derivatives | §2.2 | [`distance.py`](../src/psierra/contact/distance.py) | `PointTriangleDistance.compute`, `EdgeEdgeDistance.compute`, `PointEdgeDistance.compute`, `PointPointDistance.compute`, `_AffineBranchKernel.compute` |
| Edge–edge mollifier (unused by the model) | §2.2 | [`distance.py`](../src/psierra/contact/distance.py) | `EdgeEdgeMollifier.compute` |
| Broad phase | §2.3 | [`broadphase.py`](../src/psierra/contact/broadphase.py) | `SpatialHashBroadPhase.find_candidates` |
| Barrier $b, b', b''$ | §3.1 | [`barrier.py`](../src/psierra/contact/barrier.py) | `BarrierPotential.compute`, `BarrierPotential.compute_pair_energy`, `ScalarChainRule.compose` |
| Improved max energy, $\hat d$, $\kappa$ | §3.3 | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact.__init__`, `SurfaceContact.compute_energy`, `SurfaceContact.compute_gradient` |
| Candidate pairs, exclusion | §3.3 | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact.update_candidates` |
| Acceptable $\hat d$ warning | §3.3 | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact._check_acceptable_dhat` |
| Per-point PSD Hessian | §3.4 | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact.compute_hessian`, `SurfaceContact._point_projected_hessian`, `_Assembly.clamp_psd` |
| CCD | §4 | [`ccd.py`](../src/psierra/contact/ccd.py) | `ConservativeAdvancement.compute`, `SurfaceCCD`, `ObstacleCCD`, `SurfaceContact.compute_max_step` |
| Obstacles, `set_pose` | §5.1 | [`obstacle.py`](../src/psierra/contact/obstacle.py) | `Obstacle.set_pose`, `Obstacle.compute_signed_distance`, `PlaneObstacle`, `SphereObstacle`, `CapsuleObstacle`, `CylinderObstacle`, `MeshObstacle` |
| Barrier / penalty obstacle potentials | §5.2 | [`model.py`](../src/psierra/contact/model.py) | `ObstacleContact._vertex_terms`, `ObstacleContact.compute_energy`, `.compute_gradient`, `.compute_hessian` |
| Diagnostics | §5.3 | [`model.py`](../src/psierra/contact/model.py) | `ContactDiagnostics`, `SurfaceContact.compute_diagnostics`, `ObstacleContact.compute_diagnostics` |
| Smoothed Coulomb $f_0, f_1, f_2$ | §6 | [`friction.py`](../src/psierra/contact/friction.py) | `SmoothedCoulomb.compute` |
| Lagged friction $E_f$ | §6 | [`friction.py`](../src/psierra/contact/friction.py) | `LaggedFriction.compute_energy`, `.compute_gradient`, `.compute_hessian` |
| Lagged state, friction smoothing in dynamics | §6 | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact.update_lagged_state`, `ObstacleContact.update_lagged_state`, `set_time_step` |
| Incremental potential $\Pi$ | §7.1 | [`newton.py`](../src/psierra/analysis/newton.py) | `IncrementalPotential.compute_energy`, `.compute_gradient`, `.compute_hessian` |
| Newton step, energy line search, CCD cap | §7.2 | [`newton.py`](../src/psierra/analysis/newton.py) | `IncrementalPotentialSolver.solve`, `IncrementalPotentialSolver._line_search`, `IncrementalPotentialSolver._solve_descent` |
| Friction lagging loop | §6, §7.2 | [`newton.py`](../src/psierra/analysis/newton.py) | `IncrementalPotentialSolver.solve_lagged` |
| Backward Euler with contact | §7.1 | [`nonlinear_dynamic.py`](../src/psierra/analysis/nonlinear_dynamic.py) | `NonlinearDynamicAnalysis.solve` |
| Static contact | §7.1 | [`nonlinear_static.py`](../src/psierra/analysis/nonlinear_static.py) | `NonlinearStaticAnalysis.solve` |
| DR with contact | §7.4 | [`dynamic_relaxation.py`](../src/psierra/analysis/dynamic_relaxation.py) | `DynamicRelaxationAnalysis.solve`, `_compute_fictitious_diagonal_mass` |
| Contact registration | §7.3 | [`system.py`](../src/psierra/multibody/system.py) | `MultiBodySystem.add_contact` |
| Reduced contact | §8.1 | [`hyperreduction/contact.py`](../src/psierra/hyperreduction/contact.py) | `ReducedObstacleContact.reconstruct_surface_positions`, `.compute_reduced_forces_and_stiffness`, `.compute_stiffness_bound` |
| Contact-aware ECSW | §8.2 | [`contact_ecsw.py`](../src/psierra/hyperreduction/contact_ecsw.py) | `ContactAwareECSWTrainingMatrix`, `ContactAwareECSWOptimizer`, `ContactAwareHyperReducedModel` |
| Hertz training patch | §8.2 | [`load.py`](../src/psierra/boundary/load.py) | `HertzPatchLoad.compute_nodal_pressures`, `.compute_force_vector` |
| Hertz reference | §9.1 | [`hertz.py`](../src/psierra/verification/hertz.py) | `HertzSphereContact`, `HertzCylinderContact` |

---

## 12. Where to read further

- **M. Li, Z. Ferguson, T. Schneider, T. Langlois, D. Zorin, D. Panozzo, C. Jiang, D. M. Kaufman**, *Incremental Potential Contact: Intersection- and Inversion-free Large Deformation Dynamics*, ACM TOG 39(4), 2020: §4 (barrier, distances, area weights), §5 (lagged friction; barrier-aware projected Newton with CCD line search), supplementary material (distance branches, edge–edge mollifier).
- **M. Li, D. M. Kaufman, C. Jiang**, *Codimensional Incremental Potential Contact*, ACM TOG 40(4), 2021: §5 (additive CCD).
- **Li et al.**, *Convergent Incremental Potential Contact*, 2023 (as cited in the project contract; check the author list against the paper before citing externally): §4.1–4.3 (improved max approximator), §4.4 (acceptable $\hat d$, Def. 1), §4.5 (concave regions), §8.2 (Newmark oscillations), §9.2.1 (defect of direct summation).
- **P. Wriggers**, *Computational Contact Mechanics*, 2nd ed., Springer 2006: ch. 4 (continuum formulation, Signorini conditions), ch. 5 (friction), ch. 6 (penalty and barrier-type regularization, §6.2), ch. 10 (time integration with contact).
- **T. A. Laursen**, *Computational Contact and Impact Mechanics*, Springer 2002: chs. 2–3 (kinematics and constitutive laws), the chapters on dynamics and energy-momentum methods; **T. A. Laursen & V. Chawla**, IJNME 40 (1997) (energy consistency in impact).
- **K. L. Johnson**, *Contact Mechanics*, Cambridge 1985: ch. 4, §4.2 (Hertz, spheres), §4.3 (cylinders).
- **C. Ericson**, *Real-Time Collision Detection*, 2004: §5.1.5 and §5.1.9 (closest points), §7.1 (uniform grids). **J. A. Bærentzen & H. Aanæs**, IEEE TVCG 11(3), 2005 (signed distance with angle-weighted pseudonormals).
- **C. Farhat, T. Chapman, P. Avery**, *Structure-preserving, stability, and accuracy properties of the energy-conserving sampling and weighting (ECSW) method for the hyper reduction of nonlinear finite element dynamic models*, IJNME 102 (2015); **C. Farhat, P. Avery, T. Chapman, J. Cortial**, IJNME 98 (2014) (ECSW).
- **S. Volkwein**, *Proper Orthogonal Decomposition: Theory and Reduced-Order Modelling* (POD).
- **J. Nocedal & S. Wright**, *Numerical Optimization*, §3.1 (Armijo backtracking); **K. J. Bathe**, *Finite Element Procedures*, §8.4.
- Project contract with all measured results: [`.claude/memory/contracts/contact.md`](../.claude/memory/contracts/contact.md).

### Next Step in the Pedagogical Path
Return to the [documentation index](README.md).
