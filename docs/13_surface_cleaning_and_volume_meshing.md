# 13. Surface Cleaning before Volume Meshing

Chapters 1–11 start from a mesh. This chapter explains where a mesh of a patient organ comes from: a raw triangulated segmentation surface (STL from 3D Slicer, marching cubes) is cleaned and remeshed by [`SurfaceCleaner`](../src/psierra/mesher/clean.py), checked by `SurfaceReport` (chapter 12, §2.1), and filled with tetrahedra by [`GmshMesher`](../src/psierra/mesher/gmsh.py). The chapter is preprocessing: it uses no finite element theory, only discrete differential geometry and mesh-processing algorithms, and it needs the surface checks of [chapter 12, §2.1](12_contact_mechanics_contracts_and_baselines.md) (open, non-manifold and misoriented edges, intersections, thin triangles, nested parts).

Contract: [`.claude/memory/contracts/surface_cleaning.md`](../.claude/memory/contracts/surface_cleaning.md). Example: [`0107_surface_cleaning.py`](../examples/01_basics/0107_surface_cleaning.py) (raw STL → `SurfaceCleaner` → `GmshMesher` → report).

---

## 1. Why a raw surface cannot be meshed directly

`GmshMesher` keeps the surface triangles as the boundary of the volume mesh, unchanged, and takes the size of the interior elements from them. Two consequences:

- Any fault of the surface must be removed first: a hole leaves no closed body, a self-intersection leaves no inside, a non-manifold edge has no outward side. `GmshMesher` refuses such a surface (chapter 12, §2.1).
- Any bad triangle of the surface becomes the face of a bad tetrahedron. A sliver on the surface cannot be repaired by the volume mesher, because the triangle may not move. The surface must therefore be uniform and well shaped before it is handed over.

A segmentation surface has all of these problems: stair-stepping from the voxel grid, duplicate and unmerged vertices, spikes, small holes, and triangle sizes that follow the voxels rather than the geometry. The workflow `SurfaceCleaner` replaces is the manual one (MeshLab: close holes, delete the intersecting triangles, remesh).

---

## 2. Pipeline

Implemented by [`SurfaceCleaner.clean`](../src/psierra/mesher/clean.py) (module docstring: steps 1–6).

```
raw surface ─ clean ─ remesh ─ (refine) ─ check ─┬─ passed ────────────────> result
                                   ▲             └─ faults ─ local repair ─┐
                                   └───────────────────────────────────────┘  at most max_repairs times
```

| Step | What | Why it exists | Code |
| :--- | :--- | :--- | :--- |
| 1 Clean | merge vertices closer than $0.01\,L$; remove duplicate, zero-area and folded triangles and T-vertices; repair non-manifold edges and vertices; close holes of at most `max_hole_edges` edges; orient each part coherently, outer parts outward | produce a manifold, closed, consistently wound surface, the precondition for everything after it | `SurfaceCleaner._merge`, `._clean` |
| 2 Remesh | isotropic explicit remeshing to edge length $L$ (§3) | uniform, well-shaped triangles, so the tetrahedra of `GmshMesher` are well shaped | `SurfaceCleaner._remesh` |
| 3 Refine (optional) | select the triangles at nodes with $\kappa L > 2\pi/n$ on the remesh at $L$, remesh the cleaned input to $L_r$ and coarsen the unselected triangles back to $L$ (§5.2) | resolve curved and sharp areas that edge length $L$ cannot represent | `SurfaceCleaner._refine`, `.compute_refined_triangles` |
| 4 Check | `SurfaceReport.from_surface` | the result is accepted only if it passes every check | `SurfaceReport` |
| 5 Local repair | delete faulty triangles with one ring of neighbours, close the hole, remesh only the patch within $2L$ of the deletion with 3 iterations (§6) | the automated form of "delete by hand, close the hole" | `SurfaceCleaner._delete_with_ring`, `._faulty_triangles` |
| 6 Rescue (optional) | replace the surface by a new closed one, then steps 1–5 (§7) | surfaces whose faults local repair cannot fix | `SurfaceCleaner._compute_rescue`, `._raise_if_shell` |

Further properties of the implementation:

- **Every length derives from $L$.** Merge distance $0.01\,L$; a remeshing step may move the surface by at most $0.25$ of its target length from the cleaned input (`maxsurfdist`); wrap $\alpha = L$ and offset $0.05\,L$. Library code is unit-agnostic (CLAUDE.md §2.3, §2.4 rule 4). Test: `test_scaling_input_and_edge_length_scales_the_result`.
- **The cleaner never returns a faulty surface.** If faults remain after `max_repairs` repairs it raises [`SurfaceCleaningError`](../src/psierra/mesher/clean.py), which carries the last `surface` and its `report` for inspection (ParaView). A hole with more than `max_hole_edges` edges raises at once. The edges of a hole are counted right after hole closing, before remeshing changes the border (`SurfaceCleaner._clean`; test `test_max_hole_edges_is_inclusive`).
- **Parts.** A surface can consist of several connected parts (brain and tumor). After cleaning, each part is matched to the input part that owns most of its nearest input nodes (k-d tree), and the parts keep the input order, so the `Region` numbers of `GmshMesher` do not change (`SurfaceCleaner._match_parts`; test `test_nested_spheres_keep_count_winding_order_and_regions`). Parts that disappear, merge or split raise `SurfaceCleaningError`. Nested parts need `embedded_regions=True`; they keep their winding, because geometry cannot tell a cavity wound the wrong way from an embedded region (chapter 12, §2.1).
- **Separate bodies** stay separate; `GmshMesher` refuses a surface with several bodies. The cleaner does not choose which body to keep.
- **Reproducibility.** The same input and pymeshlab version give the same nodes, in repeated runs and in a new process on one machine (`test_same_surface_in_repeated_runs_and_new_processes`). The TetWild rescue is not repeatable.

---

## 3. Isotropic explicit remeshing (step 2)

**Goal.** Replace the triangulation by one in which almost all edges have length $L$ and almost all vertices have valence 6, while the shape stays that of the input.

**Algorithm** (Botsch & Kobbelt 2004; Botsch et al. 2010, ch. 6). Repeat for a fixed number of iterations (10 for the first remesh, 3 after a local repair; `_REMESH_ITERATIONS`, `_REPAIR_ITERATIONS`). The filter can be restricted to a selection of triangles (`selectedonly`), which refinement and local repair use:

1. **Split** every edge longer than $\tfrac43 L$ at its midpoint.
2. **Collapse** every edge shorter than $\tfrac45 L$. In the paper a collapse is skipped if it would create an edge longer than $\tfrac43 L$, so the two thresholds cannot undo each other. (This is the paper's rule; it is performed inside pymeshlab/VCGlib and not tested here.)
3. **Swap** edges to bring vertex valences toward 6 (4 on a border): an edge is flipped if it lowers $\sum_v (\mathrm{valence}(v) - 6)^2$. A regular valence-6 triangulation is the one closest to equilateral triangles.
4. **Smooth tangentially**: move each vertex toward the centroid of its neighbours, but only in the tangent plane, so the vertex slides along the surface instead of shrinking it.
5. **Reproject** each vertex onto the input surface (closest point), which removes the drift that smoothing and splitting cause. pymeshlab additionally rejects any operation that would move the surface farther than `maxsurfdist` $= 0.25$ of the target length.

The aim of the algorithm is edge lengths in $[\tfrac45 L, \tfrac43 L]$ with the nodes on the input surface; the tests check the median edge length (within 10 % of $L$) and the distance bound, not every edge. The input *triangles* are replaced; only the nodes remain on it. Hence the distance between the surfaces is bounded by the sagitta of the new triangles: a triangle of circumradius $\rho$ with corners on a sphere of radius $R$ dips $s = R - \sqrt{R^2 - \rho^2} \approx \rho^2/(2R)$ inside it, used as the expected value in `tests/test_mesher_clean.py`.

**Sharp edges.** With `feature_angle=None` edges are not kept: remeshing rounds them. With `feature_angle` $=\varphi$ (pymeshlab `featuredeg`) edges whose faces meet at more than $\varphi$ are kept. Keeping them kept 310 slivers on a CT skull and made repair fail (contract decision S1), so the default keeps none; set `feature_angle=30` for CAD-like shapes.

**Acceleration.** The filters are C++ (VCGlib through pymeshlab, Cignoni et al. 2008). Each step starts from NumPy arrays in a new `MeshSet`, because pymeshlab keeps filter state between calls: `selectedonly=True` stays on for later remeshing calls even on a new `MeshSet`, and a mesh from `current_mesh()` is invalid once its `MeshSet` is gone (contract §3.1). Every remeshing argument is passed explicitly, every time, in absolute lengths (`PureValue`), and the arrays are copied out (`_mesh_set`, `_arrays`). Tests: `test_other_options_before_leave_no_state`, `test_refinement_leaves_no_state`.

---

## 4. Distances between input and result

Cleaning moves the surface, so `CleaningResult` reports by how much. For a surface $S$ (the triangles, not only the nodes):

$$d(\boldsymbol{x}, S) = \min_{\boldsymbol{y} \in S} \lVert \boldsymbol{x} - \boldsymbol{y} \rVert \quad [L]$$

The samples are the nodes $\mathcal{X}_{\text{in}}$ of the input (those used by a triangle) and $\mathcal{X}_{\text{out}}$ of the result:

$$\{ d(\boldsymbol{x}, S_{\text{out}}) : \boldsymbol{x} \in \mathcal{X}_{\text{in}} \} \cup \{ d(\boldsymbol{x}, S_{\text{in}}) : \boldsymbol{x} \in \mathcal{X}_{\text{out}} \}$$

and `distance_median`, `distance_p99`, `distance_max` are the median, 99th percentile and maximum of this union (both directions, so a lost spike and a bridged hole both show up). The volume change is

$$\Delta V = \frac{|V_{\text{result}}| - |V_{\text{input}}|}{|V_{\text{input}}|}, \qquad V = \tfrac16 \sum_f \boldsymbol{x}_0 \cdot (\boldsymbol{x}_1 \times \boldsymbol{x}_2),$$

and is `None` if the input is not closed and consistently wound. $|V|$ makes an input wound inward comparable. A change of more than 10 %, of the whole input or of one closed part, gives a `UserWarning`.

What the distances are, and are not:

- They are distances from *nodes* to the other *surface*. Points of the triangle interiors are not sampled, so the value is a sampled, not an exact, Hausdorff distance. The unsigned distance is computed by VTK's cell locator (`_distance_to`, `vtkImplicitPolyDataDistance`).
- A hole filled by the cleaner shows as a distance equal to the hole radius, since the fill is flat (`test_hole_fill_distance_is_the_hole_radius`). The values agree with an independent computation (`test_distances_agree_with_an_independent_computation`).
- With a rescue the distances are measured to the original input, not to the rescued surface.

---

## 5. Refinement from curvature (step 3)

### 5.1 Discrete curvature (`SurfaceCurvature`)

[`SurfaceCurvature.from_arrays`](../src/psierra/mesher/curvature.py) evaluates the operators of Meyer, Desbrun, Schröder & Barr (2003, §3.3–3.5, §4) at the nodes. With $\theta_j^f$ the angle of triangle $f$ at node $j$, and $\alpha_{ij}, \beta_{ij}$ the two angles opposite the edge $ij$:

| Quantity | Formula | Docstring symbol | Unit |
| :--- | :--- | :--- | :--- |
| mixed area | $A_i = \sum_{f \ni i} A_i^f$ (below) | `area` | $L^2$ |
| mean-curvature normal | $\mathbf{K}_i = \dfrac{1}{2A_i} \sum_{j} (\cot\alpha_{ij} + \cot\beta_{ij})(\boldsymbol{x}_i - \boldsymbol{x}_j) = 2 H_i \boldsymbol{n}_i$ | (vector $K_i$) | $1/L$ |
| mean curvature | $H_i = \tfrac12 \lVert \mathbf{K}_i \rVert$ | `mean` | $1/L$ |
| Gaussian curvature | $K_i = \dfrac{2\pi - \sum_f \theta_i^f}{A_i}$ | `gaussian` | $1/L^2$ |
| largest curvature | $\kappa_i = \lvert H_i \rvert + \sqrt{\max(H_i^2 - K_i, 0)}$ | `largest` | $1/L$ |

(The vector $\mathbf{K}_i$ is bold, written `**K**_i` in the docstring; the scalar $K_i$ is the Gaussian curvature.)

**Meaning.**
- The sum over edges is the cotangent Laplace–Beltrami operator: the discrete gradient of the surface area with respect to $\boldsymbol{x}_i$ is $\tfrac12\sum_j(\cot\alpha_{ij}+\cot\beta_{ij})(\boldsymbol{x}_i-\boldsymbol{x}_j)$, and the continuous identity $\Delta_S \boldsymbol{x} = 2H\boldsymbol{n}$ turns it into the mean curvature normal after division by the area $A_i$ of the node's cell.
- The angle defect is the discrete Gauss–Bonnet term: $\sum_i K_i A_i = 2\pi\chi$ for a closed mesh (checked, §9).
- The principal curvatures $\kappa_1, \kappa_2$ satisfy $H = (\kappa_1+\kappa_2)/2$ and $K = \kappa_1\kappa_2$, so $\kappa_{1,2} = H \pm \sqrt{H^2-K}$ and $\kappa = \max(|\kappa_1|, |\kappa_2|)$. Because $H$ is stored unsigned, the formula still gives $\max|\kappa_i|$: for $H<0$, $|H| + \sqrt{H^2-K}$ is the same number.

**Mixed area $A_i$** (Meyer §3.3). For a non-obtuse triangle, the Voronoi area of corner $i$,
$\tfrac18\big(\lVert\boldsymbol{x}_i-\boldsymbol{x}_j\rVert^2\cot\theta_k + \lVert\boldsymbol{x}_i-\boldsymbol{x}_k\rVert^2\cot\theta_j\big)$; for an obtuse triangle, half the triangle area at the obtuse corner and a quarter at the other two. These areas tile the surface (a node's cells sum to the polyhedral area).

**Cylinder.** On a cylinder of radius $R$ the principal curvatures are $1/R$ and $0$, so

$$H = \frac{1}{2R}, \qquad K = 0, \qquad \kappa = |H| + \sqrt{H^2} = \frac1R .$$

$H$ alone gives half of the curvature that matters; this is why the refinement criterion uses $\kappa$, not $H$. On a sphere $H = 1/R$, $K = 1/R^2$ and $\kappa = 1/R$. For a regular prism split into right triangles, the cotangent formula gives exactly $H = 1/(2R)$ at interior nodes for every number of sides (derivation in the docstring of `tests/test_mesher_curvature.py`).

**Sharp edges.** On a straight fold of exterior angle $\vartheta$ in a grid of spacing $h$, $K = 0$ and $H_i A_i = h\sin(\vartheta/2)$, so $\kappa = 2H \sim 2\sin(\vartheta/2)/h$: $\kappa$ grows like $1/h$, which is the "$\kappa \sim$ angle$/h$" of the docstring. For a 90° cube edge $\kappa h = \sqrt2$. With the criterion of §5.2 a sharp edge is therefore selected whenever $2\sin(\vartheta/2)\,L/h > 2\pi/n$, which at 90° and $h \approx L$ holds for $n > 4.4$, and is the intended behaviour (box test, §9); gmsh's exact CAD curvature, in contrast, does not refine sharp edges between flat faces (§5.3). Only the 90° cube edge is tested.

**Open edges.** Nodes on an open edge get $H = K = \kappa = 0$: the angle defect is not defined there.

**Acceleration.** All triangles are processed at once as `(F, 3, 3)` arrays; the per-node sums are `np.bincount` over the face list. No Python loop over nodes or faces.

### 5.2 Criterion

With $n$ elements per full circle, an area of curvature $\kappa$ looks locally like a circle of radius $1/\kappa$, whose circumference $2\pi/\kappa$ is to be divided into $n$ edges:

$$h = \frac{2\pi}{n\,\kappa} .$$

The current edge length $L$ is too coarse where $L > h$, that is where

$$\kappa L > \frac{2\pi}{n}, \qquad \kappa = |H| + \sqrt{\max(H^2 - K, 0)} .$$

(The chord of one edge is $2R\sin(\pi/n)$, shorter than the arc by a relative amount $\approx (\pi/n)^2/6$, about 1 % at $n = 12$; the criterion uses the arc.)

[`SurfaceCleaner.compute_refined_triangles`](../src/psierra/mesher/clean.py) returns the triangles with at least one node where this holds; `SurfaceCleaner._refine` then works in three moves (`refined_edge_length` $L_r$, default $L/2$, must be below $L$ and needs `elements_per_circle`; $n \ge 3$):

1. the selection is made on the **remesh at $L$**, so the curvature is measured at the scale $L$ and not on the noise of the input;
2. the cleaned *input* is remeshed to $L_r$, so refined nodes are projected onto the input and not onto the coarser facets of the remesh at $L$;
3. the triangles of that fine mesh outside the selection (matched by nearest centroid) are coarsened back to $L$ with a remesh restricted to them.

After a local repair the same selection is applied inside the repair patch only (§6).

Worked example (test `test_sphere_selection_matches_kappa_L_threshold`): a sphere of radius $R = 10$, $L = 1$, has $\kappa L = 0.1$. At $n = 12, 16$ ($2\pi/n = 0.52, 0.39$) nothing is selected; at $n = 48, 64$ ($0.131, 0.098$) everything is. Cylinder, $R = 5$, $L = 1$ (test `test_cylinder_selection_uses_largest_not_mean_curvature`): $\kappa L = 0.2$, $HL = 0.1$. With $n = 44$ ($2\pi/n = 0.143$) the lateral surface is selected, which $H$ alone would not do; with $n = 12$ only the sharp rims are selected.

### 5.3 Same $n$ in gmsh

[`read_step(..., elements_per_circle=n)`](../src/psierra/mesher/cad.py) passes $n$ to gmsh's `Mesh.MeshSizeFromCurvature`, which sets $h = 2\pi/(n\kappa)$ from the exact curvature of the CAD curves and faces, clipped to `[min_mesh_size, max_mesh_size]`. A hole of radius $R$ is then resolved by about $n$ edges (test `test_elements_per_circle_sets_the_edges_around_the_hole`). The two differ in one respect: gmsh uses the exact curvature of the CAD geometry, so a flat face has $\kappa=0$ and sharp edges between flat faces are *not* refined (test `test_flat_faces_are_not_refined_by_curvature`); `SurfaceCleaner` estimates $\kappa$ from the triangles, where a sharp edge has $\kappa \sim 1/h$ and is refined. The gmsh options are set for the call only and restored (`test_open_gmsh_session_keeps_options_and_model`).

### 5.4 Cost of refinement (measured)

The transition from $L$ to $L/2$ makes triangles of unequal size. On the raw MR brain with $n = 12$ the worst gmsh tetrahedron quality was 0.138 against 0.235 without refinement (189102 Tet4; moved p99 0.255 mm, max 0.629 mm; measurement after the projection fix, which had given 0.114 before it; not a guarantee and not a test). Refine only where the geometry needs it.

---

## 6. Local repair (step 5)

If `SurfaceReport` fails after steps 1–3, the cleaner removes the faulty region and lets the hole closer and the remesher rebuild it ([`SurfaceCleaner._faulty_triangles`](../src/psierra/mesher/clean.py), `._delete_with_ring`):

1. **Faulty triangles**: those the report lists as intersecting or thin, and those at a non-manifold, misoriented or open edge (an open edge borders a hole that hole closing declined, e.g. because the fill would intersect). Edges are looked up by the integer key $a N + b$ with $a<b$ and `np.isin`, all triangles at once.
2. **Ring**: every triangle that shares a *node* with a faulty triangle is deleted too (`np.isin(faces, faulty_nodes).any(axis=1)`). If deleting the ring would cut a part in two (a thin neck), only the faulty triangles are deleted.
3. Hole closing (step 1) fills the new hole. Then **only the patch** of triangles whose centroid lies within $2L$ of a deleted triangle (`SurfaceCleaner._near`) is remeshed, with 3 iterations at $L$, and to $L_r$ where the curvature selection applies. The rest of the surface does not move: remeshing projects onto the mesh it is given, so remeshing the whole surface again would move it away from the input a little with every repair.
4. After a repair pass, step 1 also drops parts with area below $2L^2$ (`_FRAGMENT_AREA_RATIO`) that have a triangle within $2L$ of the deleted ones: fragments of a few triangles that this repair broke off. Small parts elsewhere are left alone, so a repair cannot remove a part it did not touch, and an *input* part this small is still reported by `_match_parts` as disappeared (tests: `test_fragments_below_two_L_squared_are_dropped_after_repair`, `test_a_repair_elsewhere_does_not_remove_a_part_the_plain_run_keeps`, `test_small_input_part_still_raises_with_a_repair`). Some TetWild surfaces still cannot be repaired; the rescue then runs TetWild again (§7).
5. The `max_hole_edges` limit is applied to the hole the deletion created, counted before remeshing. If it is exceeded, `SurfaceCleaningError` says the repair opened the hole.

The loop stops with `SurfaceCleaningError` if `max_repairs` is used up, if no faulty triangle is left to delete (the remaining fault is not local), or if the only fault is nested parts without `embedded_regions` (`SurfaceCleaner._raise_if_unrepairable`). `n_repairs` in `CleaningResult` counts the repairs.

Measured (contract §3, trial scripts of 2026-12-21; `.claude/memory/archive/PLAN_LOOP3.md` for the implemented class): CT skull (61k triangles, $L=3$ mm), 2 repairs, p99 distance 0.80 mm and max 3.91 mm with patch-only repair (1.6 and 5.9 mm before it); a lesion with holes and spikes added, 2 repairs and no rescue needed. With features kept at 30° the same CT skull failed with 9 open edges.

---

## 7. Rescue and its limits (step 6)

A rescue runs only on request (`rescue="wrap"` or `"tetwild"`) and only after the normal path raised `SurfaceCleaningError`. It replaces the surface by a new closed one, then runs steps 1–5 on it. Both methods lose nested parts (tumor, cavities), so a rescue refuses an input with more than one connected part (`ValueError`; `test_rescue_refuses_nested_parts`). Rescue each part on its own.

| `rescue` | Method | Good for | Limits |
| :--- | :--- | :--- | :--- |
| `"wrap"` | alpha wrapping (`generate_alpha_wrap`, CGAL; Portaneri et al. 2022) with $\alpha = L$, offset $= 0.05\,L$ | dirty surfaces with small gaps; fast | holes wider than $\alpha$ let the wrap enter the body; moves the surface outward by the offset |
| `"tetwild"` | boundary of a [`TetWildMesher`](../src/psierra/mesher/tetwild.py) mesh with edge length $L$ (fTetWild; Hu et al. 2020) | large holes | slow; not repeatable |

**Alpha wrapping** (Portaneri et al. 2022). A ball of radius $\alpha$ is carved from the complement of the input offset by `offset`: the wrap is the boundary of the part of space the ball cannot reach. Gaps narrower than $\alpha$ cannot be passed by the ball, so they are bridged; the result is a closed, manifold surface by construction, within `offset` of the input.

**The wrap enters through wide holes.** If a hole is wider than $\alpha$, the ball passes through it and also carves the *inside* of the body. The input is an open surface, so there is no solid to stop it: the wrap then follows the input on both sides, and the result is a thin closed shell around the surface, of thickness of the order of the offset. This shell is a legal closed manifold, it passes every `SurfaceReport` check, and it lies within a small distance of the input, so the distance measures of §4 do not reveal it. Its volume is wrong: on the damaged lesion with three 6 mm holes, 514 mm³ instead of 14706 mm³ (measurement, PLAN.md / OPINION.md).

**Detecting it: mean thickness.** For a closed body of volume $V$ and area $A$, define

$$t = \frac{3|V|}{A} .$$

For a ball of radius $R$: $V=\tfrac43\pi R^3$, $A = 4\pi R^2$, so $t = R$. For a long tube of radius $r$ (caps neglected): $V = \pi r^2 \ell$, $A = 2\pi r \ell$, so $t = 1.5\,r$. For a thin shell of thickness $\delta$ around a surface of area $A_s$: $V \approx A_s\delta$, $A \approx 2A_s$, so $t \approx 1.5\,\delta$, of the order of the offset, far below $L$. A body that the volume mesher can fill with elements of size $L$ must have $t \gtrsim L$, so [`SurfaceCleaner._raise_if_shell`](../src/psierra/mesher/clean.py) raises `SurfaceCleaningError` if $t < L$, directly after the rescue and again after steps 1–5 (cleaning can itself fail on a shell first), with the message that the wrap probably entered through holes wider than $\alpha$ and `rescue='tetwild'` should be tried. The check applies to either rescue; the suggestion only appears for `"wrap"`. The first failure and the rescue failure are both in the message. Tests: `test_wrap_entering_a_wide_hole_raises_with_the_thickness` (one 4 mm radius hole on a sphere; thickness $< L$ and the shell volume $< 20$ % of the sphere's), `test_wrap_entering_wide_holes_never_returns` (six hole configurations), `test_wrap_rescues_narrow_slits`, `test_tetwild_rescues_wide_holes`.

The check is a heuristic with one threshold. It catches shells (and any body thinner than $L$, which `GmshMesher` could not resolve anyway); it does not prove the rescued body is the right one. Compare `volume_change`, which warns above 10 %.

**TetWild** (Hu et al. 2020) does not need a valid input: it builds a tetrahedral mesh from the "winding number" of the triangle soup and returns its boundary. It is robust to large holes, slow, and gives a different mesh on every run; `TetWildMesher` therefore breaks repeatability, and the cleaner says so in its limitations. If steps 1–5 fail on its surface, `SurfaceCleaner.clean` runs TetWild again, at most 3 times in total (`_TETWILD_ATTEMPTS`), with a `UserWarning` for each rejected surface; every attempt passes the same checks, and after the last one `SurfaceCleaningError` is raised. Measured on a sphere with three 5 mm holes under parallel load: the first attempt failed in 4 of 80 runs, and the second succeeded in all 3 runs that reached it (the other run hit a crash that is now fixed). Wrapping is not repeated. Tests: `test_tetwild_runs_again_after_a_bad_surface`, `test_rescue_raises_when_every_attempt_is_bad`. Quality of results (contract §3, measured): see §8.

**Not an option.** TriWild triangulates line segments in a plane (Hu et al. 2019) and does not accept a 3D surface.

---

## 8. Measured results on patient surfaces

These are measurements from trial scripts and from the implemented class on the project's data; they are **not guarantees** and are not checked by the test suite unless stated. Sources: contract §3 (trials, 2026-12-21), PLAN.md and OPINION.md (implemented class, 2026-12-22/23). "Quality" is the worst tetrahedron after Netgen.

| Surface | Setting | Repairs | Result | Quality |
| :--- | :--- | :--- | :--- | :--- |
| MR brain with tumor, 193k triangles, $L=3.5$ mm | features $\ge 30°$ kept | 0 | passes; moved p99 0.29, max 0.89 mm (trial); 6.5 s | 0.241 |
| MR skull, 452k, $L=3$ mm | no features | 0 | passes; p99 0.41, max 3.55 mm (trial), 0.33 mm p99 (class, PLAN_LOOP3.md) | 0.183 |
| CT skull, 61k, $L=3$ mm | no features | 2 | passes; p99 0.80, max 3.91 mm, volume −0.38 %, 92351 Tet4 (implemented class, patch-only repair; the trial before it: p99 1.61, max 5.29 mm) | 0.129 (trial: 0.111) |
| CT skull | features $\ge 30°$ kept | 3 | **fails**, 9 open edges | – |
| Lesion with holes and spikes added, $L=2$ mm | features $\ge 30°$ kept | 2 | passes | 0.140 |

| Surface | `wrap` | `tetwild` |
| :--- | :--- | :--- |
| CT skull | passes, 7 s, p99 1.82, max 7.05 mm, volume +5 % | 103 s for TetWild alone |
| MR skull | passes, 16 s, p99 0.53, max 4.43 mm | not tried |
| Lesion with holes | **fails**: the wrap enters through the holes (volume 901 instead of 14352 mm³ in the trial) | passes, 5 s, quality 0.039 |
| MR brain with tumor | tumor lost | not tried |

Other measurements: the Netgen optimizer on the MR brain gave worst quality 0.241 against 0.156 and mean quality 0.699 against 0.599, at 8 s against 2 s; refinement at $n=12$ gave worst quality 0.138 against 0.235 without it (§5.4).

What the test suite checks on patient surfaces: the raw lesion and the raw MR brain with tumor go through `SurfaceCleaner` and `GmshMesher` to positive-volume tetrahedra with both regions present and $p99 \le 0.25 L$ (`test_raw_lesion_to_tetrahedra`, `test_raw_brain_with_tumor_to_two_regions`, `test_raw_lesion_with_refinement_to_tetrahedra`). The CT and MR skulls and the numbers above are not part of the test suite.

---

## 9. What the tests check

Only the properties below have a test; everything else in this chapter is description of the algorithm or a measurement (CLAUDE.md §2.4 rule 1).

| Property | Test (`tests/`) |
| :--- | :--- |
| clean sphere keeps radius, volume (within the sagitta bound), median edge within 10 % of $L$, either winding | `test_mesher_clean.py::test_clean_sphere_keeps_radius_volume_and_edge_length`, `::test_inward_sphere_gives_the_same_surface_as_the_outward_one` |
| known damage (hole, duplicates, unmerged nodes, T-vertex, spike, crossing sheet) repaired, distance bounded | `::test_damaged_sphere_is_repaired_close_to_the_undamaged_one`, `::test_crossing_sheet_is_repaired_in_any_orientation` |
| failure reported with the last surface; `max_hole_edges` inclusive; `max_repairs=0` | `::test_hole_larger_than_max_hole_edges_raises_with_the_last_surface`, `::test_max_hole_edges_is_inclusive`, `::test_max_repairs_zero_raises_instead_of_repairing`, `::test_unrepairable_faults_other_than_holes_do_not_blame_max_hole_edges` |
| repeatable, no state between calls | `::test_same_surface_in_repeated_runs_and_new_processes`, `::test_other_options_before_leave_no_state`, `::test_refinement_is_repeatable`, `::test_refinement_leaves_no_state` |
| nested parts: count, winding, order, regions; refused without `embedded_regions` | `::test_nested_spheres_keep_count_winding_order_and_regions`, `::test_nested_parts_need_embedded_regions` |
| scale invariance | `::test_scaling_input_and_edge_length_scales_the_result` |
| distances and volume change | `::test_distances_agree_with_an_independent_computation`, `::test_hole_fill_distance_is_the_hole_radius`, `::test_large_volume_change_warns`, `::test_volume_lost_by_one_part_warns`, `::test_small_volume_change_does_not_warn`, `::test_vanishing_part_raises` |
| refinement set equals $\kappa L > 2\pi/n$; cylinder uses $\kappa$, not $H$; box refined at edges only; refined edges reach $L_r$; refinement stays on the input; runs after repairs | `::test_sphere_selection_matches_kappa_L_threshold`, `::test_sphere_above_threshold_is_refined_to_L_r`, `::test_cylinder_selection_uses_largest_not_mean_curvature`, `::test_cylinder_is_refined_where_selected`, `::test_box_is_refined_at_its_edges_and_not_in_its_faces`, `::test_refined_sphere_stays_on_the_input_surface`, `::test_refinement_runs_after_local_repairs` |
| rescue: wrap bridges narrow slits, wide holes raise with the thickness, TetWild closes wide holes, nested parts and several bodies refused, no rescue when cleaning succeeds | `::test_wrap_rescues_narrow_slits`, `::test_wrap_entering_a_wide_hole_raises_with_the_thickness`, `::test_wrap_entering_wide_holes_never_returns`, `::test_tetwild_rescues_wide_holes`, `::test_rescue_refuses_nested_parts`, `::test_rescue_refuses_two_separate_bodies`, `::test_rescue_is_not_used_when_cleaning_succeeds` |
| curvature of sphere, cylinder (exact, $\kappa=1/R$, $H=1/(2R)$), torus (quadratic convergence, $K<0$ inside), cube (flat faces, $\kappa h=\sqrt2$ on edges), Gauss–Bonnet, mixed areas tile the surface, scale and motion invariance, open edges give 0 | `test_mesher_curvature.py` (e.g. `::test_structured_cylinder_is_exact`, `::test_cube_flat_faces_edges_and_corners`, `::test_gauss_bonnet_and_mixed_areas_tile_the_surface`, `::test_open_edge_nodes_get_zero_and_interior_stays_correct`) |
| `read_step` with `elements_per_circle`: edges around a hole, flat faces not refined, clipping, options restored | `test_mesher_cad.py::test_elements_per_circle_sets_the_edges_around_the_hole`, `::test_flat_faces_are_not_refined_by_curvature`, `::test_curvature_sizes_are_clipped_by_min_and_max`, `::test_open_gmsh_session_keeps_options_and_model` |
| Netgen default, raised mean quality, fallback to the HXT mesh with one warning, region tags kept, `RuntimeError` if the HXT mesh is also wrong | `test_mesher_gmsh.py::test_netgen_improves_mean_quality`, `::test_netgen_runs_by_default_without_a_warning`, `::test_netgen_failure_gives_the_mesh_without_netgen`, `::test_netgen_that_changes_the_surface_gives_the_mesh_without_netgen`, `::test_fallback_keeps_the_region_tags`, `::test_runtime_error_when_the_mesh_without_netgen_also_changes_the_surface` |

**Not tested, stated plainly.**
- That a remeshed edge is always in $[\tfrac45 L, \tfrac43 L]$: only the median is tested (within 10–15 % of the target).
- That a local repair leaves the surface outside the $2L$ patch unchanged, and the thin-neck fallback of `_delete_with_ring`: described from the code (working tree of 2026-12-23), no test names them.
- That `distance_*` bounds the true Hausdorff distance: it is sampled at nodes.
- That `_raise_if_shell` catches every bad rescue: it tests one threshold on spheres with holes.
- The $\le 0.25$ target-length movement per remeshing step (measured from the surface the remesh is given) is a pymeshlab parameter, observed through `distance_p99 <= 0.25 L` on the lesion and the brain, not proven.
- Quality of the tetrahedra (§8) is a measurement, except that Netgen raises the mean quality on the lesion.
- Netgen: the check after the optimizer covers the surface triangles only; inverted interior elements are not checked (`GmshMesher.generate`).

---

## 10. Volume meshing (`GmshMesher`)

See [chapter 12, §2.1](12_contact_mechanics_contracts_and_baselines.md) for the check and for the fill: HXT (a parallel Delaunay method; Marot et al. 2019) with the surface triangles as fixed boundary, one thread, fixed seed. The Netgen optimizer is the default (`optimize_netgen=True`, contract decision S4): it swaps and smooths interior tetrahedra, which raised the mean quality of the lesion (test) and the worst and mean quality of the MR brain (measurement, §8), at a few times the run time. HXT ignores the option `Mesh.OptimizeNetgen`, so the optimizer is called directly. The HXT mesh is copied out first; if Netgen raises, or the optimized mesh no longer has the surface triangles as boundary, that mesh is returned with a `UserWarning`.

---

## 11. Code map

| Concept | Formula / rule | Source | Class / method |
| :--- | :--- | :--- | :--- |
| Pipeline, steps 1–6 | §2 | [`clean.py`](../src/psierra/mesher/clean.py) | `SurfaceCleaner.clean`, `._clean_and_repair` |
| Topological cleaning, hole limit | merge $0.01\,L$, holes $\le$ `max_hole_edges` | `clean.py` | `SurfaceCleaner._merge`, `._clean` |
| Isotropic remeshing | split $>\tfrac43L$, collapse $<\tfrac45L$, swap, smooth, reproject | `clean.py` | `SurfaceCleaner._remesh` |
| Refinement | $\kappa L > 2\pi/n$ | `clean.py` | `SurfaceCleaner.compute_refined_triangles`, `._select_refined`, `._refine` |
| Curvature | $H$, $K$, $\kappa$, $A_i$ (§5.1) | [`curvature.py`](../src/psierra/mesher/curvature.py) | `SurfaceCurvature.from_arrays` |
| Local repair | delete faulty triangles + one ring | `clean.py` | `SurfaceCleaner._faulty_triangles`, `._delete_with_ring`, `._raise_if_unrepairable` |
| Part matching | nearest input nodes vote | `clean.py` | `SurfaceCleaner._match_parts` |
| Rescue | alpha wrap, TetWild boundary | `clean.py` | `SurfaceCleaner._compute_rescue` |
| Shell detection | $t = 3\lvert V\rvert/A < L$ | `clean.py` | `SurfaceCleaner._raise_if_shell` |
| Distances | $d(\boldsymbol{x},S)$, median / p99 / max | `clean.py` | `CleaningResult`, `_distance_to` |
| Volume | $V=\tfrac16\sum_f \boldsymbol{x}_0\cdot(\boldsymbol{x}_1\times\boldsymbol{x}_2)$, $\Delta V$ | `clean.py` | `_signed_volume`, `CleaningResult.volume_change` |
| Failure | last surface and report attached | `clean.py` | `SurfaceCleaningError` |
| CAD sizing from curvature | $h = 2\pi/(n\kappa)$ | [`cad.py`](../src/psierra/mesher/cad.py) | `read_step(..., elements_per_circle)` |
| Tetrahedral fill, Netgen, fallback | §10 | [`gmsh.py`](../src/psierra/mesher/gmsh.py) | `GmshMesher.generate` |

---

## 12. Example walkthrough: `0107_surface_cleaning.py`

[`examples/01_basics/0107_surface_cleaning.py`](../examples/01_basics/0107_surface_cleaning.py) uses the six-stage standard adapted to meshing: `[1/6] Loading Raw Surfaces`, `[2/6] Checking the Raw Surfaces`, `[3/6] Configuring the Cleaner and the Mesher`, `[4/6] Cleaning the Surfaces`, `[5/6] Meshing the Volumes`, `[6/6] Verifying Results & State Export`. Default cases: the raw MR brain with tumor ($L = 3.5$ mm, `feature_angle=30`, `embedded_regions=True`) and the raw CT skull ($L = 3$ mm, no features). Run: `uv run python examples/01_basics/0107_surface_cleaning.py --output-dir <dir>` (about 30 s). Output below from one run (2026-12-23; timings are one machine, not a benchmark).

**Stage 2, what is wrong with the raw surfaces.** `SurfaceReport` on the raw files:

| Surface | Nodes / triangles | Mean edge | Faults |
| :--- | :--- | :--- | :--- |
| `brain.stl` | 96656 / 193304 | 0.959 mm | 1 thin triangle (0.093 $\bar h$) |
| `skull.stl` | 30550 / 61136 | 2.5 mm | 299 thin triangles (smallest 0.000982 $\bar h$) |

Only thin triangles are reported, so `GmshMesher` would accept the brain (thin triangles only warn), but the tetrahedra at those triangles would be poor, and the surface is far finer (0.96 mm) than the elements wanted (3.5 mm): 193k triangles would give a very large mesh. The skull has slivers of altitude $10^{-3}\bar h$ (chapter 12, §2.1: they limit `dhat_ratio` and element quality).

**Stages 3–4, cleaning.**

| Surface | Time | Triangles raw → clean | Repairs | Moved median / p99 / max (mm) | Volume change | Smallest altitude |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| brain | 6.9 s | 193304 → 12852 | 0 | 0.0453 / 0.29 / 0.784 | −0.14 % | 0.412 $\bar h$ |
| skull | 6.2 s | 61136 → 40892 | 2 | 0.00855 / 0.798 / 3.91 | −0.38 % | 0.13 $\bar h$ |

- *Convergence of the repair loop.* The brain passes after steps 1–3 (0 repairs); the skull needed two local repairs (the output does not say which faults they removed). Failure would raise `SurfaceCleaningError` with the last surface.
- *Reading the distances.* The median is far below $L$: most of the surface barely moves (it is projected back onto the input). The p99 of the brain (0.29 mm) is 0.08 $L$; the skull's p99 (0.80 mm) is 0.27 $L$, and its max (3.91 mm) is about $1.3L$: the repairs deleted and refilled patches around the faulty triangles, and the largest distances mark where the surface was rebuilt rather than projected. The volume change of well under 1 % shows that no large part of the body was lost. Neither value is a bound; see §4 for what the distance is.
- *Why the skull is slower to mesh well.* No features are kept (decision S1); the remaining quality is set by the segmentation.

**Stage 5, volume mesh** (HXT plus Netgen; 3.7 s and 5.6 s):

| Surface | Nodes | Tet4 | Region volumes (mm³) | Scaled Jacobian min / mean | All tets positive |
| :--- | :--- | :--- | :--- | :--- | :--- |
| brain | 18993 | 93490 | 1407424 (brain), 14355 (tumor) | 0.235 / 0.703 | yes |
| skull | 25988 | 92351 | 606514 | 0.129 / 0.606 | yes |

The brain mesh has two regions (`Region` 0 and 1), the tumor sharing nodes and triangles with the brain. The worst tetrahedron (scaled Jacobian 0.235 and 0.129) is far below the mean, as expected: a few tetrahedra at the surface limit the quality because the surface triangles may not move. These are the numbers of one run, not guarantees; the test suite checks that the raw lesion and brain give positive-volume tetrahedra with both regions (§8).

**Stage 6, export.** Cleaned surfaces as `.stl` and volume meshes as `.vtu` with the cell array `Region` for ParaView (threshold on `Region` to show the tumor).

**Exercises.** (1) Set `elements_per_circle=12` for the brain and compare the Tet4 count (189102 in the developer's run) and the worst quality (0.138). (2) Remove `feature_angle` for the brain and look at the sharp ridges.

---

## 13. References

- **M. Botsch, L. Kobbelt, M. Pauly, P. Alliez, B. Lévy**, *Polygon Mesh Processing*, A K Peters 2010: ch. 3 (discrete differential geometry, curvature), ch. 6 (remeshing), ch. 8 (mesh repair).
- **M. Botsch & L. Kobbelt**, *A Remeshing Approach to Multiresolution Modeling*, Symposium on Geometry Processing 2004: the incremental isotropic remeshing algorithm (split, collapse, flip, tangential smoothing, projection).
- **M. Meyer, M. Desbrun, P. Schröder, A. H. Barr**, *Discrete Differential-Geometry Operators for Triangulated 2-Manifolds*, Visualization and Mathematics III, 2003: §3 (mixed Voronoi area, cotangent mean-curvature normal, angle-defect Gaussian curvature), §4 (principal curvatures).
- **P. Cignoni, M. Callieri, M. Corsini, M. Dellepiane, F. Ganovelli, G. Ranzuglia**, *MeshLab: an Open-Source Mesh Processing Tool*, Eurographics Italian Chapter Conference 2008 (the filters behind pymeshlab).
- **C. Portaneri, M. Rouxel-Labbé, M. Hemmer, D. Cohen-Steiner, P. Alliez**, *Alpha Wrapping with an Offset*, ACM TOG 41(4), 2022.
- **Y. Hu, T. Schneider, B. Wang, D. Zorin, D. Panozzo**, *Fast Tetrahedral Meshing in the Wild*, ACM TOG 39(4), 2020 (fTetWild).
- **Y. Hu, T. Schneider, X. Gao, Q. Zhou, A. Jacobson, D. Zorin, D. Panozzo**, *TriWild: Robust Triangulation with Curve Constraints*, ACM TOG 38(4), 2019 (why it is not an option).
- **C. Geuzaine & J.-F. Remacle**, *Gmsh: a 3-D finite element mesh generator with built-in pre- and post-processing facilities*, IJNME 79(11), 2009; gmsh reference manual, "Mesh element sizes" (sizes from curvature).
- **C. Marot, J. Pellerin, J.-F. Remacle**, *One machine, one minute, three billion tetrahedra*, IJNME 117(9), 2019 (HXT).
- **M. P. do Carmo**, *Differential Geometry of Curves and Surfaces*, §3-3 (curvatures of the torus, used as test values).

### Next Step in the Pedagogical Path
Return to the [documentation index](README.md).
