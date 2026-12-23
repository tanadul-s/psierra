# Contract: Surface Cleaning before Meshing

Status: **APPROVED** by the user on 2026-12-21 (decisions S1–S4, §7). All four phases implemented 2026-12-22/23 (example 0107, `docs/13`).
Scope: new `src/psierra/mesher/clean.py` and `mesher/curvature.py`, changes to `mesher/gmsh.py` and `mesher/cad.py`.

---

## 0. Goals and non-goals

**Goals**
1. One call turns a raw segmentation surface into one that passes `SurfaceReport`, replacing the manual MeshLab work: `SurfaceCleaner` → `GmshMesher`.
2. The result says how far the surface moved. The class never returns a faulty surface as if it were clean.
3. The same input gives the same output (without the TetWild rescue).
4. Refinement of curved and sharp areas without placing points by hand.
5. Netgen optimization by default in `GmshMesher`, with a fallback.

**Non-goals**
- Separating overlapping organs (brain–skull clearance), booleans, the mesh manifest: separate plan items.
- Choosing which body to keep. A surface with several separate bodies is still refused by `GmshMesher`.
- Refining the interior only, away from the surface.

---

## 1. Pipeline

```
raw STL ─ clean ─ remesh ─ (refine) ─ check ─┬─ passed ──────────────> GmshMesher
                                   ▲         └─ faults ─ local repair ─┐
                                   └───────────────────────────────────┘  at most max_repairs times
```

1. **Clean** (pymeshlab): merge close vertices; remove duplicate, zero-area and folded triangles; remove T-vertices; repair non-manifold edges and vertices; close holes.
2. **Remesh**: isotropic explicit remeshing to edge length L (Botsch & Kobbelt 2004): split long edges, collapse short ones, swap, smooth, project back onto the input.
3. **Refine** (optional, §1.1).
4. **Check** with `SurfaceReport`.
5. **Local repair**: delete the intersecting and thin triangles with one ring of neighbours (only the faulty ones if the ring would cut a part in two), repeat step 1 (dropping fragments below 2 L² it breaks off), remesh only the patch within 2 L of the deleted triangles with 3 iterations (to L_r where §1.1 selects it), check again. Remeshing the whole surface again would move it a little with every repair, because remeshing projects onto the mesh it is given (CT skull: p99 1.6 mm with whole-surface repair, 0.80 mm with patch repair). This is the "delete by hand, close the hole" step.
6. Still faulty after `max_repairs`: raise `SurfaceCleaningError`. A rescue (§1.2) runs only if the caller asked for it.

### 1.1 Refinement from curvature
With n elements per full circle, an area of curvature κ needs edge length 2π / (n κ). Triangles whose nodes have

κ_max L > 2π / n,  κ_max = |H| + √(max(H² − K, 0))

(H mean, K Gaussian curvature) are selected on the remesh at L and remeshed with `refined_edge_length`, default L/2. The refined nodes must lie on the input, not on the coarse facets: the cleaned surface is remeshed to L_r and the unselected triangles are coarsened back to L (selected-only remeshing of the L mesh left the refined nodes exactly on its facets, median κR = 1.40 on a sphere). On a sharp edge the discrete curvature grows like 1/L, so sharp edges are selected too. H alone is not enough: on a cylinder of radius R it is 1/(2R), half of the curvature that matters.

n has the same meaning as gmsh's `Mesh.MeshSizeFromCurvature`, which `read_step` will expose for CAD files. gmsh uses the exact CAD curvature, so it does not refine sharp edges between flat faces.

### 1.2 Rescue
Both options replace the raw surface by a new closed one and then run steps 1–5 on it.

| `rescue` | Method | Good for | Limits |
|---|---|---|---|
| `"wrap"` | Alpha wrapping (`generate_alpha_wrap` in pymeshlab, from CGAL) | Dirty surfaces with small gaps; fast | Holes wider than `alpha` let the wrap enter the body. Moves the surface outward by `offset` |
| `"tetwild"` | Boundary of a `TetWildMesher` mesh | Large holes | Slow, not repeatable |

Both lose nested parts (tumor, cavities), so a rescue refuses a surface with more than one connected part. Rescue each part on its own.

TriWild is not an option: it triangulates line segments in a plane (Hu et al. 2019) and does not accept a 3D surface.

---

## 2. Interface

```python
result = SurfaceCleaner(edge_length=3.5).clean(Path("brain.stl"))
print(result)                                   # checks, repairs, distances
mesh = GmshMesher(embedded_regions=True).generate(result.surface)
```

```python
class SurfaceCleaner:
    def __init__(
        self,
        edge_length: float,                          # target L [L]
        embedded_regions: bool = False,              # accept nested parts, as in GmshMesher
        feature_angle: float | None = None,          # keep edges sharper than this [deg]; None keeps none
        elements_per_circle: int | None = None,      # §1.1; None: no refinement
        refined_edge_length: float | None = None,    # default edge_length / 2
        max_hole_edges: int = 100,                   # larger holes stay open
        max_repairs: int = 4,
        rescue: Literal["wrap", "tetwild"] | None = None,
    ) -> None: ...

    def clean(self, source: Path | str | pv.PolyData | SurfaceMesh) -> CleaningResult: ...

@dataclass(frozen=True)
class CleaningResult:
    surface: SurfaceMesh
    report: SurfaceReport          # always passed
    n_repairs: int
    rescue: str | None             # rescue actually used
    distance_median: float         # [L] between input and result, both directions
    distance_p99: float
    distance_max: float
    volume_change: float | None    # relative; None if the input was not closed

class SurfaceCleaningError(ValueError):
    surface: SurfaceMesh           # last state, to inspect in ParaView
    report: SurfaceReport
```

Lengths that depend on units are not library defaults: the merge distance is 0.01 L, a remeshing step may move the surface by at most 0.25 L, and for wrapping `alpha` = L and `offset` = 0.05 L.

Phase 2 (implemented 2026-12-22, `mesher/clean.py`) has the constructor without `elements_per_circle`, `refined_edge_length` and `rescue`; phase 3 adds them. Decisions made while implementing:
- Outer closed parts wound inward are flipped outward; nested parts keep their winding. `volume_change` compares |V|.
- Parts of the result are matched to the parts of the merged input by nearest nodes and keep the input order, so `GmshMesher` region numbers do not change.
- `max_hole_edges` is inclusive and counted right after hole closing, before remeshing changes the border (on the input, or after a repair deletion). A larger hole raises at once.
- Local repair also deletes triangles at non-manifold, misoriented and open edges (a hole within the limit that hole closing declined, e.g. because the fill would intersect).

Phase 3 (implemented 2026-12-23): curvature in `mesher/curvature.py` (`SurfaceCurvature`, Meyer et al. 2003 cotangent and angle-defect operators; open-edge nodes get 0). A triangle is refined if any of its nodes passes §1.1. Refinement runs after the uniform remesh and again after each repair remesh (the repair remesh at L coarsens refined areas). `SurfaceCleaner.compute_refined_triangles(surface)` exposes the selection. `refined_edge_length` without `elements_per_circle` is a `ValueError`. A rescue runs only after the normal path raises `SurfaceCleaningError`; distances are measured to the original input. A rescued body with mean thickness 3|V|/A < L is refused (§4). If cleaning fails on a `tetwild` surface, TetWild runs again, at most 3 times in total, with a `UserWarning` each time (user decision, 2026-12-23); `wrap` runs once.

### 2.1 `GmshMesher`
`optimize_netgen` changes its default from `False` to `True`. If Netgen raises, or no longer keeps the surface triangles, the HXT mesh copied before the optimization is returned (the mesh `optimize_netgen=False` gives), and a `UserWarning` says so. The check after Netgen covers the surface only, not inverted interior elements. If that fails too, `RuntimeError` as today.

### 2.2 `read_step`
New parameter `elements_per_circle: int | None = None`, passed to `Mesh.MeshSizeFromCurvature`.

---

## 3. Evidence (trial scripts, 2026-12-21; not tests)

Cleaning, L = 2 mm (lesion), 3.5 mm (brain), 3 mm (skulls). Quality is the worst tetrahedron after Netgen.

| Surface | Setting | Repairs | Result | Quality |
|---|---|---|---|---|
| MR brain with tumor, 193k triangles | features ≥ 30° kept | 0 | pass; moved p99 0.29, max 0.89 mm | 0.241 |
| MR skull, 452k | no features | 0 | pass; p99 0.41, max 3.55 mm | 0.183 |
| CT skull, 61k | no features | 2 | pass; before the repairs p99 1.61, max 5.29 mm | 0.111 |
| CT skull | features ≥ 30° kept | 3 | **fails**, 9 open edges | – |
| Lesion with holes and spikes added | features ≥ 30° kept | 2 | pass | 0.140 |

Rescue:

| Surface | `wrap` | `tetwild` |
|---|---|---|
| CT skull | pass, 7 s, p99 1.82, max 7.05 mm, quality 0.147, volume +5 % | 103 s for TetWild alone; rest not finished |
| MR skull | pass, 16 s, p99 0.53, max 4.43 mm, quality 0.212 | not tried |
| Lesion with holes | **fails**: the wrap enters through the holes (volume 901 instead of 14352 mm³) | pass, 5 s, quality 0.039 |
| MR brain with tumor | tumor lost | not tried; on nested spheres 1 of 3 parts is left |

- The damaged lesion no longer needs a rescue once local repair is used.
- Netgen vs regular optimization on the MR brain: worst quality 0.241 vs 0.156, mean 0.699 vs 0.599, 8 s vs 2 s.
- Remeshing gave the same nodes in two separate processes on one machine.
- `read_step` option on a block with a hole: 24 nodes around the hole at n = 24, 7 without.

### 3.1 pymeshlab pitfalls (measured)
- `meshing_close_holes(maxholesize=n)` closes holes with fewer than n edges, not at most n.
- **`selectedonly=True` stays on** for later remeshing calls in the same process, even on a new `MeshSet`: the next call with default arguments did nothing (5120 triangles kept instead of 680). Pass every remeshing argument explicitly, every time.
- A mesh from `current_mesh()` is only valid while its `MeshSet` exists. Using it later crashed Python. Copy the arrays out first.
- `adaptive=True` changed nothing in the trials. Do not use it for refinement.
- Default lengths are percentages of the bounding box. Always pass absolute lengths (`PureValue`) derived from L.

---

## 4. Errors

| Input | Behaviour |
|---|---|
| Non-positive or non-finite lengths, n < 3, `refined_edge_length` ≥ `edge_length` | `ValueError` |
| Volume mesh as input | `TypeError`, as in the meshers |
| Faults left after `max_repairs`, no rescue | `SurfaceCleaningError` with the last surface and report |
| Nested parts without `embedded_regions` | `SurfaceCleaningError`, saying which option to set |
| Rescue asked for, more than one connected part | `ValueError`: clean each part on its own |
| Rescued body with mean thickness 3\|V\|/A < L (a wrap that entered through holes leaves a shell) | `SurfaceCleaningError`; both failures in the message |
| Connected parts disappear or merge during cleaning | `SurfaceCleaningError` |
| Closed input, or one of its closed parts, whose volume |V| changes by more than 10 % | `UserWarning` |
| A separate open sheet (debris) | counts as a part; if cleaning removes or splits it, `SurfaceCleaningError` |

---

## 5. Verification targets

Written by the `tester` role.

1. **Clean input stays correct**: a sphere keeps its volume and radius within the error expected for L; the median edge length is within 10 % of L.
2. **Known damage** on a sphere, each alone and combined: hole, duplicate triangles, unmerged nodes, T-vertex, spike, crossing sheet (a flap connected to the sphere; a separate sheet is a part, §4). The result passes `SurfaceReport`, and the distance to the undamaged sphere is bounded.
3. **Failure is reported**: a hole larger than `max_hole_edges` raises with the last surface attached.
4. **Repeatable**: identical nodes in repeated runs and in a new process.
5. **No state between calls**: a run with refinement followed by a run without gives the same result as the second run alone (§3.1).
6. **Nested parts**: three nested spheres keep their count, winding and region order through `GmshMesher`.
7. **Refinement**: on spheres and cylinders the refined set matches κ L > 2π/n; a box is refined at its edges and not in the middle of its faces.
8. **Scale**: scaling the input and all lengths by 1000 scales the result.
9. **Distances** agree with a known offset between two spheres, in both directions.
10. **Rescue**: `wrap` repairs a surface with small gaps; the rescue refuses nested parts.
11. **Netgen fallback**: with Netgen forced to fail, the mesh equals the one with `optimize_netgen=False`, with a warning.
12. **Patient surfaces**: lesion and MR brain from raw STL to tetrahedra, both regions present.

The new tests should take under one minute in total with `-n auto`.

---

## 6. Phases

1. **`GmshMesher`** Netgen default and fallback, `read_step` option. Tests 11 and CAD.
2. **`SurfaceCleaner`** without refinement and rescue. Tests 1–6, 8, 9, 12.
3. **Refinement and rescue**. Tests 7, 10.
4. **Example `0107_surface_cleaning.py`** (raw STL → clean → gmsh → report) and docs.

Existing meshes in `data/` are not regenerated.

---

## 7. Decisions

Approved on 2026-12-21.

| # | Question | Decision |
|---|---|---|
| S1 | Sharp edges | Not kept by default. Keeping them kept 310 slivers on the CT skull and made repair fail. Set `feature_angle=30` for CAD-like shapes, whose edges are rounded otherwise |
| S2 | Rescue | Only on request, with `wrap` and `tetwild` as options |
| S3 | Faults left at the end | Raise an error, with the surface attached for inspection |
| S4 | Netgen | On by default; examples and tests that mesh with gmsh get slower by a few seconds |

pymeshlab is licensed under GPL-3, which matters if pSierra is distributed.

---

## 8. References

- Botsch & Kobbelt (2004), *A Remeshing Approach to Multiresolution Modeling* (isotropic explicit remeshing).
- Botsch et al. (2010), *Polygon Mesh Processing*, ch. 6 (remeshing) and ch. 8 (repair).
- Cignoni et al. (2008), *MeshLab: an Open-Source Mesh Processing Tool*.
- Portaneri et al. (2022), *Alpha Wrapping with an Offset*, ACM TOG 41(4).
- Hu et al. (2020), *Fast Tetrahedral Meshing in the Wild*, ACM TOG 39(4) (fTetWild).
- Hu et al. (2019), *TriWild: Robust Triangulation with Curve Constraints*, ACM TOG 38(4).
