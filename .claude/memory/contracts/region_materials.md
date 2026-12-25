# Contract: One Material per Region

Status: **APPROVED** by the user on 2026-12-21 (decisions D1–D4, §7). Phase 1 was implemented on 2026-12-25; phases 2, 3 and 4 on the same day. D5 was settled on 2026-12-25 (§7).
Scope: `src/psierra/domain/`, `mesh/volumetric.py`, `element/tet4_fbar.py`, `hyperreduction/`, `inverse/stress_free.py`.

---

## 0. Goals and non-goals

**Goals**
1. A solid mesh with tagged regions (brain = 0, tumor = 1, from `GmshMesher(embedded_regions=True)`) uses a different material in each region.
2. Scripts with one material keep working unchanged, with identical results.
3. Every consumer of a `SolidDomain` (coupled shell, POD, DEIM, ECSW, stress-free, checkpoints) uses the right material, or raises. None falls back silently to one material.

**Non-goals**
- Different element types in one mesh. All regions share one formulation and order.
- Sliding or debonding interfaces. Regions share nodes, so displacement is continuous.
- Per-region shell materials, spatially graded properties, new batched kernels.
- ECSW for viscoelastic materials (training ignores history today, and still will).

---

## 1. Formulation

The body Ω₀ is the union of disjoint regions Ω_r with material energy Ψ_r and density ρ_r. The energy, force, tangent and mass are sums over regions:

Π_int(u) = Σ_r Σ_{e∈Ω_r} V_e Ψ_r(F_e),  f_int = Σ_r f_r,  K = Σ_r K_r,  M = Σ_r M_r(ρ_r)

At the interface the shared nodes make u continuous, and equilibrium makes the traction P·N continuous in the weak sense. Strain and the other stress components jump, so fields must not be averaged across it. Reference: Bathe, *Finite Element Procedures*, ch. 4 (compatibility and assembly).

### 1.1 F-bar averages inside each region
`Tet4Fbar` averages J over the elements around each node. With two materials J may jump at the interface, so the average is taken separately in each region:

J_node(a, r) = Σ_{e∈E_a∩Ω_r} (V_e/4) J_e / v0(a, r),  v0(a, r) = Σ_{e∈E_a∩Ω_r} V_e/4

J̄ then never couples two regions, and f_r and K_r can be assembled one region at a time by the existing formulas. The cost: elements at the interface have fewer neighbours to average with, so they may lock more. §5 test 7 measures this.

---

## 2. User interface

```python
mesh = GmshMesher(embedded_regions=True).generate(surface)   # cell_data["Region"]: 0 brain, 1 tumor
brain = NeoHookean(brain_params)
tumor = NeoHookean(tumor_params)
domain = SolidDomain(
    mesh,
    material={0: brain, 1: tumor},
    element={0: Tet4TotalLagrangian(brain), 1: Tet4TotalLagrangian(tumor)},
)
```

Same constructor as for one material, with a mapping (region tag → object) in place of each single object. The domain uses the given element objects as they are: no copies, no replaced materials. Each material appears twice, so the constructor checks that `element[tag].material is material[tag]` and raises otherwise (§4.3). With a single `Material` and `Element` the behaviour is exactly as today.

### 2.1 `VolumetricMesh`
```python
@property
def regions(self) -> np.ndarray: ...   # (n_elements,) int64 from cell_data["Region"]; zeros if absent
```
Tags already survive `copy`, `to_quadratic`, `to_linear`, `reorder_nodes` and `scale` (checked 2026-12-21); a test will keep it so.

### 2.2 `SolidDomain`
```python
def __init__(self, mesh: VolumetricMesh, material: Material | Mapping[int, Material],
             element: Element | Mapping[int, Element]) -> None: ...

@property
def materials(self) -> dict[int, Material]: ...   # region tag -> material, also for a single material
@property
def material(self) -> Material: ...               # ValueError if a mapping gave more than one region
@property
def element(self) -> Element: ...                 # same rule
@property
def dofs_per_node(self) -> int: ...               # always available

def element_at(self, elem_index: int) -> Element: ...   # element object, with its material, of one element
```
`material` and `element` become read-only (no code assigns them after construction).

Internally the domain keeps groups `(element, element_ids)`. A single material gives one group with every element, even on a tagged mesh. Each assembly loop runs over groups, then over the ids, and always passes the **global** element index.

---

## 3. Why this approach

| Option | Result |
|---|---|
| **One element object per region (chosen)** | Element and material kernels stay unchanged, except in `Tet4Fbar`. ECSW already batches by element object, so each region forms its own batch. |
| One composite material that selects by element index | Rejected: `compute_constitutive_matrix`, `mass_density` and `compute_strain_energy` take no element index, so every element class would change. |
| One body per region (`MultiBody`) | Rejected: the regions share nodes. |

---

## 4. Changes by file

| File | Change |
|---|---|
| `mesh/volumetric.py` | `regions` property |
| `domain/solid.py` | Groups; all assembly, mass, energy and stress loops; history (§4.1); `__repr__` lists each region with its material, element count and volume |
| `domain/coupled.py` | Solid K, M and tangent come from the `SolidDomain` methods, padded to the coupled size, instead of its own loops. Forward `set_time_step`, `commit_state`, `revert_state`, `has_material_history` and the history methods |
| `element/tet4_fbar.py` | Domain-level methods take `element_ids`; the cache covers that subset |
| `hyperreduction/ecsw.py`, `ecsw_model.py`, `contact_ecsw.py`, `deim_model.py` | `domain.element` → `element_at(e)` for each solid element; drop the `default_form` fallback, which would hide a missing element. Added in phase 3: `Tet4Fbar` raises `ValueError` (§4.3) |
| `inverse/stress_free.py` | Build the working domain with all regions (copies of each material and element, as for one material since 2026-12-25) |
| `contact/surface.py` | Use `domain.dofs_per_node` |
| `mesher/gmsh.py`, `docs/05`, PLAN | Remove the "one material" note; document §1 |

No change needed: gravity is computed from M, so it uses each ρ_r. POD uses the assembled matrices. Contact takes E_ref explicitly; use the modulus of the region that touches the obstacle (the brain).
The buoyancy shortcut that takes `solid_density` is valid for a single density only; with several densities, call it without that argument. Its docstring will say so.

### 4.1 History and checkpoints
- Each distinct material object is initialized, committed, reverted and reset once, even if two regions share it.
- Arrays stay indexed by global element (since 2026-12-25 by material point, e · points_per_element + q), so nothing is renumbered. Each viscoelastic region therefore stores rows it never uses.
- One material: checkpoint keys stay `Q`, `S0_prev`, so old files still load. Several: `region<tag>_Q`, and so on. A material shared by several regions is stored under its lowest tag. Missing or unknown region keys raise on load.
- Settled in phase 2: "one material" means one material *object*, so `{0: m, 1: m}` keeps the plain keys. Since 2026-12-25 every domain needs exactly the names it writes itself, so a checkpoint without history raises for any domain with a viscoelastic material, and one with history raises for an elastic domain. A refused checkpoint leaves the domain unchanged.

### 4.2 Existing bugs in the same code (fixed 2026-12-25)
Measured on a 48-element box on 2026-12-21. They affect single-material models too. The full suite passed with all three present; `tests/test_region_materials_phase1.py` now covers them.

| Bug | Evidence | Fix |
|---|---|---|
| `CoupledSolidShellDomain` with `Tet4Fbar`: the force uses F-bar, the tangent does not | Tangent vs finite difference: relative error 2.47 (3e-11 for the solid alone) | Reuse the `SolidDomain` tangent, and its linear stiffness, which had the same copied loop |
| `compute_element_stresses` with `Viscoelastic` uses the history of element 0 for all elements, and overwrites its trial state | 5 % error in the stress output. Found in phase 1: output is written after `commit_state`, so re-evaluating also relaxed the stress by one extra Δt (17 % in a test) | `Material.compute_stress(F, elem_index)`: uses the element's history, changes no state, and returns the stress of the last evaluation |
| `Tet4Fbar` keeps old geometry when `mesh.nodes` is replaced, as `StressFreeConfigurationSolver` does in each iteration | Stiffness 50 % wrong after scaling the nodes by 2 | Compare the node coordinates in the cache check |

`CoupledSolidShellDomain` also has no `set_time_step` or `commit_state`, so a viscoelastic core in it never receives a time step and responds elastically. The forwarding above fixes this.

### 4.3 Errors
| Input | Behaviour |
|---|---|
| A tag in the mesh has no material | `ValueError` listing the tags and their element counts |
| A material is given for a tag not in the mesh | `ValueError` (usually a typo, or a mesh made without `embedded_regions`) |
| Empty mapping, or non-integer tags | `ValueError` |
| `material` and `element` have different tags, or only one of them is a mapping | `ValueError` |
| `element[tag]` holds a different material object than `material[tag]` | `ValueError` naming the region |
| Regions use different element classes, or a different number of quadrature points | `ValueError` |
| Two regions share one element object | `ValueError`: `Tet4Fbar` caches data per region. Sharing a material is allowed |
| Single material on a tagged mesh | Allowed; `__repr__` shows that all regions share it |
| `ShellDomain` whose material has a history (added in phase 2 for the coupled domain, moved here the same day) | `ValueError`: shell elements keep no history. Before, the skin was silently elastic; with the forwarded time step, a material object shared with the solid would also have scaled the shell stiffness by η(Δt) |
| `Tet4Fbar` in ECSW, DEIM or their training (added in phase 3) | `ValueError`: J̄ couples neighbouring elements, which a reduced model does not evaluate. Before, it silently used the J̄ of the last full-order assembly (force 34 % off with every element at weight 1) |
| "Region" array with non-integer values | `ValueError` from `mesh.regions` |
| `domain.material` or `domain.element` with several regions | `ValueError` pointing to `materials` / `element_at` |

---

## 5. Verification targets

Written by the `tester` role, not by the author of the code.

1. **Same material in every region** equals the single-material K, M, f_int, tangent, energy and stresses to round-off, for every solid element except `Tet4Fbar` (§1.1 changes its averaging).
2. **Two-material bar in series**, ν = 0, uniform end traction t: end displacement = t (L₁/E₁ + L₂/E₂), exact for linear Tet4 to solver tolerance.
3. **Two-layer sphere** under external pressure p (core radius a, outer radius b): u = A₁r in the core, u = A₂r + B₂/r² outside, with A₁a = A₂a + B₂/a², 3K₁A₁ = 3K₂A₂ − 4G₂B₂/a³, 3K₂A₂ − 4G₂B₂/b³ = −p. The error must fall under refinement.
4. **Finite differences**: energy → force → tangent, relative error < 1e-5, with two hyperelastic materials, for TL, UL and F-bar.
5. **Mass and gravity**: total mass = Σ ρ_r V_r; total gravity force = g Σ ρ_r V_r.
6. **Order independence**: shuffling elements or renaming tags gives the same assembled matrices.
7. **F-bar**: changing the material of one region leaves the other region's J̄ and forces unchanged at fixed u; measure locking at the interface at ν = 0.499 against Tet10 and report it. Measured in phase 2 (cantilever, equal materials, compliance relative to a fine Tet10 mesh, 1 = no locking): averaging per region 0.80, over all elements 0.80, Tet4 0.24; one-cell checkerboard, the worst case, against Tet10 on the same mesh: 0.775 per region, 0.821 over all elements.
8. **History**: viscoelastic tumor in an elastic brain; two different Prony series; a shared material object; checkpoint and restart gives the same trajectory; an old single-material checkpoint loads.
9. **Reduced models**: ECSW with all elements at weight 1 and DEIM with all DOFs sampled both equal Φᵀf_int and ΦᵀKΦ, for solid and coupled domains.
10. **Coupled domain**: solid block equals the `SolidDomain` matrices; the solid block of the tangent matches finite differences to < 1e-5. With `Shell3Corotational` the full tangent is limited by the shell (0.7–1.7 % measured in phase 1), so the remaining error must equal that of the shell alone.
11. **Stress-free**: the working domain keeps every region.
12. **Regressions** for the three bugs in §4.2, each failing on the old code, and one test per row of §4.3.

---

## 6. Phases

1. **Fix the three bugs** (§4.2) with regression tests. Done 2026-12-25.
2. **Core**: `regions`, `SolidDomain`, `Tet4Fbar`, coupled domain, history. Tests 1–8, 10, 12. Done 2026-12-25.
3. **Reduced and inverse models**: ECSW, DEIM, contact-aware ECSW, stress-free. Tests 9, 11. Done 2026-12-25, together with the history of viscoelastic materials in `HyperReducedDynamicSolver`.
4. **Example and docs**: `0403_brain_tumor.py` (brain and tumor under gravity, compared with a homogeneous brain), `docs/05`.

Each phase ends with the full test suite. All single-material tests must pass unmodified, except any that rely on a bug in §4.2.

---

## 7. Decisions

D1–D4 approved on 2026-12-21.

| # | Question | Decision |
|---|---|---|
| D1 | Interface | `material={tag: material}, element={tag: element}` in the normal constructor. The user chose this over one placeholder element and over a separate `from_regions` constructor |
| D2 | F-bar at the interface | Average inside each region only |
| D3 | Single material on a tagged mesh | Allow it |
| D4 | The three bugs | Fix them first, as phase 1 |
| D5 | Tumor stiffness and density in example 0403 | **Settled 2026-12-25** by the user's rule: use the estimate of 10x the brain only if the literature agrees, otherwise the literature. It does not agree, so E_tumor = 3 E_brain (brain-shift models, e.g. SlicerCBM 2023; measured ratios 1.6–4.5, Chauvet et al. 2016), same ν, ρ = 1040e-6 g/mm³. Sources in the docstring of example 0403; the library has no default |
