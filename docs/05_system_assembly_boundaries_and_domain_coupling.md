# 05. System Assembly, Boundary Conditions & Monolithic Domain Coupling

This document details global finite element system assembly using sparse Coordinate (COO) representations, Dirichlet constraint condensation, body load integration, and the **monolithic kinematic coupling of multi-domain continua and structural shells** (`CoupledSolidShellDomain`) in `pSierra`.

---

## 1. Global Assembly via Sparse Triplet Form (COO)

In a 3D continuum mesh with $N_{\text{nodes}}$ nodes and $N_{\text{elems}}$ elements, the total number of degrees of freedom is $N_{\text{dofs}} = 3 N_{\text{nodes}}$ (or $6 N_{\text{nodes}}$ for shells). Storing the global stiffness matrix as a dense $N_{\text{dofs}} \times N_{\text{dofs}}$ array requires $\mathcal{O}(N_{\text{dofs}}^2)$ memory, which quickly becomes intractable (e.g., $10^5$ DOFs requires $\approx 80 \text{ GB}$ of RAM).

Because each element only connects a small local subset of nodes, $\boldsymbol{K}$ and $\boldsymbol{M}$ are **extremely sparse** ($>99.5\%$ zeros).

### 1.1 The Scatter-Add Assembly Loop
Let $\mathcal{I}_e$ denote the global degree-of-freedom indices for element $e$. The global stiffness matrix is the direct Boolean summation of local element contributions:
$$\boldsymbol{K} = \sum_{e=1}^{N_{\text{elems}}} \boldsymbol{L}_e^T \boldsymbol{k}_e \boldsymbol{L}_e$$
where $\boldsymbol{L}_e$ is the Boolean element connectivity gather matrix.

In `pSierra`, instead of modifying sparse structures in place, we collect index triplets:
- `rows`: Array of row indices ($i \in \mathcal{I}_e$).
- `cols`: Array of column indices ($j \in \mathcal{I}_e$).
- `data`: Array of local matrix entries ($\boldsymbol{k}_e[i_{\text{loc}}, j_{\text{loc}}]$).

```mermaid
flowchart LR
    ElemK["Element k_e<br/>Dense Array"]
    COO["Coordinate Triplets<br/>(rows, cols, data)"]
    CSR["Compressed Sparse Row (CSR)<br/>scipy.sparse.csr_matrix"]
    LU["Sparse Direct Solver<br/>DirectSolver.solve(K_ff, f)"]

    ElemK -- "Mesh Topology Mapping" --> COO
    COO -- "Duplicate Summation" --> CSR
    CSR -- "Slicing [free_dofs]" --> LU
```

### 1.2 From Triplets to Compressed Sparse Row (CSR)
Once all element contributions are collected into flat 1D arrays, [`assemble_sparse_matrix`](../src/psierra/utility/assembly.py) builds a `scipy.sparse.coo_matrix` and converts it to **Compressed Sparse Row (`csr_matrix`)**:
```python
coo = spsp.coo_matrix((data, (rows, cols)), shape=(total_dofs, total_dofs))
K = coo.tocsr()
```
The conversion sums the overlapping contributions of elements that share nodes. `rows` and `cols` depend only on the connectivity, so each domain computes them once. The solvers slice the free DOFs and pass that block to `DirectSolver` ([Chapter 06, §1.4](06_solvers_and_analysis_pipelines.md)).

#### Physical Meaning of Global Matrix Assembly (Newton's Third Law)
- **Cancellation of Internal Interface Tractions**: Consider two adjacent tetrahedral elements sharing a triangular facet. By Newton's Third Law (action and reaction), the internal stress traction that Element 1 exerts across the facet onto Element 2 is equal in magnitude and opposite in direction to the traction that Element 2 exerts on Element 1:
  $$\boldsymbol{t}_{1 \to 2} + \boldsymbol{t}_{2 \to 1} = \boldsymbol{0}$$
- When we sum the element equations at a shared global node ($\sum_e \boldsymbol{L}_e^T \boldsymbol{k}_e \boldsymbol{L}_e$), **all internal interface forces cancel out identically**. What remains at each node is purely the net resistance of the continuum resisting the external applied loads.
- **Topological Kinematic Continuity**: Matrix assembly enforces $C^0$ displacement continuity across element facets: adjacent elements share the same nodal coordinates and cannot rip apart or overlap during deformation.

### 1.3 Several Materials: One per Region
A body can consist of disjoint regions $\Omega_r$ (brain and tumor), each with its own energy $\Psi_r$ and density $\rho_r$. The integrals split into sums over regions, so the assembly loop above only needs the right material for each element:
$$\Pi_{int}(\boldsymbol{u}) = \sum_r \sum_{e \in \Omega_r} V_e \Psi_r(\boldsymbol{F}_e), \qquad \boldsymbol{f}_{int} = \sum_r \boldsymbol{f}_r, \qquad \boldsymbol{K} = \sum_r \boldsymbol{K}_r, \qquad \boldsymbol{M} = \sum_r \boldsymbol{M}_r(\rho_r)$$

The region tag of each element is [`VolumetricMesh.regions`](../src/psierra/mesh/volumetric.py), read from the cell array `Region` that `GmshMesher(embedded_regions=True)` writes. [`SolidDomain`](../src/psierra/domain/solid.py) takes one material and one element object per tag:
```python
domain = SolidDomain(
    mesh,
    material={0: brain, 1: tumor},
    element={0: Tet4TotalLagrangian(brain), 1: Tet4TotalLagrangian(tumor)},
)
```
All regions use the same element class. A tag without a material, a material without a tag, or an element created with another material raises `ValueError`. `domain.materials` gives the material of each region and `domain.element_at(e)` the element object of one element. `domain.copy()` returns an independent domain at rest with all regions.

The reduced models (ECSW, DEIM, [Chapter 09, §1.2](09_energy_conserving_hyper_reduction_ecsw.md)) and the stress-free solver ([Chapter 10, §3.2](10_inverse_fem_and_parameter_identification.md)) accept such a domain unchanged.

Example: [`0403_brain_tumor.py`](../examples/04_nonlinear_static/0403_brain_tumor.py) meshes a segmented brain with its tumor, gives the tumor its own stiffness, and compares the result with a homogeneous brain on the same mesh (setup and results in [Chapter 07, §2.8](07_simulation_tutorials_and_verification.md)).

#### Physical Meaning of the Interface
- Regions share the nodes of their interface: the displacement is continuous, and no sliding or debonding is possible.
- Equilibrium makes the traction $\boldsymbol{P}\boldsymbol{N}$ continuous in the weak sense. Strain and the other stress components **jump**, so do not average cell stresses to the nodes across an interface (`smooth_to_nodes=True` does).
- Gravity uses $\boldsymbol{M}$ (§3.2), hence each region's own density. Pass `solid_density` to `BuoyancyLoad` only if the whole body has that density.
- `Tet4Fbar` averages $J$ inside each region only ([Chapter 11, §2](11_biomechanical_continua_and_dynamic_relaxation.md)).

### 1.4 Evaluating the Elements in Blocks
The sum of §1.1 has two parts: evaluating $\boldsymbol{k}_e$ and $\boldsymbol{f}_e$, and adding them at the global DOFs. The formulas are the same for every element; only the numbers differ. A Python loop over the elements therefore spends most of its time on interpreter overhead, not on arithmetic. On a brain with 90 586 `Tet4` elements it cost more than the linear solver.

`pSierra` instead gathers $p$ elements into stacked arrays, for example $\boldsymbol{F}$ with shape $(p, 3, 3)$, and evaluates each formula once for the whole stack:
$$\underbrace{\boldsymbol{X}_e,\ \boldsymbol{u}_e = \boldsymbol{L}_e \boldsymbol{u}}_{\text{gather, }(p,\,4,\,3)} \;\to\; \underbrace{V_e,\ \boldsymbol{H}_e}_{\text{reference}} \;\to\; \underbrace{\boldsymbol{F}_e,\ \boldsymbol{S}_e,\ \boldsymbol{C}_e}_{\text{material}} \;\to\; \underbrace{\boldsymbol{f}_e\ (p,\,12),\ \boldsymbol{k}_e\ (p,\,12,\,12)}_{\text{element}} \;\to\; \underbrace{\sum_e \boldsymbol{L}_e^T(\cdot)}_{\text{scatter}}$$

The element formulas are in [Chapter 02, §5](02_solid_continua_linear_tet4.md).

**Blocks.** A domain takes 1024 elements at a time (`_BLOCK_SIZE` in [`solid.py`](../src/psierra/domain/solid.py)), so that the temporary arrays stay in the CPU cache. All tangents of the brain took 151 ms in blocks and 240 ms in one piece. Each region (§1.3) is split into its own blocks, because a block uses one material.

**Which evaluation uses which kernel.** Each quantity has its own kernel, so a force evaluation does not build tangents:

| Domain method | Batched kernel | Elements that have it |
| :--- | :--- | :--- |
| `assemble_internal_force_vector` | `compute_batch_forces` | `Tet4TotalLagrangian`, `Tet4Linear` |
| `assemble_tangent_stiffness_matrix` | `compute_batch_forces_and_tangents` | the same, and `Shell3Corotational` (also for its force) |
| `compute_strain_energy` | `compute_batch_strain_energies` | `Tet4TotalLagrangian`, `Tet4Linear` |
| `assemble_stiffness_matrix` | `compute_batch_linear_stiffness_matrices` | `Tet4` and `Shell3` elements, except `Tet4Fbar` |
| `assemble_mass_matrix` | `compute_batch_mass_matrices` | `Tet4` elements |
| `SolidDomain.compute_element_stresses` | `compute_batch_reference`, material `compute_batch_output_stresses` | `Tet4` elements; `Tet10` loops only over its gradients |

All other elements are evaluated one by one, with the same results. `Tet4Fbar` couples neighbouring elements and has its own assembly ([Chapter 11, §4](11_biomechanical_continua_and_dynamic_relaxation.md)).

**Materials.** `NeoHookean`, `Hookean` and `Viscoelastic` evaluate all points at once. The other laws use the default of [`Material`](../src/psierra/material/base.py), which loops over the points; the element part is still batched.

**A batched kernel must belong to the same formula.** It is a second implementation of an element kernel. A subclass that changes only the element kernel would inherit the batched kernel of its parent and silently get the wrong physics. [`has_batch_kernel`](../src/psierra/element/base.py) therefore compares which class provides each of the two, and falls back to the loop if they do not match. Materials are protected in the same way (`Material.__init_subclass__`).

**What the method must respect**
- *Geometry*: $V_e$ and $\boldsymbol{H}_e$ are recomputed in every evaluation (about 10 ms for the brain). Nothing is cached, so replacing `mesh.nodes` cannot leave old geometry behind.
- *History*: a force evaluation writes the trial history of a viscoelastic material, which `commit_state` accepts. Stress output uses a separate method, `compute_batch_output_stresses`, which changes no state.
- *Inversion*: if one element of a block has $\det \boldsymbol{F} \le 0$, the evaluation raises `ValueError` before the history of that block is written. Stress output reports such elements as zero instead.
- *Round-off*: the order of the operations differs from the loop, so results agree to round-off, not bit by bit.

**Measured** (brain, 18 397 nodes, 90 586 `Tet4TotalLagrangian`, December 2026):

| Evaluation | Loop | Blocks |
| :--- | :--- | :--- |
| Internal force, Neo-Hookean | 6.5 s | 0.08 s |
| Tangent with COO → CSR | 6.8 s | 0.41 s |
| Strain energy | 0.99 s | 0.04 s |
| Tangent of a skin with 12 284 `Shell3Corotational` | 3.8 s | 0.12 s |
| Element stresses, Neo-Hookean | 5.1 s | 0.53 s |
| Example `0402`, one load step, with the SuperLU solver of that time | 107.7 s | 28.4 s |

The whole solve gained less than the assembly, because the sparse factorizations then took most of the time. With PARDISO ([Chapter 06, §1.4](06_solvers_and_analysis_pipelines.md)) the same load step takes 4.1 s.

**Tests.** Batched and single evaluation agree to a relative error below $10^{-11}$, also at the block limits (1023, 1024 and 1025 elements), with interleaved regions, history and inverted elements: [`test_batched_assembly_solid.py`](../tests/test_batched_assembly_solid.py), [`test_batched_assembly_shell_viscoelastic.py`](../tests/test_batched_assembly_shell_viscoelastic.py), [`test_batched_assembly_training_stresses.py`](../tests/test_batched_assembly_training_stresses.py). A test with the `timing` mark requires at least a factor of 10 over the loop.

---

## 2. Boundary Condition Management

`pSierra` separates boundary conditions into two distinct physical categories:
1. **Dirichlet (Essential) Constraints**: Prescribed displacements $\boldsymbol{u} = \bar{\boldsymbol{u}}$ on boundary $\Gamma_u$.
2. **Neumann (Natural) Boundary Conditions**: Prescribed surface tractions $\boldsymbol{t} = \bar{\boldsymbol{t}}$ on boundary $\Gamma_t$ and body forces $\boldsymbol{b}$ in volume $\Omega$.

### 2.1 Degree-of-Freedom Partitioning
Let the global displacement vector $\boldsymbol{u} \in \mathbb{R}^{N_{\text{dofs}}}$ be partitioned into two mutually exclusive index sets:
- **Free Degrees of Freedom ($\mathcal{F}$)**: DOFs whose displacements are unknown and solved for.
- **Prescribed Degrees of Freedom ($\mathcal{P}$)**: DOFs constrained by Dirichlet supports.

$$\boldsymbol{u} = \begin{bmatrix} \boldsymbol{u}_f \\ \boldsymbol{u}_p \end{bmatrix}, \quad \boldsymbol{f}_{ext} = \begin{bmatrix} \boldsymbol{f}_f \\ \boldsymbol{f}_p \end{bmatrix}$$
where $\mathcal{F} \cup \mathcal{P} = \{0, 1, \dots, N_{\text{dofs}}-1\}$ and $\mathcal{F} \cap \mathcal{P} = \emptyset$.

Partitioning the global stiffness matrix accordingly:
$$\begin{bmatrix}
\boldsymbol{K}_{ff} & \boldsymbol{K}_{fp} \\
\boldsymbol{K}_{pf} & \boldsymbol{K}_{pp}
\end{bmatrix}
\begin{bmatrix}
\boldsymbol{u}_f \\ \boldsymbol{u}_p
\end{bmatrix} =
\begin{bmatrix}
\boldsymbol{f}_f \\ \boldsymbol{f}_p + \boldsymbol{R}_p
\end{bmatrix}$$
where $\boldsymbol{R}_p$ is the unknown support reaction force holding the constrained DOFs in place.

### 2.2 Static Condensation of Prescribed Displacements
Expanding the top row of the block system:
$$\boldsymbol{K}_{ff} \boldsymbol{u}_f + \boldsymbol{K}_{fp} \boldsymbol{u}_p = \boldsymbol{f}_f$$
Rearranging gives the reduced governing equation for the free displacements:
$$\boldsymbol{K}_{ff} \boldsymbol{u}_f = \boldsymbol{f}_f - \boldsymbol{K}_{fp} \boldsymbol{u}_p$$

#### Physical Meaning of Dirichlet Static Condensation
- **Homogeneous Supports ($\boldsymbol{u}_p = \boldsymbol{0}$)**: Corresponds to a completely rigid fixture (e.g., a cantilever beam clamped to a massive wall). The wall prevents all motion at those DOFs without contributing displacement forces to the interior.
- **Non-Homogeneous Prescribed Motion ($\boldsymbol{u}_p \neq \boldsymbol{0}$)**: Represents an active displacement actuator, such as a robotic surgical gripper squeezing an organ, a tensile test clamp moving at a specified velocity, or an indenter pressing into tissue.
- **The Effective Force $-\boldsymbol{K}_{fp} \boldsymbol{u}_p$**: Physically represents the **elastic force injected into the free interior of the body** by forcing the boundary nodes to displace by $\boldsymbol{u}_p$. Even if no external forces are applied ($\boldsymbol{f}_f = \boldsymbol{0}$), this boundary injection drives the interior deformation of the body.

### 2.3 Support Reaction Force Recovery
Once the free displacements $\boldsymbol{u}_f$ are obtained, the full displacement vector $\boldsymbol{u} \in \mathbb{R}^{N_{\text{dofs}}}$ is reconstructed:
$$\boldsymbol{u}[\mathcal{F}] = \boldsymbol{u}_f, \quad \boldsymbol{u}[\mathcal{P}] = \boldsymbol{u}_p$$

The total global reaction force vector $\boldsymbol{R} \in \mathbb{R}^{N_{\text{dofs}}}$ is evaluated directly:
$$\boldsymbol{R} = \boldsymbol{K} \boldsymbol{u} - \boldsymbol{f}_{ext}$$

#### Physical Meaning of Support Reaction Forces & Equilibrium Balance
- **Physical Meaning**: $\boldsymbol{R}_p$ is the exact physical holding force that the wall, clamp, or foundation must exert on the boundary nodes to maintain the prescribed position against the internal elastic pull of the structure.
- **Static Equilibrium Verification**: If the entire structure is in physical equilibrium, the total reaction forces at the supports must **identically balance the sum of all applied external loads and gravitational self-weight**:
  $$\sum_{i \in \mathcal{P}} \boldsymbol{R}[i] + \sum_{j} \boldsymbol{f}_{ext}[j] = \boldsymbol{0}$$
  In `pSierra`, this static equilibrium error is computed and logged in every simulation summary table. In all linear test runs, this balance is verified to machine precision ($< 10^{-6} \text{ N}$).

---

## 3. External Loading Models

### 3.1 Point and Surface Nodal Loads (`NodalForce`)
For concentrated point loads or pre-integrated surface tractions, the nodal force model directly populates the global external force vector:
$$\boldsymbol{f}_{ext}[3 n_a + c] = F_c$$
where $n_a$ is the node index and $c \in \{0, 1, 2\}$ represents the Cartesian coordinate axis $(X, Y, Z)$.

### 3.2 Consistent Mass-Matrix Body Load (`GravityLoad`)
Instead of applying simplified lumped nodal weights, `pSierra` formulates gravity and acceleration body loads through the **consistent mass matrix** $\boldsymbol{M}$:
$$\boldsymbol{f}_{ext} = \int_{\Omega} \rho \boldsymbol{N}^T \boldsymbol{g} \, d\Omega = \boldsymbol{M} \bar{\boldsymbol{g}}$$
where $\bar{\boldsymbol{g}} \in \mathbb{R}^{N_{\text{dofs}}}$ is the replicated acceleration vector:
$$\bar{\boldsymbol{g}} = \begin{bmatrix} g_x & g_y & g_z & g_x & g_y & g_z & \dots \end{bmatrix}^T$$

#### Physical Meaning & Superiority of Consistent Body Force
- **Exact Total Gravitational Weight**: Summing the vertical force components over all DOFs matches the integrated mesh mass to 10 decimal places.
- **Exact Center-of-Gravity Moments**: In meshes with varying element sizes (e.g., fine refinement near boundaries and coarse elements in the interior), consistent mass loading places the gravitational resultant force at the **exact true center of gravity** of the 3D volume, ensuring correct bending moments and dynamic inertia.

---

## 4. Monolithic Multiphysics Domain Coupling (`CoupledSolidShellDomain`)

A major architectural achievement of `pSierra` is the **monolithic kinematic coupling** between a 3D solid continuum body (`SolidDomain`) and a 2D structural shell skin (`ShellDomain`) adhering to its outer boundary.

```
=============================================================
   BOUNDARY SHELL LAYER: Nodes share [u, v, w], own [th_x, th_y, th_z]
=============================================================
   SOLID CONTINUUM CORE: 3 translational DOFs [u, v, w] per node
=============================================================
```

### 4.1 Kinematic Interface Constraints
Rather than relying on penalty springs, Lagrange multiplier constraints, or master-slave constraint matrices (which add saddle-point equations or require artificial penalty parameter tuning), `CoupledSolidShellDomain` enforces **exact $C^0$ displacement continuity directly at the nodal assembly level**:

Let:
- $N_{\text{solid}}$: Number of nodes in the 3D solid continuum mesh.
- $N_{\text{surf}}$: Number of nodes on the boundary surface mesh adhering to the solid.

The unified global displacement vector $\boldsymbol{U}_{\text{coupled}} \in \mathbb{R}^{3 N_{\text{solid}} + 3 N_{\text{surf}}}$ is partitioned as:
$$\boldsymbol{U}_{\text{coupled}} = \begin{bmatrix} \boldsymbol{u}_{\text{solid}} \\ \boldsymbol{\theta}_{\text{shell}} \end{bmatrix}$$
1. **Translational DOFs ($0 \le i < 3 N_{\text{solid}}$)**:
   Every node on the outer shell layer directly shares the 3 translational DOFs $[u_x, u_y, u_z]$ of its parent solid continuum surface node.
2. **Rotational DOFs ($3 N_{\text{solid}} \le i < 3 N_{\text{solid}} + 3 N_{\text{surf}}$)**:
   The shell layer introduces 3 rotational DOFs $[\theta_x, \theta_y, \theta_z]$ per boundary node to resist bending moments and out-of-plane curvature.

### 4.2 Unified Global Stiffness Matrix Assembly
For each shell element $e$, the element DOFs are directly mapped to their destination indices in the monolithic system:
- For node $k$ with surface index $s_k$ and underlying solid parent index $g_k$:
  $$\text{Translational DOFs}: \left[ 3 g_k, \, 3 g_k + 1, \, 3 g_k + 2 \right]$$
  $$\text{Rotational DOFs}: \left[ 3 N_{\text{solid}} + 3 s_k, \, 3 N_{\text{solid}} + 3 s_k + 1, \, 3 N_{\text{solid}} + 3 s_k + 2 \right]$$

The monolithic stiffness matrix $\boldsymbol{K}_{\text{coupled}}$ is assembled in a single sparse coordinate (COO) pass:
$$\boldsymbol{K}_{\text{coupled}} = \boldsymbol{K}_{\text{solid}} + \boldsymbol{K}_{\text{shell}}$$
This guarantees:
- Exact zero-slip kinematic coupling.
- Symmetric, positive-definite global tangent stiffness matrices.
- Direct solution with the sparse direct solver via `LinearStaticAnalysis`.

$\boldsymbol{K}_{\text{solid}}$ and $\boldsymbol{M}_{\text{solid}}$ are those of the `SolidDomain`, so regions with their own materials (§1.3) work unchanged. The time step and the material history are passed on to the solid. Shell elements keep no history, so [`ShellDomain`](../src/psierra/domain/shell.py) raises `ValueError` for a viscoelastic material.

### 4.3 Unified Domain Labeling & ParaView Thresholding
Instead of forcing users to export and manage separate solid and shell `.vtu` files, `CoupledSolidShellDomain` exports a **single unified `.vtu` mesh** containing both heterogeneous element types (`VTK_TETRA` and `VTK_TRIANGLE`):
- `save_state("beam_coupled.vtu")`: Default unified exporter.
- **Domain Labeling in Cell Data**:
  - `Domain ID = 0`: Solid continuum elements.
  - `Domain ID = 1`: Shell skin elements.
  - `Domain Name`: `"Solid"` or `"Shell"`.
  - The cell data of the solid (stresses with `include_stresses=True`, `Region`) is included. It has no value on the shell elements, which get NaN, or −1 in integer arrays.
- **ParaView Workflow**:
  - Open `beam_coupled.vtu`.
  - Apply the **Threshold** filter on `Domain ID`:
    - Range $[0, 0]$: Inspect the solid interior continuum.
    - Range $[1, 1]$: Inspect the outer shell membrane.
  - Apply **Warp By Vector** on `"Displacement"` to deform both domains simultaneously.
- **Legacy Multi-File Exporters** (preserved for backward compatibility):
  - `save_solid_state("beam_solid.vtu")`
  - `save_shell_state("beam_shell.vtu")`
  - `save_pvd("beam_coupled.pvd")`

---

## 5. Contact in the Assembled System

Contact is not assembled from per-pair "contact elements". It is a **potential** $E_c(\boldsymbol{x})$ of the stacked current nodal coordinates (shape `(n_nodes_total, 3)`), whose gradient and Hessian are scattered into the global force vector and stiffness matrix with the same COO machinery as in Section 1:

$$\boldsymbol{f}_c = -\nabla E_c, \qquad \boldsymbol{K}_c = \nabla^2 E_c \;(\text{projected to positive semi-definite blocks}), \qquad \boldsymbol{K} = \boldsymbol{K}_{\text{int}} + \boldsymbol{K}_c .$$

The chapter [12. Contact Mechanics](12_contact_mechanics_contracts_and_baselines.md) derives the barrier and penalty potentials, the improved max approximator, friction, CCD and the solver; this section only records how contact plugs into the assembly of this chapter.

### 5.1 Global DOF and node offsets

For a multi-body system the DOF offset of body $i$ is the cumulative sum of the previous bodies' `n_dofs` (Section 4.2 for the coupled domain). A contact surface carries the global numbering explicitly:

- `vertex_nodes`: rows of the stacked coordinate array $\boldsymbol{x}$;
- `vertex_dofs`: the three translational DOFs of each surface vertex (a shell node has six DOFs; contact acts on its translations only).

[`ContactSurface.from_domain`](../src/psierra/contact/surface.py#L172)`(domain, body_index, dof_offset, node_offset)` builds this mapping for a `SolidDomain` boundary or a `ShellDomain` mid-surface; [`SurfaceContact`](../src/psierra/contact/model.py#L192) (deformable-deformable and self-contact) and [`ObstacleContact`](../src/psierra/contact/model.py#L792) (rigid obstacles) take the surfaces plus `n_dofs`, the total number of global DOFs, because shells have 6 DOFs per node and it cannot be inferred from $\boldsymbol{x}$.

### 5.2 Registering contact in a `MultiBodySystem`

[`MultiBodySystem.add_contact`](../src/psierra/multibody/system.py#L228) accepts a built `SurfaceContact` or `ObstacleContact` and raises `ValueError` if its `n_dofs` differs from the system's. Analyses use `system.contacts` when no `contact=` argument is passed. A single `SurfaceContact` over several surfaces replaces the old pair registry: pair exclusion is topological (a vertex never pairs with its own faces or edges), so no master/slave roles, normal thresholds or exclusion rings exist.

The system also passes the time step and the commit, revert and reset of the material history to every body, so viscoelastic bodies relax inside it. Its checkpoint names are those of the bodies with the prefix `body<index>_`. The history is stored in the material object: two bodies that share one with history raise `ValueError`.

[`MultiBodySystem.to_pyvista`](../src/psierra/multibody/system.py) puts all bodies in one grid, labelled by `Body ID`. Each body keeps its own nodes, also where bodies touch. Fields that a body does not have are NaN there, or −1 in integer arrays such as `Region`; velocity and acceleration of a body at rest are zero. A system with solid and separate shell bodies needs `format="pvd"`, because XDMF output holds one element type.

### 5.3 What changed with respect to earlier versions of this chapter

Node-to-segment contact, mortar contact, vertex pseudonormal smoothing, the elastoplastic stick-slip return map and Augmented Lagrangian multipliers were removed together with the modules that implemented them. Friction is now the lagged smoothed-Coulomb potential of Chapter 12 (Section 6), solved inside a lagging loop of the Newton solver instead of a state machine with history.

---

## 6. Code Implementation Map

| Operational Concept | Formulation | Source File | Class & Method |
|---|---|---|---|
| Domain Base Interface | Abstract `Domain` ABC | [`base.py`](../src/psierra/domain/base.py) | `Domain` |
| Solid Domain Container | Solid Mesh + Material + Element | [`solid.py`](../src/psierra/domain/solid.py) | `SolidDomain.assemble_stiffness_matrix()` |
| One Material per Region | $\sum_r \boldsymbol{f}_r$, $\sum_r \boldsymbol{K}_r$, $\sum_r \boldsymbol{M}_r$ | [`solid.py`](../src/psierra/domain/solid.py), [`volumetric.py`](../src/psierra/mesh/volumetric.py) | `SolidDomain.materials`, `SolidDomain.element_at()`, `VolumetricMesh.regions` |
| Evaluation in Blocks | $\boldsymbol{f}_e$, $\boldsymbol{k}_e$ of $p$ elements at once (§1.4) | [`solid.py`](../src/psierra/domain/solid.py), [`shell.py`](../src/psierra/domain/shell.py), [`base.py`](../src/psierra/element/base.py) | `SolidDomain._compute_element_forces()`, `ShellDomain._compute_element_forces()`, `has_batch_kernel()` |
| Scatter to Global Arrays | $\sum_e \boldsymbol{L}_e^T \boldsymbol{k}_e \boldsymbol{L}_e$, $\sum_e \boldsymbol{L}_e^T \boldsymbol{f}_e$ | [`assembly.py`](../src/psierra/utility/assembly.py) | `assemble_sparse_matrix()`, `assemble_vector()` |
| Shell Domain Container | Surface Mesh + Material + Shell Element | [`shell.py`](../src/psierra/domain/shell.py) | `ShellDomain.assemble_stiffness_matrix()` |
| Coupled Domain Container | Monolithic Solid + Shell Coupling | [`coupled.py`](../src/psierra/domain/coupled.py) | `CoupledSolidShellDomain.assemble_stiffness_matrix()` |
| Dirichlet Management | $\mathcal{F}, \mathcal{P}, \boldsymbol{u}_p$ | [`dirichlet.py`](../src/psierra/boundary/dirichlet.py) | `DirichletManager` |
| Node Selection (Bounds/Planes) | Spatial Bounding Query | [`selector.py`](../src/psierra/boundary/selector.py) | `select_nodes_by_bounds()`, `select_nodes_by_plane()` |
| Nodal Load Assembly | $\boldsymbol{f}_{ext} \in \mathbb{R}^{N_{\text{dofs}}}$ | [`load.py`](../src/psierra/boundary/load.py) | `NodalForce.compute_force_vector()` |
| Consistent Gravity Load | $\boldsymbol{f}_{ext} = \boldsymbol{M} \bar{\boldsymbol{g}}$ | [`load.py`](../src/psierra/boundary/load.py) | `GravityLoad.compute_force_vector()` |
| Contact Surface on Global DOFs | Surface triangulation, $A_v$, $A_e$, $\bar h$, `vertex_dofs` | [`surface.py`](../src/psierra/contact/surface.py) | `ContactSurface.from_domain` |
| Deformable / Self-Contact | Barrier energy $E_c$, improved max approximator | [`model.py`](../src/psierra/contact/model.py) | `SurfaceContact.compute_gradient()`, `SurfaceContact.compute_hessian()` |
| Rigid Obstacle Contact | Barrier or penalty on signed distance $\phi$ | [`model.py`](../src/psierra/contact/model.py) | `ObstacleContact.compute_gradient()`, `ObstacleContact.compute_hessian()` |
| Contact Registration | Global `n_dofs` check | [`system.py`](../src/psierra/multibody/system.py) | `MultiBodySystem.add_contact()` |

---

## 7. References & Further Reading

- **T.A. Laursen**, *Computational Contact and Impact Mechanics: Fundamentals of Modeling Interface Phenomena in Nonlinear Finite Element Analysis*, Springer, 2002.
- **P. Wriggers**, *Computational Contact Mechanics*, 2nd Edition, Springer, 2006.
- **M. Li et al.**, *Incremental Potential Contact*, ACM TOG 39(4), 2020 (contact potentials; see [Chapter 12](12_contact_mechanics_contracts_and_baselines.md)).
- **K.J. Bathe**, *Finite Element Procedures*, Chapter 4: Formulation and Calculation of Isoparametric Finite Element Matrices.
- **Y. Saad**, *Iterative Methods for Sparse Linear Systems*, SIAM, 2nd Edition, 2003.

---

### Next Step in the Pedagogical Path
Now that our single and coupled finite element domains are fully assembled with boundary conditions and loads, how do we solve the resulting algebraic linear and nonlinear equations of motion?
- Proceed to **[06. Structural Analysis Solvers & Computational Pipelines](06_solvers_and_analysis_pipelines.md)**.

