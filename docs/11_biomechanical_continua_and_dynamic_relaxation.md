# Chapter 11: Biomechanical Continua, Volumetric Locking Alleviation & Dynamic Relaxation

This chapter presents the advanced continuum formulations and numerical strategies in `pSierra` designed specifically for biological soft tissues, nearly-incompressible hydrogels, and complex surgical digital twins.

---

## 1. Volumetric Locking in Linear Tetrahedra (`Tet4`)

### 1.1 The Physical Problem: Incompressibility in Biological Tissues
Soft biological parenchymal tissues (e.g., human brain gray and white matter, liver, kidney) are composed predominantly of interstitial fluid and bound water (>75–80% by weight). Under physiological quasi-static deformation rates, these tissues exhibit nearly-incompressible mechanical behavior characterized by a Poisson's ratio approaching the theoretical limit:
$$\nu \to 0.5 \quad (\nu \approx 0.495 - 0.4999)$$

In terms of the Lamé parameters and bulk modulus:
$$K = \frac{E}{3(1 - 2\nu)}, \quad \mu = \frac{E}{2(1 + \nu)}$$
As $\nu \to 0.5$, the bulk modulus $K \to \infty$, while the shear modulus $\mu$ remains finite. For $\nu = 0.499$, the incompressibility ratio reaches:
$$\frac{K}{\mu} \approx \frac{2(1 + 0.499)}{3(1 - 2 \times 0.499)} = \frac{2.998}{0.006} \approx 500$$

### 1.2 Parasitic Stiffening (Volumetric Locking)
Standard 4-node linear tetrahedral elements (`Tet4Linear` and `Tet4TotalLagrangian`) exhibit constant strain throughout each element ($C^0$ displacement with linear shape functions $N_i$). For a single tetrahedron:
$$\operatorname{div} \boldsymbol{u} = \operatorname{tr}(\boldsymbol{\varepsilon}) = \text{const}$$
Enforcing the incompressibility constraint $\operatorname{div} \boldsymbol{u} = 0$ imposes one independent constraint **per element**.

In a 3D unstructured tetrahedral mesh with $N_{\text{node}}$ nodes and $N_{\text{elem}}$ elements:
$$N_{\text{elem}} \approx 5 \text{ to } 6 \times N_{\text{node}}$$
Whereas the total available displacement degrees of freedom are $3 N_{\text{node}}$. Since $N_{\text{elem}} > 3 N_{\text{node}}$, the number of volumetric constraints strictly exceeds the total kinematic degrees of freedom. This causes **volumetric locking**:
- The numerical displacement field locks completely ($u \to 0$).
- The global tangent stiffness matrix $\boldsymbol{K}_T$ becomes severely ill-conditioned (condition number $\kappa(\boldsymbol{K}_T) \sim O(10^{10})$).
- Newton-Raphson solvers fail to achieve equilibrium because of spurious volumetric force spikes.

---

## 2. Mathematical Formulation of `Tet4Fbar`

`Tet4Fbar` eliminates volumetric locking by decoupling the volumetric and isochoric (deviatoric) kinematics using the Flory multiplicative split, evaluated with **nodal-averaged volume dilatation**.

### 2.1 Flory Multiplicative Split
Let $\boldsymbol{F}_e = \boldsymbol{I} + \nabla_{\boldsymbol{X}} \boldsymbol{u}_e$ be the standard deformation gradient of element $e$, with Jacobian determinant:
$$J_e = \det \boldsymbol{F}_e$$

The modified deformation gradient $\bar{\boldsymbol{F}}_e$ replaces the local volume ratio $J_e$ with an externally smoothed volume ratio $\bar{J}_e$:
$$\bar{\boldsymbol{F}}_e = \left(\frac{\bar{J}_e}{J_e}\right)^{1/3} \boldsymbol{F}_e$$
Taking the determinant verifies exact volumetric smoothing:
$$\det \bar{\boldsymbol{F}}_e = \left[\left(\frac{\bar{J}_e}{J_e}\right)^{1/3}\right]^3 \det \boldsymbol{F}_e = \frac{\bar{J}_e}{J_e} J_e = \bar{J}_e$$

### 2.2 Nodal Patch Volume Averaging
The smoothed Jacobian $\bar{J}_e$ is constructed from nodal volume patches to ensure non-local, unconstrained volumetric degrees of freedom:

1. **Reference Nodal Volumes**:
   For each node $a \in \{1, \dots, N_{\text{node}}\}$, the reference volume of the surrounding patch is:
   $$V_{0, a} = \sum_{e \in \mathcal{E}_a} \frac{1}{4} V_e$$
   where $\mathcal{E}_a$ denotes the set of elements sharing node $a$, and $V_e$ is the reference volume of element $e$.

2. **Current Deformed Nodal Volumes**:
   At the current displacement state $\boldsymbol{u}$:
   $$v_a = \sum_{e \in \mathcal{E}_a} \frac{1}{4} V_e J_e(\boldsymbol{u})$$

3. **Nodal Volume Ratio**:
   $$J_a = \frac{v_a}{V_{0, a}}$$

4. **Element Smoothed Jacobian**:
   For element $e$ connecting vertices $(a_0, a_1, a_2, a_3)$:
   $$\bar{J}_e = \frac{1}{4} \sum_{i=0}^3 J_{a_i}$$

Because the volumetric constraint is averaged at the nodes, the number of volumetric constraints drops from $N_{\text{elem}}$ (about $5N_{\text{node}}$ in a tetrahedral mesh) to about $N_{\text{node}}$, against $3N_{\text{node}}$ displacement unknowns. This relieves the over-constraint that locks linear tetrahedra (§5 measures how much).

**Several materials.** $J$ may jump at the interface between two regions with different materials ([Chapter 5, §1.3](05_system_assembly_boundaries_and_domain_coupling.md)), so the average is taken separately in each region $r$: $\mathcal{E}_a$ above becomes $\mathcal{E}_a \cap \Omega_r$, and a node on the interface has one $J_a$ per region. $\bar{J}_e$ then never couples two regions. In the code, each region has its own `Tet4Fbar` object, and `SolidDomain` passes it the elements of its region (`element_ids`). Elements at the interface have fewer neighbours to average with, so they may lock more. Measured on a cantilever with equal materials at $\nu = 0.499$ (compliance relative to Tet10, 1 = no locking): 0.80 with averaging per region and 0.80 over all elements, against 0.24 for `Tet4`. In the worst case, a checkerboard of one-cell regions, it is 0.775 against 0.821.

---

## 3. The F-bar Potential

Since 2026-12-02 [`Tet4Fbar`](../src/psierra/element/tet4_fbar.py) is defined by a potential energy. The internal force and the tangent are its exact first and second derivatives. (The earlier version built the force from a modified $\bar{\boldsymbol{B}}$ matrix and the tangent from a small-strain bulk split. Neither was the derivative of the other, Newton did not converge on the `0401` beam, and the solver had to fall back to a residual line search.)

$$\Pi_{\text{int}}(\boldsymbol{u}) = \sum_{e=1}^{N_{\text{elem}}} \psi_e(\boldsymbol{F}_e, \bar{J}_e), \qquad \psi_e(\boldsymbol{F}, \bar{J}) = V_e\, \Psi\big(r\boldsymbol{F}\big), \qquad r = (\bar{J}/J)^{1/3},\; J = \det\boldsymbol{F}$$

Here $\Psi$ is the material's strain energy density (`material.compute_strain_energy`). The averaging of §2.2 is linear in the element Jacobians, so it can be written as a sparse matrix:

$$\bar{\boldsymbol{J}} = \boldsymbol{M}\boldsymbol{J}, \qquad \boldsymbol{M} = \boldsymbol{C}\boldsymbol{W}, \quad W_{ae} = \frac{V_e}{4 V_{0,a}}, \quad C_{ea} = \tfrac{1}{4}\;(a \in e)$$

### 3.1 Derivatives of $\psi$ in $\boldsymbol{z} = (\boldsymbol{F}, \bar{J})$

Let $\bar{\boldsymbol{P}} = \bar{\boldsymbol{F}}\bar{\boldsymbol{S}}$ be the first Piola–Kirchhoff stress at $\bar{\boldsymbol{F}} = r\boldsymbol{F}$, and $\bar{\mathbb{A}}_{iJkL} = \delta_{ik}\bar{S}_{JL} + \bar{F}_{iI}\bar{C}_{IJKL}\bar{F}_{kK}$ its derivative. Both come from `material.compute_stress_and_tangent`. With $s = \ln r$:

$$\nabla r = \Big(-\tfrac{r}{3}\boldsymbol{F}^{-T},\; \tfrac{r}{3\bar{J}}\Big), \qquad \nabla^2 r = r\,(\nabla s\,\nabla s^T + \nabla^2 s), \quad \frac{\partial^2 s}{\partial F_{iJ}\partial F_{kL}} = \tfrac13 F^{-1}_{Jk}F^{-1}_{Li}, \quad \frac{\partial^2 s}{\partial \bar{J}^2} = -\frac{1}{3\bar{J}^2}$$

$$D\boldsymbol{\phi} = [\,r\boldsymbol{I}_9,\; \boldsymbol{0}\,] + \operatorname{vec}\boldsymbol{F}\otimes\nabla r, \qquad \nabla\psi = V_e\, D\boldsymbol{\phi}^T\operatorname{vec}\bar{\boldsymbol{P}}$$

$$\nabla^2\psi = V_e\Big[D\boldsymbol{\phi}^T\bar{\mathbb{A}}\,D\boldsymbol{\phi} + (\bar{\boldsymbol{P}}:\boldsymbol{F})\,\nabla^2 r + \boldsymbol{p}\otimes\nabla r + \nabla r\otimes\boldsymbol{p}\Big], \qquad \boldsymbol{p} = (\operatorname{vec}\bar{\boldsymbol{P}}, 0)$$

This is `Tet4Fbar._compute_point_derivatives`.

### 3.2 Internal force

With $\boldsymbol{D}_e$ the map $\boldsymbol{u}_e \mapsto \delta\boldsymbol{F}_e$ ($\delta F_{iJ} = \delta u_{ai}H_{aJ}$) and $\boldsymbol{L}$ the sparse matrix whose row $e$ is $\partial J_e/\partial\boldsymbol{u} = J_e\boldsymbol{F}_e^{-T}:\boldsymbol{D}_e$:

$$\boldsymbol{f}_{\text{int}} = \sum_e \boldsymbol{D}_e^T\,\psi_{\boldsymbol{F},e} + \boldsymbol{L}^T\boldsymbol{\mu}, \qquad \boldsymbol{\mu} = \boldsymbol{M}^T\boldsymbol{\psi}_{\bar{J}}$$

Both terms are element-local once $\boldsymbol{\mu}$ is known ([`assemble_internal_force_vector`](../src/psierra/element/tet4_fbar.py)).

### 3.3 Consistent tangent

$$\boldsymbol{K} = \sum_e \boldsymbol{D}_e^T\big(\psi_{\boldsymbol{FF},e} + \mu_e\,\partial^2 J_e/\partial\boldsymbol{F}^2\big)\boldsymbol{D}_e + \boldsymbol{P}\boldsymbol{Y} + (\boldsymbol{P}\boldsymbol{Y})^T + \boldsymbol{Y}^T\operatorname{diag}(\boldsymbol{\psi}_{\bar{J}\bar{J}})\,\boldsymbol{Y}$$

Here $\boldsymbol{Y} = \boldsymbol{M}\boldsymbol{L}$ (row $e$: $\partial\bar{J}_e/\partial\boldsymbol{u}$), column $e$ of $\boldsymbol{P}$ is $\boldsymbol{D}_e^T\psi_{\boldsymbol{F}\bar{J},e}$, and $\partial^2 J/\partial F_{iJ}\partial F_{kL} = J(F^{-1}_{Ji}F^{-1}_{Lk} - F^{-1}_{Jk}F^{-1}_{Li})$. The first sum is a standard element assembly. The coupling terms are sparse matrix products (scipy CSR), and they connect each element to the 2-ring of its nodes ([`assemble_tangent_stiffness_matrix`](../src/psierra/element/tet4_fbar.py)).

**Verified** (`test_fbar_energy_gradient_and_hessian` in [`tests/test_contact_strain_energy.py`](../tests/test_contact_strain_energy.py)):

- the force equals the central-difference gradient of $\Pi_{\text{int}}$ (relative error < 1e-6; measured ~5e-10);
- the tangent equals the central-difference derivative of the force (< 1e-5; measured ~4e-10);
- the tangent is symmetric.

The tangent is not positive definite in general. The solver handles indefinite steps as described in [06. Solvers](06_solvers_and_analysis_pipelines.md).

A single element called on its own (`compute_nonlinear_force_and_tangent_stiffness` without `J_bar` and before any domain evaluation) is its own nodal patch, so $\bar J = J$, $\bar{\boldsymbol F} = \boldsymbol F$, and it returns the Total Lagrangian force and tangent. With `J_bar` given, it returns the partial derivatives at fixed $\bar J$.

### 3.4 Stress output

The reported Cauchy stress is the one that does the work of the internal force, $\boldsymbol{f}_{\text{int},e} = V_e J_e\,\boldsymbol{\sigma}_e\boldsymbol{F}_e^{-T}\boldsymbol{H}_e^T$. With the Kirchhoff stress at $\bar{\boldsymbol F}$, $\bar{\boldsymbol\tau} = \bar{\boldsymbol F}\boldsymbol{S}(\bar{\boldsymbol F})\bar{\boldsymbol F}^T$:

$$\boldsymbol{\sigma}_e = \frac{1}{J_e}\operatorname{dev}\bar{\boldsymbol\tau}_e + p_e\boldsymbol{I}, \qquad p_e = \frac{\mu_e}{V_e} = \frac{1}{V_e}\sum_f M_{fe}\,\psi_{\bar J,f}, \qquad \psi_{\bar J,f} = V_f\,\frac{\operatorname{tr}\bar{\boldsymbol\tau}_f}{3\bar J_f}$$

The pressure is averaged over the nodal patches, as $J$ is. It is the projected pressure of a mean-dilatation element (Bonet & Wood, ch. 8), not the pressure of the material law at $\bar{\boldsymbol F}$. The two agree when the deformation is homogeneous. Implemented in [`Tet4Fbar.compute_cauchy_stresses`](../src/psierra/element/tet4_fbar.py) and used by `SolidDomain.compute_element_stresses`.

---

## 4. Numerical Notes

- Element kinematics ($\boldsymbol{F}_e$, $J_e$, $\partial J_e/\partial\boldsymbol{u}$, the element blocks) are vectorized with `einsum`. Force, tangent and energy evaluate the material in a Python loop over the elements, unlike `Tet4TotalLagrangian` ([Chapter 05, §1.4](05_system_assembly_boundaries_and_domain_coupling.md)). Only the stress output calls it in one batch.
- The averaging operator $\boldsymbol{M}$ and the reference gradients are cached, and rebuilt when the mesh object, its node coordinates or the element ids change (`Tet4Fbar._setup_cache`). The sparsity of $\boldsymbol{Y}^T\operatorname{diag}(\cdot)\boldsymbol{Y}$ (2-ring coupling) makes the tangent denser than a standard Tet4 matrix, which raises factorization cost on large meshes.
- Materials without a stored energy (e.g. `Viscoelastic`) still get a force and tangent from the same chain rule. Only the energy raises `NotImplementedError`, and the solver then uses residual backtracking.

---

## 5. Verification: Locking

Linear-regime gravity sag (1e-3 g, so the response is linear) of the `beam1` cantilever (§1 of [07](07_simulation_tutorials_and_verification.md)), Neo-Hookean, $E = 21$ kPa. The 10-node element on the same mesh is the reference. Measured 2026-12-02:

| $\nu$ | Tet4 (TL) | Tet4Fbar | Tet10 | Tet4 / Tet10 | Tet4Fbar / Tet10 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.35 | 0.417 mm | 0.507 mm | 0.606 mm | 0.69 | 0.84 |
| 0.45 | 0.351 mm | 0.473 mm | 0.586 mm | 0.60 | 0.81 |
| 0.49 | 0.228 mm | 0.448 mm | 0.569 mm | 0.40 | 0.79 |
| 0.499 | 0.097 mm | 0.432 mm | 0.551 mm | 0.18 | 0.78 |

Plain Tet4 locks as $\nu \to 0.5$: it is 5.7× too stiff at $\nu = 0.499$. F-bar stays at about 80 % of Tet10 for every $\nu$. The remaining gap is the bending stiffness of linear tetrahedra, which F-bar does not address; it only treats the volumetric part.

At large deformation (`0401 --fbar`, $\nu = 0.35$, full gravity) F-bar converges in 20/20 load steps with 3–7 Newton iterations each. Its tip sag is 217.9 mm, against 210.6 mm for Tet4 and 224.8 mm for Tet10.

---

## 6. API Reference & Usage Guide

```python
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.element import Tet4Fbar
from psierra.mesh import VolumetricMesh
from psierra.domain import SolidDomain
from psierra.boundary import GravityLoad
from psierra.analysis import NonlinearStaticAnalysis

# 1. Nearly-incompressible soft tissue parameters
params = IsotropicElasticParameters()
params.set_from_youngs_poisson(
    youngs_modulus=3000.0,  # Pa (3.0 kPa)
    poissons_ratio=0.499,  # nu -> 0.5
    mass_density=1040e-6,  # g/mm^3 (1040 kg/m^3), mm-g-s units
)
material = NeoHookean(params)

# 2. Instantiate Tet4Fbar element and SolidDomain
element = Tet4Fbar(material)
domain = SolidDomain(mesh, material, element)

# 3. 1G Gravitational body load
gravity = GravityLoad(acceleration=(0.0, 0.0, -9810.0))
M = domain.assemble_mass_matrix()
f_ext = gravity.compute_force_vector(M)

# 4. Solve with standard analysis pipelines
analysis = NonlinearStaticAnalysis(domain)
result = analysis.solve(dirichlet=dir_mgr, f_ext=f_ext, n_steps=5)

# 5. Export state for 3D visualization in ParaView
domain.save_state("results/1101_tet4fbar/result_tet4_fbar.vtu")
```

---

## 7. Dynamic Relaxation Explicit Static Equilibrium Solver (`DynamicRelaxationAnalysis`)

### 7.1 Motivation: Robustness Beyond Newton-Raphson
Standard static equilibrium solvers rely on the incremental Newton-Raphson procedure:
$$\boldsymbol{K}_T(\boldsymbol{u}_k) \Delta \boldsymbol{u} = \boldsymbol{R}(\boldsymbol{u}_k) = \boldsymbol{F}_{\text{ext}} - \boldsymbol{F}_{\text{int}}(\boldsymbol{u}_k)$$
While Newton-Raphson achieves quadratic asymptotic convergence near equilibrium, it is vulnerable to:
1. **Tangent Singularities ($\det \boldsymbol{K}_T \le 0$)**: Local buckling, shear band localization, and tissue collapse make $\boldsymbol{K}_T$ singular or indefinite, causing sparse factorizations ($LU$ / Cholesky) to diverge.
2. **Contact Chatter & Non-Smoothness**: Abrupt switching between contact active/inactive states creates non-differentiable residual jumps. The contact model smooths the contact law itself (barrier potential, [Chapter 12](12_contact_mechanics_contracts_and_baselines.md)), but see Section 7.6 for what dynamic relaxation can and cannot do with it.
3. **Memory Footprint**: Forming and factorizing $\boldsymbol{K}_T$ for fine meshes requires $O(N^{1.5} - N^2)$ storage and large fill-in memory.

### 7.2 The Fictitious Dynamic System
Dynamic Relaxation (DR) resolves static equilibrium without forming or factorizing $\boldsymbol{K}_T$. It embeds the static balance $\boldsymbol{F}_{\text{int}}(\boldsymbol{u}) - \boldsymbol{F}_{\text{ext}} = \mathbf{0}$ into an explicit, highly damped pseudo-dynamic system:
$$\boldsymbol{M}_{\text{fict}} \ddot{\boldsymbol{u}} + \boldsymbol{C}_{\text{fict}} \dot{\boldsymbol{u}} + \boldsymbol{F}_{\text{int}}(\boldsymbol{u}) = \boldsymbol{F}_{\text{ext}}$$
As kinetic energy is dissipated, $\dot{\boldsymbol{u}} \to \mathbf{0}$ and $\ddot{\boldsymbol{u}} \to \mathbf{0}$, leaving the exact static equilibrium:
$$\boldsymbol{F}_{\text{int}}(\boldsymbol{u}) = \boldsymbol{F}_{\text{ext}}$$

### 7.3 Gerschgorin-Scaled Diagonal Mass Matrix
To ensure numerical stability of the central-difference integrator without matrix inversion, a fictitious diagonal mass $\boldsymbol{M}_{\text{fict}}$ is constructed using Gerschgorin's circle theorem:
$$M_{ii} \ge \frac{\Delta t^2}{4} \left( \sum_{j} |K_{ij}| \right) \cdot \gamma_{\text{safety}}$$
where $\gamma_{\text{safety}} \ge 1.1$. This guarantees that the Courant-Friedrichs-Lewy (CFL) stability criterion:
$$\omega_{\max} \Delta t \le 2$$
is automatically satisfied for every degree of freedom, regardless of mesh size or material stiffness.

### 7.4 Barnes/Underwood Kinetic Energy Peak Damping
Rather than attempting to guess an optimal viscous damping coefficient $c$, kinetic damping operates parameter-free:
1. Integrate forward in pseudo-time with zero artificial viscous damping ($\boldsymbol{C} = \mathbf{0}$).
2. Track the total kinetic energy:
   $$E_k^{n+1/2} = \frac{1}{2} (\boldsymbol{v}^{n+1/2})^T \boldsymbol{M}_{\text{fict}} \boldsymbol{v}^{n+1/2}$$
3. When kinetic energy peaks ($E_k^{n+1/2} < E_k^{n-1/2}$), the coordinates are passing through the static potential energy minimum.
4. Underwood interpolation projects coordinates directly to the peak:
   $$\boldsymbol{u} \leftarrow \boldsymbol{u} - 1.5 \Delta t \, \boldsymbol{v}^{n-1/2} + 0.5 \Delta t^2 \boldsymbol{a}^{n-1}$$
5. The velocity is reset to zero ($\boldsymbol{v} \leftarrow \mathbf{0}$), completely purging the kinetic energy and restarting from rest.

### 7.5 Usage Example

```python
from psierra.analysis import DynamicRelaxationAnalysis

# Works identically on both linear and nonlinear domains
solver = DynamicRelaxationAnalysis(
    domain=domain,
    damping_type="kinetic",  # Parameter-free Barnes/Underwood kinetic damping
    safety_factor=1.1,
    dt=1.0,
)

result = solver.solve(
    dirichlet=dirichlet_manager,
    f_ext=f_ext,
    tol=1e-5,
    max_steps=2000,
    save_directory="results/dynamic_relaxation",
    format="xdmf",
)

print(f"Converged: {result.converged} in {result.steps_completed} steps")
print(f"Max Displacement: {result.displacement.max():.4f} mm")
```

### 7.6 Dynamic Relaxation with Contact

`DynamicRelaxationAnalysis.solve(contact=...)` accepts the `SurfaceContact` / `ObstacleContact` potentials of [Chapter 12](12_contact_mechanics_contracts_and_baselines.md). The contact force is $-\nabla E_c$ ([`DynamicRelaxationAnalysis._evaluate_contact_forces`](../src/psierra/analysis/dynamic_relaxation.py)), and the fictitious mass of Section 7.3 is built from the Gerschgorin row sums of $\boldsymbol{K}_{\text{int}} + \nabla^2 E_c$ ([`_compute_fictitious_diagonal_mass`](../src/psierra/analysis/dynamic_relaxation.py)), so that the stiff contact term does not violate $\omega_{\max}\Delta t \le 2$. Each pseudo-step is capped by the continuous-collision step bound `compute_max_step` (the velocity is reset on a capped step), and the mass is recomputed every pseudo-step.

**Known limitation.** With *barrier* contact the method does not converge in the case tested (a block pressed onto a plane: relative residual 3.7 and 35 for start gaps 0.03 and 0.08 after 6000 pseudo-steps, 71 and 2.0 after 20000, no convergence trend, about half of the steps CCD-capped). Use `NonlinearStaticAnalysis` for static barrier contact.

**Reduced model.** The hyper-reduced dynamic-relaxation solver of the brain examples (`1102`, `1104`) uses *penalty* contact ([`ReducedObstacleContact`](../src/psierra/hyperreduction/contact.py)); its fictitious mass uses the bound $\bar{\boldsymbol{K}} = k_n\sum_i A_i\boldsymbol{\Phi}_i^T\boldsymbol{\Phi}_i$ from [`ReducedObstacleContact.compute_stiffness_bound`](../src/psierra/hyperreduction/contact.py) (Chapter 12, Section 8.1). In the recorded headless run of `1102`, 49 of 50 load steps relaxed to $10^{-3}$ within 50 DR steps.

---

## 8. Hydrostatic Pressure & Buoyancy Loads (`HydrostaticPressureLoad`, `BuoyancyLoad`)

### 8.1 Physical Motivation & Medical Relevance
In soft-tissue biomechanics, human organs are immersed in physiological fluids that provide critical Archimedean neutral buoyant support:
- The human brain ($\rho_{\text{brain}} \approx 1040\text{ kg/m}^3$) is suspended in Cerebrospinal Fluid (CSF, $\rho_{\text{CSF}} \approx 1000\text{ kg/m}^3$).
- Intact CSF buoyant lift counteracts **$96.2\%$** of the brain's downward gravitational weight, reducing the net effective mechanical load from $\sim 14.5\text{ N}$ to a gentle $\sim 0.56\text{ N}$, preventing brainstem herniation.
- During neurosurgical craniotomy (Chen et al. 2017, 2019, 2022), CSF drainage lowers the fluid level ($h_{\text{fluid}}$), stripping away buoyant relief and causing gravitational parenchymal sag and subcortical tumor migration up to $10 - 15\text{ mm}$.

### 8.2 Surface Facet Hydrostatic Pressure Formulation (`HydrostaticPressureLoad`)
The hydrostatic fluid pressure at spatial coordinate $\boldsymbol{x}$ is:
$$p(\boldsymbol{x}) = \rho_{\text{fluid}} \|\boldsymbol{g}\| \max\left(0,\, h_{\text{fluid}} - \boldsymbol{x} \cdot \hat{\boldsymbol{u}}_{\text{up}}\right)$$
where $\hat{\boldsymbol{u}}_{\text{up}} = -\boldsymbol{g} / \|\boldsymbol{g}\|$ is the upward unit vector opposite to gravity, and $h_{\text{fluid}}$ is the elevation of the fluid free surface.

The inward normal surface traction on exterior boundary facets is:
$$\boldsymbol{t}(\boldsymbol{x}) = - p(\boldsymbol{x}) \boldsymbol{n}(\boldsymbol{x})$$

For each triangular boundary facet with area $A_k$ and outward unit normal $\boldsymbol{n}_k$, the exact 2nd-order surface quadrature yields the nodal force on facet vertex $i \in \{1, 2, 3\}$:
$$\boldsymbol{F}_i^{\text{facet}} = -\boldsymbol{n}_k A_k \left( \frac{p_i + p_1 + p_2 + p_3}{12} \right)$$

By Gauss's divergence theorem, the net vertical resultant over a closed submerged surface identically recovers Archimedes' buoyant force to machine precision ($< 10^{-12}$ relative error):
$$\oint_{\partial \Omega} -p \boldsymbol{n} \, dA = \rho_{\text{fluid}} V_{\text{sub}} (-\boldsymbol{g})$$
while simultaneously capturing the lateral hydrostatic compression (squeezing) of the continuum.

### 8.3 Volumetric Buoyancy Body Force (`BuoyancyLoad`)
As an upward volumetric body force opposing gravity:
$$\boldsymbol{F}_{\text{buoyancy}} = -\rho_{\text{fluid}} \int_{\Omega_{\text{sub}}} \boldsymbol{g} \, dV$$
For fully submerged continua, evaluated via the assembled mass matrix:
$$\boldsymbol{F}_{\text{buoyancy}} = \frac{\rho_{\text{fluid}}}{\rho_{\text{solid}}} \boldsymbol{M} (-\boldsymbol{g})$$
or via tetrahedral element volume summation for partially submerged bodies.

### 8.4 Usage in Forward Analyses

```python
from psierra.boundary import GravityLoad, HydrostaticPressureLoad, BuoyancyLoad

# 1. Downward gravity body force
gravity = GravityLoad(acceleration=(0.0, 0.0, -9810.0))
f_gravity = gravity.compute_force_vector(M)

# 2. Upward buoyancy load
buoyancy = BuoyancyLoad(
    fluid_density=1000e-12,  # Water / CSF: 1000 kg/m^3 in tonne/mm^3
    acceleration=(0.0, 0.0, -9810.0),
    fluid_level=80.0,
)
f_buoyancy = buoyancy.compute_force_vector(domain)

# 3. Net submerged force vector
f_net = f_gravity + f_buoyancy
```

### 8.5 Verification Examples
- **[`0501_beam.py`](../examples/05_nonlinear_dynamic/0501_beam.py) (`--buoyancy`)**: Cantilever beam under gravity and water buoyancy across all 4 analyses (Linear Static, Linear Dynamic, TL Static, TL Dynamic), demonstrating a 50% buoyant sag reduction.
- **[`0502_brain.py`](../examples/05_nonlinear_dynamic/0502_brain.py) (`--buoyancy`)**: Patient-specific MRI brain shift under gravity and CSF buoyancy across all 4 analyses, demonstrating $96.2\%$ buoyant gravitational relief and subcortical tumor drift telemetry.

---

## 9. Neurosurgical Burr Hole Brain Shift: Cortical Bulging vs. Gravitational Sagging

### 9.1 Clinical Biomechanics
During cranial burr hole surgery (e.g. chronic subdural hematoma drainage, stereotactic biopsy, ventriculostomy, or deep brain stimulation lead placement), two opposing deformation phenomena occur depending on intracranial pressure and patient posture:

1. **Cortical Bulging (Herniation / Prolapse)**:
   - *Etiology*: Intracranial hypertension, cerebral edema, hypercapnia, or subcortical tumor mass effect.
   - *Mechanics*: The rigid skull and tough dura mater normally prevent outward expansion. Drilling a $12 - 16\text{ mm}$ burr hole releases the displacement constraint ($u_n = 0$) over that circular patch. Internal turgor and ventricular pressure push the parenchyma outward, causing tissue to mushroom through the aperture into the skull defect.
   - *Clinical Risk*: Cortical strangulation, vascular compromise, and parenchymal infarction against the sharp bony edge of the burr hole.

2. **Cortical Sagging (Cerebral Collapse / Pneumocephalus)**:
   - *Etiology*: Patient in supine / semi-sitting posture with a superior nondependent burr hole (e.g., Kocher's point).
   - *Mechanics*: Dural incision allows CSF to drain out rapidly while air enters the subdural space. Draining CSF destroys Archimedean buoyancy ($96.2\%$ gravitational relief lost). Under the unbuoyed downward pull of gravity ($14.5\text{ N}$), the cerebral hemisphere sags down into the occipital skull base, dropping $5 - 12\text{ mm}$ away from the burr hole opening.
   - *Clinical Risk*: Stereotactic targeting error (2–4 mm shift in deep brain nuclei), cortical bridging vein tension, and acute subdural hemorrhage.

### 9.2 Implementation & Verification ([`0602_brain.py`](../examples/06_dynamic_relaxation/0602_brain.py), formerly `1108_burr_hole_brain_shift.py`)
Example 0602 provides an end-to-end clinical digital twin:
- **Kocher's Point Burr Hole**: Right frontal convexity ($X=26.5, Y=40.0, Z=43.0\text{ mm}$, radius $R=8.0\text{ mm}$, diameter $16.0\text{ mm}$).
- **Exported 3D Aperture Geometry**:
  - `burr_hole_bone_collar.vtp`: 3D annular cranial bone table collar showing the exact skull perforation thickness ($5.0\text{ mm}$).
  - `burr_hole_perimeter_ring.vtp`: Circular contour wireframe marking the aperture rim.
  - `cranial_meninges.vtp`: Dural surface mesh with boolean scalar field `burr_hole_aperture`.
- **Solver Strategies**:
  - **Linear Static Analysis**: Fast, direct sparse solve ($\sim 5\text{ s}$ runtime).
  - **Dynamic Relaxation Analysis**: Matrix-free explicit kinetic relaxation ($< 0.5\%$ error relative to direct static).
- **Results Summary**:
  - Bulging Case: $+4.422\text{ mm}$ outward protrusion mushrooming through the burr hole ring.
  - Sagging Case: $-4.589\text{ mm}$ inward collapse opening a pneumocephalus air gap under the burr hole.



