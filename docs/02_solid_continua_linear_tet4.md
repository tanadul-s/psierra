# 02. Solid Continua I: Linear Tetrahedral Elements (`Tet4`)

This document details the isoparametric formulation, shape function gradients, element matrix derivations, and **physical meaning** of the 4-node tetrahedral solid element (`Tet4`) implemented in `pSierra`.

---

## 1. Variational Principle of Virtual Work

The equilibrium of a deformable continuum body occupying reference volume $\Omega_0$ is governed by the Principle of Virtual Displacements:
$$\delta W = \delta W_{int} - \delta W_{ext} = 0, \quad \forall \delta \boldsymbol{u} \text{ kinematically admissible}$$

1. **Small-Strain Linear Equilibrium**:
   $$\int_{\Omega_0} \delta \boldsymbol{\varepsilon} : \boldsymbol{\sigma} \, d\Omega_0 = \int_{\Omega_0} \delta \boldsymbol{u} \cdot \boldsymbol{b} \, d\Omega_0 + \int_{\Gamma_t} \delta \boldsymbol{u} \cdot \boldsymbol{t} \, d\Gamma_0$$
2. **Total Lagrangian Non-linear Equilibrium**:
   $$\int_{\Omega_0} \delta \boldsymbol{E} : \boldsymbol{S} \, d\Omega_0 = \int_{\Omega_0} \delta \boldsymbol{u} \cdot \boldsymbol{b}_0 \, d\Omega_0 + \int_{\Gamma_{t0}} \delta \boldsymbol{u} \cdot \boldsymbol{t}_0 \, d\Gamma_0$$
   where $\boldsymbol{S}$ is the Second Piola-Kirchhoff stress, $\boldsymbol{E}$ is the Green-Lagrange strain, $\boldsymbol{b}_0$ is body force per unit reference volume, and $\boldsymbol{t}_0$ is reference traction.

#### Physical Meaning of the Principle of Virtual Work
- **Energy Balance under Virtual Perturbations**: The Principle of Virtual Work states that if a body is in true static equilibrium, the net virtual work performed by all internal stresses and external loads is identically zero for any arbitrary, infinitesimal "virtual" displacement perturbation $\delta \boldsymbol{u}$ that satisfies essential kinematic supports ($\delta \boldsymbol{u} = \boldsymbol{0}$ on $\Gamma_u$).
- **Weak Form vs. Strong Form**: The "strong form" (Newton's differential equation $\nabla \cdot \boldsymbol{\sigma} + \boldsymbol{b} = \boldsymbol{0}$) requires displacement fields to be twice differentiable ($C^1$ continuity). The "weak form" shifts one spatial derivative onto the test function $\delta \boldsymbol{u}$ via integration by parts (Green's theorem). This reduces continuity requirements to $C^0$ (piecewise linear displacements), making numerical approximations with simple tetrahedral meshes mathematically sound.

---

## 2. Geometry & Shape Function Gradients (`Tet4`)

The 4-node tetrahedron is defined by four reference vertices $\boldsymbol{X}_a = (X_a, Y_a, Z_a)$ for $a \in \{0, 1, 2, 3\}$.

```mermaid
flowchart TD
    node3["Node 3 (X3, Y3, Z3)"]
    node0["Node 0 (X0, Y0, Z0)"]
    node1["Node 1 (X1, Y1, Z1)"]
    node2["Node 2 (X2, Y2, Z2)"]

    node0 --- node1
    node1 --- node2
    node2 --- node0
    node0 --- node3
    node1 --- node3
    node2 --- node3
```

Inside the element, the reference coordinates $\boldsymbol{X}$ and displacements $\boldsymbol{u}$ are interpolated using linear shape functions $N_a(\boldsymbol{X})$:
$$\boldsymbol{X} = \sum_{a=0}^3 N_a(\boldsymbol{X}) \boldsymbol{X}_a, \quad \boldsymbol{u}(\boldsymbol{X}) = \sum_{a=0}^3 N_a(\boldsymbol{X}) \boldsymbol{u}_a$$

### 2.1 Coordinate Matrix $\boldsymbol{A}$ and Volume $V_e$
We construct the coordinate matrix $\boldsymbol{A} \in \mathbb{R}^{4 \times 4}$:
$$\boldsymbol{A} = \begin{bmatrix}
1 & X_0 & Y_0 & Z_0 \\
1 & X_1 & Y_1 & Z_1 \\
1 & X_2 & Y_2 & Z_2 \\
1 & X_3 & Y_3 & Z_3
\end{bmatrix}$$

The reference volume $V_e$ of the tetrahedron is given by:
$$V_e = \frac{1}{6} \det(\boldsymbol{A})$$
A positive volume requires right-handed vertex ordering ($\det(\boldsymbol{A}) > 0$). If $\det(\boldsymbol{A}) \le 0$, `pSierra` raises a `ValueError` alerting to element inversion or incorrect vertex ordering.

### 2.2 Shape Function Gradient Matrix $\boldsymbol{H}$
The linear shape functions satisfy the linear system:
$$\begin{bmatrix} N_0 \\ N_1 \\ N_2 \\ N_3 \end{bmatrix} = \boldsymbol{A}^{-1} \begin{bmatrix} 1 \\ X \\ Y \\ Z \end{bmatrix}$$
Taking spatial derivatives with respect to $(X, Y, Z)$ yields the constant gradient matrix $\boldsymbol{H} \in \mathbb{R}^{4 \times 3}$:
$$\boldsymbol{H} = \nabla_{\boldsymbol{X}} \boldsymbol{N} = \begin{bmatrix}
\frac{\partial N_0}{\partial X} & \frac{\partial N_0}{\partial Y} & \frac{\partial N_0}{\partial Z} \\
\frac{\partial N_1}{\partial X} & \frac{\partial N_1}{\partial Y} & \frac{\partial N_1}{\partial Z} \\
\frac{\partial N_2}{\partial X} & \frac{\partial N_2}{\partial Y} & \frac{\partial N_2}{\partial Z} \\
\frac{\partial N_3}{\partial X} & \frac{\partial N_3}{\partial Y} & \frac{\partial N_3}{\partial Z}
\end{bmatrix} = \left( \boldsymbol{A}^{-1}[1:, :] \right)^T$$

#### Physical Meaning of Shape Functions & Gradients
- **Barycentric Volume Coordinates**: Each shape function $N_a(\boldsymbol{X})$ physically represents the **ratio of sub-volumes**:
  $$N_a(\boldsymbol{X}) = \frac{V_a(\boldsymbol{X})}{V_e}$$
  where $V_a(\boldsymbol{X})$ is the volume of the smaller sub-tetrahedron formed by point $\boldsymbol{X}$ and the face opposite to node $a$. At node $a$, $N_a = 1$, and on the opposite face, $N_a = 0$.
- **Partition of Unity ($\sum_{a=0}^3 N_a = 1$)**: Ensures rigid-body translation invariance. If all four nodes are translated by a constant vector $\boldsymbol{u}_0$, any internal point displaces by $\boldsymbol{u}(\boldsymbol{X}) = \sum N_a \boldsymbol{u}_0 = \boldsymbol{u}_0$ with zero artificial strain.
- **Constant Strain Property**: Because $N_a$ are linear polynomials in $(X, Y, Z)$, their gradients $\boldsymbol{H} = \nabla N_a$ are **spatially constant**. This means every `Tet4` element deforms homogeneously with constant strain and constant stress throughout its volume.

---

## 3. Small-Strain Linear Formulation

### 3.1 Linear Strain-Displacement Matrix $\boldsymbol{B}_L$
The 6x12 strain-displacement matrix $\boldsymbol{B}_L$ maps element nodal displacements $\boldsymbol{u}^e \in \mathbb{R}^{12}$ to the 6-component infinitesimal strain vector $\boldsymbol{\varepsilon}_{voigt} = \boldsymbol{B}_L \boldsymbol{u}^e$:
$$\boldsymbol{B}_L = \begin{bmatrix} \boldsymbol{B}_0 & \boldsymbol{B}_1 & \boldsymbol{B}_2 & \boldsymbol{B}_3 \end{bmatrix}$$
where each 6x3 nodal submatrix $\boldsymbol{B}_a$ is formed directly from row $a$ of $\boldsymbol{H} = [b_a, c_a, d_a]$:
$$\boldsymbol{B}_a = \begin{bmatrix}
b_a & 0 & 0 \\
0 & c_a & 0 \\
0 & 0 & d_a \\
c_a & b_a & 0 \\
0 & d_a & c_a \\
d_a & 0 & b_a
\end{bmatrix}$$

### 3.2 Linear Element Stiffness Matrix $\boldsymbol{k}_e$
Since $\boldsymbol{B}_L$ and $\boldsymbol{C}$ are constant inside the element, the volume integral evaluates analytically without numerical quadrature:
$$\boldsymbol{k}_e = \int_{\Omega_e} \boldsymbol{B}_L^T \boldsymbol{C} \boldsymbol{B}_L \, d\Omega_e = \left( \boldsymbol{B}_L^T \boldsymbol{C} \boldsymbol{B}_L \right) V_e \in \mathbb{R}^{12 \times 12}$$

#### Physical Meaning of the Element Stiffness Matrix $\boldsymbol{k}_e$
- **Generalized Spring Network**: Entry $k_{ij}$ physically represents the **reaction force exerted at DOF $i$ when DOF $j$ undergoes a unit displacement**, with all other DOFs held fixed at zero:
  $$f_i = k_{ij} \cdot 1.0$$
- **Symmetry & Reciprocity (Betti's Theorem)**: $\boldsymbol{k}_e = \boldsymbol{k}_e^T$ reflects Maxwell-Betti reciprocal work: the work done by a unit force at DOF $i$ moving through the displacement caused by DOF $j$ equals the work done in reverse.
- **Zero Energy Modes (Rigid-Body Nullspace)**: A 3D solid element in free space has exactly 6 zero eigenvalues corresponding to the 6 rigid-body modes (3 translations, 3 rotations). Thus, $\operatorname{rank}(\boldsymbol{k}_e) = 12 - 6 = 6$.

### 3.3 Consistent Element Mass Matrix $\boldsymbol{m}_e$
The consistent mass matrix integrates the shape function products weighted by mass density $\rho$:
$$(\boldsymbol{m}_e)_{ab} = \int_{\Omega_e} \rho N_a(\boldsymbol{X}) N_b(\boldsymbol{X}) \boldsymbol{I}_3 \, d\Omega_e$$
For a 4-node tetrahedron, the exact volume integral gives:
$$\boldsymbol{m}_e = \frac{\rho V_e}{20} \begin{bmatrix}
2 \boldsymbol{I}_3 & \boldsymbol{I}_3 & \boldsymbol{I}_3 & \boldsymbol{I}_3 \\
\boldsymbol{I}_3 & 2 \boldsymbol{I}_3 & \boldsymbol{I}_3 & \boldsymbol{I}_3 \\
\boldsymbol{I}_3 & \boldsymbol{I}_3 & 2 \boldsymbol{I}_3 & \boldsymbol{I}_3 \\
\boldsymbol{I}_3 & \boldsymbol{I}_3 & \boldsymbol{I}_3 & 2 \boldsymbol{I}_3
\end{bmatrix} \in \mathbb{R}^{12 \times 12}$$

#### Physical Meaning of Consistent vs. Lumped Mass
- **Consistent Inertial Coupling**: The off-diagonal block entries ($\frac{1}{20} \rho V_e \boldsymbol{I}_3$) represent dynamic inertial coupling across vertices. When node $a$ accelerates, the continuum mass surrounding it transmits kinetic inertia to adjacent nodes $b$.
- **Preservation of Angular Momentum**: Consistent mass matrices preserve the exact rotational inertia and kinetic energy of the tetrahedral body:
  $$T = \frac{1}{2} (\dot{\boldsymbol{u}}^e)^T \boldsymbol{m}_e \dot{\boldsymbol{u}}^e = \frac{1}{2} \int_{\Omega_e} \rho \|\dot{\boldsymbol{u}}(\boldsymbol{X})\|^2 \, d\Omega_e$$
  In contrast, simple diagonal lumped mass matrices ($m_{aa} = \frac{1}{4} \rho V_e$) underestimate rotational frequencies and fail to capture high-frequency wave dispersion.

---

## 4. Total Lagrangian (TL) Non-linear Formulation

Under finite rotations and deformations, the deformation gradient $\boldsymbol{F}$ varies with displacement $\boldsymbol{u}$.

### 4.1 Deformation Gradient Evaluation
Let $\boldsymbol{x} = \boldsymbol{X} + \boldsymbol{u}$ be the 4x3 current nodal coordinate matrix:
$$\boldsymbol{F} = \frac{\partial \boldsymbol{x}}{\partial \boldsymbol{X}} = \boldsymbol{x}^T \boldsymbol{H} \in \mathbb{R}^{3 \times 3}$$

### 4.2 Non-linear Strain-Displacement Matrix $\boldsymbol{B}(\boldsymbol{u})$
The virtual variation of the Green-Lagrange strain tensor is:
$$\delta \boldsymbol{E} = \frac{1}{2} \left( \boldsymbol{F}^T \delta \boldsymbol{F} + \delta \boldsymbol{F}^T \boldsymbol{F} \right) = \boldsymbol{B}(\boldsymbol{u}) \delta \boldsymbol{u}^e$$
where:
$$\boldsymbol{B}(\boldsymbol{u}) = \boldsymbol{B}_L + \boldsymbol{B}_{NL}(\boldsymbol{u})$$
The displacement gradient $\boldsymbol{l} = \nabla_{\boldsymbol{X}} \boldsymbol{u} = \boldsymbol{u}^T \boldsymbol{H} \in \mathbb{R}^{3 \times 3}$ defines $\boldsymbol{B}_{NL}(\boldsymbol{u})$.

### 4.3 Tangent Stiffness Matrix $\boldsymbol{k}_{tan} = \boldsymbol{k}_{mat} + \boldsymbol{k}_{geo}$
Linearizing the virtual internal work $\delta W_{int} = \int_{\Omega_e} \delta \boldsymbol{E} : \boldsymbol{S} \, d\Omega_e$ with respect to nodal displacement increments $\Delta \boldsymbol{u}^e$ yields two fundamentally distinct physical contributions:
$$\boldsymbol{k}_{tan} = \boldsymbol{k}_{mat} + \boldsymbol{k}_{geo}$$

1. **Material Tangent Stiffness $\boldsymbol{k}_{mat}$**:
   $$\boldsymbol{k}_{mat} = \int_{\Omega_e} \boldsymbol{B}^T \boldsymbol{C} \boldsymbol{B} \, d\Omega_e = \left( \boldsymbol{B}^T \boldsymbol{C} \boldsymbol{B} \right) V_e$$
2. **Geometric (Initial-Stress) Tangent Stiffness $\boldsymbol{k}_{geo}$**:
   $$\boldsymbol{k}_{geo} = \int_{\Omega_e} \boldsymbol{G}^T \hat{\boldsymbol{S}} \boldsymbol{G} \, d\Omega_e = \left( \boldsymbol{G}^T \hat{\boldsymbol{S}} \boldsymbol{G} \right) V_e$$
   where $\boldsymbol{G} \in \mathbb{R}^{9 \times 12}$ maps nodal displacements to the 9-element displacement gradient vector, and $\hat{\boldsymbol{S}} = \boldsymbol{I}_3 \otimes \boldsymbol{S} \in \mathbb{R}^{9 \times 9}$ is the Kronecker product of the 2nd Piola-Kirchhoff stress tensor.

#### Deep Physical Meaning of Material vs. Geometric Stiffness
- **Material Stiffness $\boldsymbol{k}_{mat}$ (Constitutive Resistance)**:
  Represents the resistance of the internal atomic bonds and polymer chains against incremental stretching, shearing, and volumetric change. It depends strictly on the constitutive tangent tensor $\boldsymbol{C}$.
- **Geometric Stiffness $\boldsymbol{k}_{geo}$ (Stress-Stiffening & Buckling)**:
  Arises purely because **pre-existing internal stresses $\boldsymbol{S}$ rotate as the geometry deforms**:
  - **Tensile Pre-stress ($\boldsymbol{S} > 0 \implies \boldsymbol{k}_{geo} > 0$)**: Produces **stress-stiffening**. Think of a guitar string or trampoline membrane: the higher the tension, the stiffer the structure becomes against lateral deflection, and the higher its natural vibration frequency.
  - **Compressive Pre-stress ($\boldsymbol{S} < 0 \implies \boldsymbol{k}_{geo} < 0$)**: Produces **stress-softening**. As compressive load increases, $\boldsymbol{k}_{geo}$ becomes negative, reducing the total tangent stiffness $\boldsymbol{k}_{tan} = \boldsymbol{k}_{mat} - |\boldsymbol{k}_{geo}|$. When the negative geometric stiffness completely cancels the material stiffness ($\det(\boldsymbol{k}_{tan}) = 0$), the structure loses stability and **structural buckling** occurs!

### 4.4 Internal Force Vector $\boldsymbol{f}_{int}$
The element internal restoring force is:
$$\boldsymbol{f}_{int} = \int_{\Omega_e} \boldsymbol{B}^T \boldsymbol{S}_{voigt} \, d\Omega_e = \left( \boldsymbol{B}^T \boldsymbol{S}_{voigt} \right) V_e \in \mathbb{R}^{12}$$
- **Physical Meaning**: $\boldsymbol{f}_{int}$ represents the net elastic forces that the deformed material fibers exert back onto the 4 vertices to return to the undeformed reference state. In static equilibrium, the sum of internal forces at every free node must exactly balance the applied external loads ($\boldsymbol{f}_{int} = \boldsymbol{f}_{ext}$).

**The same force without $\boldsymbol{B}$.** $\boldsymbol{S}$ is symmetric, so only the symmetric part of $\boldsymbol{F}^T\delta\boldsymbol{F}$ does work:
$$\delta\boldsymbol{E} : \boldsymbol{S} = (\boldsymbol{F}^T \delta\boldsymbol{F}) : \boldsymbol{S} = \delta\boldsymbol{F} : \boldsymbol{P}, \qquad \boldsymbol{P} = \boldsymbol{F}\boldsymbol{S}$$
$\boldsymbol{P}$ is the first Piola–Kirchhoff stress. With $\boldsymbol{H}_a = \nabla_{\boldsymbol{X}} N_a$ (row $a$ of $\boldsymbol{H}$, as a column vector) and $\delta\boldsymbol{F} = \sum_a \delta\boldsymbol{u}_a \otimes \boldsymbol{H}_a$, the virtual work is $V_e \sum_a \delta\boldsymbol{u}_a \cdot \boldsymbol{P}\boldsymbol{H}_a$, and the force on node $a$ is
$$\boxed{\ \boldsymbol{f}_a = V_e\, \boldsymbol{P}\, \boldsymbol{H}_a, \qquad a = 0,\dots,3\ }$$
- **Meaning**: $\boldsymbol{H}_a$ is normal to the face opposite node $a$ and points towards the node. With $A_a$ the reference area of that face and $\boldsymbol{N}_a$ its outward normal, $V_e \boldsymbol{H}_a = -\tfrac13 A_a \boldsymbol{N}_a$. The nodal force is therefore minus one third of the traction force $\boldsymbol{P}\boldsymbol{N}_a A_a$ on the opposite face.
- **Balance**: $\sum_a \boldsymbol{H}_a = \boldsymbol{0}$, so the four forces add up to zero.

---

## 5. Computational & Algorithmic Notes

Notes 1 and 2 describe the kernels for a single element, which are written for reading and serve as the reference in the tests. The domains use the batched kernels of note 3, which evaluate $p$ elements at once ([Chapter 05, §1.4](05_system_assembly_boundaries_and_domain_coupling.md)).

1. **Constant Strain Tetrahedra (CST) Advantage**:
   Because $\boldsymbol{H}$, $\boldsymbol{F}$, $\boldsymbol{B}$, and $\boldsymbol{S}$ are spatially constant inside a 4-node tetrahedron, all volume integrals reduce to a single evaluation multiplied by $V_e$. No multi-point Gauss integration loops are required, making `Tet4` extremely fast.
2. **Kronecker Structure in Geometric Stiffness**:
   Instead of looping over nodes, `pSierra` constructs $\hat{\boldsymbol{S}}$ using `np.kron(np.identity(3), S)` and evaluates:
   ```python
   S_hat = np.kron(np.identity(3, dtype=np.float64), S)
   k_geo = (G.T @ S_hat @ G) * V
   ```
3. **Batched Kernels**:
   Three formulas are rewritten so that they need fewer operations and no loop. The results equal the single-element kernels to a relative error below $10^{-11}$, and energy, force and tangent match each other by finite differences ([`test_batched_assembly_solid.py`](../tests/test_batched_assembly_solid.py)).
   - **Gradients from edges** (`compute_batch_reference`). With the edges $\boldsymbol{a}, \boldsymbol{b}, \boldsymbol{c}$ from node 0 to nodes 1, 2, 3, the condition $N_1 = 1$ at node 1 and $0$ at the other nodes gives $\boldsymbol{H}_1 \cdot \boldsymbol{a} = 1$, $\boldsymbol{H}_1 \cdot \boldsymbol{b} = \boldsymbol{H}_1 \cdot \boldsymbol{c} = 0$. So $\boldsymbol{H}_1$ is parallel to $\boldsymbol{b}\times\boldsymbol{c}$, and cyclically:
     $$d = \boldsymbol{a}\cdot(\boldsymbol{b}\times\boldsymbol{c}) = 6V_e, \quad \boldsymbol{H}_1 = \frac{\boldsymbol{b}\times\boldsymbol{c}}{d}, \quad \boldsymbol{H}_2 = \frac{\boldsymbol{c}\times\boldsymbol{a}}{d}, \quad \boldsymbol{H}_3 = \frac{\boldsymbol{a}\times\boldsymbol{b}}{d}, \quad \boldsymbol{H}_0 = -(\boldsymbol{H}_1+\boldsymbol{H}_2+\boldsymbol{H}_3)$$
     This replaces the inverse of the $4\times4$ matrix $\boldsymbol{A}$ (§2.2).
   - **Force** (`compute_batch_forces`): $\boldsymbol{f}_a = V_e \boldsymbol{P}\boldsymbol{H}_a$ (§4.4). Neither $\boldsymbol{B}$ nor the material tangent is formed. `Tet4Linear` uses the same form with $\boldsymbol{\sigma} = \boldsymbol{C}:\boldsymbol{\varepsilon}$ in place of $\boldsymbol{P}$.
   - **Tangent** (`compute_batch_forces_and_tangents`): $\boldsymbol{B}$ follows directly from $\boldsymbol{F}$, without splitting it into $\boldsymbol{B}_L + \boldsymbol{B}_{NL}$, and the geometric part needs neither $\boldsymbol{G}$ nor $\hat{\boldsymbol{S}}$. For node $a$, component $i$ and Voigt row $(I,J)$:
     $$B_{(IJ),(ai)} = \begin{cases} F_{iI} H_{aI} & I = J \\ F_{iI} H_{aJ} + F_{iJ} H_{aI} & I \ne J \end{cases}, \qquad (k_{geo})_{(ai),(bj)} = \delta_{ij}\, V_e\, \boldsymbol{H}_a^T \boldsymbol{S}\, \boldsymbol{H}_b$$
     $\boldsymbol{F} = \boldsymbol{I}$ gives $\boldsymbol{B}_L$, which `compute_batch_linear_stiffness_matrices` uses.

---

## 6. The Corotational Formulation (`Tet4Corotational`)

While the **Total Lagrangian** formulation integrates non-linear Green-Lagrange strains $\boldsymbol{E}$ and Second Piola-Kirchhoff stresses $\boldsymbol{S}$, `pSierra` also provides an alternative, high-performance kinematic engine for geometric non-linearities: **The Corotational (CR) Formulation** implemented in [`Tet4Corotational`](../src/psierra/element/tet4_corotational.py).

```mermaid
flowchart LR
    X["Reference Geometry X"] -->|Finite Rigid Rotation R| p["Unrotated Local Frame p"]
    p -->|Small Strain Hookean K0| fl["Local Elastic Force f_l = K_0 u_l"]
    fl -->|Rotate to Global Frame R| fint["Global Force f_int = R f_l"]
```

### 6.1 Physical Motivation: Elimination of Artificial Volume Ballooning
In classical infinitesimal linear elasticity ($\boldsymbol{K}_0 \boldsymbol{u} = \boldsymbol{f}$), rotations are approximated as $\boldsymbol{\varepsilon} = \frac{1}{2}(\nabla \boldsymbol{u} + \nabla \boldsymbol{u}^T)$. When an element undergoes a finite rigid-body rotation $\theta$, linear elasticity evaluates a spurious, non-zero strain:
$$\varepsilon_{xx} = \cos\theta - 1 \ne 0$$
This causes rotating linear elements to artificially expand and "balloon" in volume, generating massive unphysical restoring forces (hundreds of Newtons for a simple rotation!).

The corotational formulation resolves this by **decoupling rigid-body rotation from purely deformational distortion**:
1. **Constant Deformation Gradient**: Because displacement in `Tet4` is linear, $\boldsymbol{F} = \boldsymbol{x}^T \boldsymbol{H} \in \mathbb{R}^{3 \times 3}$ is strictly constant across the entire tetrahedron.
2. **Polar Decomposition via SVD**: We decompose $\boldsymbol{F}$ into a pure rotation $\boldsymbol{R} \in \mathrm{SO}(3)$ and right stretch $\boldsymbol{U}$:
   $$\boldsymbol{F} = \boldsymbol{R} \boldsymbol{U}, \quad \text{where } \boldsymbol{F} = \boldsymbol{W} \boldsymbol{\Sigma} \boldsymbol{V}^T \implies \boldsymbol{R} = \boldsymbol{W} \boldsymbol{V}^T$$
3. **Local Deformational Displacements**: We rotate the deformed vertices back into the element's local frame:
   $$\boldsymbol{p}_i = \boldsymbol{R}^T \boldsymbol{x}_i \implies \boldsymbol{u}_{l, i} = \boldsymbol{p}_i - \boldsymbol{X}_i$$
   Under a pure rigid-body rotation ($\boldsymbol{x}_i = \boldsymbol{R} \boldsymbol{X}_i$), $\boldsymbol{p}_i = \boldsymbol{X}_i$, yielding identically **zero local displacement** ($\boldsymbol{u}_l = \boldsymbol{0}$) and **zero artificial force**!
4. **Local and Global Force Assembly**:
   $$\boldsymbol{f}_l = \boldsymbol{K}_0 \boldsymbol{u}_l \in \mathbb{R}^{12}, \quad \boldsymbol{f}_{int} = \boldsymbol{\mathcal{R}} \boldsymbol{f}_l \in \mathbb{R}^{12}$$
   where $\boldsymbol{\mathcal{R}} = \operatorname{diag}(\boldsymbol{R}, \boldsymbol{R}, \boldsymbol{R}, \boldsymbol{R}) \in \mathbb{R}^{12 \times 12}$.
5. **Energy and Consistent Tangent Stiffness Matrix**:
   The force is the gradient of $\Pi_e = \tfrac{V_e}{2}(\boldsymbol{U}-\boldsymbol{I}):\boldsymbol{C}:(\boldsymbol{U}-\boldsymbol{I})$, and its first Piola–Kirchhoff stress is $\boldsymbol{P} = \boldsymbol{R}\boldsymbol{\sigma}$, $\boldsymbol{\sigma} = \boldsymbol{C}:(\boldsymbol{U}-\boldsymbol{I})$ (isotropic $\boldsymbol{C}$). Its derivative needs the variation of the rotation. With $\boldsymbol{A} = \boldsymbol{R}^T\delta\boldsymbol{F}$ and $\boldsymbol{\Omega} = \boldsymbol{R}^T\delta\boldsymbol{R} = [\boldsymbol{\omega}]_\times$:
   $$\boldsymbol{\omega} = \big(\operatorname{tr}(\boldsymbol{U})\boldsymbol{I} - \boldsymbol{U}\big)^{-1}\operatorname{axial}(\boldsymbol{A} - \boldsymbol{A}^T), \qquad \delta\boldsymbol{U} = \boldsymbol{A} - \boldsymbol{\Omega}\boldsymbol{U}, \qquad \delta\boldsymbol{P} = \boldsymbol{R}\big(\boldsymbol{\Omega}\boldsymbol{\sigma} + \boldsymbol{C}:\delta\boldsymbol{U}\big)$$
   `Tet4Corotational._compute_consistent_tangent` assembles $\boldsymbol{K}_{tan}$ from $\delta\boldsymbol{P}$. Dropping the $\boldsymbol{\Omega}\boldsymbol{\sigma}$ term gives the common "warped" stiffness $\boldsymbol{\mathcal{R}}\boldsymbol{K}_0\boldsymbol{\mathcal{R}}^T$, which is positive semi-definite but only approximate. It was 2–11 % off the true derivative under large rotation, so Newton converged linearly, and `0401` reached only 7 of 20 load steps. The consistent tangent matches central differences to $10^{-9}$ (`test_tangent_matches_finite_differences` in [`tests/test_element_tet4_corotational.py`](../tests/test_element_tet4_corotational.py)). It is symmetric but not positive semi-definite in general: along a rigid rotation $\boldsymbol{w} = \boldsymbol{\Omega}\boldsymbol{x}$ its curvature is $\boldsymbol{w}^T\boldsymbol{K}\boldsymbol{w} = -\boldsymbol{f}\cdot\boldsymbol{\Omega}^2\boldsymbol{x}$, which is nonzero for a stressed element.

### 6.2 Comparison: Linear vs. Corotational vs. Total Lagrangian

| Feature | Linear Hookean (`Tet4`) | Corotational Hookean (`Tet4Corotational`) | Total Lagrangian (`Tet4` + `NeoHookean`) |
|---|---|---|---|
| **Rigid Rotation Invariance** | ❌ Fails (artificial dilation) | ✅ **Exact machine zero** ($< 10^{-11}$ N) | ✅ Exact machine zero |
| **Local Strains Handled** | Infinitesimal ($< 5\%$) | Moderate ($\le 15\%$) | Arbitrary Large Strains ($> 100\%$) |
| **Computational Speed** | Single linear solve | Very fast (reuses reference $\boldsymbol{K}_0$) | Tensor quadrature per iteration |
| **Inversion Vulnerability** | None | Line search handles $\det(\boldsymbol{F}) \le 0$ | Highly sensitive to negative $\det(\boldsymbol{F})$ |

---

## 7. Code Implementation Map

| Mathematical Quantity | Formula | Source File | Method |
|---|---|---|---|
| Volume & Gradients | $V_e = \frac{\det(\boldsymbol{A})}{6}, \boldsymbol{H}$ | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_volume_and_gradients()` |
| Linear $\boldsymbol{B}_L$ Matrix | $\boldsymbol{B}_L \in \mathbb{R}^{6 \times 12}$ | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_linear_B_matrix()` |
| Non-linear $\boldsymbol{B}(\boldsymbol{u})$ | $\boldsymbol{B}_L + \boldsymbol{B}_{NL}(\boldsymbol{u})$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py) | `Tet4TotalLagrangian.compute_nonlinear_B_matrix()` |
| Geometric Matrix $\boldsymbol{G}$ | $\boldsymbol{G} \in \mathbb{R}^{9 \times 12}$ | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_geometric_matrix()` |
| Linear Stiffness $\boldsymbol{k}_e$ | $(\boldsymbol{B}_L^T \boldsymbol{C} \boldsymbol{B}_L) V_e$ | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_linear_stiffness_matrix()` |
| Consistent Mass $\boldsymbol{m}_e$ | $\frac{\rho V_e}{20} [\dots]$ | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_mass_matrix()` |
| TL Tangent Stiffness $\boldsymbol{k}_{tan}$ | $\boldsymbol{k}_{mat} + \boldsymbol{k}_{geo}$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py) | `Tet4TotalLagrangian.compute_nonlinear_force_and_tangent_stiffness()` |
| TL Internal Force $\boldsymbol{f}_{int}$ | $(\boldsymbol{B}^T \boldsymbol{S}_{voigt}) V_e$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py) | `Tet4TotalLagrangian.compute_nonlinear_force_and_tangent_stiffness()` |
| Batched $V_e, \boldsymbol{H}$ | Edge cross products (§5) | [`tet4_base.py`](../src/psierra/element/tet4_base.py) | `Tet4Base.compute_batch_reference()` |
| Batched $\boldsymbol{f}_{int}$ | $\boldsymbol{f}_a = V_e \boldsymbol{P} \boldsymbol{H}_a$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py), [`tet4_linear.py`](../src/psierra/element/tet4_linear.py) | `compute_batch_forces()` |
| Batched $\boldsymbol{k}_{tan}$ | $V_e \boldsymbol{B}^T \boldsymbol{C} \boldsymbol{B} + \boldsymbol{k}_{geo}$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py) | `Tet4TotalLagrangian.compute_batch_forces_and_tangents()` |
| Batched Energy | $V_e \Psi(\boldsymbol{F})$ | [`tet4_total_lagrangian.py`](../src/psierra/element/tet4_total_lagrangian.py) | `Tet4TotalLagrangian.compute_batch_strain_energies()` |
| Polar Decomposition | $\boldsymbol{F} = \boldsymbol{R} \boldsymbol{U}$ | [`tet4_corotational.py`](../src/psierra/element/tet4_corotational.py) | `Tet4Corotational.compute_polar_decomposition()` |
| Corotational $\boldsymbol{f}_{int}, \boldsymbol{K}_{tan}$ | $\boldsymbol{\mathcal{R}} \boldsymbol{K}_0 \boldsymbol{u}_l$; $\boldsymbol{K}_{tan}$ from $\delta\boldsymbol{P}$ (§6.1) | [`tet4_corotational.py`](../src/psierra/element/tet4_corotational.py) | `Tet4Corotational.compute_nonlinear_force_and_tangent_stiffness()` |
| Corotational Cauchy Stress | $\boldsymbol{\sigma} = \boldsymbol{R} \boldsymbol{\sigma}_l \boldsymbol{R}^T$ | [`tet4_corotational.py`](../src/psierra/element/tet4_corotational.py) | `Tet4Corotational.compute_corotational_stress()` |

---

## 8. References & Further Reading

- **C.A. Felippa**, *A Systematic Approach to the Element-Independent Corotational Formulation*, Computer Methods in Applied Mechanics and Engineering, 2000.
- **M. Müller et al.**, *Point Based Animation of Deformable Objects*, Eurographics/ACM SIGGRAPH, 2004.
- **K.J. Bathe**, *Finite Element Procedures*, Chapter 5: Inelastic and Large Deformation Analysis.
- **T. Belytschko et al.**, *Nonlinear Finite Elements for Continua and Structures*, Chapter 4: Continuum Elements.
- **O.C. Zienkiewicz et al.**, *The Finite Element Method*, Chapter 6: Tetrahedral Elements.

---

### Next Step in the Pedagogical Path
While `Tet4` provides the foundational building block for 3D continua, its constant-strain nature causes severe **artificial shear locking** under bending and **volumetric locking** in incompressible tissues. 
- Proceed to **[03. Solid Continua II: Higher-Order Elements & Quadrature (`Tet10`)](03_solid_continua_quadratic_tet10_and_quadrature.md)** to explore quadratic serendipity shape functions, simplex numerical cubature, and locking alleviation.
