# Chapter 09: Energy-Conserving Sampling and Weighting (ECSW) Hyper-Reduction

Energy-Conserving Sampling and Weighting (ECSW) addresses the fundamental computational bottleneck of projection-based reduced-order modeling for **nonlinear, finite-strain, and hyperelastic mechanics**. While standard POD-Galerkin projection compresses the system state to generalized coordinates $\boldsymbol{u}_r \in \mathbb{R}^r$ ($r \ll n$), evaluating nonlinear internal forces $\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r)$ and tangent stiffness $\boldsymbol{K}_{r, t}(\boldsymbol{u}_r)$ naively still requires iterating over all $N_e$ elements in the full mesh every Newton-Raphson iteration.

ECSW resolves this bottleneck by determining a sparse cubature sub-mesh of elements (the **Reduced Integration Domain**, RID) with strictly positive weights $w_e > 0$, reducing evaluation costs from $\mathcal{O}(N_e)$ to $\mathcal{O}(|\text{RID}|)$ while preserving exact tangent stiffness symmetry, energy conservation, and numerical stability.

---

## 1. Mathematical Formulation

### 1.1 The Nonlinear Lifting Bottleneck in Projection-Based ROM
In nonlinear finite element analysis, the global internal force vector is the assembly of element contributions:
$$\boldsymbol{F}_{\text{int}}(\boldsymbol{u}) = \sum_{e=1}^{N_e} \boldsymbol{L}_e^T \boldsymbol{f}_{\text{int}, e}(\boldsymbol{u}_e)$$
where $\boldsymbol{L}_e \in \mathbb{R}^{n_e \times n}$ gathers element degrees of freedom and $\boldsymbol{f}_{\text{int}, e}(\boldsymbol{u}_e) = \int_{\Omega_e} \boldsymbol{B}^T \boldsymbol{S} \, d\Omega$.

Under classical POD-Galerkin projection $\boldsymbol{u} \approx \boldsymbol{\Phi} \boldsymbol{u}_r$, the reduced internal force is:
$$\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r) = \boldsymbol{\Phi}^T \boldsymbol{F}_{\text{int}}(\boldsymbol{\Phi} \boldsymbol{u}_r) = \sum_{e=1}^{N_e} \boldsymbol{\Phi}_e^T \boldsymbol{f}_{\text{int}, e}(\boldsymbol{\Phi}_e \boldsymbol{u}_r)$$
where $\boldsymbol{\Phi}_e = \boldsymbol{L}_e \boldsymbol{\Phi} \in \mathbb{R}^{n_e \times r}$.

> [!WARNING]
> Because $\boldsymbol{f}_{\text{int}, e}$ is a nonlinear function of displacement, the projection $\boldsymbol{\Phi}^T$ cannot pass through the sum to precompute reduced operators. Even though $\boldsymbol{f}_{r, \text{int}}$ has dimension $r \approx 5$, evaluating it still requires evaluating all $N_e \sim 10^4\text{--}10^5$ elements in the mesh at every iteration of every time step, completely destroying real-time performance.

---

### 1.2 The ECSW Cubature Approximation
Instead of summing over all $N_e$ elements with unit weight, ECSW approximates the reduced internal virtual work using a tiny subset of elements $\tilde{\mathcal{E}} \subset \{1, \dots, N_e\}$ ($|\tilde{\mathcal{E}}| \ll N_e$) and strictly positive weights $w_e > 0$:
$$\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r) \approx \sum_{e \in \tilde{\mathcal{E}}} w_e \boldsymbol{\Phi}_e^T \boldsymbol{f}_{\text{int}, e}(\boldsymbol{\Phi}_e \boldsymbol{u}_r)$$

Differentiating with respect to generalized coordinates $\boldsymbol{u}_r$ yields the hyper-reduced tangent stiffness matrix:
$$\boldsymbol{K}_{r, t}(\boldsymbol{u}_r) = \frac{\partial \boldsymbol{f}_{r, \text{int}}}{\partial \boldsymbol{u}_r} \approx \sum_{e \in \tilde{\mathcal{E}}} w_e \boldsymbol{\Phi}_e^T \boldsymbol{K}_{t, e}(\boldsymbol{\Phi}_e \boldsymbol{u}_r) \boldsymbol{\Phi}_e$$
where $\boldsymbol{K}_{t, e} = \frac{\partial \boldsymbol{f}_{\text{int}, e}}{\partial \boldsymbol{u}_e}$ is the elemental material and geometric tangent stiffness.

**Several materials.** With one material per region ([Chapter 05, §1.3](05_system_assembly_boundaries_and_domain_coupling.md)) each $\boldsymbol{f}_{\text{int}, e}$ uses the material of its region, in the training as well as online (`domain.element_at(e)`). The method does not change: the regions only decide which law an element follows. The same holds for DEIM.

**Prescribed displacements.** Non-zero Dirichlet values $\boldsymbol{u}_p$ move the elements directly:
$$\boldsymbol{u}_e = \boldsymbol{\Phi}_e \boldsymbol{u}_r + \lambda\, \boldsymbol{u}_{p,e}$$
The rows of $\boldsymbol{\Phi}$ at prescribed DOFs are taken as zero, so that the motion is not counted twice and $\boldsymbol{f}_{r, \text{int}}$ contains no reaction forces. $\lambda$ is `model.prescribed_factor`: 1 by default, ramped by the static solver and by `load_schedule` of the quasi-static solver. A new dynamic or relaxation run starts with $\lambda = 1$. The reported strain energy $\tfrac12 \boldsymbol{u}_r^T\boldsymbol{f}_{r,\text{int}}$ leaves out the work of the reactions at a moved boundary. A constant load $-\boldsymbol{K}_{fp}\boldsymbol{u}_p$, as in the linear model of [Chapter 08](08_model_order_reduction_pod_galerkin.md), would be exact only for linear elements. If the snapshots contain such a motion, pass `free_dofs` to the training, which then uses the same zero rows. DEIM treats $\boldsymbol{u}_p$ in the same way; its force snapshots must contain the motion.

**Local elements only.** Both ECSW and DEIM need $\boldsymbol{f}_{\text{int}, e}$ to depend on $\boldsymbol{u}_e$ alone. `Tet4Fbar` averages $J$ over neighbouring elements, so its force is not a sum of such terms and the reduced models raise `ValueError` for it ([`check_elements_are_local`](../src/psierra/hyperreduction/elements.py)).

---

### 1.3 Energy Conservation & Exact Tangent Symmetry
Unlike point-collocation hyper-reduction techniques (such as DEIM or Gappy POD) which perform oblique projections that break variational symmetry, ECSW is fundamentally **energy-conserving**:

1. **Symmetric Tangent Stiffness**:
   For any hyperelastic material (e.g. Neo-Hookean, Mooney-Rivlin, Yeoh), the element tangent stiffness is symmetric: $\boldsymbol{K}_{t, e} = \boldsymbol{K}_{t, e}^T$. Because $w_e > 0$:
   $$\boldsymbol{K}_{r, t}^T = \sum_{e \in \tilde{\mathcal{E}}} w_e \left( \boldsymbol{\Phi}_e^T \boldsymbol{K}_{t, e} \boldsymbol{\Phi}_e \right)^T = \sum_{e \in \tilde{\mathcal{E}}} w_e \boldsymbol{\Phi}_e^T \boldsymbol{K}_{t, e}^T \boldsymbol{\Phi}_e = \boldsymbol{K}_{r, t}$$
   Exact symmetry is guaranteed at all deformation states.

2. **Positive Definiteness**:
   In stable elastic regimes where $\boldsymbol{K}_{t, e}$ is positive semi-definite and $\boldsymbol{\Phi}$ has full column rank $r$, $\boldsymbol{K}_{r, t}$ is strictly symmetric positive definite (SPD):
   $$\boldsymbol{v}_r^T \boldsymbol{K}_{r, t} \boldsymbol{v}_r = \sum_{e \in \tilde{\mathcal{E}}} w_e (\boldsymbol{\Phi}_e \boldsymbol{v}_r)^T \boldsymbol{K}_{t, e} (\boldsymbol{\Phi}_e \boldsymbol{v}_r) > 0 \quad \forall \, \boldsymbol{v}_r \neq \boldsymbol{0}$$
   This eliminates artificial energy creation and numerical instability during long-duration dynamic simulations.

---

### 1.4 Offline Training Matrix & Sparse NNLS Formulation
Across $m$ training displacement snapshot states $\boldsymbol{u}^{(1)}, \boldsymbol{u}^{(2)}, \dots, \boldsymbol{u}^{(m)}$, the exact projected virtual work contribution of element $e$ is:
$$\boldsymbol{c}_e^{(k)} = \boldsymbol{\Phi}_e^T \boldsymbol{f}_{\text{int}, e}(\boldsymbol{u}_e^{(k)}) \in \mathbb{R}^r$$

Stacking across all $m$ snapshots yields the element column vector $\boldsymbol{a}_e \in \mathbb{R}^{m \cdot r}$:
$$\boldsymbol{a}_e = \begin{bmatrix} \boldsymbol{c}_e^{(1)} \\ \boldsymbol{c}_e^{(2)} \\ \vdots \\ \boldsymbol{c}_e^{(m)} \end{bmatrix} \in \mathbb{R}^{m \cdot r}, \quad \boldsymbol{A} = \begin{bmatrix} \boldsymbol{a}_1 & \boldsymbol{a}_2 & \cdots & \boldsymbol{a}_{N_e} \end{bmatrix} \in \mathbb{R}^{(m \cdot r) \times N_e}$$

The exact full-order target vector across all training states is:
$$\boldsymbol{b} = \sum_{e=1}^{N_e} \boldsymbol{a}_e = \boldsymbol{A} \boldsymbol{1}_{N_e} \in \mathbb{R}^{m \cdot r}$$

Snapshots with large forces dominate $\|\boldsymbol{A}\boldsymbol{w} - \boldsymbol{b}\|$, so small ones may be reproduced poorly even when the total error is small. With `normalize_snapshots=True`, [`ECSWTrainingMatrix.build`](../src/psierra/hyperreduction/ecsw.py) divides the $r$ rows of snapshot $k$ by $\|\boldsymbol{b}^{(k)}\|_2$, so that each snapshot counts equally (example 0906: gravity poses were 98 % of the unscaled total, and the probe patches had 5–7 % error each).

With `include_stiffness=True` the matrix gets $r(r+1)/2$ more rows per element: the upper triangle of $\boldsymbol{\Phi}_e^T \boldsymbol{K}_{t,e}(\boldsymbol{0}) \boldsymbol{\Phi}_e$, scaled to the average row norm of the force rows. For `HGO` with `tension_only=True` these rows are defined only up to the fiber terms: the tangent jumps at zero strain, so round-off decides which fibers count (up to 1.8 % per element).

The snapshots contain displacements but no history, so a viscoelastic material is trained with its instantaneous elastic force. Once a time step has been set on it, the training raises `ValueError` ([`check_no_time_step`](../src/psierra/hyperreduction/elements.py)); train on a domain with new material objects.

We seek a sparse non-negative weight vector $\boldsymbol{w} \in \mathbb{R}^{N_e}$ that minimizes the virtual work residual:
$$\min_{\boldsymbol{w} \ge \boldsymbol{0}} \|\boldsymbol{A} \boldsymbol{w} - \boldsymbol{b}\|_2^2 \quad \text{subject to} \quad \|\boldsymbol{w}\|_0 \ll N_e$$

#### Greedy Active-Set Column Selection Algorithm (Farhat et al., 2014)
1. Initialize $\tilde{\mathcal{E}} = \emptyset$, $\boldsymbol{w} = \boldsymbol{0}$, residual $\boldsymbol{r} = \boldsymbol{b}$.
2. While $\|\boldsymbol{r}\|_2 / \|\boldsymbol{b}\|_2 > \tau$ and $|\tilde{\mathcal{E}}| < p_{\max}$:
   * **Score candidate elements**: $s_e = \frac{\boldsymbol{a}_e^T \boldsymbol{r}}{\|\boldsymbol{a}_e\|_2 + \epsilon}$ for $e \notin \tilde{\mathcal{E}}$.
   * **Select best element**: $e^* = \operatorname{argmax}_{e \notin \tilde{\mathcal{E}}} s_e$.
   * **Update active set**: $\tilde{\mathcal{E}} \leftarrow \tilde{\mathcal{E}} \cup \{e^*\}$.
   * **Solve constrained NNLS**: $\boldsymbol{w}_{\tilde{\mathcal{E}}} = \operatorname{argmin}_{\boldsymbol{w}_{\tilde{\mathcal{E}}} \ge \boldsymbol{0}} \|\boldsymbol{A}_{:, \tilde{\mathcal{E}}} \boldsymbol{w}_{\tilde{\mathcal{E}}} - \boldsymbol{b}\|_2$ via `scipy.optimize.nnls`.
   * **Prune zero weights**: $\tilde{\mathcal{E}} = \{e \in \tilde{\mathcal{E}} \mid w_e > \epsilon\}$.
   * **Update residual**: $\boldsymbol{r} = \boldsymbol{b} - \boldsymbol{A}_{:, \tilde{\mathcal{E}}} \boldsymbol{w}_{\tilde{\mathcal{E}}}$.
3. Return optimal Reduced Integration Domain $\tilde{\mathcal{E}}$ and cubature weights $\boldsymbol{w}_{\tilde{\mathcal{E}}} > \boldsymbol{0}$.

---

## 2. Hyper-Reduced Nonlinear Solvers

### 2.1 Static Equilibrium (Newton-Raphson on $\mathbb{R}^r$)
Solves $\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r) - \boldsymbol{f}_{r, \text{ext}} = \boldsymbol{0}$ iteratively:
$$\boldsymbol{K}_{r, t}(\boldsymbol{u}_r^{(k)}) \Delta \boldsymbol{u}_r = -(\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r^{(k)}) - \boldsymbol{f}_{r, \text{ext}})$$
$$\boldsymbol{u}_r^{(k+1)} = \boldsymbol{u}_r^{(k)} + \Delta \boldsymbol{u}_r$$
Because $r \approx 5$, the linear system is solved via dense Cholesky in nanoseconds. Implemented in [`HyperReducedStaticSolver`](../src/psierra/hyperreduction/static.py).

With `n_increments` $= n$, increment $i$ uses the load $\tfrac{i}{n}\boldsymbol{f}_{r,\text{ext}}$ and $\lambda = \tfrac{i}{n}$. The residual is relative to $\max(\|\boldsymbol{f}_{r,\text{ext}}\|, \lambda\|\boldsymbol{\Phi}_f^T \boldsymbol{K}_{fp}\boldsymbol{u}_p\|, 1)$ (`compute_reference_force`). There is no line search, so a large $\boldsymbol{u}_p$ needs several increments. `last_converged` is False if an increment did not reach the tolerance.

For viscoelastic materials each converged increment advances and commits the history with the time step set on the model (`model.set_time_step`; without one the response is instantaneous). An increment that does not converge raises `RuntimeError`. A converged `relax` call of [`HyperReducedDynamicRelaxationSolver`](../src/psierra/hyperreduction/dynamic_relaxation.py) counts as one such increment. After an error, the static and quasi-static solvers return to the last converged state: $\boldsymbol{u}_r$, $\lambda$ and the history.

### 2.2 Nonlinear Dynamics (Generalized-$\alpha$ on $\mathbb{R}^r$)
Solves the second-order nonlinear equations of motion:
$$\boldsymbol{M}_r \ddot{\boldsymbol{u}}_r + \boldsymbol{C}_r \dot{\boldsymbol{u}}_r + \boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_r) = \boldsymbol{f}_{r, \text{ext}}(t)$$
using the Generalized-$\alpha$ predictor-corrector scheme. At each time step:
$$\boldsymbol{K}_{\text{eff}, r} \Delta \boldsymbol{u}_r = \boldsymbol{R}_{\text{dyn}}$$
where:
$$\boldsymbol{K}_{\text{eff}, r} = (1 - \alpha_m) a_0 \boldsymbol{M}_r + (1 - \alpha_f) a_1 \boldsymbol{C}_r + (1 - \alpha_f) \boldsymbol{K}_{r, t}(\boldsymbol{u}_{r, \text{mid}})$$
$$\boldsymbol{R}_{\text{dyn}} = \boldsymbol{f}_{r, \text{ext}} - \boldsymbol{M}_r \boldsymbol{a}_{r, \text{mid}} - \boldsymbol{C}_r \boldsymbol{v}_{r, \text{mid}} - \boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_{r, \text{mid}})$$
Because each evaluation only touches $p$ elements ($p \ll N_e$), physics update rates reach **$> 2{,}000\text{--}10{,}000\text{ Hz}$** ($< 0.2\text{ ms/step}$). Implemented in [`HyperReducedDynamicSolver`](../src/psierra/hyperreduction/dynamic.py).

**Materials with history (viscoelastic).** The steps are those of the full-order [`NonlinearDynamicAnalysis`](../src/psierra/analysis/nonlinear_dynamic.py): a strain present at the start acts instantaneously ($\Delta t = 0$); $\boldsymbol{f}_{r, \text{int}}(\boldsymbol{u}_{r, \text{mid}})$ advances the history by $(1 - \alpha_f)\Delta t$ from the state at $t_n$; after the iterations the force is evaluated once more at $\boldsymbol{u}_{r, n+1}$ with the full $\Delta t$, and the history is committed there. This costs one extra evaluation per step. $\boldsymbol{C}_r$ uses the instantaneous stiffness. The ECSW training ignores the history: it uses the instantaneous elastic force of each snapshot, so check the weights against a full-order run.

A step that does not reach the Newton tolerance within `nr_max_iter` iterations is accepted so that interactive runs keep going, but it is not in equilibrium. `last_converged` and `unconverged_steps` (also in `get_stats`) report it.

---

## 3. Code Architecture & Implementation Map

| Component | Class | Source File | Description |
| :--- | :--- | :--- | :--- |
| **RID Container** | `ReducedIntegrationDomain` | [`psierra/hyperreduction/ecsw.py`](../src/psierra/hyperreduction/ecsw.py) | Stores $\tilde{\mathcal{E}}$, $w_e > 0$, relative error, and `.save()` / `.load()` `.npz` caching. |
| **Training Matrix** | `ECSWTrainingMatrix` | [`psierra/hyperreduction/ecsw.py`](../src/psierra/hyperreduction/ecsw.py) | Assembles virtual work snapshot matrix $\boldsymbol{A} \in \mathbb{R}^{(m \cdot r) \times N_e}$ and target vector $\boldsymbol{b}$. |
| **Projected Element Quantities** | `compute_projected_forces`, `compute_projected_stiffness`, `project_element_vectors` | [`psierra/hyperreduction/training.py`](../src/psierra/hyperreduction/training.py) | $\boldsymbol{\Phi}_e^T \boldsymbol{f}_e$ and $\boldsymbol{\Phi}_e^T \boldsymbol{K}_e \boldsymbol{\Phi}_e$ of all elements in blocks (§3.2); shared with the contact-aware training. |
| **NNLS Optimizer** | `ECSWOptimizer` | [`psierra/hyperreduction/ecsw.py`](../src/psierra/hyperreduction/ecsw.py) | Greedy active-set selection with zero-weight pruning and `get_or_compute` auto-caching. |
| **Hyper-Model** | `HyperReducedECSWModel` | [`psierra/hyperreduction/ecsw_model.py`](../src/psierra/hyperreduction/ecsw_model.py) | Pre-caches element sub-bases $\boldsymbol{\Phi}_e$ and evaluates $\boldsymbol{f}_{r, \text{int}}$ and $\boldsymbol{K}_{r, t}$. |
| **Element Access** | `check_elements_are_local`, `check_no_time_step`, `compute_element_force_and_tangent`, `instantaneous_response`, `compute_reference_force` | [`psierra/hyperreduction/elements.py`](../src/psierra/hyperreduction/elements.py) | Shared by ECSW and DEIM: refuses non-local elements, and training with a time step; evaluates one element with its own history; instantaneous moduli for $\boldsymbol{C}_r$; force scale of the residual. |
| **Static Solver** | `HyperReducedStaticSolver` | [`psierra/hyperreduction/static.py`](../src/psierra/hyperreduction/static.py) | Dense $r \times r$ Newton-Raphson static equilibrium solver with load increments. |
| **Dynamic Solver** | `HyperReducedDynamicSolver` | [`psierra/hyperreduction/dynamic.py`](../src/psierra/hyperreduction/dynamic.py) | Real-time Generalized-$\alpha$ dynamic integration with interactive impulse handling. |

### 3.1 Batched Cubature Evaluation

[`HyperReducedECSWModel.compute_forces_and_stiffness`](../src/psierra/hyperreduction/ecsw_model.py) evaluates all retained elements of one formulation together. With $\boldsymbol{\Phi}_s$ the stacked element sub-bases $\boldsymbol{\Phi}_e$, the two sums of Section 1.2 become single products:
$$\boldsymbol{f}_{r,\text{int}} = \boldsymbol{\Phi}_s^T \begin{bmatrix} w_1 \boldsymbol{f}_1 \\ \vdots \\ w_p \boldsymbol{f}_p \end{bmatrix}, \qquad \boldsymbol{K}_{r,t} = \boldsymbol{\Phi}_s^T \begin{bmatrix} w_1 \boldsymbol{K}_1 \boldsymbol{\Phi}_1 \\ \vdots \\ w_p \boldsymbol{K}_p \boldsymbol{\Phi}_p \end{bmatrix}.$$

Quantities that depend only on the reference geometry are computed once by `compute_batch_reference`: $V_e$ and $\boldsymbol{H}$ for [`Tet4TotalLagrangian`](../src/psierra/element/tet4_total_lagrangian.py) and [`Tet4Linear`](../src/psierra/element/tet4_linear.py), and the local stiffness $\boldsymbol{K}_{0,\text{loc}}$ for [`Shell3Corotational`](../src/psierra/element/shell3_corotational.py) (recomputed if the elastic constants or the thickness change). Materials provide `compute_batch_stresses_and_tangents`; [`NeoHookean`](../src/psierra/material/neohookean.py), [`Hookean`](../src/psierra/material/hookean.py) and [`Viscoelastic`](../src/psierra/material/viscoelastic.py) are vectorized, the others loop over the elements. Formulations without `compute_batch_forces_and_tangents` (e.g. `Tet10TotalLagrangian`) are evaluated element by element. The kernels are the same as in the full-order assembly ([Chapter 05, §1.4](05_system_assembly_boundaries_and_domain_coupling.md)). Tests: `tests/test_element_batch_kernels.py`.

### 3.2 Batched Training

The training matrix needs every element of the mesh in every snapshot, so it gains more from batching than the online model. [`compute_projected_forces`](../src/psierra/hyperreduction/training.py) takes blocks of $p \le 1024$ elements. For one block, with the forces of all $m$ snapshots side by side,
$$\big[\boldsymbol{c}_e^{(1)} \cdots \boldsymbol{c}_e^{(m)}\big] = \boldsymbol{\Phi}_e^T \big[\boldsymbol{f}_e^{(1)} \cdots \boldsymbol{f}_e^{(m)}\big] \in \mathbb{R}^{r \times m}$$
is one stacked matrix product of shape $(p, r, n_e) \times (p, n_e, m)$. The reference data of a block serve all its snapshots, and $\boldsymbol{\Phi}_e$ is gathered per block, so the sub-bases of all elements ($N_e n_e r$ numbers) are never in memory together. The matrix $\boldsymbol{A}$ itself still is: $m\,r\,N_e$ numbers, 2.5 GB for $m = 30$, $r = 100$ on the brain with skin.

[`ContactAwareECSWTrainingMatrix.build_joint`](../src/psierra/hyperreduction/contact_ecsw.py) projects its contact forces with the same routine.

Measured on the brain with a shell skin (102 870 elements, $r = 100$): 22.6 s → 0.54 s for 2 snapshots, and 6.0 s for 30 snapshots (the loop: about 5 min, extrapolated). The matrices agree with the loop to a relative error below $10^{-11}$, and two trainings on the brain selected the same elements. Selection is sensitive to round-off in general, so only the error bound is tested, not the element list. Tests: [`test_batched_assembly_training_stresses.py`](../tests/test_batched_assembly_training_stresses.py), [`test_hyperreduction_training_time_step.py`](../tests/test_hyperreduction_training_time_step.py).

---

## 4. Verification & Demonstration ([`0903_beam_hyperreduced.py`](../examples/09_mor/0903_beam_hyperreduced.py))

* **Mesh**: 3D continuum cantilever beam (`beam1.vtk`, $257$ nodes, $791$ Tet4 elements).
* **Constitutive Model**: Finite-strain hyperelasticity (`NeoHookean`, $E = 21{,}000\text{ Pa}$, $\nu = 0.45$, $\rho = 1100\times 10^{-6}\text{ g/mm}^3$).
* **Kinematics**: Total Lagrangian finite deformation (`Tet4TotalLagrangian`).
* **Performance Summary**:
  * **Element Reduction**: From $791$ down to $\approx 30$ elements (**$> 95\%$ reduction**).
  * **Virtual Work Cubature Error**: $< 1.0\%$ relative residual error.
  * **Physics Update Rate**: **$> 3{,}000\text{ Hz}$** ($< 0.3\text{ ms}$ per dynamic step).
  * **Speedup**: **$> 20\times$ speedup** over standard Galerkin projection and **$> 100\times$ speedup** over full-order nonlinear FEM.

---

## 5. References

1. **Empirical Cubature Method (ECSW)**:
   * C. Farhat, P. Avery, T. Chapman, and J. Cortial, "Dimensional reduction of nonlinear finite element models using element-based empirical cubature," *International Journal for Numerical Methods in Engineering*, vol. 98, no. 9, pp. 625–662, 2014.
2. **ECSW for Structural Dynamics**:
   * C. Farhat, T. Chapman, and P. Avery, "Structure-preserving, stability, and accuracy properties of the energy-conserving sampling and weighting method for the hyper-reduction of nonlinear finite element models," *International Journal for Numerical Methods in Engineering*, vol. 102, no. 5, pp. 1077–1110, 2015.
