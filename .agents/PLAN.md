# Project pSierra Development Plan & Roadmap (Loop 3: Contact v2 & Next-Gen Multiphysics)

This document outlines the active engineering milestones, mathematical formulations, and architectural roadmap for Project `pSierra` in **Loop 3**.

> [!NOTE]
> **Loops 1 and 2 are fully completed, verified, and archived:**
> - 📂 **[`PLAN_ARCHIVE_LOOP1.md`](PLAN_ARCHIVE_LOOP1.md)**: Core Continuum Mechanics, Nonlinear Hyperelasticity, POD-Galerkin ROM, and Inverse FEM / Shape Sensing.
> - 📂 **[`PLAN_ARCHIVE_LOOP2.md`](PLAN_ARCHIVE_LOOP2.md)**: Biomechanical Continua (`Tet4Fbar`, Viscoelasticity), HDF5 Infrastructure (`SimulationWriter`), Dynamic Relaxation, Contact Regularization (3-Pillars, Mortar, Friction), Advanced Hyper-Reduction (DEIM, Contact-Aware ECSW), and Clinical Digital Twins (Ogden, HGO, Sensor Fusion, Interactive Inverse Burr Hole).

---

## 1. Executive Summary: Loops 1 & 2 Deliverables & Foundation

Project `pSierra` has established a comprehensive computational biomechanics and digital twin framework:

$$\text{Forward Non-Linear Continua} \longrightarrow \text{Contact Mechanics} \longrightarrow \text{Model Order Reduction (MOR)} \longrightarrow \text{Inverse FEM (iFEM)}$$

```
========================= LOOP 1: PRIMARY WORK LOOP (ARCHIVED) =========================
[ Phase 1: Linear FEM Core ]
  - Tet4 linear continua, Hookean elasticity, sparse assembly, SuperLU, Rayleigh damping.
[ Phase 2: Non-Linear Continua & Hyperelasticity ]
  - Tet10, Shell3 (DKT), Shell6, CR, TL, UL, Neo-Hookean, Yeoh, Mooney-Rivlin, Generalized-α.
[ Phase 3: Contact Mechanics (Foundations) ]
  - Rigid floor, Deformable-to-deformable mesh contact, Stanford Bunny self-contact.
[ Phase 4: Model Order Reduction (POD-Galerkin ROM & ECSW Hyper-Reduction) ]
  - Real-time dynamics (>20,000 Hz), surface sub-basis, sparse RID cubature (>900 Hz).
[ Phase 5: Inverse FEM (iFEM) & Parameter Identification ]
  - Variational shape sensing (>50,000 Hz), closed-form LLS & TRF identification, Sellier Aitken inversion.
========================================================================================
       │
       ▼
=================== LOOP 2: BIOMECHANICAL SPECIALIZATION & DIGITAL TWINS (ARCHIVED) =====
[ Phase 1: Biomechanical Continua, HDF5 Infrastructure & Dynamic Relaxation ]
  - Tet4Fbar (locking-free), Viscoelasticity (Prony series), Unified HDF5 SimulationWriter & Checkpoints,
    Dynamic Relaxation solver (kinetic damping), Hydrostatic CSF load (Chen et al.), Burr hole brain shift.
[ Phase 2: Advanced Contact Regularization & Non-Smooth Mechanics ]
  - 3-Pillar Regularization (Adaptive cutback, C¹ vertex pseudonormals, contact-aware line search),
    Segment-to-segment Mortar contact (Wohlmuth biorthogonal), Exact Coulomb stick-slip friction.
[ Phase 3: Advanced Non-Linear Hyper-Reduction (DEIM & Contact-Aware ECSW) ]
  - Out-of-core force streaming in HDF5, Greedy / Q-DEIM row selection, Contact-Aware ECSW (Method 2).
[ Phase 4: Clinical Digital Twins & Real-Time Intraoperative Navigation ]
  - Quasi-static surgical indentation with viscoelastic relaxation, Generalized Ogden hyperelasticity,
    Anisotropic Holzapfel-Gasser-Ogden (HGO) model, Online hyper-reduced parameter identification,
    Multi-modal intraoperative sensor fusion (iUS + optical), Interactive burr hole brain shift tracking.
[ Structural Harmonization ]
  - Unified 30-script canonical benchmark across 11 categories (PLAN_RESTRUCTURE.md), physical unit consistency.
========================================================================================
       │
       ▼
=================== LOOP 3: ROBUST CONTACT MECHANICS & ADVANCED MULTIPHYSICS ============
[ Phase 1: Contact v2 (done 2026-12-02, contracts/contact_v2.md) ]
  - IPC barrier + penalty obstacles, CCD, incremental-potential Newton, smoothed friction.
  - Hertz and ironing benchmarks; reduced contact with a 10 % full-order gate (0905, 0906, 1102, 1104).
[ Phase 2: Loop 2 Unfinished Enhancements & Grand Showcase ]
  - Pure CPU low-latency execution (<15 μs response, >1,000 Hz).
  - Grand Flagship Simulation: 1401_neurosurgical_digital_twin_complete.py.
[ Phase 3: Multiphysics Expansion: Coupled Biot Poroelasticity ]
  - Mixed u-p Taylor-Hood formulation (Tet10-Tet4) for brain parenchyma fluid egress and edema.
========================================================================================
```

---

## 2. Loop 3 Critical Focus: Contact Mechanics (done: contact v2)

### 2.1–2.2 Contact v2 rewrite (completed 2026-12-02)
The staged repair of the old contact stack (Milestones 1.0–1.5: penalty/augmented-Lagrangian node-to-surface, mortar, self-contact) was abandoned after an audit found its main claims false (see OPINION §9). It was replaced by **contact v2**, contract [`contracts/contact_v2.md`](contracts/contact_v2.md):

- [x] **Phase 1–2**: geometry kernels (distances, IPC barrier, broad phase, CCD), `SurfaceContact`, `ObstacleContact`, lagged smoothed friction; finite-difference, momentum and CCD tests.
- [x] **Phase 3**: `IncrementalPotentialSolver` (energy line search, CCD-limited step), backward Euler dynamics, `MultiBodySystem.add_contact`.
- [x] **Phase 4**: examples 0801, 0803–0807 ported (Hertz 0805, ironing 0807 with structured meshes); improved-max per-point PSD projection; old modules deleted.
- [x] **Phase 5**: `ReducedObstacleContact` (penalty), Hertz-patch training, 10 % full-order gate passed by 0905, 0906, 1102, 1104; project units unified to mm–g–s.
- [x] **Phase 6**: docs/12 rewritten, docs/05, 06, 07, 11, README updated; OPINION/PLAN/CLAUDE.md updated; stale docstrings fixed (signed off 2026-12-02).

### 2.3 Phase 2: Unimplemented Loop 2 Carry-Overs & Grand Showcase

- [ ] **Real-time reduced contact** (measured 2026-12-02: 0906 takes 3.7 s per step; target < 33 ms per frame):
  - Vectorise the ECSW element loop of `HyperReducedECSWModel.evaluate_forces_and_stiffness` over the sampled elements.
  - Hyper-reduce the contact itself: sample surface vertices (contact ECSW) and skip far vertices with a broad phase; replace the triangle-mesh skull query by a precomputed signed-distance grid.
  - Interactive loop: warm start from the previous frame and a fixed small iteration budget per frame. Re-run the 10 % gate after each change.
- [ ] **Meshing workflow** (discussion open, 2026-12-02): reproducible patient meshes (Slicer → MeshLab → gmsh), optional gmsh volume backend, surface checks at export (closed/oriented, smallest altitude vs d̂, brain–skull clearance), mesh manifests, embedded tumor regions and multi-body booleans.
- [ ] **Pure CPU Low-Latency Execution**:
  - Optimize dense Cholesky / BLAS inner loops for online ROM and hyper-reduced models.
  - Profile and ensure $< 15\ \mu\text{s}$ response time ($> 1{,}000\text{ Hz}$) on CPU for intraoperative haptic/visual streaming.
- [ ] **Grand Flagship Clinical Simulation (`1401_neurosurgical_digital_twin_complete.py`)**:
  - Patient-specific MRI brain with segmented tumor, dural falx cerebri membrane (`Shell3`), CSF drainage loss, intraoperative tool indentation, multi-modal sensor fusion (optical + iUS), and real-time inverse shape sensing.

---

### 2.4 Phase 3: Multiphysics Expansion: Poroelasticity vs. Vibroacoustics

#### Strategic Assessment & Evaluation

| Evaluation Dimension | Candidate A: Coupled Biot Poroelasticity ($\boldsymbol{u}-p$) | Candidate B: Vibroacoustics / Structural Acoustics ($P-\boldsymbol{u}$) |
| :--- | :--- | :--- |
| **Physical Formulation** | Coupled solid-fluid mixture theory (Biot 1941):<br/>$\nabla \cdot \boldsymbol{\sigma} + \rho \boldsymbol{g} = \mathbf{0}$<br/>$\frac{1}{M} \dot{p} + \alpha \nabla \cdot \dot{\boldsymbol{u}} - \nabla \cdot (\frac{k}{\mu_f} \nabla p) = q$ | Structural elastodynamics coupled to acoustic wave equation:<br/>$\nabla^2 P - \frac{1}{c^2} \ddot{P} = 0 \text{ in } \Omega_f$<br/>$\frac{\partial P}{\partial \boldsymbol{n}} = -\rho_f \ddot{u}_n \text{ on } \Gamma_{\text{int}}$ |
| **Clinical Relevance to Brain & Soft Tissue** | **CRITICAL & FUNDAMENTAL**: Brain tissue is 80% fluid. Long-term brain shift, edema, hydrocephalus, and tumor mass effect are fluid-driven de-swelling phenomena governed by Darcy pore pressure dissipation. | **SPECIALIZED**: Relevant for ultrasound transducer radiation, ARFI shear wave elastography, or cranial bone acoustics, but less central to surgical deformation and tissue manipulation. |
| **Computational Nature** | Mixed $\boldsymbol{u}-p$ parabolic-hyperbolic system. Requires Taylor-Hood (Tet10-Tet4) or MINI stabilization to satisfy the LBB inf-sup condition. Fits naturally into existing implicit Newton solvers. | Hyperbolic wave equation with high frequency demands ($f > 20\text{ kHz}$). Requires extremely fine spatial discretization to resolve acoustic wavelengths ($\lambda = c/f$), leading to very large system sizes. |
| **Synergy with Project Sierra** | **Direct continuation** of CSF hydrostatic pressure & drainage modeling (Chen et al.). Enables true physical volume loss during craniotomy instead of empirical viscoelastic approximations. | Moderate synergy; primarily serves imaging physics rather than intraoperative navigation biomechanics. |
| **Recommendation** | **PRIMARY FOCUS FOR LOOP 3 MULTIPHYSICS** | **DEFERRED TO FUTURE SPECIALIZED EXTENSIONS** |

#### Poroelasticity Implementation Roadmap (Phase 3)
- [ ] **Taylor-Hood Mixed Finite Element (`Tet10Tet4Poroelastic`)**:
  - Quadratic displacement serendipity interpolation on 10 nodes ($\boldsymbol{u}$).
  - Linear pore pressure interpolation on 4 vertex nodes ($p$).
  - Satisfies the Ladyzhenskaya-Babuška-Brezzi (LBB) stability condition for the undrained/impermeable limit ($k \to 0$).
- [ ] **Poro-Visco-Hyperelastic Constitutive Integration**:
  - Effective stress principle: $\boldsymbol{\sigma} = \boldsymbol{\sigma}_{\text{eff}}(\boldsymbol{C}) - \alpha p \boldsymbol{I}$.
  - Coupling with Neo-Hookean, Ogden, and viscoelastic solid skeletons.
- [ ] **Coupled Solver Pipeline**:
  - Monolithic two-field Newton-Raphson solver for coupled block system:
    $$\begin{bmatrix} \boldsymbol{K}_{uu} & \boldsymbol{K}_{up} \\ \boldsymbol{K}_{pu} & \boldsymbol{K}_{pp} \end{bmatrix} \begin{bmatrix} \Delta \boldsymbol{u} \\ \Delta \boldsymbol{p} \end{bmatrix} = \begin{bmatrix} -\boldsymbol{R}_u \\ -\boldsymbol{R}_p \end{bmatrix}$$
- [ ] **Neurosurgical Brain Shift De-swelling Benchmark**:
  - Coupled simulation of craniotomy CSF drainage with progressive pore pressure drop and parenchymal consolidation.

---

## 2.5 Future development loop: energy-consistent contact dynamics (noted 2026-11-29)

**Problem.** Contact v2 dynamics use backward Euler (user decision, contract §3.3 / D2), which is stable and never adds energy but is numerically dissipative: an elastic block dropped on a plane loses most of its rebound energy. Newmark β = 1/4 was tried first and rejected: it gains energy at stiff barrier impacts (max drift 970 %, 230 %, 120 %, 14 % at dt = 2e-3, 1e-3, 5e-4, 2.5e-4; no-contact free fall conserves to 3e-13), the known trapezoidal-rule instability with stiff contact.

**To research in a later loop** (revise the capability, keep the incremental-potential structure if possible):
- Laursen & Love (2002), *Improved implicit integrators for transient impact problems — geometric admissibility within the conserving framework* (velocity update).
- Laursen & Chawla (1997), *Design of energy conserving algorithms for frictionless dynamic contact problems*.
- Discrete-gradient / energy–momentum treatment of the barrier (Gonzalez 1996; Simo & Tarnow 1992), and whether it can be written as a minimization compatible with CCD.
- Gate for the revised scheme: drop test total energy drift < 1 % through impact and rebound, plus the existing momentum and non-penetration checks.

## 2.6 Future development loop: contact Newton acceptance and dynamic relaxation (noted 2026-11-29)

- **Energy-only line-search acceptance** (documented exception to CLAUDE.md rule 5, `analysis/newton.py`): accepted steps may raise the residual (1.13×, 1.89× measured). Revisit: combined energy + residual criteria, trust-region Newton, or projected Newton with per-element PSD projection (IPC), and measure the effect on robustness.
- **Dynamic relaxation with barrier contact does not converge** (contract Phase 3 status). Candidates: adaptive fictitious mass with damping retuned to the stiffened spectrum, or replacing DR by Newton for contact.

## 3. Engineering Invariants & Quality Standards

Every agent and contributor to Project `pSierra` must adhere to these policies:

1. **Strict Type Annotations**: Complete type hinting on all functions and methods (`from __future__ import annotations`). Tests must declare `-> None`.
2. **Strict Physical Unit System**:
   - Length: $\text{mm}$
   - Mass: $\text{g}$
   - Time: $\text{s}$
   - Force: $\text{g}\cdot\text{mm/s}^2 = 10^{-6}\text{ N} = 1\ \mu\text{N}$
   - Stress / Pressure / Modulus: $\text{Pa} = \text{g}/(\text{mm}\cdot\text{s}^2)$
   - Density: $\text{g/mm}^3$ (e.g. brain tissue: $1040 \times 10^{-6}\text{ g/mm}^3$)
   - Gravity: $9810\text{ mm/s}^2$
3. **No Automatic Git Commits**: Never run `git commit` unless explicitly instructed by the user.
4. **Clickable Links**: Reference all files with valid GitHub-style file markdown links (`file:///...` or relative links).
5. **ParaView Visualization Standard**:
   - Displacements stored as 3D vector array under `<Attribute Name="Displacement">`.
   - Provide explicit terminal instructions for applying the **Warp By Vector** filter (`Scale = 1.0`) and rescaling data ranges.
6. **Zero-Regression Verification**:
   - Every turn must conclude with automated pytest verification across modified modules.
