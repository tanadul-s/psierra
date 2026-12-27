# 06. Structural Analysis Solvers & Computational Pipelines

This document details the numerical algorithms, time integration schemes, equilibrium solvers, and their **underlying physical meanings** implemented in `pSierra`:

1. **Linear Static Analysis** (Direct Sparse Factorization)
2. **Linear Dynamic Analysis** (Implicit Generalized-$\alpha$ with Rayleigh Damping)
3. **Nonlinear Static Analysis** (Incremental Newton-Raphson with Backtracking Line Search)
4. **Nonlinear Dynamic Analysis** (Implicit Non-linear Generalized-$\alpha$)
5. **ParaView Data Exchange Pipeline** (`.pvd` & `.vtu`)

---

## 1. Linear Static Analysis (`LinearStaticAnalysis`)

### 1.1 Mathematical Formulation

Linear static equilibrium represents the balance of internal elastic restoring forces and external loads:
$$\boldsymbol{K}_{ff} \boldsymbol{u}_f = \boldsymbol{f}_f - \boldsymbol{K}_{fp} \boldsymbol{u}_p$$

### 1.2 Solution Algorithm

$\boldsymbol{K}_{ff}$ is sparse and symmetric. [`DirectSolver`](../src/psierra/solver/sparse_linear_solver.py) factorizes it with **PARDISO**:
$$\boldsymbol{P} \boldsymbol{K}_{ff} \boldsymbol{P}^T = \boldsymbol{L} \boldsymbol{D} \boldsymbol{L}^T$$
where $\boldsymbol{P}$ is a permutation that keeps the number of new nonzeros in $\boldsymbol{L}$ small, and $\boldsymbol{D}$ has $1 \times 1$ and $2 \times 2$ blocks. Forward and backward substitution then give $\boldsymbol{u}_f$. All implicit analyses use this solver; §1.4 describes it.

### 1.3 Post-Processing Quantities

1. **Reaction Forces**: $\boldsymbol{R} = \boldsymbol{K} \boldsymbol{u} - \boldsymbol{f}_{ext}$.
2. **Elastic Strain Energy**: $U = \frac{1}{2} \boldsymbol{u}^T \boldsymbol{K} \boldsymbol{u}$.

#### Physical Meaning of Linear Static Equilibrium

- **Minimum Total Potential Energy**: Linear static equilibrium corresponds physically to the state of **minimum total potential energy** $\Pi(\boldsymbol{u}) = U(\boldsymbol{u}) - W_{ext}(\boldsymbol{u})$. The gradient $\frac{\partial \Pi}{\partial \boldsymbol{u}} = \boldsymbol{K}\boldsymbol{u} - \boldsymbol{f} = \boldsymbol{0}$ defines this stationary equilibrium point.
- **Physical Meaning of Strain Energy $U$**: Represents the internal potential energy stored in the stretched and sheared interatomic bonds of the material. By conservation of energy, the work performed by external forces during gradual loading ($W_{ext} = \frac{1}{2} \boldsymbol{f}_{ext}^T \boldsymbol{u}$) is entirely converted into elastic strain energy ($U$).

### 1.4 The Sparse Direct Solver (`DirectSolver`)

```python
from psierra.solver import DirectSolver

solver = DirectSolver()             # default of every analysis
x = solver.solve(A, b)              # factorize and solve; b is (n,) or (n, k)

factorization = solver.factorize(A)  # factorize once
x = factorization.solve(b)          # solve many times
```

$\boldsymbol{A}$ must be symmetric; it may be indefinite, as an exact contact Hessian can be. `Factorization` keeps its own copy of the matrix and its own factors, so later solves do not change it. Neither object can be copied or pickled.

**Backends.** `DirectSolver(backend=...)`; `solver.backend` and `factorization.backend` tell which one is in use.

| `backend` | Behaviour |
| :--- | :--- |
| `"auto"` (default) | PARDISO, but SuperLU in `factorize` below 2000 unknowns, where its single solves are faster. SuperLU everywhere, with one `RuntimeWarning` per process where PARDISO is not available |
| `"pardiso"` | $\boldsymbol{L}\boldsymbol{D}\boldsymbol{L}^T$, Intel MKL. `ImportError` where it is not available. Linux and Windows on x86-64 only |
| `"superlu"` | $\boldsymbol{L}\boldsymbol{U}$ with COLAMD ordering, SciPy. Runs everywhere |

SuperLU is never tried after a numerical failure of PARDISO.

**Checks.** Both backends raise `numpy.linalg.LinAlgError` instead of returning a wrong vector:

| Check | Limit |
| :--- | :--- |
| $\boldsymbol{A}$, $\boldsymbol{b}$, $\boldsymbol{x}$ finite | – |
| Symmetry, $\max\lvert\boldsymbol{A} - \boldsymbol{A}^T\rvert / \max\lvert\boldsymbol{A}\rvert$ | $10^{-10}$ |
| Too small pivots (PARDISO), zero pivot (SuperLU) | none allowed |
| Residual $\lVert\boldsymbol{A}\boldsymbol{x} - \boldsymbol{b}\rVert / \lVert\boldsymbol{b}\rVert$, per column | $10^{-6}$ |
| Only if the residual of a column is larger: correction, all columns $\lVert\boldsymbol{A}^{-1}(\boldsymbol{b} - \boldsymbol{A}\boldsymbol{x})\rVert / \lVert\boldsymbol{x}\rVert$ | $10^{-4}$ |

The last check is for a stiff body on a soft one, e.g. aluminium on brain tissue. The stiff part moves far under a small force, so rounding $\boldsymbol{x}$ alone gives a residual above $10^{-6}$ although $\boldsymbol{x}$ is accurate (measured corrections up to $4 \times 10^{-6}$ for a cube of both; from $3 \times 10^{-3}$ for singular systems in Newton runs). The border is not sharp: of 35 552 random loads on singular matrices, one was accepted. If PARDISO runs out of memory it raises `MemoryError`.

A model without enough supports therefore stops with an error. The Newton solver of §3.2 regularizes a singular matrix and tries again, which a body needs that is pushed towards an obstacle it does not touch yet.

**Limits**
- A body without supports whose loads are in equilibrium has solutions, so its singular matrix is not always detected; $\boldsymbol{x}$ then contains an arbitrary rigid motion. PARDISO often finds this case through its pivots, SuperLU does not; so with `"auto"`, `factorize` on a small system does not either. Shape sensing always has such a load and therefore checks the rigid motions itself ([Chapter 10](10_inverse_fem_and_parameter_identification.md)).
- PARDISO refuses some regular matrices with zeros on the diagonal, such as $\text{tridiag}(-1, 0, -1)$.
- A soft column with a much stiffer body on top can be refused as too badly conditioned. Aluminium on brain tissue: from a soft part about 4 times as long as it is wide (1×1×4 mm); up to about 7 times, rounding decides. A higher stiffness ratio lowers this length.
- Tangents of elements stretched about 140 times or more can exceed the symmetry limit. The step is then handled as one that cannot be solved.

**Threads.** `pSierra` does not set the number of threads. MKL reads `MKL_NUM_THREADS`; 4 to 8 were fastest for the brain. Use one thread when several processes solve at the same time. With several threads, repeated solves differ in the last digits.

**Measured** (December 2026, Intel Core Ultra 7 255HX, 4 threads; $n$ = free DOFs):

| One factorization | $n$ | SuperLU | PARDISO |
| :--- | ---: | ---: | ---: |
| Brain, static (`0402`) | 31 134 | 6.0 s | 0.22 s |
| Hertz contact, Tet10 (`0804`) | 19 494 | 2.9 s | 0.16 s |
| Brain with shell skin | 49 566 | 16.8 s | 0.50 s |
| CT brain | 137 466 | > 170 s (stopped) | 3.4 s |

With a kept factorization, SuperLU is faster for small systems. Tet4 blocks, including the checks, which cost about 0.02 ms for the smallest:

| One `Factorization.solve` | SuperLU | PARDISO, 1 thread | PARDISO, 4 threads |
| :--- | ---: | ---: | ---: |
| 675 DOFs | 0.06 ms | 0.12 ms | 0.12 ms |
| 1 911 DOFs | 0.28 ms | 0.29 ms | 0.35 ms |
| 4 131 DOFs | 1.2 ms | 0.68 ms | 0.56 ms |
| 28 611 DOFs | 39 ms | 17 ms | 8.9 ms |

**Licence.** `pypardiso` is BSD, but it loads Intel MKL, which is closed source. Its licence allows free use and redistribution, and says that MKL is not intended for systems whose failure may cause injury or death. A clinical product needs a legal review, or `backend="superlu"`.

**Tests.** [`test_solver_direct.py`](../tests/test_solver_direct.py), [`test_newton_singular.py`](../tests/test_newton_singular.py), [`test_solver_call_sites.py`](../tests/test_solver_call_sites.py).

---

## 2. Linear Dynamic Analysis (`LinearDynamicAnalysis`)

### 2.1 Equations of Motion

The discretized linear equations of motion in the time domain are governed by D'Alembert's dynamic principle:
$$\boldsymbol{M} \ddot{\boldsymbol{u}}(t) + \boldsymbol{C} \dot{\boldsymbol{u}}(t) + \boldsymbol{K} \boldsymbol{u}(t) = \boldsymbol{f}_{ext}(t)$$

#### Physical Meaning of Dynamic Equilibrium Forces

At every instant in time, four physical force mechanisms maintain dynamic equilibrium:

1. **Inertial Force ($\boldsymbol{M} \ddot{\boldsymbol{u}}$)**: The resistance of the body's mass to changes in velocity ($F = ma$). Acts to maintain current momentum.
2. **Damping Force ($\boldsymbol{C} \dot{\boldsymbol{u}}$)**: Viscous dissipation that converts mechanical kinetic and strain energy into microscopic thermal heat, attenuating oscillations.
3. **Internal Restoring Force ($\boldsymbol{K} \boldsymbol{u}$)**: Elastic forces striving to restore the structure back to its undeformed state.
4. **External Excitation ($\boldsymbol{f}_{ext}(t)$)**: Time-varying external loads, boundary motions, or body forces driving the motion.

### 2.2 Rayleigh Proportional Damping

Physical dissipation is modeled through Rayleigh proportional damping:
$$\boldsymbol{C} = \alpha \boldsymbol{M} + \beta \boldsymbol{K}$$
where $\alpha \ge 0$ is the mass-proportional damping factor and $\beta \ge 0$ is the stiffness-proportional damping factor. The modal damping ratio $\xi_n$ at natural circular frequency $\omega_n$ is:
$$\xi_n = \frac{\alpha}{2 \omega_n} + \frac{\beta \omega_n}{2}$$

#### Physical Meaning of Rayleigh Damping Parameters ($\alpha$ and $\beta$)

- **Mass Damping ($\alpha \boldsymbol{M}$ - Ambient Medium Resistance)**:
  - Dominates at low frequencies ($\xi \propto 1/\omega$).
  - Physically represents resistance against an external medium (such as air resistance, surrounding fluid drag, or surrounding soft connective tissue). It damps rigid-body motion and fundamental low-frequency structural swaying.
- **Stiffness Damping ($\beta \boldsymbol{K}$ - Internal Material Hysteresis)**:
  - Dominates at high frequencies ($\xi \propto \omega$).
  - Physically represents internal viscoelastic friction between polymer chains, crystal dislocation glide, and thermoelastic relaxation within the material. It filters out non-physical high-frequency numerical noise and acoustic vibrations.

### 2.3 Implicit Generalized-$\alpha$ Time Integration Scheme

`pSierra` employs the **Generalized-$\alpha$ method** (Chung & Hulbert, 1993) for both linear and non-linear implicit structural dynamics. The method evaluates dynamic balance at generalized midpoints $t_{n+1-\alpha_m}$ and $t_{n+1-\alpha_f}$:

$$\boldsymbol{M} \ddot{\boldsymbol{u}}_{n+1-\alpha_m} + \boldsymbol{C} \dot{\boldsymbol{u}}_{n+1-\alpha_f} + \boldsymbol{K} \boldsymbol{u}_{n+1-\alpha_f} = \boldsymbol{f}_{ext}(t_{n+1-\alpha_f})$$

where the generalized midpoint quantities are:
$$\begin{aligned}
\boldsymbol{u}_{n+1-\alpha_f} &= (1 - \alpha_f) \boldsymbol{u}_{n+1} + \alpha_f \boldsymbol{u}_n \\
\dot{\boldsymbol{u}}_{n+1-\alpha_f} &= (1 - \alpha_f) \dot{\boldsymbol{u}}_{n+1} + \alpha_f \dot{\boldsymbol{u}}_n \\
\ddot{\boldsymbol{u}}_{n+1-\alpha_m} &= (1 - \alpha_m) \ddot{\boldsymbol{u}}_{n+1} + \alpha_m \ddot{\boldsymbol{u}}_n
\end{aligned}$$

The kinematic relations between time $t_n$ and endpoint $t_{n+1} = t_n + \Delta t$ follow the Newmark predictor-corrector equations:
$$\boldsymbol{u}_{n+1} = \boldsymbol{u}_n + \Delta t \dot{\boldsymbol{u}}_n + \Delta t^2 \left[ \left(\frac{1}{2} - \beta\right) \ddot{\boldsymbol{u}}_n + \beta \ddot{\boldsymbol{u}}_{n+1} \right]$$
$$\dot{\boldsymbol{u}}_{n+1} = \dot{\boldsymbol{u}}_n + \Delta t \left[ (1 - \gamma) \ddot{\boldsymbol{u}}_n + \gamma \ddot{\boldsymbol{u}}_{n+1} \right]$$

### 2.4 Control via High-Frequency Spectral Radius ($\rho_\infty$)

Instead of exposing arbitrary, error-prone coefficients $(\alpha_m, \alpha_f, \gamma, \beta)$ to the user, `pSierra` controls the entire time integration behavior via a single physical parameter: the **high-frequency spectral radius $\rho_\infty \in [0.0, 1.0]$** (`spectral_radius`).

#### Why Spectral Radius?
The spectral radius $\rho_\infty$ represents the magnitude of the largest eigenvalue of the dynamic amplification matrix $\boldsymbol{A}$ in the infinite-frequency limit ($\Delta t \to \infty$ or $\omega \Delta t \to \infty$):
$$\rho_\infty = \max_{i} |\lambda_i(\boldsymbol{A}_\infty)|$$

- It provides an intuitive, physically meaningful dial: $\rho_\infty = 1.0$ means $0\%$ damping of high frequencies, while $\rho_\infty = 0.0$ means $100\%$ annihilation of high-frequency components in a single time step.
- Chung and Hulbert proved that by tying all four parameters algebraically to $\rho_\infty$:
  $$\alpha_m = \frac{2\rho_\infty - 1}{\rho_\infty + 1}, \quad \alpha_f = \frac{\rho_\infty}{\rho_\infty + 1}$$
  $$\gamma = \frac{1}{2} - \alpha_m + \alpha_f = \frac{1}{2} + \frac{1 - \rho_\infty}{\rho_\infty + 1}$$
  $$\beta = \frac{1}{4}(1 - \alpha_m + \alpha_f)^2 = \frac{1}{(1 + \rho_\infty)^2}$$
  the algorithm **strictly guarantees unconditional linear stability and second-order time accuracy $\mathcal{O}(\Delta t^2)$ for all $\rho_\infty \in [0, 1]$**. Unlike classical Newmark (where adding numerical damping $\gamma > 0.5$ degrades accuracy to 1st-order $\mathcal{O}(\Delta t)$), Generalized-$\alpha$ maintains optimal high-frequency filtering with zero order degradation.

#### Mapping to Classic Schemes:
| Spectral Radius | Scheme Equivalent | Parameters $(\alpha_m, \alpha_f, \gamma, \beta)$ | Physical Character & Recommended Use Case |
|:---:|:---|:---:|:---|
| **$\rho_\infty = 1.0$** | **Undamped Newmark / Midpoint Rule** | $(0.5, 0.5, 0.5, 0.25)$ | **Zero Numerical Dissipation**: Total mechanical energy is preserved indefinitely. Best for ideal linear vibration tests, acoustic resonances, and celestial mechanics. |
| **$\rho_\infty = 0.8$** | **Optimal Generalized-$\alpha$ (Default)** | $(0.333, 0.444, 0.611, 0.309)$ | **Optimal High-Frequency Damping**: Selectively filters out spurious mesh discretization chatter ($\omega_h \sim c/h_{elem}$) while leaving gross physical structural motion undamped. Standard in Abaqus, FEBio, and COMSOL. |
| **$\rho_\infty = 0.5$** | **HHT-$\alpha$** (Hilber-Hughes-Taylor) | $(0.0, 0.333, 0.833, 0.444)$ | **Moderate Damping**: Reconstructs HHT-$\alpha$ with $\alpha_{HHT} = -1/3$. Effective for stiff structural frames under sudden shock loads. |
| **$\rho_\infty = 0.0$** | **Asymptotic Annihilation** | $(-1.0, 0.0, 1.5, 1.0)$ | **Maximum Damping**: Completely annihilates the highest frequency mode in 1 step. Useful for suppressing boundary constraint shock (contact problems use the backward-Euler incremental potential of Section 4.4 instead). |

### 2.5 Integration Constants & Effective Dynamic Matrix

The kinematic relations express endpoint acceleration $\ddot{\boldsymbol{u}}_{n+1}$ and velocity $\dot{\boldsymbol{u}}_{n+1}$ in terms of displacement:
$$a_0 = \frac{1}{\beta \Delta t^2}, \quad a_1 = \frac{\gamma}{\beta \Delta t}, \quad a_2 = \frac{1}{\beta \Delta t}, \quad a_3 = \frac{1}{2\beta} - 1, \quad a_4 = \frac{\gamma}{\beta} - 1, \quad a_5 = \frac{\Delta t}{2}\left(\frac{\gamma}{\beta} - 2\right)$$
$$\ddot{\boldsymbol{u}}_{n+1} = a_0 (\boldsymbol{u}_{n+1} - \boldsymbol{u}_n) - a_2 \dot{\boldsymbol{u}}_n - a_3 \ddot{\boldsymbol{u}}_n$$
$$\dot{\boldsymbol{u}}_{n+1} = a_1 (\boldsymbol{u}_{n+1} - \boldsymbol{u}_n) - a_4 \dot{\boldsymbol{u}}_n - a_5 \ddot{\boldsymbol{u}}_n$$

Substituting into the generalized midpoint balance yields the effective linear algebraic system for $\boldsymbol{u}_{f, n+1}$:
$$\boldsymbol{K}_{eff} \boldsymbol{u}_{f, n+1} = \boldsymbol{f}_{eff, n+1}$$
where:
$$\boldsymbol{K}_{eff} = (1 - \alpha_f) \boldsymbol{K}_{ff} + (1 - \alpha_m) a_0 \boldsymbol{M}_{ff} + (1 - \alpha_f) a_1 \boldsymbol{C}_{ff}$$
$$\begin{aligned}
\boldsymbol{f}_{eff, n+1} &= \boldsymbol{f}_{ext, f} - \alpha_f \boldsymbol{K}_{ff} \boldsymbol{u}_n \\
&\quad + \boldsymbol{M}_{ff} \left[ (1 - \alpha_m)(a_0 \boldsymbol{u}_n + a_2 \dot{\boldsymbol{u}}_n + a_3 \ddot{\boldsymbol{u}}_n) - \alpha_m \ddot{\boldsymbol{u}}_n \right] \\
&\quad + \boldsymbol{C}_{ff} \left[ (1 - \alpha_f)(a_1 \boldsymbol{u}_n + a_4 \dot{\boldsymbol{u}}_n + a_5 \ddot{\boldsymbol{u}}_n) - \alpha_f \dot{\boldsymbol{u}}_n \right]
\end{aligned}$$

#### Computational Acceleration: Single Factorization
In linear dynamics, $\boldsymbol{K}_{eff}$ is **constant over time**. Therefore, $\boldsymbol{K}_{eff}$ is factorized **only once**, before the first step (§1.4):
```python
factorization = DirectSolver().factorize(K_eff)
```
Each time step then needs one back-substitution, `factorization.solve(f_eff)`.

---

## 3. Nonlinear Static Analysis (`NonlinearStaticAnalysis`)

### 3.1 Incremental Newton-Raphson Iteration

In finite-deformation mechanics, equilibrium between external loads and internal resisting forces $\boldsymbol{f}_{int}(\boldsymbol{u})$ is non-linear:
$$\boldsymbol{R}(\boldsymbol{u}) = \lambda \boldsymbol{f}_{ext} - \boldsymbol{f}_{int}(\boldsymbol{u}) = \boldsymbol{0}$$
where $\lambda \in [0, 1]$ is the incremental load parameter across $N_{steps}$ load increments.

Linearizing $\boldsymbol{f}_{int}(\boldsymbol{u} + \Delta \boldsymbol{u}) \approx \boldsymbol{f}_{int}(\boldsymbol{u}) + \boldsymbol{K}_{tan}(\boldsymbol{u}) \Delta \boldsymbol{u}$ yields the Newton-Raphson system:
$$\boldsymbol{K}_{tan}(\boldsymbol{u}_k) \Delta \boldsymbol{u}_k = \boldsymbol{R}(\boldsymbol{u}_k)$$
$$\boldsymbol{u}_{k+1} = \boldsymbol{u}_k + \Delta \boldsymbol{u}_k$$

Convergence is reached when the relative residual drops below the specified tolerance:
$$\|\boldsymbol{R}_{free}\| \le \text{tol} \cdot \max(\|\boldsymbol{f}_{ext}\|, \|\boldsymbol{f}_{int}\|)$$
with norms over all DOFs, so that in displacement control the reactions set the scale. The complete rule, with contact, the first residual and the roundoff floor, is in [12, §7.2](12_contact_mechanics_contracts_and_baselines.md).

#### Physical Meaning of the Residual Vector $\boldsymbol{R}$ & Load Stepping

- **The Out-of-Balance Residual $\boldsymbol{R}$**: Physically represents the **unbalanced net external force** acting on each free node. If $\boldsymbol{R} \neq \boldsymbol{0}$, the internal stresses do not yet balance the applied load, causing a virtual acceleration. Newton-Raphson iteratively adjusts the deformed shape until the internal elastic restoring force perfectly counterbalances the applied load.
- **Physical Necessity of Load Stepping ($\lambda = 0.1 \dots 1.0$)**: In non-linear mechanics, applying 100% of the load in a single step often causes convergence failure because the initial tangent $\boldsymbol{K}_0$ points in the wrong direction for large rotations. Incrementally ramping up $\lambda$ traces the quasi-static equilibrium path step-by-step, capturing large non-linear geometric changes (like beam axial pull-in and progressive bending).

### 3.2 Newton Directions with a Merit-Function Line Search & Inversion Guard

During finite-strain loading increments or localized shear bands, an unconstrained full Newton step $\Delta \boldsymbol{u}$ may push tetrahedral elements beyond physical admissibility (inverted volumes, $\det(\boldsymbol{F}) \le 0$) or increase the residual. `NonlinearStaticAnalysis` therefore minimizes an **incremental potential** with [`IncrementalPotentialSolver`](../src/psierra/analysis/newton.py) (the same solver is used with and without contact):

$$\Pi(\boldsymbol{u}) = \Pi_{\text{int}}(\boldsymbol{u}) - \lambda\,\boldsymbol{f}_{\text{ext}}^T\boldsymbol{u} + \sum_c E_c(\boldsymbol{x}(\boldsymbol{u})), \qquad \boldsymbol{g} = \nabla\Pi = \boldsymbol{f}_{\text{int}} - \lambda\boldsymbol{f}_{\text{ext}} + \sum_c \nabla E_c = -\boldsymbol{R}, \qquad \boldsymbol{K} = \boldsymbol{K}_{\text{tan}} + \sum_c \nabla^2 E_c ,$$

where $\Pi_{\text{int}}$ is `Domain.compute_strain_energy()` and $E_c$ the contact potentials of [Chapter 12](12_contact_mechanics_contracts_and_baselines.md) (none for a contact-free problem). Per iteration ([`IncrementalPotentialSolver.solve`](../src/psierra/analysis/newton.py)):

1. Solve $\boldsymbol{K}_{ff}\,\boldsymbol{d}_f = -\boldsymbol{g}_f - \boldsymbol{K}_{fp}\boldsymbol{d}_p$ (with $\boldsymbol{d}_p$ the prescribed increment still to apply). If $\boldsymbol{g}^T\boldsymbol{d} \ge 0$ (indefinite tangent) or $\boldsymbol{K}_{ff}$ is singular (e.g. no contact yet and no other support), regularize $\boldsymbol{K}_{ff} + \tau\boldsymbol{I}$ ($\tau$ ×10, up to 5 tries) before failing.
2. With contact: update the candidate pairs over the step and cap $\alpha_0$ by the continuous-collision step bound; without contact $\alpha_0 = 1$.
3. Backtrack $\alpha \leftarrow \tfrac12\alpha$ from $\alpha_0$ until the **Armijo condition on the potential** holds, $\Pi(\boldsymbol{u}+\alpha\boldsymbol{d}) \le \Pi(\boldsymbol{u}) + c_1 \alpha\,\boldsymbol{g}^T\boldsymbol{d}$, $c_1 = 10^{-4}$. Trial states that cannot be evaluated (element inversion, inadmissible material state: `ValueError`) count as rejections, which is the **inversion guard**.
4. Domains without a strain energy (`Shell3Corotational`, `Viscoelastic`) fall back to residual backtracking, $\|\boldsymbol{g}_f(\boldsymbol{u}+\alpha\boldsymbol{d})\| \le (1 - c_1\alpha)\,\|\boldsymbol{g}_f(\boldsymbol{u})\|$, which never accepts residual growth.

In energy mode acceptance is the decrease of $\Pi$ alone, so an accepted step may raise $\|\boldsymbol{g}_f\|$ while $\Pi$ decreases; this documented exception (measured up to 1.13×–1.89× in contact benchmarks) is discussed in [Chapter 12, Section 7.2](12_contact_mechanics_contracts_and_baselines.md). If no admissible step exists the step fails, the last accepted state is restored and the analysis may cut back. Source: [`IncrementalPotentialSolver._line_search`](../src/psierra/analysis/newton.py).

#### Physical & Mathematical Principles of the Line Search:
1. **Geometric Inversion Guard ($\det(\boldsymbol{F}) > 0$)**: Prevents non-physical topological element collapse where a tetrahedron turns inside out.
2. **A merit function with meaning**: Newton's residual norm is not monotone for a nonconvex potential, whereas $\Pi$ is exactly the quantity whose stationary point is equilibrium; the Armijo test on $\Pi$ is therefore a sufficient-decrease condition with a theoretical basis (Nocedal & Wright, §3.1).
3. **No fallback acceptance**: there is no "accept the best candidate if its residual is below 5× the initial residual" rule; a step that cannot decrease $\Pi$ (or the residual in the fallback mode) is a failed step.

---

## 4. Nonlinear Dynamic Analysis (`NonlinearDynamicAnalysis`)

### 4.1 Governing System: Generalized-$\alpha$ Midpoint Equilibrium

In non-linear finite deformation dynamics, dynamic equilibrium is enforced at the generalized midpoint:
$$\boldsymbol{R}_{mid} = \boldsymbol{f}_{ext}(t_{n+1-\alpha_f}) - \boldsymbol{M} \ddot{\boldsymbol{u}}_{n+1-\alpha_m} - \boldsymbol{C} \dot{\boldsymbol{u}}_{n+1-\alpha_f} - \boldsymbol{f}_{int}(\boldsymbol{u}_{n+1-\alpha_f}) = \boldsymbol{0}$$
where:
$$\begin{aligned}
\boldsymbol{u}_{n+1-\alpha_f} &= (1 - \alpha_f) \boldsymbol{u}_{n+1} + \alpha_f \boldsymbol{u}_n \\
\dot{\boldsymbol{u}}_{n+1-\alpha_f} &= (1 - \alpha_f) \dot{\boldsymbol{u}}_{n+1} + \alpha_f \dot{\boldsymbol{u}}_n \\
\ddot{\boldsymbol{u}}_{n+1-\alpha_m} &= (1 - \alpha_m) \ddot{\boldsymbol{u}}_{n+1} + \alpha_m \ddot{\boldsymbol{u}}_n
\end{aligned}$$

### 4.2 Dynamic Tangent Stiffness Matrix

Taking the derivative of the midpoint residual with respect to the endpoint displacement $\boldsymbol{u}_{n+1}$:
$$\boldsymbol{K}_{eff} = -\frac{\partial \boldsymbol{R}_{mid}}{\partial \boldsymbol{u}_{n+1}} = (1 - \alpha_f) \boldsymbol{K}_{tan}(\boldsymbol{u}_{n+1-\alpha_f}) + (1 - \alpha_m) a_0 \boldsymbol{M} + (1 - \alpha_f) a_1 \boldsymbol{C}$$

At each Newton-Raphson iteration $k$, the displacement increment $\delta \boldsymbol{u}$ satisfies:
$$\boldsymbol{K}_{eff, ff} \delta \boldsymbol{u}_f = \boldsymbol{R}_{mid, f}^{(k)}$$
$$\boldsymbol{u}_{f, n+1}^{(k+1)} = \boldsymbol{u}_{f, n+1}^{(k)} + \delta \boldsymbol{u}_f$$

The iteration ends when
$$\|\boldsymbol{R}_{mid, f}\| \le \text{tol} \cdot F_{ref}, \qquad F_{ref} = \begin{cases} \|\boldsymbol{f}_{ext, f}\| & \text{with an external load} \\ \max(\|\boldsymbol{f}_{int,f}\|, \|(\boldsymbol{M}\ddot{\boldsymbol{u}})_f\|, \|(\boldsymbol{C}\dot{\boldsymbol{u}})_f\|) & \text{without} \end{cases}$$
A run without external load (prescribed displacement, initial velocity, release from a deformed state) has no load to compare with, so the forces on the free DOFs set the scale. Reactions are left out: those of a strained, stiff prescribed body would hide the motion of a soft body next to it. A residual at roundoff level also counts as converged, but only if the remaining correction is below $\text{tol}$ times the motion of the step or not resolvable in the coordinates (`Analysis._compute_force_scale`, `_compute_dynamic_roundoff`, `_is_negligible_motion` in [`base.py`](../src/psierra/analysis/base.py)). The steady-state test (`steady_state_tol`) compares the static residual with $\|\boldsymbol{f}_{ext,f}\|$, or without a load with the largest static force on the free DOFs reached so far; if that residual is only roundoff, the body must also be at rest (`_compute_static_imbalance`).

#### Physical Meaning of Non-linear Dynamic Coupling & Algorithmic Damping

- **Energy-Conserving vs. Chatter-Suppressed Dynamics**:
  - Setting `spectral_radius=1.0` preserves total mechanical energy in undamped systems.
  - Setting `spectral_radius=0.8` (default) introduces optimal algorithmic dissipation specifically targeted at the highest spatial discretization frequencies of the tetrahedral mesh without attenuating gross low-frequency structural deformation.
  - **With contact**, `NonlinearDynamicAnalysis` does *not* use generalized-$\alpha$: each step minimizes a backward-Euler incremental potential (Section 4.4; the spectral radius is not used). Generalized-$\alpha$ remains the scheme for contact-free problems.

#### Materials with History

For a viscoelastic material ([01, §3.3](01_continuum_mechanics_and_materials.md)) $\boldsymbol{f}_{int}$ also depends on the time elapsed since the committed state at $t_n$. The midpoint lies at $t_n + (1-\alpha_f)\Delta t$, so each Newton iteration advances the history by $(1-\alpha_f)\Delta t$:

$$\boldsymbol{Q}_{m,mid} = \gamma_m^{*}\boldsymbol{Q}_{m,n} + g_m\beta_m^{*}\big(\boldsymbol{S}^0(\boldsymbol{u}_{n+1-\alpha_f}) - \boldsymbol{S}^0_n\big), \qquad \gamma_m^{*}, \beta_m^{*} \text{ at } (1-\alpha_f)\Delta t$$

After convergence the force is evaluated once more at $\boldsymbol{u}_{n+1}$ with the full $\Delta t$, and that history is committed. State, history and reported stress then all belong to $t_{n+1}$, at the cost of one force evaluation per step.

At the start of a run the history is committed once with $\Delta t = 0$ ($\gamma_m = \beta_m = 1$): an initial or prescribed strain acts at once with its full elastic stress and relaxes from there. On a restart this changes nothing. Rayleigh damping uses the instantaneous stiffness, so it does not depend on $\Delta t$ or on earlier runs.

The reported stress converges with second order: on a small dense block with $\Delta t$ = 1.33, 0.67 and 0.33 ms its error is 8.8, 2.2 and 0.55 × 10⁻⁴ (`NonlinearDynamicAnalysis`, `InteractiveDynamicSimulation` with `nonlinear=True`).

### 4.3 Temporal Regularization: Adaptive Substepping & Automatic Cutback (Pillar 1)

During violent dynamic impact, high-speed contact transitions, or extreme soft-tissue localized distortion, a fixed nominal time step $\Delta t$ can lead to Armijo line-search stalls or divergence of Newton-Raphson iterations. `NonlinearDynamicAnalysis` provides **Pillar 1 Temporal Regularization** via [`AdaptiveTimeStepController`](../src/psierra/analysis/adaptive_time_step.py):

```mermaid
flowchart TD
    StartStep["Start Substep (t_n -> t_n + Δt)"] --> Predictor["Assemble K_eff, R_mid<br/>Solve K_eff δu = R_mid"]
    Predictor --> LineSearch{"Newton Iterations &<br/>Armijo Line Search"}
    LineSearch -- "Converged (Iter <= Target)" --> CommitStep
    LineSearch -- "Stall / Diverged" --> CutbackCheck{"Can Cutback?<br/>(dt * γ_cut >= dt_min)"}
    CommitStep["Commit State (u, v, a)<br/>Commit Viscoelastic History Q_m<br/>Record Success & Growth Streak"]
    CutbackCheck -- Yes --> Rollback["<b>Transactional Rollback</b><br/>Restore u_n, v_n, a_n<br/>Revert Viscoelastic History Q_m"]
    Rollback --> ReduceDt["<b>Cutback:</b> Δt ← max(dt_min, γ_cut * Δt)<br/>Recompute a_0 ... a_5<br/>Update Domain Time Step"]
    ReduceDt --> StartStep
    CutbackCheck -- No --> Abort["Fail Step Gracefully (converged=False)"]
    CommitStep --> CheckGrowth{"Streak >= N_grow?"}
    CheckGrowth -- Yes --> GrowDt["<b>Dynamic Growth:</b><br/>Δt ← min(dt_max, γ_grow * Δt)"]
    CheckGrowth -- No --> NextStep["Advance to t_{n+1}"]
    GrowDt --> NextStep
```

#### Mathematical Principles
1. **Transactional Rollback**: When a substep is rejected, the complete dynamic kinematic state $(\boldsymbol{u}_n, \boldsymbol{v}_n, \boldsymbol{a}_n)$, and internal Maxwell history variables (contact friction data are rebuilt from the accepted state at the start of each step) $\boldsymbol{Q}_{m, n}$ are restored without corruption.
2. **Step Cutback**:
   $$\Delta t \leftarrow \max\left(\Delta t_{\min},\, \gamma_{\text{cut}} \Delta t\right), \quad 0 < \gamma_{\text{cut}} < 1$$
   The Generalized-$\alpha$ constants $a_0, a_1, a_2, a_5$ and viscoelastic algorithmic scaling $\beta_m(\Delta t) = \frac{\tau_m}{\Delta t} (1 - e^{-\Delta t / \tau_m})$ are updated instantaneously.
3. **Dynamic Ramp-Up**:
   $$\Delta t \leftarrow \min\left(\Delta t_{\max},\, \gamma_{\text{grow}} \Delta t\right), \quad \gamma_{\text{grow}} > 1$$
   automatically recovering computational efficiency once the non-smooth transient event has resolved.

### 4.4 Dynamics with Contact: Backward-Euler Incremental Potential

Contact makes the equations of motion stiff and non-smooth in time. With contact potentials present (`contact=` argument or `domain.contacts`), `NonlinearDynamicAnalysis` replaces generalized-$\alpha$ by a **backward-Euler incremental potential**, minimized at every step with the Newton solver of Section 3.2:

$$\Pi_n(\boldsymbol{u}) = \frac{1}{2\Delta t^2}(\boldsymbol{u}-\tilde{\boldsymbol{u}})^T\boldsymbol{M}(\boldsymbol{u}-\tilde{\boldsymbol{u}}) + \frac{1}{2\Delta t}(\boldsymbol{u}-\boldsymbol{u}_n)^T\boldsymbol{C}(\boldsymbol{u}-\boldsymbol{u}_n) + \Pi_{\text{int}}(\boldsymbol{u}) - \boldsymbol{f}_{\text{ext}}^T\boldsymbol{u} + E_c + E_f, \qquad \tilde{\boldsymbol{u}} = \boldsymbol{u}_n + \Delta t\,\boldsymbol{v}_n .$$

Stationarity gives $\boldsymbol{M}\boldsymbol{a}_{n+1} + \boldsymbol{C}\boldsymbol{v}_{n+1} + \boldsymbol{f}_{\text{int}} = \boldsymbol{f}_{\text{ext}} + \boldsymbol{f}_c$ with $\boldsymbol{v}_{n+1} = (\boldsymbol{u}-\boldsymbol{u}_n)/\Delta t$ and $\boldsymbol{a}_{n+1} = (\boldsymbol{v}_{n+1}-\boldsymbol{v}_n)/\Delta t$. In the code the constant quadratic term is $\boldsymbol{A} = \boldsymbol{M}/\Delta t^2 + \boldsymbol{C}/\Delta t$ and the linear term is $\boldsymbol{f}_{\text{ext}} + \boldsymbol{M}\tilde{\boldsymbol{u}}/\Delta t^2 + \boldsymbol{C}\boldsymbol{u}_n/\Delta t$ (see [`NonlinearDynamicAnalysis.solve`](../src/psierra/analysis/nonlinear_dynamic.py) and [`IncrementalPotential`](../src/psierra/analysis/newton.py)).

- **Why not Newmark / generalized-$\alpha$ with contact:** a block dropped on a plane gained energy at impact with Newmark $\beta=\tfrac14$ (drift 14–970 % depending on $\Delta t$; no drift without contact), the known trapezoidal-rule instability with stiff contact.
- **Cost:** backward Euler never gains energy in the drop test (`test_drop_on_plane_energy_never_increases`) but is numerically dissipative: impacts lose energy and the loss shrinks with $\Delta t$. Energy-consistent contact integrators (Laursen–Love velocity update, discrete-gradient barrier) are not implemented.
- **Friction** uses lagged smoothed Coulomb with $\epsilon_u = \epsilon_v\Delta t$; `NonlinearDynamicAnalysis` sets it through `set_time_step` every step and frictional dynamics need a user-supplied slip-rate threshold $\epsilon_v$.
- **No contact velocity damping, no rebound relaxation:** the barrier force is zero beyond $\hat d$, so separating surfaces exert no force; physical dissipation comes from Rayleigh damping.

Details, measured energy changes and the formulation of the contact potentials: [Chapter 12](12_contact_mechanics_contracts_and_baselines.md), Sections 7.1–7.2.

---

## 5. ParaView Data Exchange Pipeline (`.pvd` & `.vtu`)

For time-series dynamic simulations and incremental non-linear analyses, `pSierra` generates native ParaView Data (`.pvd`) XML collection files referencing individual unstructured VTK (`.vtu`) mesh files.

```mermaid
flowchart TD
    PVD["Master result.pvd<br/>XML Collection File"]
    VTU0["step_00000.vtu (t = 0.00s)"]
    VTU1["step_00005.vtu (t = 0.05s)"]
    VTU2["step_00010.vtu (t = 0.10s)"]
    VTUn["step_00100.vtu (t = 1.00s)"]

    PVD --> VTU0
    PVD --> VTU1
    PVD --> VTU2
    PVD --> VTUn
```

The [`PvdWriter`](../src/psierra/exchange/pvd.py) outputs standard VTK XML:

```xml
<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
    <DataSet timestep="0.000000e+00" group="" part="0" file="step_00000.vtu"/>
    <DataSet timestep="2.500000e-02" group="" part="0" file="step_00005.vtu"/>
  </Collection>
</VTKFile>
```

Opening `result.pvd` in ParaView provides an interactive animation time slider allowing scrubbing through the dynamic response or non-linear loading ramp.

---

## 6. Real-Time Interactive Dynamic Simulation Pipeline (`InteractiveDynamicSimulation`)

For surgical robotics training, interactive virtual reality, and haptic feedback, physical simulation must operate in real time ($>60 \text{ FPS}$ rendering, $>1,000 \text{ Hz}$ haptic rate) with asynchronous user disturbances (force pulses, needle probes, continuous sinusoidal harmonic excitations).

[`InteractiveDynamicSimulation`](../src/psierra/analysis/interactive_dynamic.py) provides a dedicated online dynamic solver that reuses a single factorization, with Generalized-$\alpha$ time integration.

### 6.1 Architectural Pillars for Real-Time Physics

1. **Pre-Factorized Dynamic Stiffness $\boldsymbol{K}_{\text{eff}}$**:
   In linear dynamics, the effective dynamic stiffness:
   $$\boldsymbol{K}_{\text{eff}} = (1 - \alpha_f) \boldsymbol{K}_{ff} + (1 - \alpha_m) a_0 \boldsymbol{M}_{ff} + (1 - \alpha_f) a_1 \boldsymbol{C}_{ff}$$
   remains strictly constant across all time steps. It is factorized once at initialization (`DirectSolver.factorize`, §1.4), so each physics step is one forward and backward substitution:
   $$\boldsymbol{u}_{f,n+1} = \boldsymbol{K}_{\text{eff}}^{-1} \boldsymbol{f}_{\text{eff}}$$
   where $\boldsymbol{f}_{\text{eff}}$ contains the constant load $-\boldsymbol{K}_{fp}\boldsymbol{u}_p$ of prescribed displacements,
   For the 771-DOF beam of `1101` this gives about 9 000 steps per second (December 2026). A load that is not finite raises `numpy.linalg.LinAlgError` before the step changes any state.

2. **Decoupled Physics & Rendering Clocks**:
   Rendering runs at screen refresh rates ($60 - 144 \text{ FPS}$), whereas dynamic stability requires fixed physics increments $\Delta t \approx 1 - 2 \text{ ms}$ ($500 - 1000 \text{ Hz}$). The method `advance_wall_clock(dt_wall, max_substeps=20)` accumulates elapsed real time and takes sub-steps to keep physics synchronized with reality while clamping sub-steps to prevent the "spiral of death" during GUI freezes.

3. **In-Place VTK Coordinate Mutation**:
   Recreating VTK unstructured grids every frame creates severe memory allocation bottlenecks. Sierra mutates vertex coordinates and data vectors directly in-place:
   ```python
   sim.update_pyvista_grid(grid)  # grid.points = sim.deformed_nodes
   plotter.update()
   ```
   yielding seamless $60+ \text{ FPS}$ rendering.

4. **Interactive Force Perturbations & Energy Telemetry**:
   - `apply_perturbation_force(node_idx, [fx, fy, fz])`: localized point force disturbances.
   - `add_harmonic_excitation(node_idx, component, amp, freq_hz)`: continuous sinusoidal resonance driving.
   - `find_closest_node(point, deformed=True)`: closest node lookup for mouse clicks and surgical instruments.
   - Real-time tracking of kinetic energy $E_k = \frac{1}{2} \boldsymbol{v}^T \boldsymbol{M} \boldsymbol{v}$, strain energy $U$ ($\frac{1}{2} \boldsymbol{u}^T \boldsymbol{K} \boldsymbol{u}$ over all DOFs in the linear mode, the stored energy of the material in the nonlinear mode), and wall-clock speed ratio $(\text{Sim Time} / \text{Wall Time})$.

5. **Consistent Start**:
   The initial acceleration follows from the balance at $t = 0$, $\boldsymbol{M}_{ff}\boldsymbol{a}_0 = \boldsymbol{f}_{ext,f} - \boldsymbol{C}_{ff}\boldsymbol{v}_0 - \boldsymbol{f}_{int,f}(\boldsymbol{u}_0)$, with the prescribed values in $\boldsymbol{u}_0$ and every load set before the first step (`InteractiveDynamicSimulation._update_acceleration`), as in `LinearDynamicAnalysis` and `NonlinearDynamicAnalysis`.

6. **Step Recovery (nonlinear mode)**:
   With few modified-Newton iterations and a large $\Delta t$, a correction can fail to solve, invert an element, or leave a larger residual than no motion at all. The second case is detected without another assembly, with $\boldsymbol{f}_{int}(\boldsymbol{u}_{mid}) \approx (1-\alpha_f)\boldsymbol{f}_{int}(\boldsymbol{u}_{n+1}) + \alpha_f\boldsymbol{f}_{int}(\boldsymbol{u}_n)$. The step is then solved again with the full Newton method and residual backtracking, in internal steps $\Delta t/4, \dots, \Delta t/64$, halved whenever one does not converge (`InteractiveDynamicSimulation._recover_step`). This is slower than real time; `SimulationStats.recovered_steps` counts such steps. If the smallest internal step fails too, the step is given up: the displacement is kept, the velocity is halved, a `RuntimeWarning` appears once per run and `rejected_steps` counts it. A residual that is large but smaller than at the start of the step is accepted, as intended for real-time use.

---

## 7. Code Implementation Map

| Solver / Concept | Formulation | Source File | Class & Method |
| --- | --- | --- | --- |
| Sparse Direct Solver | $\boldsymbol{P}\boldsymbol{A}\boldsymbol{P}^T = \boldsymbol{L}\boldsymbol{D}\boldsymbol{L}^T$ | [`sparse_linear_solver.py`](../src/psierra/solver/sparse_linear_solver.py) | `DirectSolver.solve()`, `DirectSolver.factorize()`, `Factorization.solve()` |
| Linear Static Solver | $\boldsymbol{K}_{ff}\boldsymbol{u}_f = \boldsymbol{f}_{eff}$ | [`linear_static.py`](../src/psierra/analysis/linear_static.py) | `LinearStaticAnalysis.solve()` |
| Linear Dynamic Solver | Implicit Generalized-$\alpha$ | [`linear_dynamic.py`](../src/psierra/analysis/linear_dynamic.py) | `LinearDynamicAnalysis.solve()` |
| Rayleigh Damping | $\boldsymbol{C} = \alpha \boldsymbol{M} + \beta \boldsymbol{K}$ | [`rayleigh.py`](../src/psierra/damping/rayleigh.py) | `RayleighDamping.assemble_damping_matrix()` |
| Nonlinear Static Solver | Incremental Newton-Raphson | [`nonlinear_static.py`](../src/psierra/analysis/nonlinear_static.py) | `NonlinearStaticAnalysis.solve()` |
| Nonlinear Dynamic Solver | Dynamic Newton Generalized-$\alpha$ | [`nonlinear_dynamic.py`](../src/psierra/analysis/nonlinear_dynamic.py) | `NonlinearDynamicAnalysis.solve()` |
| Contact-Capable Newton Solver | Incremental potential $\Pi$, Armijo on $\Pi$, CCD-capped step | [`newton.py`](../src/psierra/analysis/newton.py) | `IncrementalPotentialSolver.solve()`, `IncrementalPotentialSolver.solve_lagged()` |
| Dynamics with Contact | Backward-Euler incremental potential | [`nonlinear_dynamic.py`](../src/psierra/analysis/nonlinear_dynamic.py) | `NonlinearDynamicAnalysis.solve(contact=...)` |
| Interactive Dynamic Solver | Online Pre-factorized Gen-$\alpha$ | [`interactive_dynamic.py`](../src/psierra/analysis/interactive_dynamic.py) | `InteractiveDynamicSimulation.step()` |
| ParaView PVD Exporter | XML Collection Builder | [`pvd.py`](../src/psierra/exchange/pvd.py) | `PvdWriter` |

---

## 8. Master Map of All Analysis Cases: Equations, Computational Flows & Code Architecture

This section provides an educational reference and architectural roadmap synthesizing **all analysis pipelines** implemented in `pSierra`.

### 8.1 Global Analysis Selection Decision Tree

```mermaid
flowchart TD
    Start["Physical Engineering Problem"] --> TimeDep{"Time-Dependent<br/>Dynamics?"}

    TimeDep -- No: Static --> Nonlin{"Geometric or<br/>Material Nonlinearity?"}
    Nonlin -- "No: Small Strain (ε << 1)" --> Case1["<b>Case 1: Linear Static</b><br/>LinearStaticAnalysis<br/>Sparse Direct Solver"]
    Nonlin -- "Yes: Large Strain / Rotation" --> ContactCheck{"Contact Constraints<br/>Present?"}
    ContactCheck -- No --> Case3["<b>Case 3: Nonlinear Static</b><br/>NonlinearStaticAnalysis<br/>Incremental Newton-Raphson + Line Search"]
    ContactCheck -- Yes --> Case6A["<b>Case 6A: Static Contact</b><br/>NonlinearStaticAnalysis + SurfaceContact / ObstacleContact<br/>Barrier or penalty potential, CCD-capped Newton"]

    TimeDep -- Yes: Dynamic --> Realtime{"Execution Mode"}
    Realtime -- "Real-Time Interactive (>60 FPS)" --> Case5["<b>Case 5: Interactive Dynamic</b><br/>InteractiveDynamicSimulation<br/>Online Pre-Factorized Gen-α"]
    Realtime -- "Batch / High-Fidelity Transient" --> DynNonlin{"Nonlinear Effects<br/>(Strain / Contact)?"}
    DynNonlin -- "No: Small Strain Linear" --> Case2["<b>Case 2: Linear Dynamic</b><br/>LinearDynamicAnalysis<br/>Implicit Generalized-α (Single Factorization)"]
    DynNonlin -- "Yes: Finite Strain / Contact" --> DynContact{"Contact Impact?"}
    DynContact -- No --> Case4["<b>Case 4: Nonlinear Dynamic</b><br/>NonlinearDynamicAnalysis<br/>Newton-Raphson Generalized-α"]
    DynContact -- Yes --> Case6B["<b>Case 6B: Dynamic Contact</b><br/>NonlinearDynamicAnalysis (contact=...)<br/>Backward-Euler incremental potential"]
```

---

### 8.2 Master Comparative Synthesis Table

The following master matrix cross-references every analysis case against its underlying continuum equations, discrete algebraic system, computational complexity, and code implementation:

| Analysis Case | Physical Regime & Kinematics | Continuum Governing Equation | Discrete Algebraic System & Residual | Solution Algorithm | Primary Code Classes & Methods | Canonical Examples & Output Formats |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Case 1: Linear Static** | Infinitesimal small strains ($\|\nabla \boldsymbol{u}\| \ll 1$), time-independent steady state | $\nabla \cdot \boldsymbol{\sigma} + \boldsymbol{b} = \boldsymbol{0}$<br/>$\boldsymbol{\varepsilon} = \frac{1}{2}(\nabla \boldsymbol{u} + \nabla \boldsymbol{u}^T)$<br/>$\boldsymbol{\sigma} = \mathbb{C} : \boldsymbol{\varepsilon}$ | $\boldsymbol{K}_{ff} \boldsymbol{u}_f = \boldsymbol{f}_f - \boldsymbol{K}_{fp} \boldsymbol{u}_p$<br/>$\boldsymbol{R} = \boldsymbol{K}\boldsymbol{u} - \boldsymbol{f}_{ext} = \boldsymbol{0}$ | Sparse direct factorization ($\boldsymbol{P}\boldsymbol{K}\boldsymbol{P}^T = \boldsymbol{L}\boldsymbol{D}\boldsymbol{L}^T$, §1.4) and one substitution | [`LinearStaticAnalysis.solve()`](../src/psierra/analysis/linear_static.py)<br/>[`SolidDomain.assemble_stiffness_matrix()`](../src/psierra/domain/solid.py)<br/>[`DirichletManager.condense_system()`](../src/psierra/boundary/dirichlet.py) | [`0201_beam.py`](../examples/02_linear_static/0201_beam.py) (`--load tip|gravity|both`)<br/>[`0203_beam_shell.py`](../examples/02_linear_static/0203_beam_shell.py)<br/>Output: `result.vtu` |
| **Case 2: Linear Dynamic** | Small strains with inertia, Rayleigh viscous damping, and transient vibrations | $\rho \ddot{\boldsymbol{u}} + \mu \dot{\boldsymbol{u}} - \nabla \cdot \boldsymbol{\sigma} = \boldsymbol{b}(t)$<br/>$\boldsymbol{\sigma} = \mathbb{C} : \boldsymbol{\varepsilon}$ | $\boldsymbol{M}\ddot{\boldsymbol{u}} + \boldsymbol{C}\dot{\boldsymbol{u}} + \boldsymbol{K}\boldsymbol{u} = \boldsymbol{f}_{ext}(t)$<br/>$\boldsymbol{K}_{eff}\boldsymbol{u}_{f, n+1} = \boldsymbol{f}_{eff, n+1}$<br/>$\boldsymbol{C} = \alpha \boldsymbol{M} + \beta \boldsymbol{K}$ | Implicit Generalized-$\alpha$ method ($\rho_\infty \in [0, 1]$). $\boldsymbol{K}_{eff}$ is factorized **once** at $t=0$; subsequent time steps execute via back-substitution $\mathcal{O}(N)$ | [`LinearDynamicAnalysis.solve()`](../src/psierra/analysis/linear_dynamic.py)<br/>[`RayleighDamping.assemble_damping_matrix()`](../src/psierra/damping/rayleigh.py)<br/>[`SolidDomain.assemble_mass_matrix()`](../src/psierra/domain/solid.py) | [`0301_beam.py`](../examples/03_linear_dynamic/0301_beam.py)<br/>[`0302_brain.py`](../examples/03_linear_dynamic/0302_brain.py)<br/>Output: `result.pvd` + `step_xxxxx.vtu` |
| **Case 3: Nonlinear Static** | Finite strains, large 3D rotations, hyperelasticity (Hookean, Neo-Hookean, Mooney-Rivlin, Yeoh), chord preservation, Poynting effect | $\nabla_{\boldsymbol{X}} \cdot (\boldsymbol{F}\boldsymbol{S}) + \boldsymbol{b}_0 = \boldsymbol{0}$ (TL)<br/>$\nabla_{\boldsymbol{x}} \cdot \boldsymbol{\sigma} + \boldsymbol{b} = \boldsymbol{0}$ (UL)<br/>$\boldsymbol{F} = \boldsymbol{R}\boldsymbol{U}$ (CR) | $\boldsymbol{R}(\boldsymbol{u}) = \lambda \boldsymbol{f}_{ext} - \boldsymbol{f}_{int}(\boldsymbol{u}) = \boldsymbol{0}$<br/>$\boldsymbol{K}_{tan}(\boldsymbol{u}_k)\Delta \boldsymbol{u}_k = \boldsymbol{R}(\boldsymbol{u}_k)$<br/>$\boldsymbol{K}_{tan} = \boldsymbol{K}_{mat} + \boldsymbol{K}_{geo}$ | Incremental load stepping ($\lambda = \frac{s}{N_{steps}}$) + Newton-Raphson equilibrium iterations + 16-trial backtracking line search with element inversion guard ($\det(\boldsymbol{F}) > 0$) | [`NonlinearStaticAnalysis.solve()`](../src/psierra/analysis/nonlinear_static.py)<br/>[`SolidDomain.assemble_tangent_stiffness()`](../src/psierra/domain/solid.py)<br/>[`SolidDomain.assemble_internal_force_vector()`](../src/psierra/domain/solid.py) | [`0401_beam.py`](../examples/04_nonlinear_static/0401_beam.py) (`--formulation`, `--element`, `--material`, `--all`)<br/>[`0402_brain.py`](../examples/04_nonlinear_static/0402_brain.py)<br/>Output: `result.vtu` or `result_[variant].vtu` |
| **Case 4: Nonlinear Dynamic** | Large-strain dynamic vibrations, large-amplitude swinging, shock wave mitigation, finite deformation inertia | $\rho_0 \ddot{\boldsymbol{u}} + \mu_0 \dot{\boldsymbol{u}} - \nabla_{\boldsymbol{X}} \cdot (\boldsymbol{F}\boldsymbol{S}) = \boldsymbol{b}_0(t)$ | $\boldsymbol{R}_{mid} = \boldsymbol{f}_{ext}(t_{n+1-\alpha_f}) - \boldsymbol{M}\ddot{\boldsymbol{u}}_{n+1-\alpha_m}$<br/>$\quad - \boldsymbol{C}\dot{\boldsymbol{u}}_{n+1-\alpha_f} - \boldsymbol{f}_{int}(\boldsymbol{u}_{n+1-\alpha_f}) = \boldsymbol{0}$<br/>$\boldsymbol{K}_{eff}\delta \boldsymbol{u} = \boldsymbol{R}_{mid}$ | Implicit Generalized-$\alpha$ predictor-corrector with inner Newton-Raphson tangent updates and high-frequency spectral filtering ($\rho_\infty$) | [`NonlinearDynamicAnalysis.solve()`](../src/psierra/analysis/nonlinear_dynamic.py)<br/>[`PvdWriter`](../src/psierra/exchange/pvd.py) | [`0501_beam.py`](../examples/05_nonlinear_dynamic/0501_beam.py) (`--formulation`, `--integrator`, `--material`)<br/>[`0502_brain.py`](../examples/05_nonlinear_dynamic/0502_brain.py)<br/>Output: `result.pvd` + `step_xxxxx.vtu` |
| **Case 5: Interactive Dynamic** | Real-time virtual reality, surgical simulators, haptics ($>1000\text{ Hz}$ physics, $60+\text{ FPS}$ GUI) with asynchronous external user probes | $\boldsymbol{M}\ddot{\boldsymbol{u}} + \boldsymbol{C}\dot{\boldsymbol{u}} + \boldsymbol{K}\boldsymbol{u} = \boldsymbol{f}_{ext} + \boldsymbol{f}_{user}(t)$ | $\boldsymbol{K}_{eff}\boldsymbol{u}_{n+1} = \boldsymbol{f}_{eff}(t, \boldsymbol{f}_{perturb}, \boldsymbol{f}_{harm})$ | Online Generalized-$\alpha$ with decoupled wall-clock / rendering timers (`advance_wall_clock()`), a single factorization, and in-place VTK grid buffer updates | [`InteractiveDynamicSimulation.step()`](../src/psierra/analysis/interactive_dynamic.py)<br/>[`InteractiveDynamicSimulation.advance_wall_clock()`](../src/psierra/analysis/interactive_dynamic.py)<br/>[`InteractiveDynamicSimulation.update_pyvista_grid()`](../src/psierra/analysis/interactive_dynamic.py) | [`1101_beam.py`](../examples/11_interactive/1101_beam.py) (`--mode bending|torsion`)<br/>Output: Live PyVista 3D UI + optional `result.pvd` |
| **Case 6: Contact Mechanics** | Non-penetration (Signorini: $g_N \ge 0, p_N \ge 0, p_N g_N = 0$) regularized by a barrier or penalty potential; rigid obstacles, deformable-deformable and self-contact, lagged smoothed Coulomb friction | $\boldsymbol{t}_c = p_N \boldsymbol{n} + \boldsymbol{t}_T$ on $\Gamma_c$; $\Pi = \Pi_{\text{int}} - \boldsymbol{f}_{\text{ext}}^T\boldsymbol{u} + E_c + E_f$ | $\boldsymbol{g} = \boldsymbol{f}_{\text{int}} - \boldsymbol{f}_{\text{ext}} + \nabla E_c + \nabla E_f = \boldsymbol{0}$<br/>$\boldsymbol{K} = \boldsymbol{K}_{\text{int}} + \nabla^2 E_c + \nabla^2 E_f$ (blocks projected to PSD) | Projected Newton on $\Pi$ with continuous-collision-detection step cap and Armijo backtracking; backward-Euler incremental potential in time; friction lagging loop | [`IncrementalPotentialSolver.solve()`](../src/psierra/analysis/newton.py)<br/>[`SurfaceContact`](../src/psierra/contact/model.py)<br/>[`ObstacleContact`](../src/psierra/contact/model.py)<br/>[`NonlinearDynamicAnalysis.solve()`](../src/psierra/analysis/nonlinear_dynamic.py) | [`0801_beam_floor_barrier.py`](../examples/08_contact/0801_beam_floor_barrier.py)<br/>[`0802_cuboid_self_contact.py`](../examples/08_contact/0802_cuboid_self_contact.py)<br/>[`0804_hertz_sphere_contact.py`](../examples/08_contact/0804_hertz_sphere_contact.py)<br/>[`0805_frictional_stick_slip.py`](../examples/08_contact/0805_frictional_stick_slip.py)<br/>Output: `.vtu` / `.xdmf` (see [Chapter 12](12_contact_mechanics_contracts_and_baselines.md)) |

---

### 8.3 Detailed Computational Flowcharts

#### Flowchart A: Linear Static Pipeline (`LinearStaticAnalysis`)

```mermaid
flowchart TD
    A1["Define Geometry, Material & Elements"] --> A2["Build SolidDomain / ShellDomain / CoupledDomain"]
    A2 --> A3["DirichletManager: Assign Boundary Constraints"]
    A3 --> A4["GravityLoad / NodalForce: Assemble External Force f_ext"]
    A4 --> A5["Domain: Assemble Global Sparse Stiffness K"]
    A5 --> A6["DirichletManager: Partition DOFs into Free (f) and Prescribed (p)"]
    A6 --> A7["Static Condensation: f_eff = f_f - K_fp * u_p"]
    A7 --> A8["Sparse Direct Solver: K_ff * u_f = f_eff"]
    A8 --> A9["Reconstruct Full Displacement: u = [u_f, u_p]"]
    A9 --> A10["Recover Support Reactions: R = K * u - f_ext"]
    A10 --> A11["Compute Stresses: Cauchy, von Mises, St. Venant"]
    A11 --> A12["Save State: Export result.vtu (Deformed Coordinates x = X + u)"]
```

#### Flowchart B: Linear Dynamic Pipeline (`LinearDynamicAnalysis`)

```mermaid
flowchart TD
    B1["Initialize Initial Conditions: u_0 = 0, v_0 = 0, a_0 = 0"] --> B2["User Input: Spectral Radius ρ_∞ (Default: 0.8)"]
    B2 --> B3["Calculate Chung-Hulbert Parameters: α_m, α_f, γ, β"]
    B3 --> B4["Assemble Constant Global Matrices: K, M, and C = α M + β K"]
    B4 --> B5["Form Effective Dynamic Matrix: K_eff = (1-α_f) K_ff + (1-α_m) a_0 M_ff + (1-α_f) a_1 C_ff"]
    B5 --> B6["<b>Single Factorization at t=0</b>: DirectSolver.factorize(K_eff)"]
    B6 --> B7["Time Loop: Step n = 0 to N_steps"]
    B7 --> B8["Assemble Dynamic RHS: f_eff,n+1 using u_n, v_n, a_n"]
    B8 --> B9["Fast Back-Substitution O(N): u_f,n+1 = factorization.solve(f_eff,n+1)"]
    B9 --> B10["Newmark Corrections: Update v_n+1, a_n+1"]
    B10 --> B11["Write VTK Snapshot: step_xxxxx.vtu & update result.pvd"]
    B11 --> B12{"More Steps?"}
    B12 -- Yes --> B7
    B12 -- No --> B13["Finalize PVD Collection & Verification Summary"]
```

#### Flowchart C: Nonlinear Static Pipeline (`NonlinearStaticAnalysis`)

```mermaid
flowchart TD
    C1["Set Initial State: u_0 = 0, Load Increment s = 1 to N_steps"] --> C2["Compute Load Factor: λ_s = s / N_steps"]
    C2 --> C3["Initialize Newton-Raphson Loop: Iteration k = 0"]
    C3 --> C4["Domain: Assemble Tangent Stiffness K_tan(u_k) & Internal Forces f_int(u_k)"]
    C4 --> C5["Calculate Out-of-Balance Residual: R_k = λ_s * f_ext - f_int(u_k)"]
    C5 --> C6{"Residual Norm Converged?<br/>||R_free|| / ||f_ext|| < tol"}
    C6 -- Yes --> C7["Accept Load Step s!"]
    C7 --> C8{"More Load Steps?"}
    C8 -- Yes --> C2
    C8 -- No --> C9["Save Final State: result.vtu (or result_variant.vtu)"]

    C6 -- No --> C10["Solve Newton Increment: K_tan,ff * du_free = R_k,free"]
    C10 --> C11["Line Search: α₀ = 1 (or CCD cap with contact), Armijo backtracking on Π"]
    C11 --> C12["Form Candidate: u_cand = u_k + α * du"]
    C12 --> C13{"Constitutive Evaluation:<br/>Is det(F) > 0 for all elements?"}
    C13 -- "No: Inverted Element" --> C14["Halve step: α = 0.5 * α"] --> C12
    C13 -- "Yes: Admissible" --> C15{"Acceptance Check:<br/>Armijo decrease of Π (residual decrease without strain energy)?"}
    C15 -- Yes --> C16["Update State: u_k+1 = u_cand, k = k + 1"] --> C3
    C15 -- No --> C14
```

#### Flowchart D: Nonlinear Dynamic Pipeline (`NonlinearDynamicAnalysis`)

```mermaid
flowchart TD
    D1["Dynamic Initial Conditions: u_0, v_0, a_0, Spectral Radius ρ_∞"] --> D2["Time Stepping Loop: t_n+1 = t_n + Δt"]
    D2 --> D3["Newmark Predictor: Predict u_pred, v_pred with a = 0"]
    D3 --> D4["Newton-Raphson Equilibrium Loop: Iteration k"]
    D4 --> D5["Compute Midpoint State: u_mid = (1-α_f) u + α_f u_n,<br/>v_mid = (1-α_f) v + α_f v_n,<br/>a_mid = (1-α_m) a + α_m a_n"]
    D5 --> D6["Assemble Internal Force f_int(u_mid) and Tangent Matrix K_tan(u_mid)"]
    D6 --> D7["Calculate Dynamic Midpoint Residual:<br/>R_mid = f_ext(t_mid) - M * a_mid - C * v_mid - f_int(u_mid)"]
    D7 --> D8{"||R_mid|| < tol?"}
    D8 -- Yes: Equilibrium --> D9["Correct Final Velocity & Acceleration: v_n+1, a_n+1"]
    D9 --> D10["Export step_xxxxx.vtu and update result.pvd"]
    D10 --> D11{"More Time Steps?"}
    D11 -- Yes --> D2
    D11 -- No --> D12["Simulation Complete"]

    D8 -- No: Unbalanced --> D13["Form Dynamic Matrix: K_eff = (1-α_f) K_tan + (1-α_m) a_0 M + (1-α_f) a_1 C"]
    D13 --> D14["Solve Displacement Correction: K_eff * δu = R_mid"]
    D14 --> D15["Line Search & Update: u = u + α * δu"] --> D4
```

---

### 8.4 Kinematic Formulations Comparison Matrix

`pSierra` supports four distinct kinematic continuum descriptions spanning small to finite strains:

| Kinematic Formulation | Element Classes | Reference Configuration | Strain Measure & Definition | Stress Tensor & Work Conjugate | Geometric Stiffness Matrix ($\boldsymbol{K}_{geo}$) | Physical Character & Ideal Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linear Small-Strain** | `Tet4Linear`, `Tet10Linear`, `Shell3Linear`, `Shell6Linear` | Initial undeformed $\Omega_0$ | Infinitesimal Cauchy-Green strain:<br/>$\boldsymbol{\varepsilon} = \frac{1}{2}(\nabla \boldsymbol{u} + (\nabla \boldsymbol{u})^T)$ | Cauchy stress $\boldsymbol{\sigma} = \mathbb{C} : \boldsymbol{\varepsilon}$ | None ($\boldsymbol{K}_{geo} = \boldsymbol{0}$)<br/>Constant stiffness $\boldsymbol{K}_0$ | Small deformations ($\|\nabla \boldsymbol{u}\| < 0.05$). Artificially dilates (balloons) under large rigid-body rotations. |
| **Corotational (CR)** | `Tet4Corotational`, `Shell3Corotational` | Element corotating local frame $\boldsymbol{R} \in \mathrm{SO}(3)$ via SVD polar decomposition $\boldsymbol{F} = \boldsymbol{R}\boldsymbol{U}$ | Local linear strain in unrotated frame:<br/>$\boldsymbol{\varepsilon}_l = \boldsymbol{B}_L \boldsymbol{u}_l$<br/>$\boldsymbol{u}_l = \boldsymbol{R}^T \boldsymbol{x} - \boldsymbol{X}$ | Local rotated Cauchy stress:<br/>$\boldsymbol{\sigma}_l = \mathbb{C} : \boldsymbol{\varepsilon}_l$<br/>$\boldsymbol{f}_{int} = \boldsymbol{\mathcal{R}} \boldsymbol{K}_0 \boldsymbol{u}_l$ | Geometric rotation filtering matrix $\boldsymbol{\mathcal{R}}$ maintains symmetry $\boldsymbol{K}_{tan} = \boldsymbol{\mathcal{R}} \boldsymbol{K}_0 \boldsymbol{\mathcal{R}}^T$ | Moderate to large rotations with small to moderate local strains. Ideal for thin biological membranes, beam flexure, and fast surgery simulators without numerical locking. |
| **Total Lagrangian (TL)** | `Tet4TotalLagrangian`, `Tet10TotalLagrangian` | Initial undeformed material coordinates $\boldsymbol{X} \in \Omega_0$ | Green-Lagrange strain tensor:<br/>$\boldsymbol{E} = \frac{1}{2}(\boldsymbol{F}^T\boldsymbol{F} - \boldsymbol{I})$ | Second Piola-Kirchhoff stress:<br/>$\boldsymbol{S} = 2 \frac{\partial \Psi}{\partial \boldsymbol{C}}$<br/>Work conjugate to $\boldsymbol{E}$ | Initial-stress matrix:<br/>$\boldsymbol{K}_{geo} = \int_{\Omega_0} \boldsymbol{G}^T \hat{\boldsymbol{S}} \boldsymbol{G} \, d\Omega_0$ | Arbitrarily large strains and finite rotations. Shape function gradients $\nabla_{\boldsymbol{X}} N_a$ are evaluated once in $\Omega_0$, saving spatial gradient updates. |
| **Updated Lagrangian (UL)** | `Tet4UpdatedLagrangian`, `Tet10UpdatedLagrangian` | Current deformed spatial coordinates $\boldsymbol{x} \in \Omega_t$ | Almansi strain tensor:<br/>$\boldsymbol{e} = \frac{1}{2}(\boldsymbol{I} - \boldsymbol{F}^{-T}\boldsymbol{F}^{-1})$ | Cauchy true stress:<br/>$\boldsymbol{\sigma} = \frac{1}{J} \boldsymbol{F} \boldsymbol{S} \boldsymbol{F}^T$<br/>Work conjugate to rate of deformation $\boldsymbol{d}$ | Spatial stress stiffness:<br/>$\boldsymbol{k}_{geo} = \int_{\Omega_t} \boldsymbol{g}^T \hat{\boldsymbol{\sigma}} \boldsymbol{g} \, d\Omega_t$ | Exact mathematical equivalence to Total Lagrangian (within machine precision $< 10^{-13}\text{ mm}$), while using spatial gradients $\nabla_{\boldsymbol{x}} N_a$ matching spatial contact formulations. |

---

### 8.5 Constitutive Material Models Synthesis

All non-linear solid continuum elements interface modularly with any hyperelastic material model:

| Constitutive Model | Class Name | Strain Energy Density Potential $\Psi(\boldsymbol{C})$ | Second Piola-Kirchhoff Stress $\boldsymbol{S} = 2 \frac{\partial \Psi}{\partial \boldsymbol{C}}$ | Tangent Elasticity Tensor $\mathbb{C} = 4 \frac{\partial^2 \Psi}{\partial \boldsymbol{C} \partial \boldsymbol{C}}$ | Physical Behavior & Recommended Application |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hookean (Saint Venant-Kirchhoff)** | [`Hookean`](../src/psierra/material/hookean.py) | $\Psi = \frac{\lambda}{2}(\operatorname{tr} \boldsymbol{E})^2 + \mu \operatorname{tr}(\boldsymbol{E}^2)$ | $\boldsymbol{S} = \lambda \operatorname{tr}(\boldsymbol{E})\boldsymbol{I} + 2\mu \boldsymbol{E}$ | $\mathbb{C}_{ijkl} = \lambda \delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})$ | Linear stress-strain relation in Green-Lagrange strain. Accurate for finite rotations with moderate strains ($\|\boldsymbol{E}\| < 0.10$). |
| **Compressible Neo-Hookean** | [`NeoHookean`](../src/psierra/material/neohookean.py) | $\Psi = \frac{\mu}{2}(\bar{I}_1 - 3) + \frac{K}{2}(\ln J)^2$ | $\boldsymbol{S} = \mu J^{-2/3}\left(\boldsymbol{I} - \frac{\bar{I}_1}{3}\boldsymbol{C}^{-1}\right) + K \ln(J)\boldsymbol{C}^{-1}$ | Deviatoric projection $\mathbb{P} : \mathbb{I}$ plus volumetric logarithmic stiffness | Classical 1-parameter hyperelasticity for rubber, elastomers, and soft parenchyma. Infinite repulsive barrier prevents element collapse ($J \to 0$). |
| **Mooney-Rivlin (2-Parameter)** | [`MooneyRivlin`](../src/psierra/material/mooney_rivlin.py) | $\Psi = c_{10}(\bar{I}_1 - 3) + c_{01}(\bar{I}_2 - 3) + \frac{K}{2}(J - 1)^2$ | $\boldsymbol{S} = 2 \frac{\partial \Psi}{\partial \bar{I}_1}\frac{\partial \bar{I}_1}{\partial \boldsymbol{C}} + 2 \frac{\partial \Psi}{\partial \bar{I}_2}\frac{\partial \bar{I}_2}{\partial \boldsymbol{C}} + K(J-1)J\boldsymbol{C}^{-1}$ | Invariant-based tensor expansion across both first ($\bar{I}_1$) and second ($\bar{I}_2$) invariants | Captures distinct tension vs compression stiffness asymmetry in vulcanized rubbers and silicone elastomers up to $150\%$ stretch. |
| **Yeoh (3-Parameter Soft Tissue)** | [`Yeoh`](../src/psierra/material/yeoh.py) | $\Psi = \sum_{i=1}^3 c_{i0}(\bar{I}_1 - 3)^i + \frac{K}{2}(\ln J)^2$ | $\boldsymbol{S} = 2 \left[\sum_{i=1}^3 i c_{i0}(\bar{I}_1 - 3)^{i-1}\right]\frac{\partial \bar{I}_1}{\partial \boldsymbol{C}} + K \ln(J)\boldsymbol{C}^{-1}$ | Higher-order polynomial invariant derivatives capturing stretch stiffening | Characteristic physiological strain-stiffening (collagen fiber recruitment) in arteries, organ capsules, liver, and brain tissue. Prevents runaway sag under heavy gravity. |

---

## 9. References & Further Reading

- **J. Chung and G.M. Hulbert**, *A Time Integration Algorithm for Structural Dynamics with Improved Numerical Dissipation: The Generalized-$\alpha$ Method*, Journal of Applied Mechanics, 60(2):371-375, 1993.
- **H.M. Hilber, T.J.R. Hughes, and R.L. Taylor**, *Improved Numerical Dissipation for Time Integration Algorithms in Structural Dynamics*, Earthquake Engineering & Structural Dynamics, 5(3):283-292, 1977.
- **W.L. Wood, M. Bossak, and O.C. Zienkiewicz**, *An Alpha Modification of Newmark's Method*, International Journal for Numerical Methods in Engineering, 15(10):1562-1566, 1980.
- **N.M. Newmark**, *A Method of Computation for Structural Dynamics*, Journal of the Engineering Mechanics Division, ASCE, 85:67-94, 1959.
- **K.J. Bathe**, *Finite Element Procedures*, 2nd Edition, Prentice Hall, 2014.
- **T. Belytschko, W.K. Liu, B. Moran, and K.I. Elkhodary**, *Nonlinear Finite Elements for Continua and Structures*, 2nd Edition, Wiley, 2014.
- **J. Bonet and R.D. Wood**, *Nonlinear Continuum Mechanics for Finite Element Analysis*, 2nd Edition, Cambridge University Press, 2008.
- **G.A. Holzapfel**, *Nonlinear Solid Mechanics: A Continuum Approach for Engineering*, John Wiley & Sons, 2000.

---

### Next Step in the Pedagogical Path: The Grand Synthesis

Now that the entire simulation pipeline is complete—from constitutive continuum laws and spatial element discretizations to monolithic multi-domain coupling and sparse numerical solvers—we put everything to the test across canonical benchmarks and biomechanical case studies!

- Proceed to **[07. Simulation Tutorials, Analytical Verification & Benchmarks](07_simulation_tutorials_and_verification.md)**.
