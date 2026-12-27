# 07. Simulation Tutorials & Verification

This chapter walks through the solid, shell and brain examples in [`examples/`](../examples/) (groups `02`–`07` and the interactive beam `1101`). For each example it gives the setup, the command, the measured result and what the result does and does not show. Other examples are covered elsewhere:

| Topic | Examples | Chapter |
| :--- | :--- | :--- |
| Contact (barrier, penalty, friction, Hertz, ironing) | `0801`–`0806` | [12. Contact Mechanics](12_contact_mechanics_contracts_and_baselines.md), §9 |
| Model order reduction and hyper-reduction | `0901`–`0906` | [08. POD-Galerkin](08_model_order_reduction_pod_galerkin.md), [09. ECSW](09_energy_conserving_hyper_reduction_ecsw.md) |
| Inverse FEM and parameter identification | `1001`–`1006` | [10. Inverse FEM](10_inverse_fem_and_parameter_identification.md) |
| Interactive brain models | `1102`–`1104` | [12](12_contact_mechanics_contracts_and_baselines.md) §8 (reduced contact), [11](11_biomechanical_continua_and_dynamic_relaxation.md) |

**How the numbers were obtained.** Unless a section gives another date, every figure below was measured on 2026-12-02 by running the listed command from the repository root (`uv run python <script> <flags>`) on the current code, in the mm–g–s unit system ([CLAUDE.md §2.3](../CLAUDE.md)): lengths in mm, forces in µN (= g·mm/s²), stresses in Pa, energies in nJ. Runtimes are wall-clock on a shared 20-thread CPU and are only indicative. Where a run did not converge, the table says so.

---

## 1. The test beam and its analytical references

Most examples use the cantilever mesh `data/beam1/mesh/beam1.vtk` (local data folder, not in git): 257 nodes, 791 `Tet4` elements (771 DOFs). Its geometry, measured from the mesh:

- a **50 × 50 mm square beam** from $z \approx 0$ to $z = 200$ mm (cross-section $A = 2500\ \text{mm}^2$, $I = b h^3/12 = 5.21 \times 10^5\ \text{mm}^4$);
- a **120 × 120 × 30 mm root block** from $z = -30$ to $0$, clamped on its back face $z = -30$ (43 nodes, all three components fixed).

Material: `Hookean` (linear) or `NeoHookean` (nonlinear), $E = 21\ \text{kPa} = 21000$ Pa, $\nu = 0.35$, $\rho = 1100 \times 10^{-6}\ \text{g/mm}^3$ (a soft silicone). Gravity acts along $-y$ with $g = 9810\ \text{mm/s}^2$, so the beam's distributed weight is $q = \rho g A = 2.70 \times 10^4\ \mu\text{N/mm}$.

### 1.1 Beam formulas

For a cantilever of span $L$, with $G = E / (2(1+\nu)) = 7778$ Pa and shear correction $\kappa = 5/6$ (rectangular section):

| Load | Euler–Bernoulli | Timoshenko (adds shear) |
| :--- | :--- | :--- |
| Tip force $P$ | $w = \dfrac{P L^3}{3 E I}$ | $w = \dfrac{P L^3}{3 E I} + \dfrac{P L}{\kappa G A}$ |
| Self-weight $q$ | $w = \dfrac{q L^4}{8 E I}$ | $w = \dfrac{q L^4}{8 E I} + \dfrac{q L^2}{2 \kappa G A}$ |

With $L = 200$ mm, $P = 10^6\ \mu$N (1 N) and $q = 2.70 \times 10^4\ \mu$N/mm:

| Load | Euler–Bernoulli | Timoshenko |
| :--- | :---: | :---: |
| Tip force (1 N) | 243.8 mm | 256.2 mm |
| Self-weight | 493.3 mm | 526.6 mm |

**Why these are lower bounds for this mesh.** The formulas assume a rigid clamp at $z = 0$. In the mesh, the clamp is 30 mm further back and the root block between them deforms, so the real cantilever is softer than the formula. A converged FE solution should therefore lie somewhat **above** the Timoshenko value.

**Why shear matters.** Euler–Bernoulli assumes cross-sections stay plane and normal to the neutral axis, so it ignores shear deformation. For this stubby beam ($L/h = 4$) the shear term adds 5–7 %. A 3D solid model includes shear automatically.

**No refined mesh is available.** `0201 --fine` loads `data/beam1/mesh/beam1_fine.vtk`, but in the current data folder that file is a symbolic link to `beam1.vtk`, so `--fine` runs the same 791-element mesh. Use Tet10 (below) to check discretization error.

---

## 2. Example walkthroughs

### 2.1 `0201` Linear static cantilever

- **Script**: [`0201_beam.py`](../examples/02_linear_static/0201_beam.py), flags `--load tip|gravity|both`.
- **Solver**: [`LinearStaticAnalysis`](../src/psierra/analysis/linear_static.py) with one sparse factorization ($\boldsymbol{K}_{ff}\boldsymbol{u}_f = \boldsymbol{f}_f$).
- **Load**: `--load tip` puts 1 N along $-y$, shared equally by the tip nodes (`NodalForce`); `--load gravity` uses the consistent mass, $\boldsymbol{f} = \boldsymbol{M}\bar{\boldsymbol{g}}$ (`GravityLoad`).

| Load | FE Tet4 (example) | FE Tet10, same mesh | Timoshenko (lower bound) |
| :--- | :---: | :---: | :---: |
| Tip force (1 N) | 197.6 mm | 286.2 mm | 256.2 mm |
| Self-weight | 417.2 mm | 606.0 mm | 526.6 mm |

(Max $|u_y|$ over the tip nodes. The Tet10 column was computed separately with `Tet10Linear` on `mesh.to_quadratic()`; the example itself has no element flag.)

**What this shows.** The coarse linear tetrahedra are too stiff: Tet4 gives 23 % (tip) and 21 % (gravity) less deflection than Timoshenko, although the true answer is above Timoshenko. This is the well-known stiffness of constant-strain tetrahedra in bending; it is a discretization error, not a bug. Tet10 on the same nodes is 45 % softer than Tet4 and lies 12–15 % above Timoshenko, as expected for a compliant root block. Use Tet10 (or a finer Tet4 mesh) for quantitative bending results.

**Limits.** These deflections are 1–3 beam heights: far outside small-strain theory. The linear solution is a verification of the linear algebra, not a physical prediction; see `0401` for the large-deformation answer (210.6 mm under gravity instead of 417.2 mm).

### 2.2 `0202` Plate bending with shell elements

- **Script**: [`0202_plate.py`](../examples/02_linear_static/0202_plate.py), flags `--element shell3|shell6` or `--all`.
- **Setup**: simply supported 1000 × 1000 × 10 mm aluminium plate ($E = 70$ GPa, $\nu = 0.3$) under 10 kPa uniform pressure.
- **Reference**: Navier series for a simply supported Kirchhoff plate, $w_c = 0.004062\, q L^4 / D$ with $D = E t^3 / (12(1-\nu^2))$: $w_c = 6.337$ mm.

| Element | Nodes / DOFs | Centre deflection | Ratio to Navier |
| :--- | :---: | :---: | :---: |
| `Shell3Linear` (DKT, thin plate) | 121 / 726 | 6.299 mm | 99.40 % |
| `Shell6Linear` (Reissner–Mindlin) | 289 / 1734 | 5.972 mm | 94.25 % |

**What this shows.** The DKT triangle matches Kirchhoff theory within 0.6 %. The 6-node Reissner–Mindlin shell is 5.8 % stiffer on this mesh; part of that is shear (Mindlin plates are slightly softer, not stiffer, so the gap is discretization stiffness of this mesh, not physics). Theory: [04. Shells](04_structural_shells_thin_and_thick.md).

### 2.3 `0203` Solid beam coated by a shell

- **Script**: [`0203_beam_shell.py`](../examples/02_linear_static/0203_beam_shell.py).
- **Setup**: the test beam as a soft core ($E = 50$ kPa, $\nu = 0.45$) under gravity, once alone (`SolidDomain`) and once with a 0.5 mm shell skin ($E = 10$ MPa) on its surface, coupled monolithically by [`CoupledSolidShellDomain`](../src/psierra/domain/coupled.py).

| Model | DOFs | Tip sag | Strain energy |
| :--- | :---: | :---: | :---: |
| Solid only | 771 | 150.8 mm | 1.602 × 10⁸ nJ |
| Solid + shell skin | 1371 | 25.4 mm | 3.09 × 10⁷ nJ |

The thin stiff skin reduces the sag 5.94×: in bending, a surface layer far from the neutral axis carries most of the stress. This is the mechanism used for the pia–arachnoid membrane in the brain examples. Theory: [05. Assembly & coupling](05_system_assembly_boundaries_and_domain_coupling.md).

### 2.4 `0301` Linear dynamic cantilever

- **Script**: [`0301_beam.py`](../examples/03_linear_dynamic/0301_beam.py), flags `--steps` (default 100), `--dt` (default 0.005 s).
- **Setup**: gravity applied suddenly at $t = 0$, Rayleigh damping $\boldsymbol{C} = 2.0\,\boldsymbol{M} + 0.001\,\boldsymbol{K}$, generalized-α with $\rho_\infty = 0.8$ ([`LinearDynamicAnalysis`](../src/psierra/analysis/linear_dynamic.py); $\boldsymbol{K}_{\text{eff}}$ factorized once).
- **Result**: 100/100 steps (0.5 s); peak displacement 663.6 mm against 421.9 mm static (`0201 --load gravity`, max total displacement), a dynamic amplification of 1.57. An undamped single-degree-of-freedom system under a suddenly applied load reaches 2× its static value; damping reduces that.
- **Limits**: as in `0201`, linear kinematics far outside their validity; this verifies the time integrator, not the physics. Output: `results/03_linear_dynamic/0301_beam/result.xdmf`.

### 2.5 `0302` Linear dynamic brain

- **Script**: [`0302_brain.py`](../examples/03_linear_dynamic/0302_brain.py).
- **Setup**: MRI brain mesh `data/mrbraintumor1` (18 397 nodes, 90 586 Tet4, 55 191 DOFs), `Hookean` $E = 3$ kPa, $\nu = 0.45$, $\rho = 1040 \times 10^{-6}$ g/mm³; cranial base and posterior fossa clamped; gravity step; Rayleigh $\alpha = 1.5$, $\beta = 0.005$; 100 steps of 5 ms.
- **Result**: 100/100 steps in 6 s (whole script); peak cortical displacement 57.1 mm. This is again a linear model under a full gravity step and over-predicts: the converged nonlinear static sag is 10.7 mm (`0402`). Use it to check the pipeline on a real mesh, not as a brain-shift estimate.

### 2.6 `0401` Nonlinear static cantilever: kinematic formulations

- **Script**: [`0401_beam.py`](../examples/04_nonlinear_static/0401_beam.py), flags `--formulation total_lagrangian|updated_lagrangian|corotational|svk|linear`, `--element tet4|tet10`, `--material neohookean|hookean|ogden|hgo`, `--fbar`, `--steps` (default 20), `--all`.
- **Solver**: [`NonlinearStaticAnalysis`](../src/psierra/analysis/nonlinear_static.py), 20 load increments, each solved by [`IncrementalPotentialSolver`](../src/psierra/analysis/newton.py) (Newton with energy line search; see [06. Solvers](06_solvers_and_analysis_pipelines.md)). Gravity along $-y$.

`0401 --all` (Tet4) and `0401 --element tet10`:

| Formulation | Element / material | Status | Max tip sag | Max displacement | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Linear | Tet4, Hookean | converged | 417.2 mm | 421.9 mm | 0.02 s |
| Total Lagrangian | Tet4, Neo-Hookean | converged 20/20 | 210.6 mm | 228.0 mm | 12 s |
| Updated Lagrangian | Tet4, Neo-Hookean | converged 20/20 | 210.6 mm | 228.0 mm | 14 s |
| Total Lagrangian | Tet10, Neo-Hookean | converged 20/20 | 224.8 mm | 250.5 mm | 71 s |
| Corotational | Tet4, linear-elastic $C$ in the rotated frame | converged 20/20 | 202.2 mm | 218.9 mm | 15 s |
| F-bar (TL) | Tet4, Neo-Hookean | converged 20/20 | 217.9 mm | 239.3 mm | 11 s |
| SVK (TL + Hookean) | Tet4 | **14/20**: limit point near 74 % load | (183.7 at step 14) | | 13 s |

**What this shows.**

- **TL and UL agree to all printed digits.** They are two descriptions of the same continuum problem (reference vs current configuration), so this is a strong consistency check of both element kernels ([02. Tet4](02_solid_continua_linear_tet4.md)).
- **Large deformation halves the sag.** As the beam bends, its weight acts at a shorter lever arm and the clamp region stiffens; the linear model ignores both and predicts 417 mm.
- **Tet10 is 7 % softer than Tet4** (224.8 vs 210.6 mm), the same discretization stiffness as in `0201`, now in the nonlinear regime.
- **F-bar is 3.5 % softer than plain Tet4** (217.9 vs 210.6 mm), moving towards Tet10: the nodal averaging of $J$ removes part of the volumetric stiffness of linear tetrahedra even at $\nu = 0.35$.
- **Corotational** uses linear elasticity in the element's rotated frame (energy $\tfrac{V}{2}(U-I):C:(U-I)$), a different material law from Neo-Hookean, so its 202.2 mm is not expected to equal TL.
- **SVK stops at a limit point; this is the material, not the solver.** The Saint Venant–Kirchhoff stress in uniaxial compression peaks at stretch $1/\sqrt{3} \approx 0.58$ and falls to zero beyond it. At 70 % load, 8 elements at the compressed clamp corner are already past that stretch (smallest principal stretch 0.20; Neo-Hookean: 0.68), and the smallest eigenvalue of $K_{ff}$ is falling towards zero (100 vs 241 for Neo-Hookean). Newton converges in 3–4 iterations right up to the limit, which is at the same load with 20 steps (15/20) and 80 steps (59/80, 73.8 %). A load-controlled solver cannot pass a limit point; the example prints this explanation. Use Neo-Hookean for loads of this size.

**Fixed 2026-12-02.** Corotational (previously 7/20) and F-bar (0/20) did not reach full load, also before the contact rewrite changed the solver (commit `31de109`). Both were element bugs:

- [`Tet4Corotational`](../src/psierra/element/tet4_corotational.py) used the "warped" stiffness $R K_0 R^T$, which omits the variation of the rotation $R$. It was 2–11 % off the finite-difference derivative of its own force, so Newton converged only linearly. The tangent is now the consistent one, $dP = R(\Omega\sigma + C:dU)$ with the polar-decomposition derivative (class docstring); it matches finite differences to $10^{-9}$.
- [`Tet4Fbar`](../src/psierra/element/tet4_fbar.py) had an internal force that was not the gradient of any energy and a tangent built from a small-strain volumetric split. It is now the energy $\Pi = \sum_e V_e \Psi(\bar F_e)$ with the same nodal averaging of $J$; the force and tangent are its exact gradient and Hessian, including the coupling through $\bar J$, and the solver uses the energy line search. Test: `test_fbar_energy_gradient_and_hessian` in [`tests/test_contact_strain_energy.py`](../tests/test_contact_strain_energy.py).

### 2.7 `0402` Nonlinear static brain shift

- **Script**: [`0402_brain.py`](../examples/04_nonlinear_static/0402_brain.py), posture flag (default supine).
- **Setup**: brain mesh as in `0302`, Neo-Hookean $E = 3$ kPa, $\nu = 0.45$; 8019 cranial-base nodes fixed; supine gravity $(0, -9810, 0)$ mm/s²; 10 load increments.
- **Result**: 10/10 increments, 3 Newton iterations each; peak parenchymal sag **10.7 mm**; 29 s (635 s before the batched assembly and PARDISO). Intraoperative brain shift is typically reported at 5–20 mm, so this is plausible in magnitude, but the model has no CSF buoyancy and no skull contact, which both reduce it (see `0502 --buoyancy` and the contact examples in [12](12_contact_mechanics_contracts_and_baselines.md)).

### 2.8 `0403` Brain shift with a tumor (one material per region)

- **Script**: [`0403_brain_tumor.py`](../examples/04_nonlinear_static/0403_brain_tumor.py), flags `--stiffness-ratio` (default 3), `--posture` (default supine), `--edge-length` (default 5 mm), `--steps` (default 2).
- **Setup**: the segmented brain surface contains the tumor as a nested part. [`SurfaceCleaner`](../src/psierra/mesher/clean.py) and [`GmshMesher`](../src/psierra/mesher/gmsh.py) with `embedded_regions=True` give 7263 nodes and 33 546 Tet4: 1406 cm³ of brain (`Region` 0) and 14 cm³ of tumor (`Region` 1). Neo-Hookean with $\nu = 0.45$ and $\rho = 1040 \times 10^{-6}$ g/mm³ in both; $E = 3$ kPa in the brain and $3 \times 3 = 9$ kPa in the tumor. Clamp and gravity as in `0402`. The same mesh is solved again with one material ([Chapter 05, §1.3](05_system_assembly_boundaries_and_domain_coupling.md)).
- **Why a ratio of 3**: finite element models of brain shift commonly give the tumor three times the shear modulus of healthy brain, and intraoperative shear wave elastography found ratios of 1.6 to 4.5. The sources are in the script's docstring. The tumor type of this data set is unknown, so treat the ratio as an assumption and vary it.
- **Result** (measured 2026-12-25, supine; every solve converged, 4 Newton iterations per step; about 5 s per solve since 2026-12-27):

| | homogeneous (ratio 1) | ratio 3 | ratio 10 |
| :--- | :---: | :---: | :---: |
| Peak displacement | 10.61 mm | 10.69 mm | 10.82 mm |
| Mean displacement along gravity | 2.424 mm | 2.386 mm | 2.355 mm |
| Mean tumor displacement | 5.99 mm | 5.68 mm | 5.45 mm |
| Mean equivalent strain in the tumor | 10.2 % | 5.9 % | 2.5 % |
| Mean equivalent strain in the brain | 5.30 % | 5.24 % | 5.19 % |
| Largest difference to homogeneous | – | 1.0 mm | 1.8 mm |

**What this shows.** A stiff tumor mainly changes itself: it strains less and moves as a more rigid piece, 0.3 mm less than the same tissue in a homogeneous brain. The rest of the brain hardly notices, because the tumor is 1 % of the volume. The peak displacement rises slightly although the body became stiffer. That is no contradiction: stiffness lowers the work of the load, here the mean displacement along gravity, while a single point can still move more.

Checks: with `--stiffness-ratio 1` the two-material and the homogeneous solution agree to every printed digit. For a stiffer sphere in an infinite linear elastic body under uniform strain, Eshelby (1957) gives the ratio of the shear strain inside to that far away,

$$\frac{\varepsilon_{in}}{\varepsilon_\infty} = \frac{1}{1 + \beta\,(r - 1)}, \qquad \beta = \frac{2\,(4 - 5\nu)}{15\,(1 - \nu)}, \qquad r = \frac{\mu_{tumor}}{\mu_{brain}}$$

(`compute_inclusion_strain_ratio` in the script). It predicts 0.54 for $r = 3$ and 0.21 for $r = 10$; the model gives 0.58 and 0.24. The tumor is not a sphere, the brain is finite and the strain is not uniform, so this confirms the size of the effect, not the third digit.

Mesh: with `--edge-length 3.5` (18 993 nodes, 93 490 Tet4) the ratio-3 case gives a peak of 10.79 mm, a mean tumor displacement of 5.63 mm and a tumor strain of 5.7 % (homogeneous 10.3 %, ratio 0.55). Displacements change by less than 1 % and the tumor strain by 4 %, so 5 mm is enough for this comparison.

**Limits**: as in `0402`, no CSF buoyancy and no skull contact. The tumor is bonded to the brain (shared nodes), and there is no edema, mass effect or pre-stress. The clamp holds only the posterior side ($y < -20$ mm), which suits the supine posture: `--posture upright` converges too, but with a peak displacement of 65 mm, which is not physical without skull and CSF. The comparison still holds there (tumor strain ratio 0.55).

### 2.9 `0501` Nonlinear dynamic cantilever

- **Script**: [`0501_beam.py`](../examples/05_nonlinear_dynamic/0501_beam.py), flags `--formulation tl|ul|svk|cr`, `--integrator generalized_alpha|newmark|hht`, `--material neohookean|ogden|viscoelastic`, `--buoyancy`, `--all`.
- **Setup**: suddenly applied gravity, Rayleigh $\alpha = 2.0$, $\beta = 0.001$, 50 steps of 5 ms (0.25 s), [`NonlinearDynamicAnalysis`](../src/psierra/analysis/nonlinear_dynamic.py) (generalized-α family, at most 15 Newton iterations per step).

`0501 --all` (state at $t = 0.25$ s; tip sag is the mean over the tip nodes):

| Case | Integrator ($\rho_\infty$) | Steps | Max displacement | Mean tip sag | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TL, Neo-Hookean | generalized-α (0.8) | 50/50 | 229.95 mm | 200.51 mm | 30 s |
| UL, Neo-Hookean | generalized-α (0.8) | 50/50 | 229.95 mm | 200.51 mm | 35 s |
| CR, Neo-Hookean | generalized-α (0.8) | 50/50 | 225.77 mm | 193.95 mm | 34 s |
| SVK | generalized-α (0.8) | **47/50** | 211.71 mm | 182.90 mm | 24 s |
| TL, Neo-Hookean | Newmark (1.0) | 50/50 | 229.95 mm | 200.51 mm | 30 s |
| TL, Neo-Hookean | HHT (0.5) | 50/50 | 229.91 mm | 200.48 mm | 30 s |
| TL, Ogden | generalized-α (0.8) | 50/50 | 229.95 mm | 200.51 mm | 46 s |
| TL, viscoelastic | generalized-α (0.8) | 50/50 | 238.77 mm | 213.00 mm | 32 s |
| TL, Neo-Hookean, buoyancy | generalized-α (0.8) | 50/50 | 141.35 mm | 132.33 mm | 30 s |

**What this shows.** TL and UL again agree. The three integrators differ by < 0.05 mm: at this step size the response is dominated by low-frequency bending, which none of them damps much. The Ogden case uses one term with $\alpha = 2$, which is exactly the Neo-Hookean model, so identical numbers are the expected check. The viscoelastic beam is softer (its long-term modulus is lower). `--buoyancy` uses a fluid of half the beam's density (`BuoyancyLoad`, 50 % relief of the weight); the sag at $t = 0.25$ s drops 34 %, less than 50 % because the response is geometrically nonlinear and the beam is still moving. SVK stops at step 47 (same compressive material instability as in `0401`). CR converged here even with its former approximate tangent, because the mass term in the Newton matrix dominates at this time step; with the consistent tangent (2026-12-02) the results are unchanged (the equilibrium is the same) and the run is 34 s instead of 22 s, since each element tangent now costs about as much as a Total Lagrangian one (90 vs 70 µs).

### 2.10 `0502` Nonlinear dynamic brain shift

- **Script**: [`0502_brain.py`](../examples/05_nonlinear_dynamic/0502_brain.py), flags `--posture`, `--material hyperelastic|viscoelastic`, `--buoyancy`, `--steps` (default 200), `--dt` (default 0.005 s), `--all`.
- **Setup**: brain mesh as in `0302`, Neo-Hookean $E = 3$ kPa, $\nu = 0.45$, Rayleigh $\alpha = 1.5$, $\beta = 0.005$; gravity applied suddenly; optional CSF buoyancy (`BuoyancyLoad`).
- **Cost**: about 26 s per step on 55 191 DOFs, so the default 200 steps (1 s) take about 1.5 h. The run below used `--steps 20` (0.1 s).
- **Result** (`--steps 20`, supine): 20/20 steps in 516 s; peak displacement 17.0 mm, cortical surface 16.9 mm, tumor centroid 9.0 mm at $t = 0.1$ s. This is larger than the static sag of 10.7 mm (`0402`) because a suddenly applied load overshoots its static equilibrium before damping brings it back; the full 200-step run shows the settling.

### 2.11 `0601` Dynamic relaxation of the cantilever

- **Script**: [`0601_beam.py`](../examples/06_dynamic_relaxation/0601_beam.py), flags `--damping kinetic|viscous`, `--material`, `--max-steps` (default 1000), `--tol` (default 10⁻⁴), `--all`.
- **Method**: [`DynamicRelaxationAnalysis`](../src/psierra/analysis/dynamic_relaxation.py) integrates fictitious dynamics with a diagonal mass and removes kinetic energy at each kinetic-energy peak, until the out-of-balance force is below the tolerance. No tangent matrix is assembled or factorized ([11. Dynamic relaxation](11_biomechanical_continua_and_dynamic_relaxation.md)).
- **Result** (kinetic damping, Neo-Hookean): converged in **698 steps** with 15 kinetic-energy resets, 47 s. Max displacement 228.9 mm against 228.0 mm from Newton (`0401`, TL), a 0.4 % difference consistent with the 10⁻⁴ residual tolerance. (`0601` reports the *mean* tip sag, 191.9 mm; `0401` reports the *maximum*, 210.6 mm.)
- **Note**: until 2026-12-02 the default `--max-steps` was 400, which stopped the run before convergence while the script still printed "equilibrium achieved". The default is now 1000 and the script reports a non-converged run as such.

### 2.12 `0602` Burr-hole brain shift (dynamic relaxation)

- **Script**: [`0602_brain.py`](../examples/06_dynamic_relaxation/0602_brain.py), scenario flag (default bulging).
- **Setup**: brain mesh with a frontal burr hole of radius 10 mm (28 aperture nodes left free; the rest of the cortex supported); raised intracranial pressure as a `HydrostaticPressureLoad`; Neo-Hookean $E = 3$ kPa; DR with relative tolerance 10⁻² and at most 60 steps.
- **Result**: converged in 50 DR steps (relative residual 8.9 × 10⁻³), 62 s; the aperture moves **3.1 mm outward** (prolapse) and the peak displacement is 6.3 mm. The tolerance 10⁻² is loose: it is a demonstration setting, not a converged-to-engineering-accuracy one.

### 2.13 `0701` Quasi-static viscoelastic creep of the cantilever

- **Script**: [`0701_beam.py`](../examples/07_quasi_static/0701_beam.py).
- **Setup**: Neo-Hookean beam with one Prony term ($g_1 = 0.5$, $\tau_1 = 0.2$ s): the long-term modulus is half the instantaneous one. Gravity ramps up over 0.2 s, then is held to 1.0 s; $\Delta t = 0.05$ s; [`QuasiStaticAnalysis`](../src/psierra/analysis/quasi_static.py) solves equilibrium without inertia at each time.
- **Result**: 15 increments, about 35 s. The maximum displacement grows from 50.2 mm at the end of the ramp to 76.1 mm at $t = 1.0$ s, a creep ratio of 1.51; the tip sag is then 73.3 mm. The run ends 4 relaxation times after the ramp, so this is not yet the long-term equilibrium. (Before 2026-12-25 the adaptive steps overshot the end time, and this section called the last value the long-term one.)
- Halving the modulus does not double the sag here because the response is geometrically nonlinear.

### 2.14 `0702` Quasi-static brain relaxation

- **Script**: [`0702_brain.py`](../examples/07_quasi_static/0702_brain.py).
- **Setup**: brain mesh, viscoelastic parenchyma (Franceschini et al. Prony spectrum), supine gravity ramp then hold, 3 increments of 0.05 s.
- **Result**: 12 s. Peak sag 13.7 mm after the ramp and 15.1 mm at the end, $t = 0.15$ s (creep ratio 1.11); the tumor centroid moves 8.1 mm. (Before 2026-12-25 the adaptive steps overshot the end time: 16.0 mm and 8.5 mm.) Three increments is a coarse time discretization; refine with `--dt`, `--ramp-time` and `--total-time` before using the relaxation curve quantitatively.

### 2.15 `1101` Interactive cantilever

- **Script**: [`1101_beam.py`](../examples/11_interactive/1101_beam.py), flags `--mode bending|torsion`, `--element tet4|tet10`, `--formulation` / `--nonlinear`, `--headless`.
- **Engine**: [`InteractiveDynamicSimulation`](../src/psierra/analysis/interactive_dynamic.py), generalized-α with $\Delta t = 2$ ms. With linear kinematics the effective matrix is factorized once and each step is one back-substitution.
- **Headless sequence** (`--headless`, 2 s): gravity, a 0.3 N tip impulse at 0.4–0.5 s, then a 15 Hz harmonic tip force at 1.0–1.6 s (bending); a twisting moment and release (torsion).

| Mode | Kinematics | Steps | Physics rate | Result |
| :--- | :--- | :---: | :---: | :--- |
| Bending | linear (default) | 1000 | 2 000 Hz (4 600 Hz) | peak tip sag −1379 mm |
| Bending | `--nonlinear` (TL) | 1000 | 8 Hz | peak tip sag −280.7 mm |
| Torsion | linear (default) | 1000 | 1 900 Hz (3 800 Hz) | max tip twist 23.95° |

Linear rates: default MKL threads, in brackets `MKL_NUM_THREADS=1` (2026-12-27). With SuperLU they were 11 700 and 7 800 Hz: for a system this small PARDISO is slower ([Chapter 06, §1.4](06_solvers_and_analysis_pipelines.md)).

**What this shows.** The linear engine is fast enough for interaction (> 1 kHz), but on this soft beam it is not physical: −1379 mm is about seven times the 200 mm span. The nonlinear engine gives a plausible −281 mm but runs at 8 Hz, far from real time; making nonlinear (and contact) models interactive is what the reduced models of chapters 08, 09 and 12 are for.

---

## 3. Summary

| Example | Command | Analysis | Key result | Status |
| :--- | :--- | :--- | :--- | :--- |
| `0201` | `0201_beam.py --load tip` | linear static | tip 197.6 mm (Tet4) vs Timoshenko ≥ 256.2 mm | Tet4 23 % stiff (discretization) |
| `0201` | `0201_beam.py --load gravity` | linear static | 417.2 mm (Tet4) vs Timoshenko ≥ 526.6 mm | Tet4 21 % stiff |
| `0202` | `0202_plate.py --all` | linear static, shells | Shell3 99.40 %, Shell6 94.25 % of Navier | verified |
| `0203` | `0203_beam_shell.py` | linear static, solid + shell | sag 150.8 → 25.4 mm with skin | runs |
| `0301` | `0301_beam.py` | linear dynamic | peak 663.6 mm, amplification 1.57 | 100/100 steps |
| `0302` | `0302_brain.py` | linear dynamic, brain | peak 57.1 mm | 100/100 steps |
| `0401` | `0401_beam.py --all` | nonlinear static | TL = UL = 210.6 mm; Tet10 224.8 mm; F-bar 217.9 mm; CR 202.2 mm | SVK limit point at ~74 % load (material) |
| `0402` | `0402_brain.py` | nonlinear static, brain | sag 10.7 mm | 10/10 steps |
| `0403` | `0403_brain_tumor.py` | nonlinear static, brain + tumor | tumor strain 5.9 % vs 10.2 % homogeneous; sag 10.7 mm | 2/2 steps, both solves |
| `0501` | `0501_beam.py --all` | nonlinear dynamic | TL = UL; integrators agree < 0.05 mm | SVK 47/50 |
| `0502` | `0502_brain.py --steps 20` | nonlinear dynamic, brain | 17.0 mm at 0.1 s (overshoot of static 10.7 mm) | 20/20 steps; default 200 steps ≈ 1.5 h |
| `0601` | `0601_beam.py` | dynamic relaxation | 228.9 mm vs Newton 228.0 mm | converged, 698 steps |
| `0602` | `0602_brain.py` | dynamic relaxation, brain | aperture +3.1 mm | converged (tol 10⁻²) |
| `0701` | `0701_beam.py` | quasi-static viscoelastic | max displacement 50.2 → 76.1 mm at 1.0 s | 15 steps |
| `0702` | `0702_brain.py` | quasi-static viscoelastic, brain | 13.7 → 15.1 mm at 0.15 s, tumor 8.1 mm | 3 steps |
| `1101` | `1101_beam.py --headless` | interactive dynamic | 2 kHz linear (4.6 kHz with one MKL thread); 8 Hz nonlinear | linear result unphysical on this beam |

### 3.1 Problems found while writing this chapter (2026-12-02)

Fixed:

- `0201 --load tip` crashed (`NodalForce` called with arguments it does not have, since the examples restructure of 2026-11-15).
- `0401 --element tet10` crashed: the example passed the 4-node mesh to a 10-node element. It now calls `mesh.to_quadratic()`.
- `0401 --all` crashed on the SVK case: `Tet4TotalLagrangian.compute_strain_energy` (and the UL variants) returned a finite energy for an inverted element while the internal force raised, so the energy line search accepted an inverted iterate. The energies now reject the same states as the forces (test: [`tests/test_element_energy_admissibility.py`](../tests/test_element_energy_admissibility.py)).
- `0401` corotational and F-bar did not reach full load: inconsistent element tangents (§2.6).
- `0601` printed "equilibrium achieved" after stopping at `--max-steps`; `0602` did not report whether DR converged; `0202`/`0203` printed wrong unit labels (kPa/mJ). All corrected.

Open:

- `beam1_fine.vtk` is a link to the coarse mesh, so `0201 --fine` is not a refinement (§1).
- `1101`'s default linear kinematics are not physical on this soft beam (§2.15).

---

## 4. Viewing results in ParaView

Each example prints the path of its output; files are written under `results/<group>/<example>/<case>/`.

1. **Single states** (`.vtu`, e.g. `results/04_nonlinear_static/0401_beam/total_lagrangian_tet4/result.vtu`): File → Open, Apply, colour by `Displacement`. Apply the **Warp By Vector** filter with vector `Displacement` and scale 1.0 to see the deformed shape.
2. **Time series** (`.xdmf` with `.h5`, or `.pvd`, e.g. `results/03_linear_dynamic/0301_beam/result.xdmf`): open the `.xdmf` (choose the *Xdmf3 Reader S* if asked) or `.pvd`, Apply, warp as above, and press Play in the animation toolbar. Rescale the colour range over all time steps.
3. **Solid + shell** (`results/02_linear_static/0203_beam_shell/result_coupled.vtu`): one mesh with both domains; use **Threshold** on the domain id to show the solid core or the shell skin alone.
