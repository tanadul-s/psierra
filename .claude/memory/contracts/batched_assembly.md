# Contract: Batched Full-Order Assembly

Status: **APPROVED** by the user on 2026-12-26 (decisions D1–D4, §7). Phases 1 and 2 done 2026-12-26, phases 3 and 4 on 2026-12-27: complete.
Scope: `src/psierra/domain/` (`solid.py`, `shell.py`, `coupled.py`), `element/` (`base.py`, `tet4_base.py`, `tet4_linear.py`, `tet4_total_lagrangian.py`), `material/` (`base.py`, `neohookean.py`, `hookean.py`, `viscoelastic.py`), `hyperreduction/` (`ecsw.py`, `ecsw_model.py`, `contact_ecsw.py`, `training.py`).

---

## 0. Goals and non-goals

**Problem.** The domains evaluate one element at a time in Python. On the full brain this costs more than the linear solver.

**Goals**
1. Evaluate the elements of a domain together (batched NumPy) wherever a batched kernel exists.
2. The same results as today to round-off, with no change in any script or public call.
3. Compute only what is asked for: a force evaluation does not build tangents.

**Non-goals**
- The linear solver. After this work it takes about 90 % of a static solve (§1), so it is the next topic (§8).
- Batched kernels for `Tet4UpdatedLagrangian`, `Tet4Corotational`, `Tet10*` and `Tet4Fbar`. They keep the loop (D1).
- New dependencies (Numba, CuPy), multiprocessing, changes to the CSR conversion (D4).

---

## 1. Measurements (2026-12-26)

Brain mesh of example 0402: 18 397 nodes, 90 586 Tet4, Neo-Hookean, 4 BLAS threads. "Batched" is the existing kernel or a scratch prototype.

| Evaluation | Today | Batched | Factor |
|---|---|---|---|
| Element tangents and forces | 6.5 s | 0.15 s | 43 |
| Tangent including COO → CSR (0.24 s) | 6.8 s | 0.39 s | 17 |
| Internal force | 6.5 s | 0.05 s | 130 |
| Strain energy | 0.99 s | 0.03 s | 33 |
| Linear stiffness, mass | 1.1 s each | not measured | |
| Element stresses | 4.8 s | not measured | |

The batched force and energy times include 10 ms for the reference gradients (§3.3).

**Whole solve** (0402, supine, one load step, 5 Newton iterations, prototype patched into the real solver):

| | Force | Tangent | Energy | Linear solves | Total |
|---|---|---|---|---|---|
| Today | 35.3 s | 36.2 s | 9.7 s | 26.3 s | **107.7 s** |
| Batched | 0.3 s | 2.3 s | 0.2 s | 27.7 s | **30.5 s** |

Both converge in the same 5 iterations; the displacements differ by at most 2e-14 mm. The whole solve is **3.5 times** faster, not 40 times, because of the linear solves.

**Per element** (µs, 2 threads; force and tangent):

| | Loop | Batched element kernel |
|---|---|---|
| `Shell3Corotational` | 311 | 5.4 |
| `Tet4TotalLagrangian` + Neo-Hookean (batched material) | 70 | 2.7 |
| + Hookean (material still loops) | 50 | 7.9 |
| + Viscoelastic (material still loops) | 75 | 30 |
| + Yeoh, HGO, Mooney–Rivlin, Ogden (material still loops) | 73–111 | 27–63 |

The brain skin has 12 284 shell triangles, so the shell loop costs about 3.8 s per force or tangent of a coupled brain; batched about 0.07 s.

---

## 2. User interface

Unchanged. `SolidDomain`, `ShellDomain`, `CoupledSolidShellDomain`, the analyses and all examples are called as before. There is no switch between loop and batch: the domain uses the batched kernel if the element has one that matches its element kernel, otherwise the loop.

---

## 3. Design

### 3.1 Kernels

p elements at once; `reference` holds X, V and H = dN/dX. `ids` are global element indices, for materials with history.

| Class | Method | Returns | State |
|---|---|---|---|
| `Tet4TotalLagrangian`, `Shell3Corotational` | `compute_batch_reference(X)` | reference data | exists; both to be vectorized (the shell's local stiffness K_0,loc was still built element by element) |
| both | `compute_batch_forces_and_tangents(reference, u, ids)` | (p, n, n), (p, n) | exists |
| `Tet4TotalLagrangian` | `compute_batch_forces(reference, u, ids)` | (p, 12) | new |
| `Tet4TotalLagrangian` | `compute_batch_strain_energies(reference, u)` | (p,) | new |
| `Tet4Linear` | the same three evaluations, with constant k_e: f = k_e u, Π = ½ uᵀk_e u | as above | new |
| `Tet4Base`, `Shell3Base` | `compute_batch_linear_stiffness_matrices(reference)` | (p, n, n) | new |
| `Tet4Base` | `compute_batch_mass_matrices(volumes)` | (p, 12, 12) | new |
| `Material` | `compute_batch_stresses_and_tangents(F, ids)` | (p, 6, 6), (p, 3, 3) | exists |
| `Material` | `compute_batch_stresses(F, ids)` | (p, 3, 3) | new |
| `Material` | `compute_batch_strain_energies(F)` | (p,) | new |
| `Material` | `compute_batch_output_stresses(F, ids)`: batched `compute_stress` for output, writes no trial state | (p, 3, 3) | new (phase 3) |

Equations, with F = (X + u)ᵀH and P = F S:

- force: f_a = V P H_a (row a of H), the same as V Bᵀ S without forming B;
- energy: Π_e = V Ψ(F);
- Tet4 gradients from the edges a, b, c out of node 0: det = a·(b×c), V = det/6, H₁ = (b×c)/det, H₂ = (c×a)/det, H₃ = (a×b)/det, H₀ = −(H₁+H₂+H₃).

The `Material` base class gets defaults that loop over the points, as `compute_batch_stresses_and_tangents` already does, so every material works from the start. `NeoHookean`, `Hookean` and `Viscoelastic` get vectorized versions (D3).

### 3.2 Domains

`SolidDomain` evaluates each region group (element object, ids) in blocks of 1024 elements. Blocks keep the arrays in the CPU cache: 151 ms with 1024, 240 ms with all elements at once. The block size is a private constant.

- `assemble_internal_force_vector` calls `compute_batch_forces`; `assemble_tangent_stiffness_matrix` calls `compute_batch_forces_and_tangents`.
- `assemble_stiffness_matrix`, `assemble_mass_matrix` and `compute_strain_energy` use their batched kernels.
- `ShellDomain` and the shell part of `CoupledSolidShellDomain` use one shared routine instead of today's three loops, with u gathered through the DOF table. The shell has no force-only kernel: force and tangent together cost 5.4 µs. `Shell3Corotational` has no strain energy, so nothing changes there.
- ECSW training (`ecsw.py`, `contact_ecsw.py`) evaluates each snapshot with the same routine.

### 3.3 Reference data are not cached
`mesh.nodes` can be replaced on a live domain (`StressFreeConfigurationSolver` does it in every iteration). A cache would have to notice that; a stale cache in `Tet4Fbar` was one of the bugs fixed on 2026-12-25. Recomputing V and H takes 10 ms for the full brain, against 6 s for a linear solve, so they are recomputed on every evaluation (D2).

---

## 4. Traps

1. **Force evaluations write the material history.** `Viscoelastic.compute_stress_and_tangent` stores the trial state that `commit_state` accepts. `compute_batch_stresses` must do the same. It must not be built on `Material.compute_stress`, which changes no state on purpose.
2. **Inherited kernels.** A subclass that overrides only the element kernel, or a helper it calls, inherits a batched kernel of another formulation (`Tet4Fbar` from `Tet4TotalLagrangian`). `has_batch_kernel` in `element/base.py` checks each kernel separately (force, energy, stiffness, mass) with `is_batched_method_current` (`utility/inheritance.py`), which compares the owners in the method resolution order, so mixins and diamond inheritance are covered. Its list per kernel must name only methods that the kernel depends on: one method too many silently disables it for some elements, with right results. Materials have the same trap: `Material.__init_subclass__` puts the default loop back when a subclass changes the law.
3. **Inverted elements** must raise `ValueError` from force, tangent and energy alike, before any history is written in that block. The line search relies on it. The message may name another element than today.
4. **Memory.** The tangent buffer (104 MB for the brain) already exists. Blocks keep the temporary arrays to a few MB.
5. **Summation order changes**, so results agree to round-off, not bit by bit. The Newton solver measures the round-off of the energy itself, so its tolerances need no change. The same holds for states compared across kernels: a failed step must restore everything the stress depends on, including the time step (`HyperReducedQuasiStaticSolver.step`).
6. **Regions**: each group uses its own material; `ids` are global, also inside a block.

---

## 5. Verification targets

Written by the `tester` role, not by the author of the code.

1. **Batched equals loop**, relative error < 1e-11: force, tangent, energy, linear stiffness and mass, for every material, at large random deformation. The element kernels stay in the library as the reference.
2. **Finite differences**: energy → force → tangent, relative error < 1e-5, for the new kernels.
3. **Block limits**: meshes with fewer elements than one block, exactly one block, and one element more give the same result as the loop.
4. **History**: viscoelastic quasi-static and dynamic runs give the same trajectory as the loop; a force evaluation followed by `commit_state` stores the same history; a failed step restores it.
5. **Regions**: two materials with interleaved element ids; a viscoelastic region next to an elastic one.
6. **Coupled domain and `ShellDomain`**: force and tangent equal the loop, with large rotations.
7. **Inversion** raises from force, tangent and energy, in the first, a middle and the last block, and leaves the history unchanged after `revert_state`.
8. **Changed geometry**: replacing `mesh.nodes` changes the next evaluation (no stale data).
9. **Fallback**: elements without a batched kernel, and a subclass that overrides only the element kernel, use the loop.
10. **Speed** (`timing` mark): force and tangent on a mesh of about 10 000 elements at least 10 times faster than the loop.
11. **Whole runs**: `0402` 10.71 mm, `0403` table of `docs/07` §2.8, `0702` 13.70 → 15.15 mm, all unchanged to the printed digits.

All existing tests must pass unmodified.

---

## 6. Phases

1. **Solid**: new kernels for `Tet4TotalLagrangian` and `Tet4Linear`, `SolidDomain`, vectorized `NeoHookean` and `Hookean`. Tests 1–3, 5, 7–11. This gives the 3.5 times measured above. **Done 2026-12-26**; result below.
2. **Shell and viscoelastic**: `ShellDomain`, `CoupledSolidShellDomain`, vectorized `Viscoelastic`. Tests 4, 6 and 11 (`0702`). **Done 2026-12-26**; result below.
3. **ECSW training and stresses**: snapshot evaluation in `ecsw.py` and `contact_ecsw.py`; `compute_element_stresses`. The selected elements and weights may change in the last digits, because NNLS is sensitive to round-off; the error bound must still hold. **Done 2026-12-27**; result below.
4. **Docs**: `docs/05` (assembly in blocks), `docs/02` (force without B), PLAN and OPINION. **Done 2026-12-27**: `docs/05` §1.4, `docs/02` §4.4 and §5, `docs/09` §1.4 and §3.

Each phase ends with the full test suite.

**Result of phase 1** (same brain mesh as §1, final code):

| Evaluation | Loop | Batched |
|---|---|---|
| Internal force | 6.5 s | 0.08 s |
| Tangent including COO → CSR | 6.8 s | 0.41 s |
| Strain energy | 0.99 s | 0.04 s |
| Linear stiffness | 1.15 s | 0.35 s (since phase 2; `Tet4TotalLagrangian` first fell back to the loop, trap 2) |
| Mass | 1.13 s | 0.24 s |

- Largest relative difference to the loop: 1.6e-12 (force). Against extended precision the batched force is off by 1.5e-12, the loop by 2.7e-12.
- `0402` with one load step: 107.7 → 28.4 s, 10.71 mm. `0403`: the table of `docs/07` §2.8. `0702` (viscoelastic, material still loops): 302 → 160 s, 13.70 → 15.15 mm.
- Tests: `tests/test_batched_assembly_solid.py`.

**Result of phase 2** (same brain; skin with 12 284 `Shell3Corotational`; viscoelastic with 2 Prony terms on Neo-Hookean):

| Evaluation | Loop | Batched |
|---|---|---|
| Shell force | 3.7 s | 0.07 s |
| Shell tangent | 3.8 s | 0.12 s |
| Shell linear stiffness | 1.3 s | 0.12 s |
| Coupled solid and shell: force / tangent (solid batched in both) | 3.8 / 4.2 s | 0.15 / 0.55 s |
| Viscoelastic force / tangent (only the material law looped) | 2.7 / 3.1 s | 0.10 / 0.44 s |
| Same with `deviatoric_only` | 8.0 / 8.2 s | 0.15 / 0.57 s |

- Largest relative difference to the loop: 1.5e-14 (shell force), 6.7e-15 (viscoelastic history).
- `0702`: 160 → 54 s (302 s before phase 1), same table.
- The shell part evaluates tangents also for a force; the local stiffness is recomputed every time (D2).
- Tests: `tests/test_batched_assembly_shell_viscoelastic.py`.

**Result of phase 3** (same brain; coupled: with the skin, 102 870 elements, basis of 1102):

| Evaluation | Loop | Batched |
|---|---|---|
| ECSW training, coupled, r = 100, 2 snapshots | 22.6 s | 0.54 s |
| Same, 30 snapshots | about 5 min (extrapolated) | 6.0 s |
| ECSW training with stiffness rows, solid, r = 20, 2 snapshots | 21.7 s | 0.58 s |
| Joint contact training, solid, r = 20, 2 snapshots | 14.6 s | 0.23 s |
| Element stresses, Neo-Hookean / viscoelastic | 5.1 / 6.5 s | 0.53 / 0.36 s |

- Largest relative difference to the loop: 5e-14 (training matrices), 9e-12 (stresses). Two training sets on the brain (tolerance 0.02) give the same elements, weights equal to 6e-13. `0903` and `0905` print the same results.
- The three training loops are one module, `hyperreduction/training.py`. The sub-bases are gathered per block, so they are never all in memory.
- Tet10: the gradients at the centroid are still computed one element at a time (D1).
- Exception to target 1 of §5: the stiffness rows of HGO with `tension_only=True`. Its tangent jumps at E = 0, so round-off in F decides which fibers are active in K_e(0); the loop has the same scatter (up to 1.8 % for a change of one ulp in the coordinates). Accepted by the user on 2026-12-27.
- Training refuses a viscoelastic material with a time step explicitly (`check_no_time_step`). Before, `Tet4Linear` trained with the relaxed stiffness, and a mesh of one element wrote the trial history.
- Tests: `tests/test_batched_assembly_training_stresses.py`.

---

## 7. Decisions

D1–D4 approved on 2026-12-26.

| # | Question | Decision |
|---|---|---|
| D1 | Which elements get batched kernels? | `Tet4TotalLagrangian`, `Tet4Linear` and `Shell3Corotational`: together they cover every brain example (0602 relaxes a `Tet4Linear` brain, with many force evaluations). Updated Lagrangian, corotational, Tet10 and F-bar appear only in the beam examples 0401, 0501, 1101 (and linear Tet10 in 0804) |
| D2 | Cache the reference gradients? | No. Recompute them (10 ms) and exclude stale data by design |
| D3 | Which materials are vectorized? | `NeoHookean` (tangent exists), `Hookean`, `Viscoelastic`. The others use the default loop and still gain a factor of 1.8–2.8 |
| D4 | Replace COO → CSR by a fixed scatter plan? | Not now. It would save 0.2 s per tangent (0.24 → 0.03 s), about 3 % of a Newton iteration while the linear solve takes 6–7 s |

---

## 8. Afterwards: the linear solver

Not part of this contract. After it, a Newton iteration on the brain is about 90 % SuperLU. First measurement: `splu` with the symmetric ordering (`MMD_AT_PLUS_A`, symmetric mode) takes 4.6 s instead of 6.8 s and stores 28 % fewer entries in L. That mode restricts pivoting, so it needs its own tests, in particular for unsymmetric or indefinite matrices from contact. A sparse Cholesky solver would be a new dependency.
