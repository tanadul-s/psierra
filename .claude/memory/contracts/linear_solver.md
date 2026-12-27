# Contract: Sparse Direct Solver

Status: **APPROVED** by the user on 2026-12-27 (decisions D1–D6, §7). Steps 1 and 2 done. **Amended** 2026-12-27 (user): D7–D10, §7.
Task: 3.6 of Loop 3 ([`PLAN.md`](../PLAN.md)).
Scope: `src/psierra/solver/`, `analysis/` (`newton.py`, `linear_dynamic.py`, `interactive_dynamic.py`), `inverse/shape_sensing.py`, `reduction/basis.py`, examples that call SciPy's solvers directly, `pyproject.toml`.

---

## 0. Goals and non-goals

**Problem.** Every implicit step solves K_ff d = r with SuperLU (`scipy.sparse.linalg.spsolve`). Since the batched assembly this is about 90 % of a static brain solve: 6 s per Newton iteration. SuperLU factorizes on one thread, ignores that K is symmetric, and its default ordering (COLAMD) creates many new nonzeros (fill-in).

**Goals**
1. Factorize the brain in well under 1 s, with the same results to round-off and the same Newton iterations.
2. One solver for all sparse systems of the library, with a way to factorize once and solve many times.
3. A singular system raises an error instead of returning a wrong vector (limit: §4, trap 1).
4. pSierra still runs where PARDISO is not available, with SuperLU as today (§3.3).

**Non-goals**
- Iterative or multigrid solvers, GPU, out-of-core factorization.
- Dense reduced systems (Cholesky of the online models).
- Unsymmetric matrices. No current model produces one (§1.3). Biot poroelasticity (PLAN, Task 4.1) must be written in symmetric form or needs its own matrix type.
- Using the number of negative eigenvalues (inertia) in the Newton algorithm.
- Reusing the symbolic analysis between solves (§8).

---

## 1. Measurements (2026-12-27)

Intel Core Ultra 7 255HX, 20 logical CPUs, 4 threads unless stated. The matrices were recorded from real runs. n = free DOFs.

### 1.1 Factorization

| System | n | SuperLU, COLAMD (today) | SuperLU, MMD | SuperLU, METIS | CHOLMOD, METIS | PARDISO |
|---|---|---|---|---|---|---|
| Brain, static (0402) | 31 134 | 6.0 s | 4.0 s | 1.7 s | 1.8 s | **0.22 s** |
| Hertz, Tet10 with contact (0804) | 19 494 | 2.9 s | 8.6 s | 1.0 s | 1.1 s | **0.16 s** |
| Brain, mass matrix | 31 134 | 6.0 s | – | – | – | **0.27 s** |
| Brain, dynamic K_eff | 31 134 | 6.1 s | – | 1.8 s | – | **0.26 s** |
| Brain with shell skin | 49 566 | 16.8 s | – | 3.8 s | – | **0.50 s** |
| CT brain | 137 466 | > 170 s (stopped) | – | 39 s | – | **3.4 s**, 1.2 GB |

"–" = not measured. The METIS, CHOLMOD and PARDISO times include the ordering, except METIS for K_eff and the CT brain.

- **The ordering recommended earlier is wrong in general.** MMD (`MMD_AT_PLUS_A`, suggested after Task 3.5) is 1.5 times faster on the brain and 3 times slower on Hertz.
- Back-substitution on the brain: SuperLU 38 ms, PARDISO 14–17 ms; 20 right-hand sides together 77 ms.
- PARDISO on 1 / 4 / 8 / default threads: 0.58 / 0.27 / 0.23 / 0.30 s (whole solve). Even one thread is 10 times faster than today.
- An old factorization as preconditioner for CG needs 0.6–0.8 s on the brain and does not converge for self-contact. Not worthwhile.

### 1.2 Small systems

Most contact examples solve many small systems. Creating a PARDISO handle costs about 27 ms, so it must be kept:

| System | n | `spsolve` | PARDISO, new handle | PARDISO, kept handle |
|---|---|---|---|---|
| 0806 floor | 639 | 1.4 ms | 30 ms | 1.4 ms |
| Bunny self-contact | 2 052 | 6.9 ms | 34 ms | 3.7 ms |
| Tet10 beam | 4 074 | 28 ms | 48 ms | 16 ms |

### 1.3 Accuracy

117 recorded systems (static, Tet10, F-bar, viscoelastic, barrier, self-contact, friction):
- All are symmetric to 1e-15, friction included.
- PARDISO: relative residual ≤ 6.5e-12, no perturbed pivot. One system was indefinite (0802, one negative eigenvalue) and was solved to 1e-15.
- Its residuals are not larger than those of SuperLU; the solutions checked against each other differ by ≤ 7e-13.

### 1.4 Whole examples (prototype patched into `DirectSolver`)

| Example | Solves | Solver time | Total |
|---|---|---|---|
| `0402 --steps 1` | 3 | 18.6 → 0.8 s | 21.9 → **4.1 s** |
| `0804` | 38 | 119 → 8.2 s | 167 → **62 s** (first run shared the computer with other jobs) |
| `0806` | 218 | 4.7 → 2.0 s | 21.8 → 21.8 s |

Same iteration counts and same printed results. Contact and assembly are now the largest cost in 0804 and 0806.

### 1.5 Singular systems

| System | `spsolve` (today) | PARDISO |
|---|---|---|
| A DOF pair attached to nothing | warning, returns NaN | **silent**, \|x\| = 2e16, residual 0.08, 1 perturbed pivot |
| Brain without supports, arbitrary load | **silent**, \|x\| = 3e11, residual 5.5 | **silent**, \|x\| = 6e11, residual 6.3, no perturbed pivot |

PARDISO replaces a pivot that is too small by a small number and continues. Neither indicator catches both cases alone; pivots and residual together do.

The analysis, contact and F-bar tests were run with the prototype (1 thread):
- without a singularity check, 2 tests fail;
- with the check, all 1594 pass, **but one scenario silently stops working** (§3.4).

SuperLU with the same checks: residuals ≤ 6.6e-12 on 113 recorded systems, and 273 Newton, contact-Hessian, solver and viscoelastic tests pass.

---

## 2. User interface

```python
solver = DirectSolver()                 # default everywhere, as today
x = solver.solve(A, b)                  # factorize and solve

factorization = solver.factorize(K_eff)  # factorize once
x = factorization.solve(b)              # solve many times; b (n,) or (n, k)
```

- `linear_solver=` of the analyses is unchanged. Scripts that use the default need no change.
- `DirectSolver(backend="auto")` is the default: PARDISO, or SuperLU if PARDISO is not available. `"pardiso"` and `"superlu"` select one explicitly; `"pardiso"` raises `ImportError` if it is missing. `solver.backend` tells which one is used.
- `FactorizedSolver` is removed. Its `solve(A, b)` ignores the A it receives.
- `ConjugateGradientSolver` is not touched.

---

## 3. Design

### 3.1 Equations

A = Aᵀ ∈ ℝⁿˣⁿ is factorized as P A Pᵀ = L D Lᵀ: P is a nested-dissection permutation (METIS, inside PARDISO), D has 1×1 and 2×2 blocks. Unlike Cholesky (A = L Lᵀ) this also works for an indefinite A, which the exact contact Hessian can be. The SuperLU fallback computes P_r A P_c = L U with the COLAMD ordering, as today.

### 3.2 Classes

| Class | Method | Input → output | Behaviour |
|---|---|---|---|
| `DirectSolver(backend="auto")` | `solve(A, b)` | (n, n) sparse, (n,) or (n, k) → same shape as b | keeps one PARDISO handle for its lifetime |
| | `factorize(A)` | (n, n) sparse → `Factorization` | the result owns a separate handle (PARDISO) or `splu` object (SuperLU) |
| `Factorization` | `solve(b)` | (n,) or (n, k) → same shape as b | does not change the factorization |

PARDISO is called through `pypardiso`, public methods only, with matrix type −2 (real, symmetric, indefinite) and default parameters. The input is the upper triangle in CSR format, sorted, with every diagonal entry stored. SuperLU is called through `scipy.sparse.linalg.splu` with its default options.

**Checks**, the same for both backends, all raising `numpy.linalg.LinAlgError`, which Newton and the dynamic solver already handle:

| Check | Limit | Reason |
|---|---|---|
| Symmetry: max\|A − Aᵀ\| / max\|A\| | 1e-10 | PARDISO reads only the upper triangle, so an unsymmetric A would give a wrong answer. SuperLU could solve it, but a model must not work on one computer and fail on another. Recorded: 1e-15. Cost 16 ms on the brain |
| Perturbed pivots (PARDISO); "exactly singular" error (SuperLU) | none | §1.5 |
| Residual ‖A x − b‖ / ‖b‖, per column | 1e-6 | The recorded systems reach 6.5e-12, singular ones 0.08 and more. Cost 1 ms |
| Only if the residual fails: correction ‖A⁻¹(b − A x)‖ / ‖x‖, per column | 1e-4 | D7. Aluminium on brain: residual 1e-6 to 7e-6 but correction ≤ 2e-6. Singular systems: correction ≥ 3e-3 |
| A, b and x finite; no error from the backend (except out of memory, §3.3) | – | |

b = 0 returns x = 0.

### 3.3 Fallback to SuperLU

The fallback answers one question: **is PARDISO available on this computer?** It is decided once, when the first solver with `backend="auto"` is created.

| Situation | Result |
|---|---|
| PARDISO loads | PARDISO |
| No package for this platform (ARM), or the MKL library cannot be loaded | SuperLU, with one `RuntimeWarning` per process that gives the reason and says that large models will be much slower (27 times for one factorization of the brain) |
| PARDISO loads, but a matrix fails a check of §3.2 | `LinAlgError`. **SuperLU is not tried**: a singular matrix is singular for both, SuperLU can also return a wrong vector silently (§1.5), and on a large model the second attempt would take minutes |
| PARDISO runs out of memory (error −2) | `MemoryError`, which Newton does not catch: regularizing and trying again would not help. SuperLU is not tried: its COLAMD ordering stores twice as many entries in L as a METIS ordering (26 against 13 million on the brain) |

`pypardiso` is a required dependency with a platform marker (Linux and Windows on x86-64), so that installing on another platform succeeds and uses SuperLU.

### 3.4 Newton with a singular matrix

A body that starts apart from its obstacle and is pushed towards it has a singular K_ff until contact begins. Today `spsolve` returns a direction of size 1e14, the collision check shortens the step to 1e-17, and the run converges by luck. With an error instead, the run stops with "linear solve failed". The test `plane_force` does not notice, because it is marked as an expected failure for another reason.

Therefore `_solve_descent` treats a `LinAlgError` like a direction that does not descend: it goes on with the existing regularization K_ff + τI (τ = 1e-6 max|K_ii|, five attempts, ×10). In predictor steps, where descent is not required, the first solvable system is accepted. If all attempts fail, the solve is reported as not converged.

Prototype on `plane_force`, with PARDISO and with SuperLU: converges to the same displacement as today, −0.2607349220765 mm.

### 3.5 Call sites

| Place | Today | New |
|---|---|---|
| `newton.py`, `linear_static.py`, `nonlinear_static.py`, `quasi_static.py`, `nonlinear_dynamic.py` | `DirectSolver` | unchanged, except §3.4 |
| `linear_dynamic.py`, `interactive_dynamic.py`: K_eff | `factorized` | `factorize` once |
| same files: mass matrix, tangent | `spsolve` | `solve` |
| `shape_sensing.py` | `spsolve`, new factorization for **every measurement** | factorize once per system matrix |
| `basis.py`, contact enrichment | `spsolve`, new factorization of the same K_0 for **every column**; `except Exception: pass` hides every failure | one factorization, all columns together; errors are raised (D5) |
| Examples 0906, 1002, 1004, 1006, 1102, 1103, 1104 | `spsolve`, `splu` | `DirectSolver` |

---

## 4. Traps

1. **Silent singular systems** (§1.5). **Limit of the check:** a singular system with a load in equilibrium (free body, forces summing to zero) has a solution, so its residual can be small; x then contains an arbitrary rigid motion. This is the same today. The docstring must say so.
2. **Memory outside Python.** MKL memory is not released with the Python object: 40 solves with new handles grew the process by 390 MB. `free_memory()` with its default argument still leaks (250 MB); `free_memory(everything=True)` does not, and leaves other live handles valid. `Factorization` and `DirectSolver` must release it when they are deleted.
3. **Handles cannot be copied.** Two objects freeing the same handle would crash. Copying and pickling must raise a clear error.
4. **Two live factorizations** need two handles. `solver.solve` must not invalidate a `Factorization` made earlier by the same solver.
5. **Missing diagonal entries** must be stored as explicit zeros; an empty row can crash PARDISO.
6. **Threads.** Twelve brain solves at the same time take 4.5 s each with default threads and 1.3 s with one thread each. This concerns `pytest -n auto` (D6).
7. **Not bit-identical.** With several threads, repeated solves differ by up to 2e-14 (relative, brain) and 3e-13 (Tet10). One thread, or `MKL_CBWR=AVX2,STRICT` with 4 threads (about 5 % slower), was identical in 6 of 6 runs. Tests must not compare bits.
8. **`pypardiso` raises its own error class**, which Newton does not catch. It must be converted.
9. **A fallback nobody notices.** A broken MKL installation would only look like a slow computer. Hence the warning, `solver.backend`, and a test that the development environment really uses PARDISO.

---

## 5. Verification targets

Written by the `tester` subagent. Targets 1–5 and 7 run with both backends.

1. **Agreement**: PARDISO, SuperLU and plain `spsolve` give solutions within 1e-9 relative for static, dynamic, mass, Tet10, F-bar, shell-coupled, barrier and friction systems (measured 7e-13; the margin allows for worse conditioning).
2. **Known solutions**: definite and indefinite matrices with a prescribed x; one and several right-hand sides; b = 0; n = 1.
3. **Singular systems raise**: loose DOF pair, unsupported body with a load not in equilibrium, zero matrix, empty row, NaN in A or b.
4. **Unsymmetric matrix raises**, also when only the lower triangle differs.
5. **Factorization**: many solves with one factorization; two alive at the same time; `solve` and `factorize` mixed on one solver; a change to A afterwards has no effect.
6. **Memory**: 100 factorizations created and deleted grow the process by less than the size of 5.
7. **Newton**: `plane_force` **converges** to today's displacement within 1e-8, checked outside the expected-failure test; failure of all regularization attempts is reported as not converged; the state is restored after a failed dynamic step.
8. **Call sites**: linear and interactive dynamics give today's trajectory within 1e-9; shape sensing and the contact-enriched basis give today's result; both factorize only once.
9. **Whole runs**: `0402` 10.71 mm, `0403` table of `docs/07` §2.8, `0702` 13.70 → 15.15 mm, `0804` with Newton iterations [14, 13, 11]; unchanged to the printed digits.
10. **Speed** (`timing` mark): at least 5 times faster than `spsolve` on a system of about 20 000 DOFs; not more than 2 times slower at about 600 DOFs (catches a handle that is not kept).

11. **Fallback**: with PARDISO made unavailable (missing package; library that does not load), `"auto"` gives SuperLU and exactly one warning, and `"pardiso"` raises `ImportError`. A singular matrix with PARDISO raises and never calls SuperLU. Error −2 becomes a `MemoryError` that leaves Newton at once. On Linux x86-64, `"auto"` is PARDISO.

Existing tests pass without changes, except those of the removed `FactorizedSolver`.

---

## 6. Steps

1. **Solver and Newton**: dependency, `DirectSolver` with both backends, `Factorization`, §3.4. Targets 1–7, 9–11.
2. **Other call sites**: dynamics, shape sensing, `basis.py`, examples. Target 8.
3. **Docs**: `docs/06` (solver, fallback, limits, threads), `docs/05`, `docs/07`, `docs/README.md`, installation note, PLAN and OPINION.

Each step ends with the full test suite.

---

## 7. Decisions

D1–D10 approved on 2026-12-27.

| # | Question | Decision |
|---|---|---|
| D1 | Which solver? | **PARDISO** (Intel MKL), **with today's SuperLU as fallback** when PARDISO is not available (§3.3). Comparison below |
| D2 | Required or optional dependency? | **Required** on the platforms that have it (Linux and Windows, x86-64) |
| D3 | What happens with a singular matrix? | **Raise an error; Newton regularizes** (§3.4). Changes behaviour: a linear static model without enough supports stops with an error instead of returning huge displacements |
| D4 | Replace `FactorizedSolver` by `DirectSolver.factorize`? | **Yes** |
| D5 | Also fix the repeated factorizations in `shape_sensing.py` and `basis.py`, and the hidden exceptions in `basis.py`? | **Yes.** `basis.py` stops with an error where it silently dropped a contact mode |
| D7 | The residual check rejects valid stiff-on-soft models | **Second check** on the correction, limit 1e-4 (§3.2). Slender soft columns (from about 4 times as long as wide) stay refused: their corrections overlap with singular systems |
| D8 | PARDISO refuses the regular matrix tridiag(−1, 0, −1) for its small pivots | **Keep the pivot check**, document the limit: it finds a loose part under balanced loads |
| D9 | `FullOrderShapeSensingSolver` ignores `free_dofs` | **Solve on the free DOFs**, zero elsewhere |
| D10 | Tangents of elements stretched 140 times and more exceed the symmetry limit | **Leave it**, document |
| D6 | Threads | **The library sets nothing** (MKL default; 4–8 were fastest here). `tests/conftest.py` sets one thread when pytest runs several workers |

**D1 in detail**

| | PARDISO (chosen) | SuperLU with METIS ordering | CHOLMOD |
|---|---|---|---|
| Brain / CT brain | 0.22 / 3.4 s | 1.7 / 39 s | 1.8 s / not measured |
| Indefinite contact matrices | yes | yes, but the symmetric mode restricts pivoting: needs its own tests | no: Newton would lose the exact Hessian there |
| New packages | `pypardiso` (BSD), `mkl` (closed source) | `pymetis` (MIT/Apache) | `scikit-sparse` (BSD), SuiteSparse |
| Installation | 229 MB download, about 740 MB on disk | small | compiled on installation; needs the SuiteSparse system library |
| Platforms (PyPI wheels) | Linux and Windows, x86-64. **No macOS, no ARM** | also macOS and ARM Macs; no Windows wheel | source only |
| Licence | free use and redistribution, see below | open source | its fast (supernodal) part is GPL |

Consequences:
- **Licence.** The Intel Simplified Software License says that MKL is "not intended for use in systems or applications where failure of the software may cause personal injury or death" and puts the responsibility on the user. This is no obstacle for research. A surgical navigation product needs legal review, or `backend="superlu"`.
- **Platform.** ARM Linux (for example an NVIDIA Jetson) uses the fallback. Macs would too, but `cupy-cuda12x`, a required and unused dependency, has no macOS wheel and already prevents the installation there.
- **Speed of the fallback** is that of today: 6 s per factorization on the brain; the CT brain did not finish in 170 s. A METIS ordering would make it about 4 times faster on the brain, at the price of one more dependency (§8).

---

## 8. Afterwards

- METIS ordering (`pymetis`) for the SuperLU fallback, if ARM computers become a target. Its symmetric mode restricts pivoting and needs tests with contact matrices.
- Keep the symbolic analysis while the sparsity pattern stays the same: saves about 0.07 of 0.22 s on the brain. Contact changes the pattern, so it needs a comparison.
- Contact and assembly become the largest cost of 0804 and 0806. Measure them next.
