from __future__ import annotations

import functools
import warnings
import weakref
from collections.abc import Callable
from typing import Literal, NoReturn

import numpy as np
import scipy.sparse as spsp
import scipy.sparse.linalg as spspla

from psierra.solver.base import SparseLinearSolver

# Largest accepted max|A − Aᵀ| / max|A|. PARDISO reads the upper triangle only.
SYMMETRY_TOLERANCE = 1e-10
# ‖A x − b‖ / ‖b‖ up to which x is accepted without a second check.
RESIDUAL_TOLERANCE = 1e-6
# Otherwise: largest accepted correction ‖A⁻¹ (b − A x)‖ / ‖x‖. Measured with residuals above the
# limit: up to 4e-6 for a cube of aluminium bonded on brain tissue, from 3e-3 for bodies without
# supports in Newton runs. Not a sharp border: slender soft columns lie between.
CORRECTION_TOLERANCE = 1e-4

# Below this number of unknowns ``factorize`` with backend "auto" uses SuperLU, whose triangular
# solves are then faster. Measured on Tet4 blocks with 1, 4 and all threads: 0.06 against 0.12 ms
# at 675 DOFs, equal at 1911, 1.2 against 0.7 ms at 4131.
SMALL_SYSTEM = 2000

# PARDISO matrix type: real, symmetric, indefinite.
_MATRIX_TYPE = -2
_ERROR_OUT_OF_MEMORY = -2


@functools.cache
def _find_pardiso_problem() -> str | None:
    """Why PARDISO cannot be used on this computer, or None if it can (looked up once per process)."""
    try:
        from pypardiso.pardiso_wrapper import PyPardisoSolver

        PyPardisoSolver(mtype=_MATRIX_TYPE)
    except (ImportError, OSError, AttributeError) as error:
        return f"{type(error).__name__}: {error}"
    return None


@functools.cache
def _choose_backend() -> Literal["pardiso", "superlu"]:
    """Backend of ``"auto"``. Decided, and warned about, once per process."""
    problem = _find_pardiso_problem()
    if problem is None:
        return "pardiso"
    warnings.warn(
        f"PARDISO is not available ({problem}). DirectSolver uses SuperLU instead, "
        "which is much slower for large models (27 times for a brain with 31 000 DOFs).",
        RuntimeWarning,
        stacklevel=2,
    )
    return "superlu"


def _refuse_copy(self: object, protocol: object) -> NoReturn:
    raise TypeError(
        f"{type(self).__name__} cannot be copied or pickled: it may own memory of the PARDISO library. Create a new one."
    )


def _check_matrix(A: spsp.spmatrix) -> spsp.csr_matrix:
    """Copy of A in CSR format, sorted; ``LinAlgError`` if it is not finite or not symmetric."""
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, but has shape {A.shape}")
    A = spsp.csr_matrix(A, dtype=np.float64, copy=True)
    A.sum_duplicates()
    if not np.all(np.isfinite(A.data)):
        raise np.linalg.LinAlgError("the matrix contains NaN or infinite values")
    largest = float(np.max(np.abs(A.data), initial=0.0))
    difference = float(np.max(np.abs((A - A.T).data), initial=0.0))
    if difference > SYMMETRY_TOLERANCE * largest:
        raise np.linalg.LinAlgError(f"the matrix is not symmetric: max|A - A^T| / max|A| = {difference / largest:.1e}")
    return A


def _extract_upper_triangle(A: spsp.csr_matrix) -> spsp.csr_matrix:
    """Upper triangle of A in sorted CSR format with every diagonal entry stored, as PARDISO requires."""
    upper = spsp.triu(A, format="coo")
    n = A.shape[0]
    diagonal = np.arange(n)
    # Explicit zeros: added to an existing diagonal entry they change nothing.
    rows = np.concatenate([upper.row, diagonal])
    cols = np.concatenate([upper.col, diagonal])
    values = np.concatenate([upper.data, np.zeros(n)])
    result = spsp.csr_matrix((values, (rows, cols)), shape=(n, n))
    result.sort_indices()
    return result


class _PardisoHandle:
    """One PARDISO instance with its library memory, which is released with this object.

    The memory lies outside Python: ``free_memory()`` without ``everything=True``
    leaves most of it allocated.
    """

    def __init__(self) -> None:
        from pypardiso.pardiso_wrapper import PyPardisoError, PyPardisoSolver

        self._error_type = PyPardisoError
        self._solver = PyPardisoSolver(mtype=_MATRIX_TYPE)
        self._upper: spsp.csr_matrix | None = None
        self._finalizer = weakref.finalize(self, self._solver.free_memory, everything=True)
        self._finalizer.atexit = False  # the process returns its memory anyway

    __reduce_ex__ = _refuse_copy

    def _call(self, function: Callable[..., np.ndarray | None], *args: object) -> np.ndarray | None:
        try:
            return function(*args)
        except self._error_type as error:
            if error.value == _ERROR_OUT_OF_MEMORY:
                raise MemoryError("PARDISO ran out of memory") from error
            raise np.linalg.LinAlgError(f"PARDISO failed with error code {error.value}") from error

    def factorize(self, A: spsp.csr_matrix) -> None:
        self._upper = _extract_upper_triangle(A)
        self._call(self._solver.factorize, self._upper)
        perturbed = int(self._solver.get_iparm(14))
        if perturbed > 0:
            raise np.linalg.LinAlgError(f"the matrix is singular ({perturbed} pivots too small)")

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self._call(self._solver.solve, self._upper, b)


class _SuperLUHandle:
    """SuperLU factorization with the interface of ``_PardisoHandle``."""

    def __init__(self) -> None:
        self._lu: spspla.SuperLU | None = None

    def factorize(self, A: spsp.csr_matrix) -> None:
        try:
            self._lu = spspla.splu(A.tocsc())
        except RuntimeError as error:
            raise np.linalg.LinAlgError(f"SuperLU failed: {error}") from error

    def solve(self, b: np.ndarray) -> np.ndarray:
        return self._lu.solve(b)


def _solve_checked(handle: _PardisoHandle | _SuperLUHandle, A: spsp.csr_matrix, b: np.ndarray) -> np.ndarray:
    """x = A⁻¹ b from the factorization in ``handle``; ``LinAlgError`` if A x = b does not hold."""
    b = np.asarray(b, dtype=np.float64)
    if b.ndim not in (1, 2) or b.shape[0] != A.shape[0]:
        raise ValueError(f"b must have shape (n,) or (n, k) with n = {A.shape[0]}, but has shape {b.shape}")
    if not np.all(np.isfinite(b)):
        raise np.linalg.LinAlgError("the right-hand side contains NaN or infinite values")
    if not np.any(b):
        return np.zeros_like(b)
    x = handle.solve(b)
    if not np.all(np.isfinite(x)):
        raise np.linalg.LinAlgError("the matrix is singular (the solution is not finite)")
    residual = b - A @ x
    if np.all(np.linalg.norm(residual, axis=0) <= RESIDUAL_TOLERANCE * np.linalg.norm(b, axis=0)):
        return x
    # A stiff body on a soft one moves far under small forces, and rounding x alone then leaves
    # a residual of about eps ‖A‖ ‖x‖ > 1e-6 ‖b‖. x is still accurate if the residual changes it little.
    correction = np.linalg.norm(handle.solve(residual), axis=0)
    # Written as "not <=" so that an overflow to NaN fails too.
    if not np.all(correction <= CORRECTION_TOLERANCE * np.linalg.norm(x, axis=0)):
        raise np.linalg.LinAlgError(
            "the matrix is singular or too badly conditioned: the solution does not satisfy A x = b "
            f"(largest residual norm {float(np.max(np.linalg.norm(residual, axis=0))):.1e})"
        )
    return x


class Factorization:
    """A factorized symmetric matrix, for many solves with the same A.

    Created by ``DirectSolver.factorize``. It keeps its own copy of A and its own
    factors, so later changes to A or other solves do not affect it. It cannot be
    copied or pickled.
    """

    def __init__(self, handle: _PardisoHandle | _SuperLUHandle, A: spsp.csr_matrix) -> None:
        self._handle = handle
        self._A = A

    __reduce_ex__ = _refuse_copy

    @property
    def backend(self) -> Literal["pardiso", "superlu"]:
        """The backend that holds the factors."""
        return "pardiso" if isinstance(self._handle, _PardisoHandle) else "superlu"

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve A x = b.

        Args:
            b: right-hand side (n,), or k of them as columns (n, k).

        Returns:
            x with the shape of b.

        Raises:
            numpy.linalg.LinAlgError: see ``DirectSolver``.
        """
        return _solve_checked(self._handle, self._A, b)


class DirectSolver(SparseLinearSolver):
    """Direct solver for sparse symmetric systems A x = b, definite or indefinite.

    Governing equations, A = Aᵀ (n, n), b (n,) or (n, k):

        PARDISO:  P A Pᵀ = L D Lᵀ     P: nested-dissection permutation, L: unit lower
                                      triangular, D: 1×1 and 2×2 diagonal blocks
        SuperLU:  P_r A P_c = L U     P_c: COLAMD column ordering, P_r: row pivoting

    followed by two triangular solves. The cost lies in the new nonzeros of L
    (fill-in): the nested-dissection ordering creates fewer of them, PARDISO uses
    the symmetry, and it factorizes blocks of columns with threaded dense kernels.
    For a brain with 31 000 DOFs one factorization takes 0.22 s instead of 6.0 s.

    ``solve`` keeps one PARDISO instance for the lifetime of the solver, because
    creating one costs more than solving a small system. Use ``factorize`` for
    several solves with one matrix. The number of threads is that of MKL
    (environment variable ``MKL_NUM_THREADS``); with several threads repeated
    solves differ in the last digits.

    Errors: ``numpy.linalg.LinAlgError`` if A or b is not finite, A is not
    symmetric (relative 1e-10), the factorization meets a zero or too small pivot, or
    x is not a solution: ‖A x − b‖ > 1e-6 ‖b‖ for a column and also
    ‖A⁻¹(b − A x)‖ > 1e-4 ‖x‖ for a column. ``MemoryError`` if PARDISO runs out of
    memory. SuperLU is never tried after a failure of PARDISO.

    Limitations:

    - Not every singular matrix is detected. For a body without supports whose
      loads are in equilibrium the system has solutions, so the residual can be
      small; x then contains an arbitrary rigid motion. The pivot check of PARDISO
      often finds this case, SuperLU does not.
    - PARDISO refuses some regular indefinite matrices with zeros on the diagonal
      (e.g. tridiag(−1, 0, −1)), because it meets small pivots there.
    - A soft column that carries a much stiffer body can be refused as too badly
      conditioned (measured: from about 4 times as long as wide, aluminium on brain).
    - Tangents of extremely stretched elements (measured from about 140 times) can
      exceed the symmetry limit.

    Args:
        backend: "auto" uses PARDISO, or SuperLU with a warning where PARDISO is
            not available. ``factorize`` with "auto" also uses SuperLU for fewer than
            2000 unknowns, because its single solves are faster there. "pardiso" and
            "superlu" always use that one; "pardiso" raises ``ImportError`` where it is
            not available.

    References: Schenk & Gärtner (2004), *Solving unsymmetric sparse systems of
    linear equations with PARDISO*, Future Gener. Comput. Syst. 20; Li (2005), *An
    overview of SuperLU*, ACM Trans. Math. Softw. 31; Davis (2006), *Direct
    Methods for Sparse Linear Systems*, ch. 4 and 7.
    """

    # Class-level defaults: a subclass that does not call __init__ gets "auto".
    _automatic: bool = True
    _backend: Literal["pardiso", "superlu"] | None = None
    _handle: _PardisoHandle | _SuperLUHandle | None = None

    def __init__(self, backend: Literal["auto", "pardiso", "superlu"] = "auto") -> None:
        if backend not in ("auto", "pardiso", "superlu"):
            raise ValueError(f"unknown backend {backend!r}; use 'auto', 'pardiso' or 'superlu'")
        if backend == "pardiso" and (problem := _find_pardiso_problem()) is not None:
            raise ImportError(f"PARDISO is not available ({problem})")
        self._automatic = backend == "auto"
        self._backend = _choose_backend() if self._automatic else backend

    __reduce_ex__ = _refuse_copy

    @property
    def backend(self) -> Literal["pardiso", "superlu"]:
        """The backend of ``solve``; see ``Factorization.backend`` for that of ``factorize``."""
        return self._backend if self._backend is not None else _choose_backend()

    def _create_handle(self) -> _PardisoHandle | _SuperLUHandle:
        return _PardisoHandle() if self.backend == "pardiso" else _SuperLUHandle()

    def solve(self, A: spsp.spmatrix, b: np.ndarray) -> np.ndarray:
        """Factorize A (n, n) and solve A x = b for b (n,) or (n, k); x has the shape of b."""
        A = _check_matrix(A)
        if A.shape[0] == 0:
            return np.zeros_like(b, dtype=np.float64)
        if self._handle is None:
            self._handle = self._create_handle()
        self._handle.factorize(A)
        return _solve_checked(self._handle, A, b)

    def factorize(self, A: spsp.spmatrix) -> Factorization:
        """Factorize A (n, n) once, for many solves. The result is independent of this solver."""
        A = _check_matrix(A)
        small = self._automatic and A.shape[0] < SMALL_SYSTEM
        handle = _SuperLUHandle() if small else self._create_handle()
        if A.shape[0] > 0:
            handle.factorize(A)
        return Factorization(handle, A)


class ConjugateGradientSolver(SparseLinearSolver):
    """
    Iterative Conjugate Gradient solver for large symmetric positive-definite (SPD) systems.
    Memory-efficient for massive 3D meshes (>100k DOFs).
    """

    def __init__(
        self,
        tolerance: float = 1e-8,
        max_iterations: int = 2000,
        preconditioner: Literal["jacobi"] | None = "jacobi",
    ) -> None:
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.preconditioner = preconditioner

    def solve(self, A: spsp.spmatrix, b: np.ndarray) -> np.ndarray:
        if not isinstance(A, spsp.csr_matrix):
            A = A.tocsr()

        M_prec = None
        if self.preconditioner == "jacobi":
            diag = A.diagonal()
            inv_diag = np.where(np.abs(diag) > 1e-14, 1.0 / diag, 1.0)
            M_prec = spspla.LinearOperator(shape=A.shape, matvec=lambda x: inv_diag * x)

        x, info = spspla.cg(A, b, M=M_prec, rtol=self.tolerance, maxiter=self.max_iterations)
        if info != 0:
            raise RuntimeError(f"Conjugate Gradient did not converge (info={info}).")
        return x
