"""
Discrete Empirical Interpolation Method (DEIM / Q-DEIM): index selection and force basis.

Given a force basis Psi_f in R^(n x m_f) (thin SVD of force snapshots, S_f = Psi_f Sigma_f V_f^T):
1. Greedy DEIM (Chaturantabut & Sorensen 2010) or Q-DEIM (Drmac & Gugercin 2016)
   selects interpolation indices P in R^(n x m_f).
2. ``DEIMForceBasis`` stores Psi_f, P and the conditioning of P^T Psi_f.

Related modules:
- ``psierra.hyperreduction.snapshots.ForceSnapshotManager``: force snapshot collection
  (with HDF5 streaming) and ``compute_basis`` returning a ``DEIMForceBasis``.
- ``psierra.hyperreduction.deim_model.HyperReducedDEIMModel``: online evaluation
  f_r_int(u_r) = E_DEIM f_sample(u_r) with E_DEIM = Phi^T Psi_f (P^T Psi_f)^(-1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.linalg as spla


def greedy_deim(psi: np.ndarray, m_select: int | None = None) -> np.ndarray:
    """
    Standard Greedy Discrete Empirical Interpolation Method (Chaturantabut & Sorensen, 2010).

    Selects an optimal sequence of m interpolation row indices (DOFs) that minimize
    the interpolation error growth of the basis Psi in R^(n x m):
        p_1 = argmax_i |psi_{i, 0}|
        For l = 1, ..., m - 1:
            solve (P_l^T * U_l) * c = P_l^T * psi_{l+1}
            r = psi_{l+1} - U_l * c
            p_{l+1} = argmax_i |r_i|

    Parameters:
    -----------
    psi : np.ndarray of shape (n, m)
        Orthonormal basis matrix (e.g. from SVD of force snapshots).
    m_select : int, optional
        Number of interpolation indices to select (defaults to m = psi.shape[1]).

    Returns:
    --------
    indices : np.ndarray of shape (m_select,)
        Selected row indices in {0, ..., n - 1}.
    """
    psi_arr = np.asarray(psi, dtype=np.float64)
    if psi_arr.ndim != 2:
        raise ValueError(f"Basis Psi must be 2D, got shape {psi_arr.shape}")
    n, m = psi_arr.shape
    if m == 0 or n == 0:
        raise ValueError(f"Empty basis matrix with shape ({n}, {m})")

    k = m if m_select is None else int(m_select)
    if k <= 0 or k > min(n, m):
        raise ValueError(f"m_select must be in 1..{min(n, m)}, got {k}")

    indices = np.zeros(k, dtype=np.int64)

    # First index: maximum magnitude component of first mode
    indices[0] = int(np.argmax(np.abs(psi_arr[:, 0])))

    if k == 1:
        return indices

    # Iterative greedy selection
    for l in range(1, k):
        # Basis modes selected so far: U_l in R^(n x l)
        U_l = psi_arr[:, :l]
        # Interpolation submatrix: P_l^T * U_l in R^(l x l)
        p_prev = indices[:l]
        P_U = psi_arr[p_prev, :l]

        psi_curr = psi_arr[:, l]
        P_psi = psi_curr[p_prev]

        # Solve interpolation coefficients: P_U * c = P_psi
        try:
            c = spla.solve(P_U, P_psi)
        except Exception:
            c = spla.lstsq(P_U, P_psi)[0]

        # Residual vector
        r = psi_curr - U_l @ c

        # Mask previously selected indices to prevent duplication
        r_abs = np.abs(r)
        r_abs[p_prev] = -1.0

        indices[l] = int(np.argmax(r_abs))

    return indices


def q_deim(psi: np.ndarray, m_select: int | None = None) -> np.ndarray:
    """
    Q-DEIM Interpolation Selection via QR Factorization with Column Pivoting (Drmac & Gugercin, 2016).

    Computes rank-revealing QR factorization on Psi^T in R^(m x n):
        Psi^T * Pi = Q * R
    where Pi is the column permutation matrix selecting the most linearly independent
    columns of Psi^T (corresponding to rows of Psi).

    Parameters:
    -----------
    psi : np.ndarray of shape (n, m)
        Orthonormal basis matrix.
    m_select : int, optional
        Number of interpolation indices to select (defaults to m = psi.shape[1]).

    Returns:
    --------
    indices : np.ndarray of shape (m_select,)
        Selected row indices in {0, ..., n - 1}.
    """
    psi_arr = np.asarray(psi, dtype=np.float64)
    if psi_arr.ndim != 2:
        raise ValueError(f"Basis Psi must be 2D, got shape {psi_arr.shape}")
    n, m = psi_arr.shape
    if m == 0 or n == 0:
        raise ValueError(f"Empty basis matrix with shape ({n}, {m})")

    k = m if m_select is None else int(m_select)
    if k <= 0 or k > min(n, m):
        raise ValueError(f"m_select must be in 1..{min(n, m)}, got {k}")

    # QR with column pivoting on psi^T
    _, _, piv = spla.qr(psi_arr.T, pivoting=True)
    return np.asarray(piv[:k], dtype=np.int64)


@dataclass
class DEIMForceBasis:
    """
    Container for the DEIM force basis and selected interpolation DOFs.

    Attributes:
    -----------
    basis : np.ndarray
        Force subspace basis matrix Psi_f in R^(n_dofs x m_f).
    interpolation_indices : np.ndarray
        Selected interpolation row indices (DOFs) in R^(m_p,).
    singular_values : np.ndarray
        Singular values from thin SVD of the force snapshot matrix.
    cumulative_energy : float
        Fraction of force snapshot energy captured by retained modes (e.g. >= 0.9999).
    total_energy : float
        Sum of squared singular values.
    method : str
        Algorithm used for index selection ('greedy' or 'qdeim').
    metadata : dict
        Optional metadata dictionary (e.g. threshold, mesh name, snapshot count).
    """

    basis: np.ndarray
    interpolation_indices: np.ndarray
    singular_values: np.ndarray
    cumulative_energy: float
    total_energy: float
    method: str = "greedy"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.basis = np.asarray(self.basis, dtype=np.float64)
        self.interpolation_indices = np.asarray(self.interpolation_indices, dtype=np.int64).ravel()
        self.singular_values = np.asarray(self.singular_values, dtype=np.float64).ravel()
        self.cumulative_energy = float(self.cumulative_energy)
        self.total_energy = float(self.total_energy)

        if self.basis.ndim != 2:
            raise ValueError(f"Basis matrix must be 2D, got shape {self.basis.shape}")
        if self.interpolation_indices.size == 0:
            raise ValueError("Interpolation indices cannot be empty.")
        if np.any(self.interpolation_indices < 0) or np.any(self.interpolation_indices >= self.basis.shape[0]):
            raise ValueError("Interpolation indices out of bounds for basis dimension.")

    @property
    def n_dofs(self) -> int:
        """Physical DOF dimension n."""
        return self.basis.shape[0]

    @property
    def n_modes(self) -> int:
        """Number of retained force modes m_f."""
        return self.basis.shape[1]

    @property
    def n_sampled(self) -> int:
        """Number of selected interpolation points (DOFs) m_p."""
        return int(self.interpolation_indices.size)

    @property
    def submatrix(self) -> np.ndarray:
        """Interpolation submatrix P^T * Psi_f in R^(m_p x m_f)."""
        return self.basis[self.interpolation_indices, :]

    @property
    def condition_number(self) -> float:
        """Condition number of the interpolation submatrix P^T * Psi_f."""
        P_Psi = self.submatrix
        return float(np.linalg.cond(P_Psi))

    def recompute_indices(
        self,
        method: Literal["greedy", "qdeim"] = "greedy",
        m_select: int | None = None,
    ) -> None:
        """Recomputes interpolation indices using the specified algorithm."""
        k = self.n_modes if m_select is None else m_select
        if method == "greedy":
            self.interpolation_indices = greedy_deim(self.basis, m_select=k)
        elif method == "qdeim":
            self.interpolation_indices = q_deim(self.basis, m_select=k)
        else:
            raise ValueError(f"Unknown method '{method}', expected 'greedy' or 'qdeim'")
        self.method = method

    def save(self, path: Path | str, **extra_metadata) -> Path:
        """Saves the DEIM force basis to a compressed .npz archive."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        meta.update(extra_metadata)

        np.savez_compressed(
            p,
            basis=self.basis,
            interpolation_indices=self.interpolation_indices,
            singular_values=self.singular_values,
            cumulative_energy=np.array(self.cumulative_energy),
            total_energy=np.array(self.total_energy),
            method=np.array(self.method),
            metadata=np.array(meta, dtype=object),
        )
        return p

    @classmethod
    def load(cls, path: Path | str) -> DEIMForceBasis:
        """Loads a DEIM force basis from a compressed .npz archive."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"DEIM basis archive not found: {p}")

        with np.load(p, allow_pickle=True) as data:
            meta = data["metadata"].item() if "metadata" in data else {}
            method = str(data["method"].item()) if "method" in data else "greedy"
            return cls(
                basis=data["basis"],
                interpolation_indices=data["interpolation_indices"],
                singular_values=data["singular_values"],
                cumulative_energy=float(data["cumulative_energy"]),
                total_energy=float(data["total_energy"]),
                method=method,
                metadata=meta,
            )
