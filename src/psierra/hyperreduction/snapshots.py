"""
Force Snapshot Collection for DEIM Hyper-Reduction.

``ForceSnapshotManager`` extends ``psierra.reduction.snapshots.SnapshotManager`` (validation,
.npz caching, truncated SVD) with force harvesting from displacement states,
out-of-core HDF5 streaming, and DEIM basis construction:
    S_f = [f_int(u_1), ..., f_int(u_m)] = Psi_f Sigma_f V_f^T,
    P = greedy DEIM / Q-DEIM interpolation indices of Psi_f.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import h5py
import numpy as np

from psierra.domain.base import Domain
from psierra.hyperreduction.deim import (
    DEIMForceBasis,
    greedy_deim,
    q_deim,
)
from psierra.reduction.snapshots import SnapshotManager


class ForceSnapshotManager(SnapshotManager):
    """
    Collects nonlinear internal force snapshots f_int(u) and computes DEIM force bases.

    Features:
    ---------
    - In-memory collection of force snapshot vectors.
    - Out-of-core streaming directly into an HDF5 dataset to prevent memory exhaustion
      for large 3D solid continuum models.
    - Automated harvesting from displacement snapshot trajectories using Domain constitutive models.
    - Thin SVD with cumulative energy spectrum truncation.
    - Greedy DEIM and Q-DEIM interpolation index selection.
    """

    def __init__(self, n_dofs: int | None = None) -> None:
        """
        Parameters:
        -----------
        n_dofs : int, optional
            Expected degree-of-freedom size of the system.
        """
        super().__init__(n_dofs=n_dofs)

        # Out-of-core HDF5 streaming state
        self._h5_file: h5py.File | None = None
        self._h5_dataset: h5py.Dataset | None = None
        self._h5_path: Path | None = None

    @property
    def n_snapshots(self) -> int:
        """Total number of collected snapshots."""
        if self._h5_dataset is not None:
            return self._h5_dataset.shape[1]
        return len(self._snapshots)

    def open_hdf5_stream(
        self,
        file_path: Path | str,
        dataset_name: str = "force_snapshots",
        chunk_size: int = 16,
    ) -> None:
        """
        Enables out-of-core streaming of force snapshots directly into an HDF5 dataset.

        Parameters:
        -----------
        file_path : Path or str
            Destination HDF5 file path.
        dataset_name : str, default='force_snapshots'
            Dataset name inside the root group.
        chunk_size : int, default=16
            Number of snapshots per chunk in the HDF5 dataset.
        """
        if self.n_dofs is None:
            raise ValueError(
                "n_dofs must be explicitly specified when initializing ForceSnapshotManager for HDF5 streaming."
            )
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._h5_path = p
        self._h5_file = h5py.File(p, "w")

        # Create resizable dataset: shape (n_dofs, 0), maxshape (n_dofs, None)
        chunk_dofs = min(self.n_dofs, 1024)
        self._h5_dataset = self._h5_file.create_dataset(
            dataset_name,
            shape=(self.n_dofs, 0),
            maxshape=(self.n_dofs, None),
            chunks=(chunk_dofs, max(1, chunk_size)),
            dtype=np.float64,
        )

        # Flush any existing in-memory snapshots to the dataset
        if self._snapshots:
            for s in self._snapshots:
                self._stream_snapshot_to_h5(s)
            self._snapshots.clear()

    def _stream_snapshot_to_h5(self, f_arr: np.ndarray) -> None:
        """Appends a single snapshot column to the active HDF5 dataset."""
        if self._h5_dataset is None:
            return
        curr_m = self._h5_dataset.shape[1]
        self._h5_dataset.resize((self.n_dofs, curr_m + 1))
        self._h5_dataset[:, curr_m] = f_arr

    def close(self) -> None:
        """Flushes and closes active HDF5 file stream."""
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
            self._h5_dataset = None

    def __enter__(self) -> ForceSnapshotManager:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _append(self, u: np.ndarray) -> None:
        """Stores one validated force snapshot: streamed to HDF5 when a stream is open, else in memory."""
        if self._h5_dataset is not None:
            self._stream_snapshot_to_h5(u)
        else:
            super()._append(u)

    def get_snapshot_matrix(self) -> np.ndarray:
        """
        Returns the full force snapshot matrix S_f in R^(n_dofs x m).

        Reads from in-memory cache or streamed HDF5 file.
        """
        if self._h5_dataset is not None:
            return np.asarray(self._h5_dataset[:], dtype=np.float64)
        return super().get_snapshot_matrix()

    def collect_from_displacements(
        self,
        domain: Domain,
        displacements: np.ndarray | Sequence[np.ndarray],
        free_dofs: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Harvests nonlinear internal force snapshots from displacement states.

        For each displacement snapshot u^{(k)}, sets domain.displacement = u^{(k)},
        evaluates f_int(u^{(k)}), and appends it to this manager.

        Parameters:
        -----------
        domain : Domain
            Physical continuum domain (e.g. SolidDomain).
        displacements : np.ndarray of shape (n_dofs, m) or sequence of (n_dofs,) vectors
        free_dofs : np.ndarray, optional
            If specified, stores only the free unconstrained DOFs.

        Returns:
        --------
        S_f : np.ndarray of shape (n_out_dofs, m)
            The collected internal force snapshot matrix.
        """
        if isinstance(displacements, np.ndarray):
            if displacements.ndim == 1:
                disp_mat = displacements.reshape(-1, 1)
            elif displacements.ndim == 2:
                disp_mat = displacements
            else:
                raise ValueError(f"Displacements array must be 1D or 2D, got shape {displacements.shape}")
        elif isinstance(displacements, (list, tuple)):
            if len(displacements) == 0:
                raise ValueError("Displacements sequence cannot be empty.")
            disp_mat = np.column_stack(displacements)
        else:
            raise ValueError(f"Displacements must be 2D array or sequence of 1D vectors, got {type(displacements)}")

        n_dofs, m_snapshots = disp_mat.shape
        if n_dofs != domain.n_dofs:
            raise ValueError(f"Displacement DOF count ({n_dofs}) does not match domain DOF count ({domain.n_dofs}).")

        original_u = domain.u.copy()

        for k in range(m_snapshots):
            u_k = disp_mat[:, k]
            if hasattr(domain, "update_state"):
                domain.update_state(u=u_k)
            else:
                domain.u[:] = u_k
            f_int = domain.assemble_internal_force_vector()
            if free_dofs is not None:
                f_int = f_int[free_dofs]
            self.add_snapshot(f_int)

        # Restore original displacement state
        if hasattr(domain, "update_state"):
            domain.update_state(u=original_u)
        else:
            domain.u[:] = original_u
        return self.get_snapshot_matrix()

    def compute_basis(
        self,
        energy_threshold: float = 0.9999,
        max_modes: int | None = None,
        method: Literal["greedy", "qdeim"] = "greedy",
        m_sample: int | None = None,
    ) -> DEIMForceBasis:
        """
        Computes thin SVD on the force snapshot matrix and extracts the DEIM basis:
            S_f = Psi_f Sigma_f V_f^T

        Parameters:
        -----------
        energy_threshold : float, default=0.9999
            Cumulative energy retention threshold (0.0 < energy_threshold <= 1.0).
            Default 0.9999 retains 99.99% of nonlinear force energy.
        max_modes : int, optional
            Hard upper limit on the number of retained force modes m_f.
        method : 'greedy' or 'qdeim', default='greedy'
            Algorithm for selecting interpolation DOFs.
        m_sample : int, optional
            Number of interpolation points to select. Defaults to m_f.

        Returns:
        --------
        basis : DEIMForceBasis
        """
        Psi_f, s_r, cum_energy, total_energy = self._compute_truncated_svd(energy_threshold, max_modes)
        r = Psi_f.shape[1]

        # Select interpolation indices
        k_sample = r if m_sample is None else int(m_sample)
        if method == "greedy":
            wp = greedy_deim(Psi_f, m_select=k_sample)
        elif method == "qdeim":
            wp = q_deim(Psi_f, m_select=k_sample)
        else:
            raise ValueError(f"Unknown method '{method}', expected 'greedy' or 'qdeim'")

        return DEIMForceBasis(
            basis=Psi_f,
            interpolation_indices=wp,
            singular_values=s_r,
            cumulative_energy=cum_energy,
            total_energy=total_energy,
            method=method,
            metadata=dict(self._metadata),
        )
