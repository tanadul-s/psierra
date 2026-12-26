from __future__ import annotations

import numpy as np

from psierra.element.tet4_base import _VOIGT_I, _VOIGT_J, Tet4Base, Tet4BatchReference
from psierra.material.base import Material


class Tet4Linear(Tet4Base):
    """
    Linear (Small-Strain) 4-Node Tetrahedral Solid Element.

    Assumes infinitesimal displacements and strains. Tangent stiffness is constant
    and internal forces scale linearly with nodal displacements: f_int = k_0 @ u.
    """

    def __init__(self, material: Material) -> None:
        super().__init__(material)

    def compute_nonlinear_force_and_tangent_stiffness(
        self, node_coords: np.ndarray, u_nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes linear tangent stiffness matrix k_e (12x12)
        and linear internal force vector f_int = k_e @ u (12,).

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference coordinates X.
        u_nodes : np.ndarray of shape (4, 3)
            Nodal displacements u.

        Returns:
        --------
        k_tan : np.ndarray of shape (12, 12)
            Linear stiffness matrix k_0.
        f_int : np.ndarray of shape (12,)
            Internal force vector k_0 @ u.
        """
        k_lin = self.compute_linear_stiffness_matrix(node_coords)
        f_int = k_lin @ u_nodes.reshape(-1)
        return k_lin, f_int

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """Linear strain energy Pi_e = (1/2) u^T k_0 u [F*L]."""
        u = np.asarray(u_nodes, dtype=np.float64).reshape(-1)
        return 0.5 * float(u @ self.compute_linear_stiffness_matrix(node_coords) @ u)

    # =========================================================================
    # Batched Kernels
    # =========================================================================

    def compute_batch_forces_and_tangents(
        self, reference: Tet4BatchReference, u_nodes: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Batched ``compute_nonlinear_force_and_tangent_stiffness``: k_0 (p, 12, 12) and f = k_0 u (p, 12).

        ``elem_indices`` is accepted for the common batch interface and ignored.
        """
        k_lin = self.compute_batch_linear_stiffness_matrices(reference)
        u = np.asarray(u_nodes, dtype=np.float64).reshape(-1, 12, 1)
        return k_lin, (k_lin @ u)[:, :, 0]

    def compute_batch_forces(
        self, reference: Tet4BatchReference, u_nodes: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Internal forces f = k_0 u of p elements, shape (p, 12), without forming k_0:

            f_a = V sigma H_a,  sigma = C : eps,  eps = sym(grad u),  grad u = u^T H

        ``elem_indices`` is accepted for the common batch interface and ignored.
        """
        H, V = reference.gradients, reference.volumes
        grad_u = np.asarray(u_nodes, dtype=np.float64).reshape(-1, 4, 3).transpose(0, 2, 1) @ H
        strain = grad_u[:, _VOIGT_I, _VOIGT_J]
        strain[:, 3:] += grad_u[:, _VOIGT_J[3:], _VOIGT_I[3:]]
        stress = strain @ self._material.compute_constitutive_matrix().T
        sigma = np.empty_like(grad_u)
        sigma[:, _VOIGT_I, _VOIGT_J] = stress
        sigma[:, _VOIGT_J, _VOIGT_I] = stress
        return ((H @ sigma) * V[:, None, None]).reshape(-1, 12)

    def compute_batch_strain_energies(self, reference: Tet4BatchReference, u_nodes: np.ndarray) -> np.ndarray:
        """Batched ``compute_strain_energy``: Pi_e = (1/2) u^T k_0 u [F*L], shape (p,)."""
        u = np.asarray(u_nodes, dtype=np.float64).reshape(-1, 12)
        return 0.5 * np.einsum("ea,ea->e", u, self.compute_batch_forces(reference, u))
