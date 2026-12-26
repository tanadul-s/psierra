from __future__ import annotations

import numpy as np

from psierra.element.tet4_base import _VOIGT_I, _VOIGT_J, Tet4Base, Tet4BatchReference
from psierra.material.base import Material
from psierra.utility.tensor import tensor_to_voigt_stress


class Tet4TotalLagrangian(Tet4Base):
    """
    Total Lagrangian 4-Node Tetrahedral Solid Element.

    Formulated in the initial undeformed reference configuration X using the
    Green-Lagrange strain tensor E and Second Piola-Kirchhoff (2nd PK) stress tensor S.
    Fully captures large displacements, rotations, and finite deformations.
    """

    supports_element_indexing: bool = True

    def __init__(self, material: Material) -> None:
        super().__init__(material)
        self.supports_element_indexing = True

    def compute_nonlinear_B_matrix(self, H: np.ndarray, u_nodes: np.ndarray) -> np.ndarray:
        """
        Computes the Total Lagrangian strain-displacement matrix B(u) = B_L + B_NL(u).

        Parameters:
        -----------
        H : np.ndarray of shape (4, 3)
            Shape function gradient matrix.
        u_nodes : np.ndarray of shape (4, 3)
            Current nodal displacements for the 4 vertices.

        Returns:
        --------
        B : np.ndarray of shape (6, 12)
        """
        BL = self.compute_linear_B_matrix(H)
        BNL = np.zeros((6, 12), dtype=np.float64)

        # Displacement gradient l = u^T @ H (shape: 3 x 3)
        # l[i, j] = du_i / dX_j
        l = u_nodes.T @ H
        du, dv, dw = l[0], l[1], l[2]

        for i in range(4):
            b, c, d = H[i, 0], H[i, 1], H[i, 2]
            col = i * 3

            # Normal strain derivatives: du_k/dX_i * dN_a/dX_i
            BNL[0, col : col + 3] = du[0] * b, dv[0] * b, dw[0] * b
            BNL[1, col : col + 3] = du[1] * c, dv[1] * c, dw[1] * c
            BNL[2, col : col + 3] = du[2] * d, dv[2] * d, dw[2] * d

            # Shear strain derivatives
            BNL[3, col : col + 3] = (
                du[0] * c + du[1] * b,
                dv[0] * c + dv[1] * b,
                dw[0] * c + dw[1] * b,
            )
            BNL[4, col : col + 3] = (
                du[1] * d + du[2] * c,
                dv[1] * d + dv[2] * c,
                dw[1] * d + dw[2] * c,
            )
            BNL[5, col : col + 3] = (
                du[0] * d + du[2] * b,
                dv[0] * d + dv[2] * b,
                dw[0] * d + dw[2] * b,
            )

        return BL + BNL

    def compute_nonlinear_force_and_tangent_stiffness(
        self,
        node_coords: np.ndarray,
        u_nodes: np.ndarray,
        elem_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the Total Lagrangian tangent stiffness matrix k_tan (12x12)
        and internal load vector f_int (12,) for the current deformed state.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference coordinates X.
        u_nodes : np.ndarray of shape (4, 3)
            Nodal displacements u.
        elem_index : int, optional
            Element index for tracking history variables in rate-dependent materials.

        Returns:
        --------
        k_tan : np.ndarray of shape (12, 12)
            Tangent stiffness matrix: k_mat + k_geo.
        f_int : np.ndarray of shape (12,)
            Internal force vector.
        """
        V, H = self.compute_volume_and_gradients(node_coords)

        # Current coordinates: x = X + u
        x = node_coords + u_nodes

        # Deformation gradient: F = x^T @ H (shape: 3 x 3)
        F = x.T @ H
        J = np.linalg.det(F)
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")

        # Query material for constitutive tangent C and 2nd PK stress S
        if elem_index is not None and getattr(self._material, "supports_element_indexing", False):
            C, S = self._material.compute_stress_and_tangent(F, elem_index=elem_index)
        else:
            C, S = self._material.compute_stress_and_tangent(F)

        # Matrices B(u) and G
        B = self.compute_nonlinear_B_matrix(H, u_nodes)
        G = self.compute_geometric_matrix(H)

        # 1. Material Stiffness: k_mat = B^T @ C @ B * V
        k_mat = (B.T @ C @ B) * V

        # 2. Geometric Stiffness: k_geo = G^T @ (I3 ⊗ S) @ G * V
        S_hat = np.kron(np.identity(3, dtype=np.float64), S)
        k_geo = (G.T @ S_hat @ G) * V

        k_tan = k_mat + k_geo

        # 3. Internal Force: f_int = B^T @ S_voigt * V
        S_voigt = tensor_to_voigt_stress(S)
        f_int = (B.T @ S_voigt) * V

        return k_tan, f_int

    def compute_batch_forces_and_tangents(
        self, reference: Tet4BatchReference, u_nodes: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Batched ``compute_nonlinear_force_and_tangent_stiffness`` for p elements.

        k_mat = V B^T C B and f = V B^T S with B = B_L + B_NL from
        ``_compute_batch_B_matrices`` for F = (X + u)^T H; the geometric stiffness is
        k_geo[(a,i), (b,j)] = delta_ij V (H S H^T)_ab.

        Acceleration: H and V come from ``reference``; all elements are evaluated
        at once with ``einsum``/``matmul``.

        Parameters:
        -----------
        reference : Tet4BatchReference
            From ``compute_batch_reference``.
        u_nodes : np.ndarray of shape (p, 4, 3)
            Nodal displacements.
        elem_indices : np.ndarray of shape (p,), optional
            Element indices for materials with history variables.

        Returns:
        --------
        k_tan : np.ndarray of shape (p, 12, 12)
        f_int : np.ndarray of shape (p, 12)
        """
        H, V = reference.gradients, reference.volumes
        F = self._compute_batch_deformation_gradients(reference, u_nodes)
        C, S = self._material.compute_batch_stresses_and_tangents(F, elem_indices)

        B = self._compute_batch_B_matrices(F, H)
        BtV = B.transpose(0, 2, 1) * V[:, None, None]
        f_int = (BtV @ S[:, _VOIGT_I, _VOIGT_J, None])[:, :, 0]
        k_tan = BtV @ C @ B
        k_geo = (H @ S @ H.transpose(0, 2, 1)) * V[:, None, None]
        for i in range(3):
            k_tan[:, i::3, i::3] += k_geo
        return k_tan, f_int

    @staticmethod
    def _compute_batch_deformation_gradients(reference: Tet4BatchReference, u_nodes: np.ndarray) -> np.ndarray:
        """F = (X + u)^T H of p elements, shape (p, 3, 3); raises ValueError if any det(F) <= 0."""
        u = np.asarray(u_nodes, dtype=np.float64).reshape(-1, 4, 3)
        F = (reference.node_coords + u).transpose(0, 2, 1) @ reference.gradients
        J = np.linalg.det(F)
        if np.any(J <= 0.0):
            raise ValueError(f"Element inversion detected: det(F) = {J.min():.4e} <= 0.")
        return F

    def compute_batch_forces(
        self, reference: Tet4BatchReference, u_nodes: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Internal forces of p elements without their tangents:

            f_a = V P H_a,  P = F S  (first Piola-Kirchhoff stress),  a = 0..3

        the same force as V B^T S of ``compute_batch_forces_and_tangents``.

        Acceleration: neither B (6 x 12) nor the material tangent (6 x 6) is formed.

        Parameters:
        -----------
        reference : Tet4BatchReference
            From ``compute_batch_reference``.
        u_nodes : np.ndarray of shape (p, 4, 3)
            Nodal displacements.
        elem_indices : np.ndarray of shape (p,), optional
            Element indices for materials with history variables, whose trial state is
            written as in ``compute_nonlinear_force_and_tangent_stiffness``.

        Returns:
        --------
        f_int : np.ndarray of shape (p, 12)
        """
        F = self._compute_batch_deformation_gradients(reference, u_nodes)
        P = F @ self._material.compute_batch_stresses(F, elem_indices)
        return ((reference.gradients @ P.transpose(0, 2, 1)) * reference.volumes[:, None, None]).reshape(-1, 12)

    def compute_batch_strain_energies(self, reference: Tet4BatchReference, u_nodes: np.ndarray) -> np.ndarray:
        """Batched ``compute_strain_energy``: Pi_e = V Psi(F) [F*L], shape (p,); raises for inverted elements."""
        F = self._compute_batch_deformation_gradients(reference, u_nodes)
        return self._material.compute_batch_strain_energies(F) * reference.volumes

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """Pi_e = Psi(F) V_e [F*L], F = (X + u)^T H constant over the element."""
        V, H = self.compute_volume_and_gradients(node_coords)
        F = (node_coords + u_nodes).T @ H
        # Same admissibility as the internal force: an energy line search must not
        # accept a state whose gradient cannot be evaluated.
        J = float(np.linalg.det(F))
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")
        return self._material.compute_strain_energy(F) * V
