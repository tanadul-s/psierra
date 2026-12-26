from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from psierra.element.base import Element
from psierra.material.base import Material
from psierra.utility.tensor import VOIGT_MAP_3D

_VOIGT_I, _VOIGT_J = np.array([VOIGT_MAP_3D[a] for a in range(6)]).T


@dataclass
class Tet4BatchReference:
    """Reference data of p Tet4 elements for the batched kernels.

    Attributes:
        node_coords: (p, 4, 3) reference coordinates X [L].
        volumes: (p,) reference volumes V_e [L^3].
        gradients: (p, 4, 3) shape function gradients H = dN/dX [1/L].
    """

    node_coords: np.ndarray
    volumes: np.ndarray
    gradients: np.ndarray


class Tet4Base(Element):
    """
    Base class for 4-Node Linear Tetrahedral Solid Elements.

    Provides core geometry, shape function gradients, linear strain-displacement
    matrix B_L, geometric matrix G, linear stiffness matrix k_e, and consistent mass matrix m_e.
    The ``compute_batch_*`` methods evaluate p elements at once.
    """

    def __init__(self, material: Material) -> None:
        super().__init__(material)
        self._nodes_per_element = 4
        self._dofs_per_node = 3
        self._dofs_per_element = 12

    @property
    def nodes_per_element(self) -> int:
        return self._nodes_per_element

    @property
    def dofs_per_element(self) -> int:
        return self._dofs_per_element

    # =========================================================================
    # Geometry & Shape Function Gradients
    # =========================================================================

    def compute_volume_and_gradients(self, node_coords: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Computes reference element volume and shape function gradient matrix H.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference nodal coordinates [X, Y, Z] for the 4 vertices.

        Returns:
        --------
        volume : float
            Reference volume V_e.
        H : np.ndarray of shape (4, 3)
            Shape function gradient matrix in reference configuration:
            [[dN0/dX, dN0/dY, dN0/dZ], ..., [dN3/dX, dN3/dY, dN3/dZ]]
        """
        A = np.ones((4, 4), dtype=np.float64)
        A[:, 1:] = node_coords

        detA = np.linalg.det(A)
        if detA <= 0.0:
            raise ValueError(
                f"Negative or zero element volume detected (det(A) = {detA}). Check element vertex ordering."
            )

        volume = detA / 6.0
        A_inv = np.linalg.inv(A)
        H = A_inv[1:, :].T  # Shape (4, 3)

        return volume, H

    # =========================================================================
    # Strain-Displacement (B) and Geometric (G) Matrices
    # =========================================================================

    def compute_linear_B_matrix(self, H: np.ndarray) -> np.ndarray:
        """
        Computes the linear strain-displacement matrix B_L (6 x 12).
        """
        BL = np.zeros((6, 12), dtype=np.float64)

        for i in range(4):
            b, c, d = H[i, 0], H[i, 1], H[i, 2]
            col = i * 3
            BL[0, col + 0] = b
            BL[1, col + 1] = c
            BL[2, col + 2] = d

            BL[3, col + 0] = c
            BL[3, col + 1] = b

            BL[4, col + 1] = d
            BL[4, col + 2] = c

            BL[5, col + 0] = d
            BL[5, col + 2] = b

        return BL

    def compute_geometric_matrix(self, H: np.ndarray) -> np.ndarray:
        """
        Computes the geometric gradient matrix G (9 x 12).
        Maps nodal displacements to the 9-element displacement gradient vector.
        """
        G = np.zeros((9, 12), dtype=np.float64)

        for i in range(4):
            b, c, d = H[i, 0], H[i, 1], H[i, 2]
            col = i * 3

            # du/dX, du/dY, du/dZ
            G[0, col + 0] = b
            G[1, col + 0] = c
            G[2, col + 0] = d

            # dv/dX, dv/dY, dv/dZ
            G[3, col + 1] = b
            G[4, col + 1] = c
            G[5, col + 1] = d

            # dw/dX, dw/dY, dw/dZ
            G[6, col + 2] = b
            G[7, col + 2] = c
            G[8, col + 2] = d

        return G

    # =========================================================================
    # Linear Stiffness & Mass Matrices
    # =========================================================================

    def compute_linear_stiffness_matrix(self, node_coords: np.ndarray, elem_index: int | None = None) -> np.ndarray:
        """Computes the 12x12 linear stiffness matrix k_e = (B^T C B) * V_e."""
        V, H = self.compute_volume_and_gradients(node_coords)
        BL = self.compute_linear_B_matrix(H)
        C = self._material.compute_constitutive_matrix()
        return (BL.T @ C @ BL) * V

    def compute_mass_matrix(self, volume: float) -> np.ndarray:
        """Computes the 12x12 consistent element mass matrix."""
        rho = self._material.mass_density
        factor = (rho * volume) / 20.0

        I3 = np.identity(3, dtype=np.float64)
        m_e = np.zeros((12, 12), dtype=np.float64)

        for i in range(4):
            for j in range(4):
                weight = 2.0 if i == j else 1.0
                m_e[i * 3 : (i + 1) * 3, j * 3 : (j + 1) * 3] = weight * factor * I3

        return m_e

    # =========================================================================
    # Batched Kernels
    # =========================================================================

    def compute_batch_reference(self, node_coords: np.ndarray) -> Tet4BatchReference:
        """
        Volumes and shape function gradients of p elements with coordinates (p, 4, 3).

        With the edges a, b, c from node 0 to nodes 1, 2, 3:

            det = a . (b x c),  V = det / 6,
            H_1 = (b x c) / det,  H_2 = (c x a) / det,  H_3 = (a x b) / det,  H_0 = -(H_1 + H_2 + H_3)

        Acceleration: cross products instead of the 4 x 4 inverse of
        ``compute_volume_and_gradients``; cheap enough to repeat in every evaluation, so
        no reference data has to be stored that could become stale.
        """
        X = np.array(node_coords, dtype=np.float64)
        a, b, c = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
        H = np.empty_like(X)
        H[:, 1], H[:, 2], H[:, 3] = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        det = np.einsum("ei,ei->e", a, H[:, 1])
        if np.any(det <= 0.0):
            raise ValueError(
                f"Negative or zero element volume detected (det(A) = {det.min()}). Check element vertex ordering."
            )
        H[:, 1:] /= det[:, None, None]
        H[:, 0] = -(H[:, 1] + H[:, 2] + H[:, 3])
        return Tet4BatchReference(X, det / 6.0, H)

    @staticmethod
    def _compute_batch_B_matrices(F: np.ndarray, H: np.ndarray) -> np.ndarray:
        """
        Strain-displacement matrices (p, 6, 12) for F (p, 3, 3) and H (p, 4, 3):

            B[(I,J), (a,i)] = F_iI H_aJ                    (I = J)
                            = F_iI H_aJ + F_iJ H_aI        (I != J)

        This is B_L + B_NL(u) for F = I + grad u, and B_L for F = I.
        """
        FH = np.einsum("eiI,eaJ->eIJai", F, H).reshape(len(H), 3, 3, 12)
        B = FH[:, _VOIGT_I, _VOIGT_J]
        B[:, 3:] += FH[:, _VOIGT_J[3:], _VOIGT_I[3:]]
        return B

    def compute_batch_linear_stiffness_matrices(self, reference: Tet4BatchReference) -> np.ndarray:
        """Batched ``compute_linear_stiffness_matrix``: k_e = V B_L^T C B_L, shape (p, 12, 12)."""
        H, V = reference.gradients, reference.volumes
        B = self._compute_batch_B_matrices(np.broadcast_to(np.identity(3), (len(V), 3, 3)), H)
        return (B.transpose(0, 2, 1) * V[:, None, None]) @ self._material.compute_constitutive_matrix() @ B

    def compute_batch_mass_matrices(self, volumes: np.ndarray) -> np.ndarray:
        """Batched ``compute_mass_matrix``: m_ab = rho V (1 + delta_ab) / 20 I_3 for volumes (p,), shape (p, 12, 12)."""
        pattern = np.kron(np.ones((4, 4)) + np.identity(4), np.identity(3))
        return (self._material.mass_density * np.asarray(volumes) / 20.0)[:, None, None] * pattern
