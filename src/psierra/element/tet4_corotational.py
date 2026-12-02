from __future__ import annotations
import numpy as np

from psierra.element.tet4_base import Tet4Base
from psierra.material.base import Material


class Tet4Corotational(Tet4Base):
    """
    Corotational 4-Node Linear Tetrahedral Solid Element.

    Decomposes element motion into a rigid-body motion (translation + finite rotation R)
    and a purely deformational displacement field u_l in the local corotating frame.
    This formulation eliminates artificial volume dilation (ballooning) under large rotations
    while retaining the speed, robustness, and simplicity of linear elasticity locally.

    Kinematics:
      - Deformed coordinates: x = X + u
      - Deformation gradient: F = x^T @ H  (strictly constant across element)
      - Polar decomposition : F = R @ U  (R in SO(3), U symmetric positive-definite stretch)
      - Local unrotated coordinates: p = x @ R  (p_i = R^T @ x_i)
      - Local deformational displacement: u_l = p - X
      - Local elastic forces: f_l = K_0 @ u_l
      - Global internal force: f_int = diag(R, R, R, R) @ f_l
        (evaluated as f_a = V (R sigma) H_a, the same quantity without
        cancellation of the rigid translation)

    Energy and consistent tangent (isotropic C):
      Pi_e = V/2 (U - I) : C : (U - I),   P = dPi/dF / V = R sigma,  sigma = C : (U - I)
      dP = R (Omega sigma + C : dU),  with the polar-decomposition variation
        A = R^T dF,  Omega = R^T dR = [omega]_x,
        omega = (tr(U) I - U)^{-1} axial(A - A^T),  dU = A - Omega U.
      The term R Omega sigma is the variation of the rotation; dropping it gives the
      "warped" stiffness R_blk K_0 R_blk^T, which is only an approximation of the
      tangent (Newton then converges linearly under large rotation).
      The consistent tangent is symmetric (Hessian of Pi_e) but not positive
      semi-definite in general (compressive sigma).

    References: Felippa & Haugen (2005), A unified formulation of small-strain
    corotational finite elements, CMAME 194; Crisfield, Non-linear Finite Element
    Analysis of Solids and Structures, Vol. 2, ch. 17; polar-decomposition
    derivative: Chen & Wheeler (1993), Derivatives of the stretch and rotation
    tensors, J. Elasticity 32.
    """

    def __init__(self, material: Material) -> None:
        super().__init__(material)

    # =========================================================================
    # Polar Decomposition & Rotation Extraction
    # =========================================================================

    @staticmethod
    def compute_polar_decomposition(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the polar decomposition of the 3x3 deformation gradient F = R @ U.

        Uses Singular Value Decomposition (SVD):
          F = W @ diag(s) @ V^T
          R = W @ V^T
          U = V @ diag(s) @ V^T

        Ensures R is a pure, right-handed proper rotation in SO(3) with det(R) = +1.

        Parameters:
        -----------
        F : np.ndarray of shape (3, 3)
            Deformation gradient tensor.

        Returns:
        --------
        R : np.ndarray of shape (3, 3)
            Rigid body rotation tensor in SO(3).
        U : np.ndarray of shape (3, 3)
            Right stretch tensor (symmetric positive-definite).
        """
        W, s, Vt = np.linalg.svd(F)
        R = W @ Vt

        # Safeguard against reflection/mirroring (ensure det(R) = +1)
        if np.linalg.det(R) < 0.0:
            W_mod = W.copy()
            W_mod[:, -1] *= -1.0
            R = W_mod @ Vt
            s_mod = s.copy()
            s_mod[-1] *= -1.0
            U = Vt.T @ np.diag(s_mod) @ Vt
        else:
            U = Vt.T @ np.diag(s) @ Vt

        return R, U

    def extract_rotation(
        self, node_coords: np.ndarray, u_nodes: np.ndarray
    ) -> np.ndarray:
        """
        Extracts the rigid-body rotation matrix R in SO(3) of the tetrahedron.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference nodal coordinates X.
        u_nodes : np.ndarray of shape (4, 3)
            Current nodal displacements u.

        Returns:
        --------
        R : np.ndarray of shape (3, 3)
            Orthonormal rotation matrix representing element orientation.
        """
        _, H = self.compute_volume_and_gradients(node_coords)
        x = node_coords + u_nodes
        F = x.T @ H
        R, _ = self.compute_polar_decomposition(F)
        return R

    # =========================================================================
    # Nonlinear Force & Tangent Stiffness Assembly
    # =========================================================================

    def compute_nonlinear_force_and_tangent_stiffness(
        self, node_coords: np.ndarray, u_nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the Corotational tangent stiffness matrix k_tan (12x12)
        and internal force vector f_int (12,) for the current deformed state.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference coordinates X of the element vertices.
        u_nodes : np.ndarray of shape (4, 3)
            Current nodal displacements u of the element vertices.

        Returns:
        --------
        k_tan : np.ndarray of shape (12, 12)
            Consistent tangent d f_int / d u (see class docstring).
        f_int : np.ndarray of shape (12,)
            Internal nodal force vector in global coordinates.
        """
        V, H = self.compute_volume_and_gradients(node_coords)

        # Deformation gradient from u (not x = X + u): no translation of size |X| to cancel
        F = np.eye(3) + u_nodes.T @ H
        J = np.linalg.det(F)
        if J <= 0.0:
            raise ValueError(f"Element inversion detected in Tet4Corotational: det(F) = {J:.4e} <= 0.")

        # Extract pure rigid rotation R in SO(3) and stretch U
        R, U = self.compute_polar_decomposition(F)

        # f_(a,i) = V (R sigma)_iJ H_aJ, sigma = C : (U - I). Equals R_blk K_0 u_l
        # (u_l = x R - X) in exact arithmetic, without the cancellation of |X|.
        _, sigma = self._compute_local_strain_and_stress(U)
        f_int = V * (H @ (R @ sigma).T).ravel()

        k_tan = self._compute_consistent_tangent(V, H, R, U)
        return k_tan, f_int

    def _compute_consistent_tangent(
        self, V: float, H: np.ndarray, R: np.ndarray, U: np.ndarray
    ) -> np.ndarray:
        """
        k_tan[(a,i),(b,k)] = V sum_{J,L} H_aJ A_iJkL H_bL,  A_iJkL = dP_iJ / dF_kL.

        A is built column by column from the nine unit variations dF = e_k e_L^T
        using dP = R (Omega sigma + C : dU) (class docstring). Vectorized over the
        nine variations with einsum; symmetrized to remove roundoff.
        """
        C = self._material.compute_constitutive_matrix()  # 6x6, engineering shear strains
        I3 = np.eye(3)
        eps = U - I3
        eps_v = np.array([eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[0, 1], 2 * eps[1, 2], 2 * eps[2, 0]])
        sv = C @ eps_v
        sigma = np.array([[sv[0], sv[3], sv[5]], [sv[3], sv[1], sv[4]], [sv[5], sv[4], sv[2]]])

        dF = np.einsum("kp,Lq->kLpq", I3, I3).reshape(9, 3, 3)  # unit variations e_k e_L^T
        A = np.einsum("ji,njk->nik", R, dF)  # R^T dF
        W = A - np.transpose(A, (0, 2, 1))
        w = np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=1)  # axial(A - A^T)
        omega = np.linalg.solve(np.trace(U) * I3 - U, w.T).T  # (9, 3)
        Om = np.zeros((9, 3, 3))
        Om[:, 0, 1], Om[:, 0, 2], Om[:, 1, 2] = -omega[:, 2], omega[:, 1], -omega[:, 0]
        Om -= np.transpose(Om, (0, 2, 1))
        dU = A - Om @ U
        dU = 0.5 * (dU + np.transpose(dU, (0, 2, 1)))  # symmetric up to roundoff
        de_v = np.stack(
            [dU[:, 0, 0], dU[:, 1, 1], dU[:, 2, 2], 2 * dU[:, 0, 1], 2 * dU[:, 1, 2], 2 * dU[:, 2, 0]], axis=1
        )
        ds = de_v @ C.T
        dsigma = np.stack(
            [ds[:, [0, 3, 5]], ds[:, [3, 1, 4]], ds[:, [5, 4, 2]]], axis=1
        )
        dP = np.einsum("ij,njk->nik", R, Om @ sigma + dsigma)  # (9 = kL, 3, 3 = iJ)
        A4 = dP.reshape(3, 3, 3, 3).transpose(2, 3, 0, 1)  # A[i, J, k, L]
        k = V * np.einsum("aJ,iJkL,bL->aibk", H, A4, H).reshape(12, 12)
        return 0.5 * (k + k.T)

    # =========================================================================
    # Corotational Stresses
    # =========================================================================

    def compute_corotational_stress(
        self, node_coords: np.ndarray, u_nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluates local and rotated Cauchy stress and engineering strain tensors.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (4, 3)
            Reference nodal coordinates X.
        u_nodes : np.ndarray of shape (4, 3)
            Current nodal displacements u.

        Returns:
        --------
        sigma : np.ndarray of shape (3, 3)
            Cauchy stress tensor in global coordinates: sigma = R @ sigma_l @ R^T.
        strain : np.ndarray of shape (3, 3)
            Small strain tensor in global coordinates: eps = R @ eps_l @ R^T.
        R : np.ndarray of shape (3, 3)
            Element rigid rotation matrix in SO(3).
        """
        _, H = self.compute_volume_and_gradients(node_coords)
        x = node_coords + u_nodes
        F = x.T @ H
        R, _ = self.compute_polar_decomposition(F)

        # Local coordinates and displacement
        p = x @ R
        u_l_nodes = p - node_coords

        # Local displacement gradient: grad_u_l = u_l^T @ H
        grad_u_l = u_l_nodes.T @ H

        # Local small strain tensor: eps_l = 0.5 * (grad_u_l + grad_u_l^T)
        eps_l = 0.5 * (grad_u_l + grad_u_l.T)

        # Voigt strain [eps_xx, eps_yy, eps_zz, 2*eps_xy, 2*eps_yz, 2*eps_zx]
        eps_voigt = np.array(
            [
                eps_l[0, 0],
                eps_l[1, 1],
                eps_l[2, 2],
                2.0 * eps_l[0, 1],
                2.0 * eps_l[1, 2],
                2.0 * eps_l[2, 0],
            ],
            dtype=np.float64,
        )

        C_mat = self._material.compute_constitutive_matrix()
        sigma_voigt = C_mat @ eps_voigt

        sigma_l = np.array(
            [
                [sigma_voigt[0], sigma_voigt[3], sigma_voigt[5]],
                [sigma_voigt[3], sigma_voigt[1], sigma_voigt[4]],
                [sigma_voigt[5], sigma_voigt[4], sigma_voigt[2]],
            ],
            dtype=np.float64,
        )

        # Rotate local stress and strain back to global orientation
        sigma = R @ sigma_l @ R.T
        strain = R @ eps_l @ R.T

        return sigma, strain, R

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """
        Pi_e = V/2 (U - I) : C : (U - I) [F*L], from the polar stretch U.

        Equal to (1/2) u_l^T K_0 u_l (u_l = x R - X) in exact arithmetic, but
        computed from U - I so that no rigid translation of size |X| has to cancel
        (that form loses accuracy as eps |K_0| |X|^2 for meshes far from the origin).
        """
        V, H = self.compute_volume_and_gradients(node_coords)
        F = np.eye(3) + u_nodes.T @ H
        if np.linalg.det(F) <= 0.0:
            raise ValueError("Element inversion detected in Tet4Corotational.")
        _, U = self.compute_polar_decomposition(F)
        eps_v, sigma = self._compute_local_strain_and_stress(U)
        return 0.5 * V * float(eps_v @ self._material.compute_constitutive_matrix() @ eps_v)

    def _compute_local_strain_and_stress(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Voigt strain of eps = U - I (engineering shear) and sigma = C : eps (3x3)."""
        eps = U - np.eye(3)
        eps_v = np.array([eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[0, 1], 2 * eps[1, 2], 2 * eps[2, 0]])
        sv = self._material.compute_constitutive_matrix() @ eps_v
        sigma = np.array([[sv[0], sv[3], sv[5]], [sv[3], sv[1], sv[4]], [sv[5], sv[4], sv[2]]])
        return eps_v, sigma
