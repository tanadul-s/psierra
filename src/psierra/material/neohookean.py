from __future__ import annotations

import numpy as np

from psierra.material.base import Material
from psierra.material.parameters import IsotropicElasticParameters
from psierra.utility.tensor import VOIGT_MAP_3D

_VOIGT_I, _VOIGT_J = np.array([VOIGT_MAP_3D[a] for a in range(6)]).T


class NeoHookean(Material):
    """
    Compressible Neo-Hookean Hyperelastic Material.

    Strain energy function:
        Psi = 0.5 * mu * (J^(-2/3) * I1 - 3) + 0.5 * K * (ln J)^2

    Provides infinite resistance against volume collapse (J -> 0),
    preventing element inversion in large deformations and soft tissues.
    """

    def __init__(self, parameters: IsotropicElasticParameters) -> None:
        self._parameters = parameters

    @property
    def parameters(self) -> IsotropicElasticParameters:
        """Access underlying elastic parameters."""
        return self._parameters

    @property
    def mass_density(self) -> float:
        """Mass density."""
        return self._parameters.mass_density

    def compute_constitutive_matrix(self) -> np.ndarray:
        """
        Computes the small-strain 6x6 isotropic elasticity matrix C.
        Identical to Hooke's law at the undeformed reference state.
        """
        lam = self._parameters.lame_parameter_1
        mu = self._parameters.shear_modulus
        c11 = lam + 2.0 * mu

        C = np.zeros((6, 6), dtype=np.float64)

        # Normal block
        C[0, 0] = C[1, 1] = C[2, 2] = c11
        C[0, 1] = C[1, 0] = lam
        C[0, 2] = C[2, 0] = lam
        C[1, 2] = C[2, 1] = lam

        # Shear block
        C[3, 3] = C[4, 4] = C[5, 5] = mu

        return C

    def compute_strain_energy(self, deformation_gradient: np.ndarray) -> float:
        """
        Strain energy density [F/L^2]:
            Psi = (mu/2) (J^(-2/3) I1 - 3) + (K/2) (ln J)^2,   I1 = tr(F^T F).
        """
        F = np.asarray(deformation_gradient, dtype=np.float64)
        J = float(np.linalg.det(F))
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")
        I1 = float(np.sum(F * F))
        mu = self._parameters.shear_modulus
        K_bulk = self._parameters.bulk_modulus
        return 0.5 * mu * (J ** (-2.0 / 3.0) * I1 - 3.0) + 0.5 * K_bulk * np.log(J) ** 2

    def compute_stress_and_tangent(self, deformation_gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the 6x6 tangent constitutive matrix C (Voigt notation)
        and 3x3 Second Piola-Kirchhoff stress S for the current deformation gradient.

        Parameters:
        -----------
        deformation_gradient : np.ndarray of shape (3, 3)
            Deformation gradient tensor F.

        Returns:
        --------
        C_voigt : np.ndarray of shape (6, 6)
            Tangent elasticity matrix.
        S : np.ndarray of shape (3, 3)
            2nd Piola-Kirchhoff stress tensor.
        """
        F = deformation_gradient
        J = float(np.linalg.det(F))
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")

        C = F.T @ F
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))

        mu = self._parameters.shear_modulus
        K_bulk = self._parameters.bulk_modulus
        I3 = np.identity(3, dtype=np.float64)

        factor = mu * (J ** (-2.0 / 3.0))

        # 1. Second Piola-Kirchhoff Stress S = S_iso + S_vol
        S_iso = factor * (I3 - (1.0 / 3.0) * I1 * C_inv)
        S_vol = K_bulk * np.log(J) * C_inv
        S = S_iso + S_vol

        # 2. 4th-Order Material Tangent Elasticity Tensor C4
        C_inv_outer = np.einsum("ij,kl->ijkl", C_inv, C_inv)
        I_Cinv = 0.5 * (np.einsum("ik,jl->ijkl", C_inv, C_inv) + np.einsum("il,jk->ijkl", C_inv, C_inv))

        # Volumetric contribution
        C4_vol = K_bulk * C_inv_outer - 2.0 * K_bulk * np.log(J) * I_Cinv

        # Isochoric contribution
        C_inv_I = np.einsum("ij,kl->ijkl", C_inv, I3) + np.einsum("ij,kl->ijkl", I3, C_inv)
        C4_iso = (
            -(2.0 / 3.0) * factor * C_inv_I
            + (2.0 / 9.0) * factor * I1 * C_inv_outer
            + (2.0 / 3.0) * factor * I1 * I_Cinv
        )

        C4 = C4_vol + C4_iso

        # 3. Convert 4th-Order Tensor to 6x6 Voigt Notation Matrix using VOIGT_MAP_3D
        C_voigt = np.zeros((6, 6), dtype=np.float64)
        for a, (i, j) in VOIGT_MAP_3D.items():
            for b, (k, l) in VOIGT_MAP_3D.items():
                C_voigt[a, b] = C4[i, j, k, l]

        return C_voigt, S

    def compute_batch_stresses_and_tangents(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorized ``compute_stress_and_tangent`` for p deformation gradients.

        Acceleration: the tangent is formed directly in the 36 Voigt entries
        instead of the 81 entries of the 4th-order tensor. With c = C^-1 in Voigt
        order and d = (1, 1, 1, 0, 0, 0):

            C_ab = [K + (2/9) f I1] c_a c_b
                   + [(2/3) f I1 - 2 K ln J] I_ab - (2/3) f (c_a d_b + d_a c_b),
            f = mu J^(-2/3),  I_ab = (c_ik c_jl + c_il c_jk)/2,  a = (i,j), b = (k,l).

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray, optional
            Ignored (no history variables).

        Returns:
        --------
        C_voigt : np.ndarray of shape (p, 6, 6)
        S : np.ndarray of shape (p, 3, 3)
        """
        F = np.asarray(deformation_gradients, dtype=np.float64)
        J = self._compute_batch_jacobians(F)
        C = F.transpose(0, 2, 1) @ F
        C_inv = np.linalg.inv(C)
        I1 = np.trace(C, axis1=1, axis2=2)[:, None, None]
        mu = self._parameters.shear_modulus
        K_bulk = self._parameters.bulk_modulus
        factor = mu * (J ** (-2.0 / 3.0))[:, None, None]
        lnJ = np.log(J)[:, None, None]

        S = factor * (np.identity(3) - I1 * C_inv / 3.0) + K_bulk * lnJ * C_inv

        c = C_inv[:, _VOIGT_I, _VOIGT_J]
        d = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        i, j, k, l = _VOIGT_I[:, None], _VOIGT_J[:, None], _VOIGT_I[None], _VOIGT_J[None]
        I_Cinv = 0.5 * (C_inv[:, i, k] * C_inv[:, j, l] + C_inv[:, i, l] * C_inv[:, j, k])
        c_outer = c[:, :, None] * c[:, None, :]
        c_d = c[:, :, None] * d
        C_voigt = (
            (K_bulk + (2.0 / 9.0) * factor * I1) * c_outer
            + ((2.0 / 3.0) * factor * I1 - 2.0 * K_bulk * lnJ) * I_Cinv
            - (2.0 / 3.0) * factor * (c_d + c_d.transpose(0, 2, 1))
        )
        return C_voigt, S

    def compute_batch_stresses(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Vectorized second Piola-Kirchhoff stresses (p, 3, 3):

            S = mu J^(-2/3) (I - I1/3 C^-1) + K ln(J) C^-1,   C = F^T F,  I1 = tr C

        ``elem_indices`` is ignored (no history variables).
        """
        F = np.asarray(deformation_gradients, dtype=np.float64)
        J = self._compute_batch_jacobians(F)[:, None, None]
        C = F.transpose(0, 2, 1) @ F
        C_inv = np.linalg.inv(C)
        I1 = np.trace(C, axis1=1, axis2=2)[:, None, None]
        factor = self._parameters.shear_modulus * J ** (-2.0 / 3.0)
        return factor * (np.identity(3) - I1 * C_inv / 3.0) + self._parameters.bulk_modulus * np.log(J) * C_inv

    def compute_batch_strain_energies(self, deformation_gradients: np.ndarray) -> np.ndarray:
        """Vectorized ``compute_strain_energy``: Psi (p,) [F/L^2]."""
        F = np.asarray(deformation_gradients, dtype=np.float64)
        J = self._compute_batch_jacobians(F)
        I1 = np.einsum("eij,eij->e", F, F)
        mu = self._parameters.shear_modulus
        return 0.5 * mu * (J ** (-2.0 / 3.0) * I1 - 3.0) + 0.5 * self._parameters.bulk_modulus * np.log(J) ** 2

    @staticmethod
    def _compute_batch_jacobians(F: np.ndarray) -> np.ndarray:
        """det(F) (p,); raises ValueError if any is not positive."""
        J = np.linalg.det(F)
        if np.any(J <= 0.0):
            raise ValueError(f"Element inversion detected: det(F) = {J.min():.4e} <= 0.")
        return J
