from __future__ import annotations

import numpy as np

from psierra.utility.inheritance import is_batched_method_current


class Material:
    """
    Base class for all continuum mechanics material models.

    Defines the standard interface for material properties and constitutive laws.
    Subclasses override these methods for specific constitutive models (Hookean, NeoHookean, etc.).

    The ``compute_batch_*`` methods take p deformation gradients at once. Here they loop over
    the points, so they hold for every material; subclasses may override them with a vectorized
    version. A subclass whose pointwise law is no longer the one of its batched method gets the loop
    back (``__init_subclass__``), instead of using the vectorized law of its parent.
    """

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for batched, single in (
            ("compute_batch_stresses_and_tangents", "compute_stress_and_tangent"),
            ("compute_batch_stresses", "compute_stress_and_tangent"),
            ("compute_batch_strain_energies", "compute_strain_energy"),
            ("compute_batch_output_stresses", "compute_stress"),
        ):
            if not is_batched_method_current(cls, batched, (single,)):
                setattr(cls, batched, vars(Material)[batched])

    @property
    def mass_density(self) -> float:
        """Mass density of the material."""
        raise NotImplementedError("Subclasses must implement mass_density.")

    def compute_constitutive_matrix(self) -> np.ndarray:
        """
        Computes the 6x6 elasticity constitutive matrix in Voigt notation.

        Returns:
        --------
        C : np.ndarray of shape (6, 6)
        """
        raise NotImplementedError("Subclasses must implement compute_constitutive_matrix.")

    def compute_strain_energy(self, deformation_gradient: np.ndarray) -> float:
        """
        Strain energy density Psi(F) per unit reference volume [F/L^2].

        Hyperelastic materials implement it so that S = 2 dPsi/dC. Materials
        without a stored-energy function (e.g. viscoelastic) raise
        NotImplementedError; analyses then use residual-norm backtracking
        (contact contract §3.1).
        """
        raise NotImplementedError(f"{type(self).__name__} has no strain energy function.")

    def compute_stress_and_tangent(self, deformation_gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the 6x6 tangent constitutive matrix C and the 3x3 Second Piola-Kirchhoff stress S.

        Parameters:
        -----------
        deformation_gradient : np.ndarray of shape (3, 3)
            Deformation gradient tensor F.

        Returns:
        --------
        C : np.ndarray of shape (6, 6)
            Tangent elasticity matrix.
        S : np.ndarray of shape (3, 3)
            2nd Piola-Kirchhoff stress tensor.
        """
        raise NotImplementedError("Subclasses must implement compute_stress_and_tangent.")

    def compute_stress(self, deformation_gradient: np.ndarray, elem_index: int) -> np.ndarray:
        """
        Second Piola-Kirchhoff stress S of one element for post-processing; changes no state.

        Materials with history variables override it, because their
        ``compute_stress_and_tangent`` writes the trial state.

        Parameters:
        -----------
        deformation_gradient : np.ndarray of shape (3, 3)
            Deformation gradient tensor F.
        elem_index : int
            Element whose history applies. Required, so that a missing index cannot
            silently select the history of another element.

        Returns:
        --------
        S : np.ndarray of shape (3, 3)
        """
        _, S = self.compute_stress_and_tangent(deformation_gradient)
        return S

    def compute_batch_stresses_and_tangents(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        ``compute_stress_and_tangent`` for p deformation gradients.

        This default loops over the points, so it holds for every material,
        including those with history variables; materials override it with a
        vectorized version.

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray of shape (p,), optional
            Element indices, passed on when the material supports element indexing.

        Returns:
        --------
        C : np.ndarray of shape (p, 6, 6)
        S : np.ndarray of shape (p, 3, 3)
        """
        if elem_indices is not None and getattr(self, "supports_element_indexing", False):
            results = [
                self.compute_stress_and_tangent(F, elem_index=int(e))
                for F, e in zip(deformation_gradients, elem_indices, strict=True)
            ]
        else:
            results = [self.compute_stress_and_tangent(F) for F in deformation_gradients]
        return np.stack([C for C, _ in results]), np.stack([S for _, S in results])

    def compute_batch_stresses(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Second Piola-Kirchhoff stresses S (p, 3, 3) for the internal force, without the tangents.

        Unlike ``compute_stress``, which is for post-processing, it writes the trial state of
        materials with history variables, exactly as ``compute_stress_and_tangent`` does.
        This default takes S from ``compute_batch_stresses_and_tangents``.

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray of shape (p,), optional
            Element indices, passed on when the material supports element indexing.
        """
        return self.compute_batch_stresses_and_tangents(deformation_gradients, elem_indices)[1]

    def compute_batch_output_stresses(self, deformation_gradients: np.ndarray, elem_indices: np.ndarray) -> np.ndarray:
        """
        ``compute_stress`` for p deformation gradients: S (p, 3, 3) for post-processing; changes no state.

        Without an own ``compute_stress`` the material has no history, and S is that of
        ``compute_batch_stresses``. Otherwise this default loops over the points.

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray of shape (p,)
            Elements whose history applies.
        """
        if type(self).compute_stress is Material.compute_stress:
            return self.compute_batch_stresses(deformation_gradients)
        return np.stack(
            [
                self.compute_stress(F, elem_index=int(e))
                for F, e in zip(deformation_gradients, elem_indices, strict=True)
            ]
        )

    def compute_batch_strain_energies(self, deformation_gradients: np.ndarray) -> np.ndarray:
        """``compute_strain_energy`` for p deformation gradients (p, 3, 3): energy densities (p,) [F/L^2]."""
        return np.array([self.compute_strain_energy(F) for F in deformation_gradients], dtype=np.float64)
