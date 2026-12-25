"""
Reduced rigid-obstacle contact for (hyper-)reduced models (contact contract §3.5).

The surface of the full-order body is reconstructed from the reduced
coordinates and the full-order penalty obstacle potential is evaluated on it:

    x_s(u_r) = X_s + Φ_s u_r + u_p,s                      surface vertex positions
                                                          (Φ_s rows zero at prescribed DOFs)
    E(x_s)   = ½ k_n Σ_i A_i ⟨−φ(x_s,i)⟩²                 penalty potential [F·L]
    f_r,c    = −Φ_sᵀ ∇E(x_s)                               reduced contact force (r,)
    K_r,c    =  Φ_sᵀ ∇²E(x_s) Φ_s                          reduced contact stiffness (r, r)

Φ_s (3 n_s × r) are the rows of the basis at the surface vertex DOFs, u_p,s the
prescribed displacements there, A_i the vertex areas, φ the obstacle signed
distance and k_n = κ̂ E_ref / h̄ (``ObstacleContact`` with
``potential="penalty"``). There are no multipliers and no contact damping.
∇²E is the PSD-projected penalty Hessian of ``ObstacleContact``, so K_r,c is
symmetric positive semi-definite (Φ_sᵀ P Φ_s with P PSD). For a curved obstacle
the projection drops the negative tangential curvature term k A (φ/ρ)(I − n nᵀ),
so K_r,c is stiffer than the exact derivative of f_r,c (strict xfail in
``tests/test_hyperreduction_reduced_contact.py``); Newton still converges, more slowly.

Only the penalty potential is supported: a barrier needs a CCD-limited line
search over the reconstructed surface, which the reduced solvers do not have.

Numerics: Φ_s is sliced once; each evaluation costs one obstacle query over
the n_s surface vertices plus O(n_a r²) for the n_a penetrating vertices
(the penalty Hessian is block-diagonal per vertex).

Where to read further:
- P. Wriggers, *Computational Contact Mechanics*, 2nd ed., §6.2 (penalty method).
- C. Farhat et al., IJNME 98 (2014) (ECSW); contact-aware cubature in
  ``psierra/hyperreduction/contact_ecsw.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from psierra.contact.model import ContactDiagnostics, ObstacleContact
from psierra.contact.surface import ContactSurface


class ReducedObstacleContact:
    """Penalty obstacle contact of a reduced model, projected on its basis.

    Args:
        model: reduced model with ``basis.basis_matrix`` (n_dofs, r), ``r``,
            ``prescribed_dofs`` and ``prescribed_values`` (e.g.
            ``HyperReducedECSWModel``).
        obstacle_contact: the full-order ``ObstacleContact`` with
            ``potential="penalty"`` (the same object used for full-order
            training solves). Its obstacles are shared, so
            ``Obstacle.set_pose`` moves them for both.

    Raises:
        ValueError: if ``obstacle_contact`` is not a penalty contact, or its DOFs
            do not fit the model.
    """

    def __init__(self, model: Any, obstacle_contact: ObstacleContact) -> None:
        if obstacle_contact.potential != "penalty":
            raise ValueError("ReducedObstacleContact supports only potential='penalty' (contract §3.5)")
        if obstacle_contact.friction is not None:
            raise ValueError("ReducedObstacleContact does not support friction")
        Phi = np.asarray(model.basis.basis_matrix)
        surface = obstacle_contact.surface
        dofs = np.asarray(surface.vertex_dofs, dtype=np.int64)  # (n_s, 3)
        if dofs.max() >= Phi.shape[0]:
            raise ValueError("Contact surface DOFs exceed the model's DOF count")
        self.model = model
        self.r = int(model.r)
        self.obstacle_contact = obstacle_contact
        self.surface_dofs = dofs
        # Prescribed DOFs take u_p and no modal part (as model.reconstruct_displacement), so their
        # basis rows are zeroed: the variations δu = Φ δu_r vanish there and f_r has no reaction work.
        u_p = np.zeros(Phi.shape[0])
        is_free = np.ones(Phi.shape[0], dtype=bool)
        prescribed = np.asarray(getattr(model, "prescribed_dofs", []), dtype=np.int64)
        if prescribed.size:
            u_p[prescribed] = np.asarray(model.prescribed_values, dtype=np.float64)
            is_free[prescribed] = False
        rows = dofs.ravel()
        self.Phi_s = np.ascontiguousarray(Phi[rows, :] * is_free[rows, None])  # (3 n_s, r)
        self.u_p_s = u_p[rows]
        self.reference_positions = np.asarray(surface.reference_positions, dtype=np.float64)

        # Compact copy of the contact on local numbering (rows 0..n_s-1, DOFs 3i+k)
        # with the same surface, obstacles and penalty stiffness k_n.
        compact = ContactSurface.from_arrays(self.reference_positions, surface.faces)
        self._local = ObstacleContact(
            compact,
            obstacle_contact.obstacles,
            youngs_modulus=obstacle_contact.stiffness * compact.mean_edge_length,  # k_n = E_ref / h̄ with κ̂ = 1
            n_dofs=3 * compact.n_vertices,
            potential="penalty",
        )
        if not np.isclose(self._local.stiffness, obstacle_contact.stiffness, rtol=1e-12):
            raise RuntimeError("Compact contact copy does not reproduce the penalty stiffness")

    # ------------------------------------------------------------------ evaluation

    def reconstruct_surface_positions(self, u_r: np.ndarray) -> np.ndarray:
        """Current surface vertex positions x_s (n_s, 3) [L]."""
        factor = getattr(self.model, "prescribed_factor", 1.0)  # ramped by the static and quasi-static solvers
        u = self.Phi_s @ np.asarray(u_r, dtype=np.float64).ravel() + factor * self.u_p_s
        return self.reference_positions + u.reshape(-1, 3)

    def compute_reduced_forces_and_stiffness(
        self, u_r: np.ndarray, v_r: np.ndarray | None = None, a1: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduced contact force f_r,c = −Φ_sᵀ∇E (r,) and stiffness K_r,c = Φ_sᵀ∇²EΦ_s (r, r).

        ``v_r`` and ``a1`` are accepted for the reduced solvers' interface and
        ignored (no contact damping).
        """
        x = self.reconstruct_surface_positions(u_r)
        self._local.update_candidates(x)
        g = self._local.compute_gradient(x)
        H = self._local.compute_hessian(x)
        f_r = -(self.Phi_s.T @ g)
        active = np.unique(H.nonzero()[0])
        if active.size == 0:
            return f_r, np.zeros((self.r, self.r))
        P = self.Phi_s[active]
        K_r = P.T @ (H[active][:, active] @ P)
        return f_r, 0.5 * (K_r + K_r.T)

    def compute_stiffness_bound(self) -> np.ndarray:
        """Upper bound K̄ = k_n Σ_i A_i Φ_iᵀ Φ_i (r, r) of the reduced penalty stiffness.

        With every vertex in contact the penalty Hessian per vertex is
        k_n A_i ∇φ∇φᵀ (+ k_n A_i ⟨−φ⟩∇²φ, neglected here), and ∇φ∇φᵀ ≤ I because
        |∇φ| = 1. Used for the fictitious mass of explicit dynamic relaxation.
        """
        k = self._local.stiffness
        A = np.repeat(np.asarray(self._local.surface.vertex_areas, dtype=np.float64), 3)
        return k * (self.Phi_s.T @ (A[:, None] * self.Phi_s))

    def compute_surface_forces(self, u_r: np.ndarray) -> np.ndarray:
        """Contact force on each surface vertex (n_s, 3) [F], for output."""
        x = self.reconstruct_surface_positions(u_r)
        self._local.update_candidates(x)
        return -self._local.compute_gradient(x).reshape(-1, 3)

    def compute_diagnostics(self, u_r: np.ndarray) -> ContactDiagnostics:
        """``ContactDiagnostics`` (active vertices, penetration, energy, normal force) at u_r."""
        x = self.reconstruct_surface_positions(u_r)
        self._local.update_candidates(x)
        return self._local.compute_diagnostics(x)


__all__ = ["ReducedObstacleContact"]
