"""Smoothed Coulomb friction functions.

Contact (see ``.claude/memory/contracts/contact.md`` §1.6): scalar smoothing
(Phase 1) and the lagged friction potential ``LaggedFriction`` (Phase 3).

The friction potential of one contact pair with lagged normal force λ [F],
tangential slip magnitude y = ||T^T (x - x^n)|| [L] and smoothing ε_u [L] is

    E_f = μ λ f0(y)

    f0(y) = -y^3 / (3 ε_u^2) + y^2 / ε_u + ε_u / 3    for y < ε_u,   f0 = y otherwise   [L]
    f1(y) = f0'(y) = -y^2 / ε_u^2 + 2 y / ε_u           for y < ε_u,   f1 = 1 otherwise   [-]
    f2(y) = f1'(y) = -2 y / ε_u^2 + 2 / ε_u             for y < ε_u,   f2 = 0 otherwise   [1/L]

f0 is C^2 at y = ε_u. The friction force magnitude is μ λ f1(y): it grows
smoothly from zero (static regime, approximating stick) to the Coulomb limit
μ λ once the slip exceeds ε_u. The gradient direction needs f1(y)/y, which is
finite at y = 0:

    f1(y) / y = -y / ε_u^2 + 2 / ε_u   for y < ε_u,   1 / y otherwise.

Reference: Li et al. (2020), *Incremental Potential Contact*, ACM TOG 39(4), §5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as spsp


@dataclass(frozen=True)
class FrictionSmoothingValue:
    """f0, f1, f2 and f1(y)/y at N slip magnitudes."""

    f0: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    f1_over_y: np.ndarray


class SmoothedCoulomb:
    """C^2 smoothing of the Coulomb friction law.

    Args:
        smoothing_distance: ε_u > 0 [L], slip at which the full Coulomb force is reached.
    """

    def __init__(self, smoothing_distance: float) -> None:
        if not np.isfinite(smoothing_distance) or smoothing_distance <= 0.0:
            raise ValueError(f"smoothing_distance must be finite and positive, got {smoothing_distance}")
        self.smoothing_distance = float(smoothing_distance)

    def compute(self, slip: np.ndarray) -> FrictionSmoothingValue:
        """Evaluate f0, f1, f2, f1/y at slip magnitudes y >= 0 (any shape)."""
        y = np.asarray(slip, dtype=np.float64)
        if np.any(~np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError("slip magnitudes must be finite and nonnegative")
        eps = self.smoothing_distance
        smooth = y < eps
        f0 = np.where(smooth, -(y**3) / (3.0 * eps**2) + y**2 / eps + eps / 3.0, y)
        f1 = np.where(smooth, -(y**2) / eps**2 + 2.0 * y / eps, 1.0)
        f2 = np.where(smooth, -2.0 * y / eps**2 + 2.0 / eps, 0.0)
        with np.errstate(divide="ignore"):
            f1_over_y = np.where(smooth, -y / eps**2 + 2.0 / eps, 1.0 / np.where(smooth, 1.0, y))
        return FrictionSmoothingValue(f0, f1, f2, f1_over_y)


@dataclass(frozen=True)
class LaggedFrictionTerms:
    """Frozen (lagged) data of N friction terms with k vertices each.

    Attributes:
        rows: (N, k) rows of the global coordinate array x.
        dofs: (N, 3k) global DOFs of those vertices.
        weights: (N, k) closest-point weights w (r = Σ_i w_i x_i is the
            separation vector of the two closest points).
        projector: (N, 3, 3) tangent projector P = I − n nᵀ, n = r/|r| lagged.
        normal_force: (N,) lagged normal force λ [F] (signed: correction terms
            of the improved max approximator are negative).
        anchor: (N, 3) r at the start of the step, Σ_i w_i x_i^n [L].
    """

    rows: np.ndarray
    dofs: np.ndarray
    weights: np.ndarray
    projector: np.ndarray
    normal_force: np.ndarray
    anchor: np.ndarray


class LaggedFriction:
    """Lagged smoothed Coulomb friction potential (contract §1.6).

        E_f(x) = μ Σ_k λ_k f0(y_k),   y_k = |u_k|,   u_k = P_k (Σ_i w_ki x_i − r_k^n)

    With λ, P, w frozen, u_k is linear in x and

        ∇_{x_i} E_f   = μ λ_k (f1/y) w_ki u_k
        ∇²_{x_i x_j}  = w_ki w_kj B_k,   B_k = μ λ_k [ (f1/y) P_k + c u_k u_kᵀ ],
        c = (f2 − f1/y) / y²   (= −1/(ε_u² y) for y < ε_u, −1/y³ otherwise; u uᵀ c → 0 as y → 0).

    The term Hessian is (w wᵀ) ⊗ B_k and w wᵀ is PSD of rank one, so projecting
    the 3×3 B_k to PSD projects the whole term (one 3×3 eigendecomposition per
    term instead of a 3k×3k one).

    Stick creep (inherent to the smoothing, accepted 2026-11-29): the slip is
    measured from the anchor at the start of each step, so a contact that should
    stick under a tangential load ratio r = |f_t| / (μ λ) < 1 still slips y with
    f1(y) = r in every step, i.e. creeps by f1⁻¹(r) · ε_u per step
    (f1⁻¹(r) = 1 − sqrt(1 − r); e.g. 0.48 ε_u at r = 0.73). Reduce ε_u for
    tighter stick, at the cost of a stiffer Newton problem. In dynamics
    ε_u = ε_v Δt (slip-rate threshold ε_v, set through the contacts'
    ``set_time_step``), so the creep velocity is f1⁻¹(r) ε_v.

    Args:
        coefficient: μ >= 0.
        smoothing_distance: ε_u > 0 [L].
    """

    def __init__(self, coefficient: float, smoothing_distance: float) -> None:
        if not np.isfinite(coefficient) or coefficient < 0.0:
            raise ValueError("friction coefficient must be finite and nonnegative")
        self.coefficient = float(coefficient)
        self.smoothing = SmoothedCoulomb(smoothing_distance)
        self.terms: list[LaggedFrictionTerms] = []

    def _evaluate(
        self, x: np.ndarray
    ) -> list[tuple[LaggedFrictionTerms, np.ndarray, np.ndarray, FrictionSmoothingValue]]:
        out = []
        for t in self.terms:
            if len(t.normal_force) == 0:
                continue
            r = np.einsum("nk,nka->na", t.weights, x[t.rows])
            u = np.einsum("nab,nb->na", t.projector, r - t.anchor)
            y = np.linalg.norm(u, axis=1)
            out.append((t, u, y, self.smoothing.compute(y)))
        return out

    def compute_energy(self, x: np.ndarray) -> float:
        """E_f [F·L]."""
        return float(sum((self.coefficient * t.normal_force * f.f0).sum() for t, _, _, f in self._evaluate(x)))

    def compute_gradient(self, x: np.ndarray, n_dofs: int) -> np.ndarray:
        """∇E_f (n_dofs,) [F]."""
        g = np.zeros(n_dofs)
        for t, u, _, f in self._evaluate(x):
            scale = self.coefficient * t.normal_force * f.f1_over_y  # (N,)
            local = scale[:, None, None] * t.weights[:, :, None] * u[:, None, :]  # (N, k, 3)
            np.add.at(g, t.dofs.ravel(), local.ravel())
        return g

    def compute_hessian(self, x: np.ndarray, n_dofs: int, project: bool = True) -> spsp.csr_matrix:
        """∇²E_f (n_dofs, n_dofs) [F/L]; each 3×3 block B_k PSD-projected unless ``project=False``."""
        eps = self.smoothing.smoothing_distance
        rows, cols, vals = [], [], []
        for t, u, y, f in self._evaluate(x):
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.where(y < eps, -1.0 / (eps**2 * y), -1.0 / y**3)
            c = np.where(y > 0.0, c, 0.0)
            B = (
                self.coefficient
                * t.normal_force[:, None, None]
                * (f.f1_over_y[:, None, None] * t.projector + c[:, None, None] * np.einsum("na,nb->nab", u, u))
            )
            if project:
                w, V = np.linalg.eigh(0.5 * (B + np.swapaxes(B, 1, 2)))
                B = np.einsum("nij,nj,nkj->nik", V, np.maximum(w, 0.0), V)
            k = t.weights.shape[1]
            H = np.einsum("ni,nj,nab->niajb", t.weights, t.weights, B).reshape(-1, 3 * k, 3 * k)
            rows.append(np.repeat(t.dofs, 3 * k, axis=1).ravel())
            cols.append(np.tile(t.dofs, (1, 3 * k)).ravel())
            vals.append(H.ravel())
        if not vals:
            return spsp.csr_matrix((n_dofs, n_dofs))
        H = spsp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_dofs, n_dofs)
        )
        return H.tocsr()

    def compute_force_magnitude(self, x: np.ndarray) -> float:
        """Σ_k μ |λ_k| f1(y_k) [F]."""
        return float(sum((self.coefficient * np.abs(t.normal_force) * f.f1).sum() for t, _, _, f in self._evaluate(x)))
