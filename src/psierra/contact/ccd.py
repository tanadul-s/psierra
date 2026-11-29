"""Continuous collision detection: largest safe step along x + t dx.

Contact v2, Phase 2 (see ``.agents/contracts/contact_v2.md`` §1.5).

For a primitive pair with distance d(t) along the linear path x + t dx, the
step bound is the largest α ∈ (0, 1] found such that

    d(t) >= g = (1 - η) d(0)   for all t ∈ [0, α]

(η = 0.9 keeps 10% of the current distance).

Method: conservative advancement with the additive-CCD Lipschitz bound of
Li et al. (2021). Remove the common translation p̄ = mean of the four vertex
steps (distance is translation invariant), p_i = dx_i - p̄, and set

    l_p = |p_0| + max(|p_1|, |p_2|, |p_3|)           (point–triangle)
    l_p = max(|p_0|, |p_1|) + max(|p_2|, |p_3|)      (edge–edge)

Every point of either primitive moves with speed <= its max |p_i| (convex
combination), and the distance is 1-Lipschitz in the positions, so

    d(t_k + τ) >= d(t_k) - l_p τ.

A second lower bound handles sliding, where l_p is large but the distance
barely changes. With n̂ the unit direction between the current closest points
(oriented from the second primitive to the first), both primitives are convex
hulls of their vertices and lie on either side of the slab between the closest
points, so for every τ >= 0 (projection onto a fixed axis)

    d(t_k + τ) >= min_{i ∈ P, j ∈ Q} n̂ · (x_i(t_k + τ) - x_j(t_k + τ)),

a minimum of functions linear in τ that equals d(t_k) at τ = 0. Its largest
safe step τ_axis = min over decreasing terms of (offset - g) / (-rate) has a
closed form; pure tangential motion gives τ_axis = ∞.

Iterate t_{k+1} = t_k + c max((d(t_k) - g)/l_p, τ_axis) with c = 0.99 < 1;
both bounds keep d >= g on each sub-interval, hence on all of [0, α]. Stop
when t reaches 1, when d(t_k) - g <= ζ (d(0) - g) (ζ = 0.05: little room
left), or after ``max_iterations`` (returning the last safe t_k). The bound
is conservative: α may be smaller than the true first time of reaching g.

Rigid obstacles use the same iteration on the distance to the obstacle, with
l_p = |dx_i|: the signed distance φ of a solid obstacle (plane, sphere, capsule,
cylinder, closed mesh) and the unsigned distance |φ| of an open mesh are
1-Lipschitz. The signed φ of an open mesh is not (its sign jumps beyond a
boundary edge), so open meshes are treated as two-sided surfaces. Convex
obstacles (sphere, capsule, cylinder) add the tangent-plane bound
φ(y) >= ∇φ(x) · (y - x) + φ(x) (the obstacle lies behind its tangent plane).
Planes use the exact closed form.

Unlike the step rule of Li et al. (2021), which guarantees d > 0 and a final
distance >= (1 - η) d(0), this variant keeps d >= (1 - η) d(0) on the whole
interval, which is what contract §1.5 requires.

Vectorization: all pairs advance together; converged pairs leave the active set.

Reference: Li, Kaufman, Jiang (2021), *Codimensional Incremental Potential
Contact*, ACM TOG 40(4), §5 (additive CCD).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from psierra.contact.distance import EdgeEdgeDistance, PointTriangleDistance
from psierra.contact.obstacle import (
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
    Obstacle,
    PlaneObstacle,
    SphereObstacle,
)


class ConservativeAdvancement:
    """Lipschitz-bounded conservative advancement shared by all CCD queries.

    Args:
        eta: fraction of the current distance that may be consumed, 0 < η < 1.
        max_iterations: iteration cap per query (the last safe step is returned).
        step_factor: c in t_{k+1} = t_k + c (d - g)/l_p, 0 < c < 1.
        stop_ratio: ζ, stop when d - g <= ζ (d(0) - g).
    """

    def __init__(
        self, eta: float = 0.9, max_iterations: int = 1000, step_factor: float = 0.99, stop_ratio: float = 0.05
    ) -> None:
        if not 0.0 < eta < 1.0:
            raise ValueError("eta must lie in (0, 1)")
        if not 0.0 < step_factor < 1.0 or not 0.0 < stop_ratio < 1.0 or max_iterations < 1:
            raise ValueError("invalid conservative advancement parameters")
        self.eta = float(eta)
        self.max_iterations = int(max_iterations)
        self.step_factor = float(step_factor)
        self.stop_ratio = float(stop_ratio)

    def compute(
        self,
        evaluate: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
        n: int,
        lipschitz: np.ndarray,
    ) -> np.ndarray:
        """Safe steps α (n,).

        Args:
            evaluate: ``evaluate(t, idx) -> (d, offsets, rates)`` for queries idx at
                times t: the distance d (len(idx),) and an optional linear lower
                bound d(t + τ) >= min_m (offsets[:, m] + τ rates[:, m]) for τ >= 0
                (offsets and rates of shape (len(idx), M), M may be 0).
            n: number of queries.
            lipschitz: (n,) l_p >= 0, |d'(t)| <= l_p [L per unit t].
        """
        lp = np.asarray(lipschitz, dtype=np.float64)
        idx_all = np.arange(n)
        d, offsets, rates = evaluate(np.zeros(n), idx_all)
        if np.any(~np.isfinite(d)) or np.any(d <= 0.0):
            raise ValueError("CCD requires strictly positive current distances (no intersection)")
        alpha = np.ones(n)
        g = (1.0 - self.eta) * d
        room0 = d - g
        t = np.zeros(n)
        tau_axis = self._axis_step(offsets, rates, g)
        active = np.flatnonzero(lp > 0.0)
        tau_axis = tau_axis[active]
        for _ in range(self.max_iterations):
            if active.size == 0:
                break
            room = d[active] - g[active]
            done_room = room <= self.stop_ratio * room0[active]
            with np.errstate(divide="ignore"):
                tau_lip = room / lp[active]
            step = self.step_factor * np.maximum(tau_lip, tau_axis)
            reaches_end = t[active] + step >= 1.0
            alpha[active[done_room]] = t[active[done_room]]
            finished = done_room | reaches_end  # reaches_end alone keeps alpha = 1
            active, step = active[~finished], step[~finished]
            if active.size == 0:
                break
            t[active] += step
            d_new, offsets, rates = evaluate(t[active], active)
            d[active] = d_new
            tau_axis = self._axis_step(offsets, rates, g[active])
        else:
            alpha[active] = t[active]
        return alpha

    @staticmethod
    def _axis_step(offsets: np.ndarray, rates: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Largest τ with min_m (offsets + τ rates) >= g (0 if already below g, ∞ if never)."""
        if offsets.shape[1] == 0:
            return np.zeros(len(g))
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = np.where(rates < 0.0, (offsets - g[:, None]) / -rates, np.inf)
        return np.maximum(tau.min(axis=1), 0.0)


class SurfaceCCD:
    """Step bound for point–triangle and edge–edge pairs (contract §1.5)."""

    def __init__(self, eta: float = 0.9, max_iterations: int = 1000) -> None:
        self.advancement = ConservativeAdvancement(eta=eta, max_iterations=max_iterations)

    @staticmethod
    def _axis_bound(
        y: np.ndarray, dy: np.ndarray, w: np.ndarray, r: np.ndarray, first: list[int], second: list[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance and separating-axis bound for pairs y (N, 4, 3) with residual r = Σ w_i y_i."""
        d = np.linalg.norm(r, axis=1)
        sigma = np.sign(w[:, first].sum(axis=1))  # +1: r points from the second primitive to the first
        n_hat = (sigma / np.where(d > 0.0, d, 1.0))[:, None] * r
        proj = np.einsum("nia,na->ni", y, n_hat)
        rate = np.einsum("nia,na->ni", dy, n_hat)
        offsets = (proj[:, first][:, :, None] - proj[:, second][:, None, :]).reshape(len(y), -1)
        rates = (rate[:, first][:, :, None] - rate[:, second][:, None, :]).reshape(len(y), -1)
        return d, offsets, rates

    def compute_point_triangle(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Safe steps for N pairs; x, dx: (N, 4, 3), rows [point, t0, t1, t2]."""
        x, dx = np.asarray(x, dtype=np.float64), np.asarray(dx, dtype=np.float64)
        if len(x) == 0:
            return np.ones(0)
        p = dx - dx.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(p, axis=2)
        lp = norms[:, 0] + norms[:, 1:].max(axis=1)

        def evaluate(t: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            y = x[idx] + t[:, None, None] * dx[idx]
            w, r = PointTriangleDistance.compute_residual(y[:, 0], y[:, 1:])
            return self._axis_bound(y, dx[idx], w, r, [0], [1, 2, 3])

        return self.advancement.compute(evaluate, len(x), lp)

    def compute_edge_edge(self, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Safe steps for N pairs; x, dx: (N, 4, 3), rows [a0, a1, b0, b1]."""
        x, dx = np.asarray(x, dtype=np.float64), np.asarray(dx, dtype=np.float64)
        if len(x) == 0:
            return np.ones(0)
        p = dx - dx.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(p, axis=2)
        lp = norms[:, :2].max(axis=1) + norms[:, 2:].max(axis=1)

        def evaluate(t: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            y = x[idx] + t[:, None, None] * dx[idx]
            w, r = EdgeEdgeDistance.compute_residual(y[:, :2], y[:, 2:])
            return self._axis_bound(y, dx[idx], w, r, [0, 1], [2, 3])

        return self.advancement.compute(evaluate, len(x), lp)


class ObstacleCCD:
    """Step bound for vertices against a rigid obstacle (signed distance φ > 0)."""

    def __init__(self, eta: float = 0.9, max_iterations: int = 1000) -> None:
        self.advancement = ConservativeAdvancement(eta=eta, max_iterations=max_iterations)

    @staticmethod
    def is_two_sided(obstacle: Obstacle) -> bool:
        """Open meshes are two-sided: contact acts on |φ| from either side."""
        return isinstance(obstacle, MeshObstacle) and not obstacle.is_closed

    def compute(self, obstacle: Obstacle, x: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Safe steps (N,) for vertices x (N, 3) moving by dx (N, 3).

        Keeps φ >= (1 − η) φ(0) (solid obstacles) or |φ| >= (1 − η) |φ(0)|
        (open meshes) on [0, α].
        """
        x, dx = np.asarray(x, dtype=np.float64), np.asarray(dx, dtype=np.float64)
        if len(x) == 0:
            return np.ones(0)
        phi0 = obstacle.compute_signed_distance(x).value
        if self.is_two_sided(obstacle):
            if np.any(phi0 == 0.0):
                raise ValueError("Obstacle CCD requires nonzero distance to an open mesh (no contact)")

            def unsigned(t: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                d = np.abs(obstacle.compute_signed_distance(x[idx] + t[:, None] * dx[idx]).value)
                return d, np.zeros((len(idx), 0)), np.zeros((len(idx), 0))

            return self.advancement.compute(unsigned, len(x), np.linalg.norm(dx, axis=1))
        if np.any(phi0 <= 0.0):
            raise ValueError("Obstacle CCD requires positive signed distances (no penetration)")
        if isinstance(obstacle, PlaneObstacle):
            # φ(t) = φ0 + t n.dx exactly: largest t with φ >= (1 - η) φ0.
            n = obstacle.compute_signed_distance(x).gradient
            rate = np.einsum("na,na->n", n, dx)
            alpha = np.ones(len(x))
            approaching = rate < 0.0
            alpha[approaching] = np.minimum(1.0, self.advancement.eta * phi0[approaching] / -rate[approaching])
            return alpha

        convex = isinstance(obstacle, (SphereObstacle, CapsuleObstacle, CylinderObstacle))

        def evaluate(t: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            res = obstacle.compute_signed_distance(x[idx] + t[:, None] * dx[idx])
            if not convex:
                return res.value, np.zeros((len(idx), 0)), np.zeros((len(idx), 0))
            # Convex obstacle: φ(y + τ dx) >= φ(y) + τ ∇φ(y) · dx (tangent plane).
            return res.value, res.value[:, None], np.einsum("na,na->n", res.gradient, dx[idx])[:, None]

        return self.advancement.compute(evaluate, len(x), np.linalg.norm(dx, axis=1))
