"""Smoothed Coulomb friction functions.

Contact v2, Phase 1 (see ``.agents/contracts/contact_v2.md`` §1.6). Phase 1
provides only the scalar smoothing; the lagged friction potential that uses it
is built in Phase 2.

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
