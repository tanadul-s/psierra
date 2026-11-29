"""Smooth log-barrier on squared distance.

Contact v2, Phase 1 (see ``.agents/contracts/contact_v2.md`` §1.3).

With squared distance s [L^2] and activation ŝ = d̂^2:

    b(s)   = -(s - ŝ)^2 ln(s / ŝ)                          for 0 < s < ŝ, else 0   [L^4]
    b'(s)  = -2 (s - ŝ) ln(s / ŝ) - (s - ŝ)^2 / s                                  [L^2]
    b''(s) = -2 ln(s / ŝ) - 4 (s - ŝ) / s + (s - ŝ)^2 / s^2                         [-]

b, b', b'' all vanish at s = ŝ (C^2 activation) and b → +inf as s → 0+, so
along a *continuous* path the energy stays finite only while s > 0. The barrier
alone does not prevent a *discrete* step from jumping over s = 0 (tunnelling);
that requires the continuous-collision step bound of contract §1.5
(``contact/ccd.py``: every step is limited to α from ``compute_max_step``,
tested in ``tests/test_contact_v2_ccd.py``).

The pair energy is assembled by the chain rule from the squared-distance
derivatives of ``psierra.contact.distance``:

    e(q)        = b(s(q))
    grad e      = b'(s) grad s
    Hess e      = b''(s) grad s grad s^T + b'(s) Hess s

Reference: Li et al. (2020), *Incremental Potential Contact*, ACM TOG 39(4), §4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalarDerivatives:
    """Values of a scalar function f(s) and its first two derivatives at N points."""

    value: np.ndarray
    first: np.ndarray
    second: np.ndarray


@dataclass(frozen=True)
class PairEnergy:
    """Energy of N primitive pairs and its derivatives w.r.t. the 12 local DOFs."""

    value: np.ndarray  # (N,)
    gradient: np.ndarray  # (N, 12)
    hessian: np.ndarray  # (N, 12, 12)


class BarrierPotential:
    """Log-barrier b(s) on squared distance with activation distance d̂.

    Args:
        activation_distance: d̂ > 0 [L]. Pairs with distance >= d̂ have zero energy.
    """

    def __init__(self, activation_distance: float) -> None:
        if not np.isfinite(activation_distance) or activation_distance <= 0.0:
            raise ValueError(f"activation_distance must be finite and positive, got {activation_distance}")
        self.activation_distance = float(activation_distance)
        self.activation_squared = self.activation_distance**2

    def compute(self, squared_distance: np.ndarray) -> ScalarDerivatives:
        """Evaluate b, b', b'' at squared distances s (array of any shape).

        Raises:
            ValueError: if any s <= 0 (intersecting or touching primitives).
        """
        s = np.asarray(squared_distance, dtype=np.float64)
        if np.any(~np.isfinite(s)) or np.any(s <= 0.0):
            raise ValueError("Barrier requires strictly positive, finite squared distances")
        s_hat = self.activation_squared
        active = s < s_hat
        value = np.zeros_like(s)
        first = np.zeros_like(s)
        second = np.zeros_like(s)
        sa = s[active]
        delta = sa - s_hat
        log_ratio = np.log(sa / s_hat)
        value[active] = -(delta**2) * log_ratio
        first[active] = -2.0 * delta * log_ratio - delta**2 / sa
        second[active] = -2.0 * log_ratio - 4.0 * delta / sa + delta**2 / sa**2
        return ScalarDerivatives(value, first, second)

    def compute_pair_energy(
        self, squared_distance: np.ndarray, gradient: np.ndarray, hessian: np.ndarray
    ) -> PairEnergy:
        """Barrier energy of N pairs from their squared-distance derivatives.

        Args:
            squared_distance: (N,) s [L^2].
            gradient: (N, 12) ds/dq [L].
            hessian: (N, 12, 12) d^2 s/dq^2 [-].

        Returns:
            ``PairEnergy`` with value [L^4], gradient [L^3], Hessian [L^2]
            (unscaled: the contact model multiplies by κ A / d̂^2).
        """
        b = self.compute(squared_distance)
        return ScalarChainRule.compose(b, gradient, hessian)


class ScalarChainRule:
    """Chain and product rules for pair energies built from scalar functions."""

    @staticmethod
    def compose(f: ScalarDerivatives, gradient: np.ndarray, hessian: np.ndarray) -> PairEnergy:
        """Derivatives of e(q) = f(s(q)): grad = f' grad s, Hess = f'' grad s grad s^T + f' Hess s."""
        g = np.asarray(gradient, dtype=np.float64)
        H = np.asarray(hessian, dtype=np.float64)
        value = f.value
        grad = f.first[:, None] * g
        hess = f.second[:, None, None] * np.einsum("nk,nl->nkl", g, g) + f.first[:, None, None] * H
        return PairEnergy(value, grad, hess)

    @staticmethod
    def multiply(left: PairEnergy, right: PairEnergy) -> PairEnergy:
        """Derivatives of the product e = l r (used for mollified edge–edge energy m · b)."""
        value = left.value * right.value
        grad = left.gradient * right.value[:, None] + right.gradient * left.value[:, None]
        hess = (
            left.hessian * right.value[:, None, None]
            + right.hessian * left.value[:, None, None]
            + np.einsum("nk,nl->nkl", left.gradient, right.gradient)
            + np.einsum("nk,nl->nkl", right.gradient, left.gradient)
        )
        return PairEnergy(value, grad, hess)
