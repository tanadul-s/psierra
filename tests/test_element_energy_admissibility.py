"""Strain energy and internal force reject the same inadmissible states (det F <= 0).

Regression: with a material that has no inversion check of its own (Hookean /
SVK), Tet4TotalLagrangian.compute_strain_energy returned a finite value for an
inverted element while the internal force raised. The energy line search of
IncrementalPotentialSolver then accepted an inverted iterate and the next
gradient evaluation failed (0401 --all crashed on the SVK case).
"""

from __future__ import annotations

import numpy as np
import pytest

from psierra.element import (
    Tet4TotalLagrangian,
    Tet4UpdatedLagrangian,
    Tet10TotalLagrangian,
    Tet10UpdatedLagrangian,
)
from psierra.material import Hookean, IsotropicElasticParameters

TET4 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
# Tet10 node order: 4 vertices, then mid-edges (0-1, 1-2, 2-0, 0-3, 1-3, 2-3).
TET10 = np.vstack(
    [
        TET4,
        0.5 * (TET4[0] + TET4[1]),
        0.5 * (TET4[1] + TET4[2]),
        0.5 * (TET4[2] + TET4[0]),
        0.5 * (TET4[0] + TET4[3]),
        0.5 * (TET4[1] + TET4[3]),
        0.5 * (TET4[2] + TET4[3]),
    ]
)


def _material() -> Hookean:
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=21000.0, poissons_ratio=0.35, mass_density=1100e-6)
    return Hookean(p)


def _inverted_displacement(X: np.ndarray) -> np.ndarray:
    """u such that x = X + u is X mirrored through z = 0 (det F = -1)."""
    u = np.zeros_like(X)
    u[:, 2] = -2.0 * X[:, 2]
    return u


@pytest.mark.parametrize(
    ("element_cls", "X"),
    [
        (Tet4TotalLagrangian, TET4),
        (Tet4UpdatedLagrangian, TET4),
        (Tet10UpdatedLagrangian, TET10),
    ],
)
def test_energy_raises_where_force_raises(element_cls: type, X: np.ndarray) -> None:
    element = element_cls(_material())
    u = _inverted_displacement(X)
    with pytest.raises(ValueError, match="inversion"):
        element.compute_nonlinear_force_and_tangent_stiffness(X, u)
    with pytest.raises(ValueError, match="inversion"):
        element.compute_strain_energy(X, u)


@pytest.mark.parametrize(
    ("element_cls", "X"),
    [
        (Tet4TotalLagrangian, TET4),
        (Tet4UpdatedLagrangian, TET4),
        (Tet10TotalLagrangian, TET10),
        (Tet10UpdatedLagrangian, TET10),
    ],
)
def test_energy_finite_for_admissible_state(element_cls: type, X: np.ndarray) -> None:
    element = element_cls(_material())
    rng = np.random.default_rng(0)
    u = 0.05 * rng.standard_normal(X.shape)
    energy = element.compute_strain_energy(X, u)
    assert np.isfinite(energy) and energy > 0.0
