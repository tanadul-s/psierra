"""Distance-query skipping in ``ObstacleContact.update_candidates``.

The candidate set must be identical to the one from a full distance query at
every state of a motion history (surface motion, rigid obstacle motion, swept
steps), and vertices far from the obstacle must not be queried again.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from psierra.contact import (
    CapsuleObstacle,
    ContactSurface,
    CylinderObstacle,
    MeshObstacle,
    Obstacle,
    ObstacleContact,
    PlaneObstacle,
    SphereObstacle,
)
from psierra.contact.obstacle import ObstacleDistance

E_REF = 2500.0
CUBE_V = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
CUBE_F = np.array(
    [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4]]
    + [[1, 5, 7], [1, 7, 3]]
)


def _obstacle(name: str) -> Obstacle:
    match name:
        case "plane":
            return PlaneObstacle([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
        case "sphere":
            return SphereObstacle([0.0, 0.0, 0.0], 1.0)
        case "capsule":
            return CapsuleObstacle([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], 1.0)
        case "cylinder":
            return CylinderObstacle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, height=2.0)
        case "closed_mesh":
            return MeshObstacle(CUBE_V, CUBE_F)
        case "open_mesh":
            return MeshObstacle(CUBE_V[[1, 3, 5, 7]], [[0, 2, 3], [0, 3, 1]])
    raise ValueError(name)


NAMES = ["plane", "sphere", "capsule", "cylinder", "closed_mesh", "open_mesh"]


def _sheet(n: int = 15, width: float = 6.0) -> ContactSurface:
    """Flat n × n vertex sheet above the obstacles (top at z ≈ 1)."""
    t = np.linspace(-0.5 * width, 0.5 * width, n)
    gx, gy = np.meshgrid(t, t, indexing="ij")
    X = np.column_stack([gx.ravel(), gy.ravel(), np.full(n * n, 1.3)])
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return ContactSurface.from_arrays(X, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]))


def _contact(surface: ContactSurface, obstacles: list[Obstacle], potential: str) -> ObstacleContact:
    n_dofs = 3 * len(surface.reference_positions)
    return ObstacleContact(surface, obstacles, youngs_modulus=E_REF, n_dofs=n_dofs, potential=potential)


def _full_query_candidates(oc: ObstacleContact, ob: Obstacle, x: np.ndarray, dx: np.ndarray | None) -> np.ndarray:
    phi = ob.compute_signed_distance(x).value
    if oc.potential == "barrier" and isinstance(ob, MeshObstacle) and not ob.is_closed:
        phi = np.abs(phi)
    reach = 0.0 if dx is None else np.linalg.norm(dx, axis=1)
    return np.flatnonzero(phi - reach < (oc.activation_distance if oc.potential == "barrier" else 0.0))


def _random_rotation(rng: np.random.Generator, angle: float) -> np.ndarray:
    axis = rng.standard_normal(3)
    return Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("potential", ["barrier", "penalty"])
@pytest.mark.parametrize("swept", [False, True])
def test_candidates_equal_full_query_along_motion(name: str, potential: str, swept: bool) -> None:
    """Surface and obstacle move together with small steps and occasional jumps."""
    rng = np.random.default_rng(3)
    ob, surface = _obstacle(name), _sheet()
    oc = _contact(surface, [ob], potential)
    X = surface.reference_positions
    R, t = np.eye(3), np.zeros(3)
    total = 0
    for step in range(60):
        x = X + [0.0, 0.0, 0.6 * np.sin(0.4 * step) - 0.3] + 0.02 * rng.standard_normal(X.shape)
        jump = 8.0 if step % 10 == 9 else 1.0
        t = 0.9 * t + 0.05 * jump * rng.standard_normal(3)
        R = _random_rotation(rng, 0.05 * jump) @ R
        ob.set_pose(t, R)
        dx = 0.2 * rng.standard_normal(X.shape) if swept else None
        oc.update_candidates(x, dx)
        expected = _full_query_candidates(oc, ob, x, dx)
        np.testing.assert_array_equal(oc._candidates[0], expected)
        total += len(expected)
    assert 0 < total < 60 * len(X), "the history must contain both active and inactive vertices"


def test_obstacles_keep_separate_histories() -> None:
    rng = np.random.default_rng(7)
    obs = [SphereObstacle([-2.0, 0.0, 0.0], 1.0), SphereObstacle([2.0, 0.0, 0.0], 1.2)]
    surface = _sheet()
    oc = _contact(surface, obs, "penalty")
    hits = np.zeros(2, dtype=int)
    for step in range(40):
        obs[step % 2].set_pose(0.5 * rng.standard_normal(3))
        x = surface.reference_positions - [0.0, 0.0, 0.5]
        oc.update_candidates(x)
        for k, ob in enumerate(obs):
            expected = _full_query_candidates(oc, ob, x, None)
            np.testing.assert_array_equal(oc._candidates[k], expected)
            hits[k] += len(expected)
    assert np.all(hits > 0)


class _CountingSphere(SphereObstacle):
    """Sphere that records how many points each distance query evaluates."""

    def __init__(self, radius: float) -> None:
        super().__init__([0.0, 0.0, 0.0], radius)
        self.counts: list[int] = []

    def compute_signed_distance(self, points: np.ndarray) -> ObstacleDistance:
        self.counts.append(len(points))
        return super().compute_signed_distance(points)


def test_far_vertices_are_not_queried_again() -> None:
    ob, surface = _CountingSphere(1.0), _sheet()
    oc = _contact(surface, [ob], "penalty")
    n = len(surface.reference_positions)
    x = surface.reference_positions - [0.0, 0.0, 0.5]  # cap of the sphere penetrates the sheet
    oc.update_candidates(x)
    assert ob.counts == [n]
    n_active = oc.n_candidates
    assert 0 < n_active < n // 4

    ob.counts.clear()
    oc.update_candidates(x)  # same state: only the penetrating vertices
    assert sum(ob.counts) == n_active

    ob.counts.clear()
    for k in range(20):
        ob.set_pose([0.005 * k, 0.0, 0.0])
        oc.update_candidates(x + [0.0, 0.0, 0.002 * k])
    assert max(ob.counts) < n // 4


def test_rigid_motion_of_body_and_obstacle_needs_no_query_of_far_vertices() -> None:
    """Moving the surface and the obstacle together leaves y unchanged, so no far vertex is queried."""
    ob, surface = _CountingSphere(1.0), _sheet()
    oc = _contact(surface, [ob], "penalty")
    x = surface.reference_positions - [0.0, 0.0, 0.5]
    oc.update_candidates(x)
    n_active = oc.n_candidates
    ob.counts.clear()
    R, t = _random_rotation(np.random.default_rng(1), 1.1), np.array([30.0, -5.0, 12.0])
    ob.set_pose(t, R)
    oc.update_candidates(x @ R.T + t)
    assert ob.counts == [n_active]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_positions_are_still_rejected(bad: float) -> None:
    surface = _sheet()
    oc = _contact(surface, [SphereObstacle([0.0, 0.0, 0.0], 1.0)], "penalty")
    x = surface.reference_positions.copy()
    oc.update_candidates(x)
    x[0, 0] = bad
    with pytest.raises(ValueError):
        oc.update_candidates(x)
