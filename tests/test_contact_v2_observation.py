"""Phase 1 gate: ``inverse/observation.py`` after switching to ``PointTriangleDistance``.

``SensorObservationOperator.from_surface_coordinates`` finds the closest surface
point with VTK and then computes its barycentric weights with
``PointTriangleDistance.compute_closest_points``. Independent references on a
procedural tetrahedral box [0, 2] x [0, 1] x [0, 1.5]:

- closest point on the box surface for an exterior point = clip(x, lo, hi)
  (exact for a convex box), distance = |x - clip(x)|;
- barycentric weights solved directly from [t0 t1 t2; 1 1 1] w = [c; 1];
- an affine displacement field u(X) = A X + b must be observed exactly as
  A c + b (linear completeness of barycentric interpolation).
Sensors are placed off-node, above face interiors, and beyond box edges and
corners, so face, edge and vertex closest-point regions of the triangles are all used.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv

from psierra.inverse import SensorObservationOperator
from psierra.mesh import VolumetricMesh

LO = np.array([0.0, 0.0, 0.0])
HI = np.array([2.0, 1.0, 1.5])


@pytest.fixture(scope="module")
def box_mesh() -> VolumetricMesh:
    grid = pv.ImageData(dimensions=(5, 3, 4), spacing=(0.5, 0.5, 0.5)).triangulate()
    mesh = VolumetricMesh(pv.UnstructuredGrid(grid))
    np.testing.assert_allclose(mesh.nodes.min(axis=0), LO)
    np.testing.assert_allclose(mesh.nodes.max(axis=0), HI)
    return mesh


def _exterior_points(rng: np.random.Generator, n: int) -> np.ndarray:
    """Points outside the box: above faces (1 coordinate outside), beyond edges (2), corners (3)."""
    pts = []
    for k in range(n):
        n_out = 1 + k % 3
        x = rng.uniform(LO + 0.05, HI - 0.05)
        for axis in rng.choice(3, n_out, replace=False):
            gap = rng.uniform(0.01, 0.4)
            x[axis] = LO[axis] - gap if rng.integers(2) == 0 else HI[axis] + gap
        pts.append(x)
    return np.array(pts)


def _on_surface_points(rng: np.random.Generator, n: int) -> np.ndarray:
    """Points exactly on the box faces (generic positions, not mesh nodes)."""
    x = rng.uniform(LO, HI, size=(n, 3))
    axis = rng.integers(3, size=n)
    side = rng.integers(2, size=n)
    x[np.arange(n), axis] = np.where(side == 0, LO[axis], HI[axis])
    return x


def test_observation_weights_reproduce_closest_point(box_mesh: VolumetricMesh) -> None:
    rng = np.random.default_rng(91)
    P = np.vstack([_exterior_points(rng, 150), _on_surface_points(rng, 50)])
    op = SensorObservationOperator.from_surface_coordinates(box_mesh, P)
    closest_ref = np.clip(P, LO, HI)
    np.testing.assert_allclose(op.closest_points, closest_ref, atol=1e-10)
    np.testing.assert_allclose(op.projection_distances, np.linalg.norm(P - closest_ref, axis=1), atol=1e-10)

    nodes = box_mesh.nodes
    for sensor in op.sensors:
        w = np.asarray(sensor.weights)
        verts = nodes[list(sensor.node_indices)]
        assert np.all(w >= 0.0) and abs(w.sum() - 1.0) < 1e-14
        np.testing.assert_allclose(w @ verts, sensor.closest_point, atol=1e-12)
        # Independent barycentric solve on the triangle (unique for a nondegenerate triangle).
        A = np.vstack([verts.T, np.ones(3)])
        w_ref, *_ = np.linalg.lstsq(A, np.append(sensor.closest_point, 1.0), rcond=None)
        np.testing.assert_allclose(w, w_ref, atol=1e-9)

    # Edge and vertex regions of the triangle must actually be used (some zero weights).
    W = np.array([s.weights for s in op.sensors])
    n_zero = np.sum(W <= 1e-14, axis=1)
    assert np.sum(n_zero == 0) >= 20 and np.sum(n_zero == 1) >= 5 and np.sum(n_zero == 2) >= 5


def test_observation_affine_field_is_exact(box_mesh: VolumetricMesh) -> None:
    rng = np.random.default_rng(92)
    P = np.vstack([_exterior_points(rng, 100), _on_surface_points(rng, 30)])
    op = SensorObservationOperator.from_surface_coordinates(box_mesh, P)
    A = rng.normal(size=(3, 3))
    b = rng.normal(size=3)
    u = (box_mesh.nodes @ A.T + b).reshape(-1)
    observed = op.observe_3d(u)
    np.testing.assert_allclose(observed, np.clip(P, LO, HI) @ A.T + b, atol=1e-10)
    # Row sums of H are exactly one (partition of unity).
    np.testing.assert_allclose(np.asarray(op.matrix.sum(axis=1)).ravel(), 1.0, atol=1e-14)
