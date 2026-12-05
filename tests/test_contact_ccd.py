"""Phase 2 gate: continuous collision detection (contract §1.5, §5).

Requirement checked: for the returned α, along x + t dx for every t ∈ [0, α]
the pair distance stays >= (1 - η) d(0) (hence > 0, no intersection).

Verification is independent of the CCD internals:
- the distance along the path is evaluated densely with the independent
  closest-point code of ``_contact_reference`` (surface pairs) or closed-form
  signed distance fields written here (analytic obstacles) / brute force over
  the triangles (mesh obstacle);
- between samples, the distance can drop by at most l Δt with l the maximum
  relative vertex speed, which certifies that no intersection hides between
  samples;
- tightness in simple cases uses closed forms: head-on approach at speed v
  from distance d0 reaches (1 - η) d0 at t* = η d0 / v exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from _contact_reference import (
    point_segment_distance,
    point_triangle_distance,
    rotation_matrix,
    segment_segment_distance,
)

from psierra.contact.ccd import ConservativeAdvancement, ObstacleCCD, SurfaceCCD
from psierra.contact.obstacle import (
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
    PlaneObstacle,
    SphereObstacle,
)

ETA = 0.9
N_DENSE = 1025


# ---------------------------------------------------------------------------
# Dense path checks
# ---------------------------------------------------------------------------


def _pt_dist(y: np.ndarray) -> np.ndarray:
    return point_triangle_distance(y[:, 0], y[:, 1], y[:, 2], y[:, 3])


def _ee_dist(y: np.ndarray) -> np.ndarray:
    return segment_segment_distance(y[:, 0], y[:, 1], y[:, 2], y[:, 3])


def _relative_speed(dx: np.ndarray, kind: str) -> np.ndarray:
    """Upper bound on |d'(t)|: max relative speed between a point of each primitive."""
    if kind == "pt":
        return np.max(np.linalg.norm(dx[:, :1] - dx[:, 1:], axis=2), axis=1)
    rel = dx[:, :2, None, :] - dx[:, None, 2:, :]
    return np.max(np.linalg.norm(rel, axis=3), axis=(1, 2))


def _assert_safe_pairs(x: np.ndarray, dx: np.ndarray, alpha: np.ndarray, kind: str, eta: float = ETA) -> None:
    dist = _pt_dist if kind == "pt" else _ee_dist
    assert np.all(alpha > 0.0) and np.all(alpha <= 1.0)
    d0 = dist(x)
    g = (1.0 - eta) * d0
    dmin = np.full(len(x), np.inf)
    for t in np.linspace(0.0, 1.0, N_DENSE):
        dmin = np.minimum(dmin, dist(x + (t * alpha)[:, None, None] * dx))
    # Independent certification between samples: advance with the exact reference distance
    # and the Lipschitz bound l, t <- t + (d(t) - g/2)/l. Reaching α proves d >= g/2 > 0 on
    # [0, α] (no hidden intersection); every visited point must itself satisfy d >= g.
    l = _relative_speed(dx, kind)
    t = np.zeros(len(x))
    active = np.flatnonzero(l > 0.0)
    for _ in range(20000):
        if active.size == 0:
            break
        d = dist(x[active] + (t[active])[:, None, None] * dx[active])
        dmin[active] = np.minimum(dmin[active], d)
        step = (d - 0.5 * g[active]) / l[active]
        assert np.all(step > 0.0), "certification failed: distance below g/2"
        t[active] = np.minimum(t[active] + step, alpha[active])
        active = active[t[active] < alpha[active]]
    # Fallback for long grazing paths that the Lipschitz walk cannot finish: a uniform grid of
    # M samples on [t, α] with d(τ) >= d(sample) - l Δ/2 between samples is an equally rigorous
    # certificate of d >= g/2 on the rest of the interval.
    for i in active:
        M = 200_001
        ts = np.linspace(t[i], alpha[i], M)
        d = dist(x[i][None] + ts[:, None, None] * dx[i][None])
        dmin[i] = min(dmin[i], d.min())
        assert d.min() - l[i] * (ts[1] - ts[0]) / 2 >= 0.5 * g[i], "certification failed on grid fallback"
        active = active[active != i]
    assert active.size == 0, "certification did not finish"
    slack = 1e-12 * (d0 + np.linalg.norm(dx, axis=2).max(axis=1))
    bad = np.flatnonzero(dmin < g - slack)
    assert bad.size == 0, (
        f"{bad.size}/{len(x)} pairs fall below (1-η)d0 on [0, α]; worst ratio d_min/d0 = "
        f"{(dmin[bad] / d0[bad]).min():.3e}, alpha = {alpha[bad][:5]}"
    )


def _random_triangles(rng: np.random.Generator, n: int) -> np.ndarray:
    tri = rng.uniform(-1.0, 1.0, size=(n, 3, 3))
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    a_rel = np.linalg.norm(np.cross(e1, e2), axis=1) / np.maximum(
        np.einsum("na,na->n", e1, e1), np.einsum("na,na->n", e2, e2)
    )
    keep = a_rel > 0.2
    return tri[keep]


def _pt_cases(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tri = _random_triangles(rng, 400)
    n = len(tri)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    # Affine weights (sum 1); scaling about the centroid puts some projections outside the face.
    bary = 1.0 / 3.0 + rng.uniform(0.6, 1.6, size=(n, 1)) * (rng.dirichlet(np.ones(3), size=n) - 1.0 / 3.0)
    q = np.einsum("nk,nka->na", bary, tri)
    h = 10.0 ** rng.uniform(-4, -0.5, size=n)
    p = q + h[:, None] * nrm
    x = np.concatenate([p[:, None], tri], axis=1)
    dx = np.zeros_like(x)
    tang = np.cross(nrm, rng.standard_normal((n, 3)))
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    if kind == "head_on":
        dx[:, 0] = -rng.uniform(0.5, 5.0, size=(n, 1)) * h[:, None] * nrm
    elif kind == "vertex_through_face":
        dx[:, 0] = -(h[:, None] + rng.uniform(0.01, 1.0, size=(n, 1))) * nrm
    elif kind == "grazing":
        dx[:, 0] = rng.uniform(0.5, 2.0, size=(n, 1)) * tang - 2.0 * h[:, None] * nrm
    elif kind == "sliding":
        dx[:, 0] = rng.uniform(0.1, 1.0, size=(n, 1)) * tang
        dx[:, 1:] = rng.normal(scale=0.3, size=(n, 1, 3))  # common translation of everything
        dx[:, 0] += dx[:, 1]
    elif kind == "rotating":
        for k in range(n):
            R = rotation_matrix(rng.standard_normal(3), rng.uniform(0.5, 3.0))
            c = rng.uniform(-1, 1, 3)
            y = (x[k] - c) @ R.T + c
            dx[k] = y - x[k]
        dx[:, 0] -= 2.0 * h[:, None] * nrm  # and the point approaches
    elif kind == "both_moving":
        dx = rng.normal(scale=1.0, size=x.shape) * (3.0 * h)[:, None, None]
        dx[:, 0] -= 2.0 * h[:, None] * nrm
    else:  # pragma: no cover
        raise ValueError(kind)
    return x, dx


def _ee_cases(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 300
    a0 = rng.uniform(-1, 1, size=(n, 3))
    da = rng.standard_normal((n, 3))
    da /= np.linalg.norm(da, axis=1, keepdims=True)
    a1 = a0 + rng.uniform(0.5, 2.0, size=(n, 1)) * da
    u = rng.uniform(0.1, 0.9, size=(n, 1))
    pa = a0 + u * (a1 - a0)
    if kind == "near_parallel":
        ang = 10.0 ** rng.uniform(-6, -1, size=n)
        perp = np.cross(da, rng.standard_normal((n, 3)))
        perp /= np.linalg.norm(perp, axis=1, keepdims=True)
        db = np.cos(ang)[:, None] * da + np.sin(ang)[:, None] * np.cross(perp, da)
    else:
        db = np.cross(da, rng.standard_normal((n, 3)))
        db /= np.linalg.norm(db, axis=1, keepdims=True)
        db = db + rng.uniform(-0.5, 0.5, size=(n, 1)) * da
        db /= np.linalg.norm(db, axis=1, keepdims=True)
    off = np.cross(da, db)
    off /= np.linalg.norm(off, axis=1, keepdims=True)
    if kind == "near_parallel":
        off = np.cross(da, rng.standard_normal((n, 3)))
        off /= np.linalg.norm(off, axis=1, keepdims=True)
    h = 10.0 ** rng.uniform(-4, -0.5, size=n)
    v = rng.uniform(0.2, 0.8, size=(n, 1))
    lb = rng.uniform(0.5, 2.0, size=(n, 1))
    b0 = pa + h[:, None] * off - v * lb * db
    b1 = b0 + lb * db
    x = np.stack([a0, a1, b0, b1], axis=1)
    dx = np.zeros_like(x)
    if kind in ("head_on", "near_parallel"):
        dx[:, 2:] = -(rng.uniform(0.5, 5.0, size=(n, 1)) * h[:, None] * off)[:, None]
    elif kind == "edge_through_edge":
        dx[:, 2:] = -((h[:, None] + rng.uniform(0.01, 1.0, size=(n, 1))) * off)[:, None]
    elif kind == "sliding":
        dx[:, 2:] = (rng.uniform(0.1, 1.0, size=(n, 1)) * da)[:, None]
    elif kind == "rotating":
        for k in range(n):
            R = rotation_matrix(rng.standard_normal(3), rng.uniform(0.5, 3.0))
            c = rng.uniform(-1, 1, 3)
            dx[k] = (x[k] - c) @ R.T + c - x[k]
        dx[:, 2:] -= (2.0 * h[:, None] * off)[:, None]
    elif kind == "both_moving":
        dx = rng.normal(size=x.shape) * (3.0 * h)[:, None, None]
    else:  # pragma: no cover
        raise ValueError(kind)
    return x, dx


# ---------------------------------------------------------------------------
# Surface pairs: randomized adversarial trajectories
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kind", ["head_on", "vertex_through_face", "grazing", "sliding", "rotating", "both_moving"])
def test_point_triangle_step_is_safe_on_whole_interval(kind: str, seed: int) -> None:
    x, dx = _pt_cases(kind, seed)
    alpha = SurfaceCCD(eta=ETA).compute_point_triangle(x, dx)
    _assert_safe_pairs(x, dx, alpha, "pt")


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize(
    "kind", ["head_on", "edge_through_edge", "near_parallel", "sliding", "rotating", "both_moving"]
)
def test_edge_edge_step_is_safe_on_whole_interval(kind: str, seed: int) -> None:
    x, dx = _ee_cases(kind, seed)
    alpha = SurfaceCCD(eta=ETA).compute_edge_edge(x, dx)
    _assert_safe_pairs(x, dx, alpha, "ee")


@pytest.mark.parametrize("eta", [0.1, 0.5, 0.99])
def test_other_eta_values_are_respected(eta: float) -> None:
    x, dx = _pt_cases("both_moving", 5)
    _assert_safe_pairs(x, dx, SurfaceCCD(eta=eta).compute_point_triangle(x, dx), "pt", eta=eta)
    x, dx = _ee_cases("edge_through_edge", 5)
    _assert_safe_pairs(x, dx, SurfaceCCD(eta=eta).compute_edge_edge(x, dx), "ee", eta=eta)


def test_through_motions_are_actually_limited() -> None:
    """Sanity of the adversarial sets: every 'through' trajectory intersects at t = 1 without CCD."""
    x, dx = _pt_cases("vertex_through_face", 0)
    # Crossing the plane over the face interior (projection of the end point inside the triangle).
    end = x[:, 0] + dx[:, 0]
    tri = x[:, 1:]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    w = end - tri[:, 0]
    nn = np.einsum("na,na->n", nrm, nrm)
    b1 = np.einsum("na,na->n", np.cross(w, tri[:, 2] - tri[:, 0]), nrm) / nn
    b2 = np.einsum("na,na->n", np.cross(tri[:, 1] - tri[:, 0], w), nrm) / nn
    inside = (b1 > 0) & (b2 > 0) & (b1 + b2 < 1)
    assert inside.sum() > 50
    alpha = SurfaceCCD().compute_point_triangle(x, dx)
    assert np.all(alpha[inside] < 1.0)
    x, dx = _ee_cases("edge_through_edge", 0)
    assert np.all(SurfaceCCD().compute_edge_edge(x, dx) < 1.0)


# ---------------------------------------------------------------------------
# Surface pairs: closed-form tightness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d0", [1e-6, 1e-3, 0.1, 0.7])
@pytest.mark.parametrize("overshoot", [1.0, 2.0, 50.0])
def test_point_triangle_head_on_is_not_overly_conservative(d0: float, overshoot: float) -> None:
    tri = np.array([[-1.0, -1.0, 0.0], [2.0, -1.0, 0.0], [-1.0, 2.0, 0.0]])
    x = np.concatenate([[[0.1, 0.2, d0]], tri])[None]
    dx = np.zeros_like(x)
    dx[0, 0, 2] = -overshoot * d0
    t_star = ETA / overshoot  # d(t) = d0 (1 - overshoot t) reaches 0.1 d0
    alpha = SurfaceCCD(eta=ETA).compute_point_triangle(x, dx)[0]
    assert alpha <= min(1.0, t_star) * (1 + 1e-12)
    assert alpha >= 0.9 * min(1.0, t_star)


@pytest.mark.parametrize("d0", [1e-5, 0.05])
def test_edge_edge_head_on_is_not_overly_conservative(d0: float) -> None:
    x = np.array([[[-1, 0, 0], [1, 0, 0], [0.2, -1, d0], [0.2, 1, d0]]], dtype=float)
    dx = np.zeros_like(x)
    dx[0, 2:, 2] = -3.0 * d0
    alpha = SurfaceCCD(eta=ETA).compute_edge_edge(x, dx)[0]
    t_star = ETA / 3.0
    assert 0.9 * t_star <= alpha <= t_star * (1 + 1e-12)


def test_separating_and_common_translation_give_full_step() -> None:
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    x = np.concatenate([[[0.2, 0.2, 0.01]], tri])[None]
    ccd = SurfaceCCD()
    up = np.zeros_like(x)
    up[0, 0, 2] = 5.0
    assert ccd.compute_point_triangle(x, up)[0] == 1.0
    common = np.broadcast_to(np.array([3.0, -7.0, 100.0]), x.shape).copy()
    assert ccd.compute_point_triangle(x, common)[0] == 1.0
    assert ccd.compute_point_triangle(x, np.zeros_like(x))[0] == 1.0
    assert ccd.compute_point_triangle(np.zeros((0, 4, 3)), np.zeros((0, 4, 3))).shape == (0,)


def test_tangential_sliding_at_small_gap_is_not_capped() -> None:
    tri = np.array([[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]])
    x = np.concatenate([[[0.0, 0.0, 1e-4]], tri])[None]
    dx = np.zeros_like(x)
    dx[0, 0, 0] = 0.5
    assert SurfaceCCD().compute_point_triangle(x, dx)[0] >= 0.5


def test_conservative_advancement_validation() -> None:
    for eta in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            ConservativeAdvancement(eta=eta)
    ca = ConservativeAdvancement()
    with pytest.raises(ValueError):
        ca.compute(lambda t, i: np.ones(len(i)), np.array([1.0, 0.0]), np.ones(2))
    with pytest.raises(ValueError):
        ca.compute(lambda t, i: np.ones(len(i)), np.array([1.0, -1.0]), np.ones(2))
    # Touching pair: CCD must refuse rather than return a step.
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    x = np.concatenate([[[0.2, 0.2, 0.0]], tri])[None]
    with pytest.raises(ValueError):
        SurfaceCCD().compute_point_triangle(x, np.ones_like(x))


def test_ccd_does_not_mutate_inputs() -> None:
    x, dx = _pt_cases("rotating", 3)
    x0, dx0 = x.copy(), dx.copy()
    a1 = SurfaceCCD().compute_point_triangle(x, dx)
    a2 = SurfaceCCD().compute_point_triangle(x, dx)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(dx, dx0)


# ---------------------------------------------------------------------------
# Obstacles
# ---------------------------------------------------------------------------


def _l_prism() -> tuple[np.ndarray, np.ndarray]:
    pts = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [1, 2, 0], [0, 2, 0]], dtype=float)
    poly = pv.PolyData(pts, [6, 0, 1, 2, 3, 4, 5])
    L = (
        poly.triangulate()
        .extrude((0.0, 0.0, 1.0), capping=True)
        .triangulate()
        .clean()
        .compute_normals(consistent_normals=True, auto_orient_normals=True, split_vertices=False)
    )
    assert L.n_open_edges == 0
    return np.asarray(L.points, dtype=float), np.asarray(L.regular_faces)


def _in_l_prism(P: np.ndarray) -> np.ndarray:
    x, y, z = P.T
    slab = (z > 0) & (z < 1)
    return slab & (((x > 0) & (x < 2) & (y > 0) & (y < 1)) | ((x > 0) & (x < 1) & (y > 0) & (y < 2)))


def _mesh_unsigned(P: np.ndarray, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = len(P)
    t = V[F]
    d = point_triangle_distance(
        np.repeat(P, len(F), axis=0), np.tile(t[:, 0], (n, 1)), np.tile(t[:, 1], (n, 1)), np.tile(t[:, 2], (n, 1))
    )
    return d.reshape(n, len(F)).min(axis=1)


def _obstacle_cases():
    V, F = _l_prism()
    return {
        "plane": (
            PlaneObstacle([0.1, -0.2, 0.3], [0.3, 0.4, 1.0]),
            lambda P: (P - [0.1, -0.2, 0.3]) @ (np.array([0.3, 0.4, 1.0]) / np.linalg.norm([0.3, 0.4, 1.0])),
            np.array([0.1, -0.2, 0.3]),
        ),
        "sphere": (
            SphereObstacle([0.2, 0.1, -0.3], 0.8),
            lambda P: np.linalg.norm(P - [0.2, 0.1, -0.3], axis=1) - 0.8,
            np.array([0.2, 0.1, -0.3]),
        ),
        "capsule": (
            CapsuleObstacle([-0.5, 0.0, 0.0], [0.7, 0.3, 0.2], 0.3),
            lambda P: (
                point_segment_distance(
                    P, np.broadcast_to([-0.5, 0.0, 0.0], P.shape), np.broadcast_to([0.7, 0.3, 0.2], P.shape)
                )
                - 0.3
            ),
            np.array([0.1, 0.15, 0.1]),
        ),
        "cylinder_infinite": (
            CylinderObstacle([0.0, 0.0, 0.0], [0.0, 0.3, 1.0], 0.5),
            lambda P: (
                np.linalg.norm(
                    P
                    - np.outer(
                        P @ (np.array([0, 0.3, 1.0]) / np.linalg.norm([0, 0.3, 1.0])),
                        np.array([0, 0.3, 1.0]) / np.linalg.norm([0, 0.3, 1.0]),
                    ),
                    axis=1,
                )
                - 0.5
            ),
            np.array([0.0, 0.0, 0.0]),
        ),
        "cylinder_capped": (
            CylinderObstacle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5, height=0.8),
            lambda P: (
                np.minimum(np.maximum(np.hypot(P[:, 0], P[:, 1]) - 0.5, np.abs(P[:, 2]) - 0.4), 0.0)
                + np.hypot(np.maximum(np.hypot(P[:, 0], P[:, 1]) - 0.5, 0.0), np.maximum(np.abs(P[:, 2]) - 0.4, 0.0))
            ),
            np.array([0.0, 0.0, 0.0]),
        ),
        "mesh_concave": (
            MeshObstacle(V, F),
            lambda P: np.where(_in_l_prism(P), -1.0, 1.0) * _mesh_unsigned(P, V, F),
            np.array([1.5, 1.5, 0.5]),  # aim into the re-entrant notch
        ),
    }


@pytest.mark.parametrize("name", ["plane", "sphere", "capsule", "cylinder_infinite", "cylinder_capped", "mesh_concave"])
@pytest.mark.parametrize("seed", [0, 1])
def test_obstacle_step_is_safe_on_whole_interval(name: str, seed: int) -> None:
    obstacle, phi_ref, target = _obstacle_cases()[name]
    rng = np.random.default_rng(seed)
    n = 60 if name == "mesh_concave" else 200
    # Start points outside, at phi0 in [1e-4, 0.5]: from random directions around the target.
    P = target + rng.normal(size=(4 * n, 3)) * 1.2
    phi = phi_ref(P)
    P = P[(phi > 1e-4) & (phi < 0.6)][:n]
    assert len(P) >= n // 2
    toward = target - P
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    tang = np.cross(toward, rng.standard_normal((len(P), 3)))
    dx = rng.uniform(0.2, 3.0, size=(len(P), 1)) * toward + rng.uniform(-1, 1, size=(len(P), 1)) * tang
    alpha = ObstacleCCD(eta=ETA).compute(obstacle, P, dx)
    assert np.all((alpha > 0.0) & (alpha <= 1.0))
    phi0 = phi_ref(P)
    g = (1.0 - ETA) * phi0
    ts = np.linspace(0.0, 1.0, 257 if name == "mesh_concave" else N_DENSE)
    phimin = np.full(len(P), np.inf)
    for t in ts:
        phimin = np.minimum(phimin, phi_ref(P + (t * alpha)[:, None] * dx))
    bad = np.flatnonzero(phimin < g - 1e-12)
    assert bad.size == 0, f"{bad.size} vertices go below (1-η)φ0; worst φmin/φ0 = {(phimin[bad] / phi0[bad]).min()}"
    # φ is 1-Lipschitz for these closed solids: nothing hides between samples.
    assert np.all(phimin - np.linalg.norm(dx, axis=1) * alpha / (len(ts) - 1) > 0.0)
    # The adversarial set really collides without CCD.
    assert np.mean(alpha < 1.0) > 0.3


@pytest.mark.parametrize("phi0", [1e-5, 0.02, 0.4])
@pytest.mark.parametrize("speed", [0.5, 1.0, 40.0])
def test_plane_closed_form(phi0: float, speed: float) -> None:
    n = np.array([0.0, 0.6, 0.8])
    ob = PlaneObstacle([1.0, 2.0, 3.0], n)
    P = np.array([1.0, 2.0, 3.0]) + phi0 * n + np.array([[0.3, 0.8, -0.6]])  # tangential offset
    dx = -speed * phi0 * n[None] + np.array([[0.5, 0.4, -0.3]])  # plus a tangential component
    alpha = ObstacleCCD(eta=ETA).compute(ob, P, dx)[0]
    rate = dx[0] @ n
    phi_exact = (P[0] - [1.0, 2.0, 3.0]) @ n  # φ0 as represented after rounding of P
    assert alpha == pytest.approx(min(1.0, ETA * phi_exact / -rate), rel=1e-10)
    away = ObstacleCCD().compute(ob, P, phi0 * n[None])
    assert away[0] == 1.0


@pytest.mark.parametrize("d0", [1e-4, 0.1])
def test_sphere_and_cylinder_head_on_not_overly_conservative(d0: float) -> None:
    sphere = SphereObstacle([0, 0, 0], 1.0)
    cyl = CylinderObstacle([0, 0, 0], [0, 0, 1], 1.0)
    for ob, p, n in ((sphere, [0, 0, 1 + d0], [0, 0, 1]), (cyl, [1 + d0, 0, 0.3], [1, 0, 0])):
        P = np.array([p], dtype=float)
        dx = -3.0 * d0 * np.array([n], dtype=float)
        alpha = ObstacleCCD(eta=ETA).compute(ob, P, dx)[0]
        t_star = ETA / 3.0
        assert 0.9 * t_star <= alpha <= t_star * (1 + 1e-12)


def test_obstacle_ccd_rejects_penetrating_start() -> None:
    ob = SphereObstacle([0, 0, 0], 1.0)
    with pytest.raises(ValueError):
        ObstacleCCD().compute(ob, np.array([[0.0, 0.0, 0.5]]), np.array([[0.0, 0.0, 1.0]]))
    assert ObstacleCCD().compute(ob, np.zeros((0, 3)), np.zeros((0, 3))).shape == (0,)


def test_open_mesh_obstacle_step_keeps_unsigned_distance() -> None:
    """Open MeshObstacle is two-sided: the sign of φ jumps beyond a boundary edge
    (φ = +1.005 at (2, 0.5, 0.1), -1.005 at (2, 0.5, -0.1) for the unit square sheet),
    but |φ| is 1-Lipschitz. The step must keep |φ| >= (1 - η)|φ(0)|, and the barrier
    contact must accept the end state (passing beside the sheet is not contact)."""
    from psierra.contact.model import ObstacleContact
    from psierra.contact.surface import ContactSurface

    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    ob = MeshObstacle(V, np.array([[0, 1, 2], [0, 2, 3]]))
    P = np.array([[2.0, 0.5, 0.1]])
    dx = np.array([[0.0, 0.0, -0.2]])
    alpha = ObstacleCCD(eta=ETA).compute(ob, P, dx)[0]
    phi0 = ob.compute_signed_distance(P).value[0]
    ts = np.linspace(0.0, alpha, 201)
    phi = ob.compute_signed_distance(P + ts[:, None] * dx).value
    assert np.abs(phi).min() >= (1.0 - ETA) * abs(phi0)
    assert phi[-1] < 0.0  # the sign really flips along this path

    # Barrier ObstacleContact on a small body whose vertex passes beside the sheet edge.
    body = np.array([[2.0, 0.5, 0.1], [2.5, 0.5, 0.1], [2.0, 1.0, 0.1]])
    surf = ContactSurface.from_arrays(body, [[0, 1, 2]])
    contact = ObstacleContact(surf, [ob], youngs_modulus=1.0, n_dofs=9, dhat_ratio=2.0)
    step = np.tile([0.0, 0.0, -0.2], (3, 1))
    contact.update_candidates(body, step)
    a = contact.compute_max_step(body, step)
    end = body + a * step
    assert np.isfinite(contact.compute_energy(end))


# ---------------------------------------------------------------------------
# Value-only distance path used by the CCD (must equal .compute(...).value)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_value_only_squared_distance_equals_full_kernel(seed: int) -> None:
    from psierra.contact.distance import EdgeEdgeDistance, PointTriangleDistance

    rng = np.random.default_rng(seed)
    # Point–triangle: every branch (points spread around and outside the triangle, near and far).
    x, _ = _pt_cases("both_moving", seed)
    far = x.copy()
    far[:, 0] += rng.normal(scale=1.5, size=(len(x), 3))
    for y in (x, far):
        full = PointTriangleDistance.compute(y[:, 0], y[:, 1:])
        assert len(np.unique(full.branch)) >= (3 if y is x else 7)
        np.testing.assert_array_equal(PointTriangleDistance.compute_squared_distance(y[:, 0], y[:, 1:]), full.value)
    # Edge–edge: generic, near-parallel, exactly parallel, and far apart.
    cases = [_ee_cases("both_moving", seed)[0], _ee_cases("near_parallel", seed)[0]]
    par = _ee_cases("near_parallel", seed)[0].copy()
    par[:, 3] = par[:, 2] + (par[:, 1] - par[:, 0]) * rng.uniform(0.3, 2.0, size=(len(par), 1))
    cases.append(par)
    spread = cases[0].copy()
    spread[:, 2:] += rng.normal(scale=2.0, size=(len(spread), 1, 3))
    cases.append(spread)
    branches = set()
    for y in cases:
        full = EdgeEdgeDistance.compute(y[:, :2], y[:, 2:])
        branches |= set(np.unique(full.branch).tolist())
        np.testing.assert_array_equal(EdgeEdgeDistance.compute_squared_distance(y[:, :2], y[:, 2:]), full.value)
    assert branches == set(range(9))
    # And both agree with the independent reference distance.
    y = cases[0]
    np.testing.assert_allclose(
        np.sqrt(EdgeEdgeDistance.compute_squared_distance(y[:, :2], y[:, 2:])), _ee_dist(y), rtol=1e-9, atol=1e-13
    )
    np.testing.assert_allclose(
        np.sqrt(PointTriangleDistance.compute_squared_distance(far[:, 0], far[:, 1:])),
        _pt_dist(far),
        rtol=1e-9,
        atol=1e-13,
    )
