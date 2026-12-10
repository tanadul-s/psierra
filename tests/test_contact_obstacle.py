"""Phase 1 gate: rigid obstacle signed distances (contract §1.4, §5).

Expected values are derived independently:
- closed-form signed distance fields (plane, sphere, capsule, infinite and
  capped cylinder — the capped one via the standard box-in-(ρ, z) SDF
  min(max(a, b), 0) + |(max(a, 0), max(b, 0))|, a = ρ - R, b = |z| - h),
- brute-force closest point over all mesh triangles (plane projection, else the
  three clamped segments),
- inside/outside by exact half-space test (convex icosphere) and by ray parity
  from an interior point (star-shaped non-convex mesh),
- central finite differences for ∇φ and ∇²φ, with stencils that cross a
  region boundary (closest feature changes) excluded.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial.transform import Rotation

from psierra.contact.obstacle import (
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
    PlaneObstacle,
    SphereObstacle,
)

FD_RTOL = 1e-6


# ---------------------------------------------------------------------------
# Independent reference geometry (world parameters)
# ---------------------------------------------------------------------------


class RefPlane:
    def __init__(self, origin, normal):
        self.o = np.asarray(origin, float)
        self.n = np.asarray(normal, float) / np.linalg.norm(normal)

    def phi(self, x):
        return (x - self.o) @ self.n

    def region(self, x):
        return np.zeros(len(x), dtype=int)


class RefSphere:
    def __init__(self, center, radius):
        self.c, self.R = np.asarray(center, float), float(radius)

    def phi(self, x):
        return np.linalg.norm(x - self.c, axis=1) - self.R

    def region(self, x):
        return np.zeros(len(x), dtype=int)


class RefCapsule:
    def __init__(self, p0, p1, radius):
        self.p0, self.p1, self.R = np.asarray(p0, float), np.asarray(p1, float), float(radius)

    def _t(self, x):
        d = self.p1 - self.p0
        return ((x - self.p0) @ d) / (d @ d)

    def phi(self, x):
        t = np.clip(self._t(x), 0, 1)
        return np.linalg.norm(x - self.p0 - t[:, None] * (self.p1 - self.p0), axis=1) - self.R

    def region(self, x):
        t = self._t(x)
        return np.where(t <= 0, 0, np.where(t >= 1, 2, 1))


class RefCylinder:
    """Infinite (height None) or capped cylinder; regions: barrel, cap±, rim±, inside-barrel, inside-cap±."""

    def __init__(self, center, axis, radius, height=None):
        self.c = np.asarray(center, float)
        self.a = np.asarray(axis, float) / np.linalg.norm(axis)
        self.R, self.H = float(radius), height

    def _rz(self, x):
        y = x - self.c
        z = y @ self.a
        rho = np.linalg.norm(y - z[:, None] * self.a, axis=1)
        return rho, z

    def phi(self, x):
        rho, z = self._rz(x)
        a = rho - self.R
        if self.H is None:
            return a
        b = np.abs(z) - 0.5 * self.H
        return np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0))

    def region(self, x):
        rho, z = self._rz(x)
        a = rho - self.R
        if self.H is None:
            return np.zeros(len(x), dtype=int)
        b = np.abs(z) - 0.5 * self.H
        top = z >= 0
        reg = np.full(len(x), -1)
        reg[(a > 0) & (b <= 0)] = 0  # barrel
        reg[(b > 0) & (a <= 0)] = 1  # cap
        reg[(a > 0) & (b > 0)] = 2  # rim
        inside = (a <= 0) & (b <= 0)
        reg[inside & (a >= b)] = 3  # inside, nearest the barrel
        reg[inside & (b > a)] = 4  # inside, nearest a cap
        return reg * 2 + top  # distinguish the two ends


def _fd_obstacle(obstacle, ref, x: np.ndarray, h: float):
    """FD of φ -> ∇φ and ∇φ -> ∇²φ; returns errors, clean-stencil mask and the result."""
    res = obstacle.compute_signed_distance(x)
    reg0 = ref.region(x)
    g_fd = np.zeros_like(x)
    H_fd = np.zeros((len(x), 3, 3))
    clean = np.ones(len(x), dtype=bool)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        rp, rm = obstacle.compute_signed_distance(x + e), obstacle.compute_signed_distance(x - e)
        g_fd[:, k] = (rp.value - rm.value) / (2 * h)
        H_fd[:, :, k] = (rp.gradient - rm.gradient) / (2 * h)
        clean &= (ref.region(x + e) == reg0) & (ref.region(x - e) == reg0)
    g_err = np.linalg.norm(g_fd - res.gradient, axis=1) / np.linalg.norm(res.gradient, axis=1)
    # Relative to |∇²φ| where it is nonzero (a floor of 1 would loosen the check for |∇²φ| < 1,
    # i.e. every point farther than one unit from a curved feature); absolute where ∇²φ = 0.
    H_norm = np.linalg.norm(res.hessian, axis=(1, 2))
    H_scale = np.where(H_norm > 0.0, H_norm, 1.0)
    H_err = np.linalg.norm(H_fd - res.hessian, axis=(1, 2)) / H_scale
    return g_err, H_err, clean, reg0, res


def _random_rotation(seed: int) -> np.ndarray:
    return Rotation.random(random_state=seed).as_matrix()


def _make_cases():
    axis = np.array([0.3, -0.5, 0.8])
    return {
        "plane": (
            lambda: PlaneObstacle([0.1, 0.2, -0.3], [0.2, 0.4, 1.0]),
            RefPlane([0.1, 0.2, -0.3], [0.2, 0.4, 1.0]),
            None,
        ),
        "sphere": (lambda: SphereObstacle([0.2, -0.1, 0.3], 0.7), RefSphere([0.2, -0.1, 0.3], 0.7), None),
        "capsule": (
            lambda: CapsuleObstacle([-0.4, 0.1, 0.0], [0.5, 0.3, 0.6], 0.3),
            RefCapsule([-0.4, 0.1, 0.0], [0.5, 0.3, 0.6], 0.3),
            None,
        ),
        "cylinder_infinite": (
            lambda: CylinderObstacle([0.1, 0.0, -0.2], axis, 0.6),
            RefCylinder([0.1, 0.0, -0.2], axis, 0.6),
            None,
        ),
        "cylinder_capped": (
            lambda: CylinderObstacle([0.1, 0.0, -0.2], axis, 0.6, height=1.4),
            RefCylinder([0.1, 0.0, -0.2], axis, 0.6, 1.4),
            None,
        ),
        "cylinder_capped_squat": (
            lambda: CylinderObstacle([0.0, 0.0, 0.0], [0, 0, 1], 1.0, height=0.6),
            RefCylinder([0.0, 0.0, 0.0], [0, 0, 1], 1.0, 0.6),
            None,
        ),
    }


CASES = _make_cases()


# ---------------------------------------------------------------------------
# Analytic shapes: FD, unit gradient, reference value, closest point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_analytic_obstacle_fd_and_reference(name: str) -> None:
    make, ref, _ = CASES[name]
    obstacle = make()
    rng = np.random.default_rng(list(CASES).index(name) + 100)
    x = rng.uniform(-1.6, 1.6, size=(3000, 3))
    # Reject points that are (numerically) singular for the radial direction.
    if isinstance(ref, RefSphere):
        x = x[np.linalg.norm(x - ref.c, axis=1) > 1e-2]
    if isinstance(ref, (RefCapsule, RefCylinder)):
        if isinstance(ref, RefCapsule):
            t = np.clip(ref._t(x), 0, 1)
            radial = np.linalg.norm(x - ref.p0 - t[:, None] * (ref.p1 - ref.p0), axis=1)
        else:
            radial, _ = ref._rz(x)
        x = x[radial > 1e-2]
    g_err, H_err, clean, reg, res = _fd_obstacle(obstacle, ref, x, 1e-6)

    np.testing.assert_allclose(res.value, ref.phi(x), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(res.gradient, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(res.hessian, np.swapaxes(res.hessian, 1, 2), atol=1e-12)
    # Closest point: x - φ ∇φ, and it lies on the reference surface.
    np.testing.assert_allclose(res.closest, x - res.value[:, None] * res.gradient, atol=1e-12)
    np.testing.assert_allclose(ref.phi(res.closest), 0.0, atol=1e-12)
    # Inward/outward Hessian null vector: ∇²φ ∇φ = 0 for a distance field.
    np.testing.assert_allclose(np.einsum("nab,nb->na", res.hessian, res.gradient), 0.0, atol=1e-10)

    assert clean.sum() > 0.9 * len(x)
    assert np.max(g_err[clean]) < FD_RTOL, f"{name} gradient FD {np.max(g_err[clean]):.2e}"
    assert np.max(H_err[clean]) < FD_RTOL, f"{name} Hessian FD {np.max(H_err[clean]):.2e}"
    if name.startswith("cylinder_capped"):
        seen = set(np.unique(reg[clean]) // 2)
        assert seen == {0, 1, 2, 3, 4}, f"capped-cylinder regions not all exercised: {seen}"


def test_capped_cylinder_regions_hand_points() -> None:
    """Capped cylinder (center 0, axis z, R = 1, H = 4): one point per region, hand-computed."""
    cyl = CylinderObstacle([0, 0, 0], [0, 0, 1], 1.0, height=4.0)
    x = np.array(
        [
            [3.0, 0.0, 1.0],  # barrel: 2
            [0.5, 0.0, 5.0],  # top cap: 3
            [0.0, 0.5, -4.0],  # bottom cap: 2
            [4.0, 0.0, 6.0],  # rim: hypot(3, 4) = 5
            [0.8, 0.0, 0.5],  # inside barrel: -0.2
            [0.1, 0.0, 1.9],  # inside top cap: -0.1
            [0.0, 0.0, 3.0],  # on axis beyond top cap: 1 (must not raise)
            [0.0, 0.0, -3.0],  # on axis beyond bottom cap: 1
            [0.0, 0.0, 1.5],  # on axis inside, nearer to the cap (0.5 < 1): -0.5
        ]
    )
    res = cyl.compute_signed_distance(x)
    np.testing.assert_allclose(res.value, [2, 3, 2, 5, -0.2, -0.1, 1, 1, -0.5], atol=1e-14)
    np.testing.assert_allclose(
        res.gradient,
        [
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, -1],
            [0.6, 0, 0.8],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 1],
            [0, 0, -1],
            [0, 0, 1],
        ],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        res.closest,
        [
            [1, 0, 1],
            [0.5, 0, 2],
            [0, 0.5, -2],
            [1, 0, 2],
            [1, 0, 0.5],
            [0.1, 0, 2],
            [0, 0, 2],
            [0, 0, -2],
            [0, 0, 2],
        ],
        atol=1e-14,
    )
    # Barrel Hessian: (I - e_r e_r - e_z e_z)/ρ = diag(0, 1/3, 0) at (3, 0, 1).
    np.testing.assert_allclose(res.hessian[0], np.diag([0, 1 / 3, 0]), atol=1e-14)
    # Rim Hessian: (I - n n)/d restricted to the (e_r, e_z) plane + (a/(d ρ)) e_θ e_θ.
    n = np.array([0.6, 0, 0.8])
    H_rim = (np.diag([1.0, 0, 1.0]) - np.outer(n, n)) / 5.0 + np.diag([0, 3.0 / (5.0 * 4.0), 0])
    np.testing.assert_allclose(res.hessian[3], H_rim, atol=1e-14)
    for k in (1, 2, 5, 6, 7, 8):
        np.testing.assert_array_equal(res.hessian[k], 0.0)


def test_analytic_values_hand_points() -> None:
    plane = PlaneObstacle([0, 0, 1], [0, 0, 2])
    np.testing.assert_allclose(plane.compute_signed_distance([[3, 4, 5], [1, 1, -1]]).value, [4, -2])

    sphere = SphereObstacle([1, 2, 3], 2.0)
    res = sphere.compute_signed_distance([[1, 2, 8], [1, 2, 3.5], [4, 6, 3]])
    np.testing.assert_allclose(res.value, [3, -1.5, 3])
    np.testing.assert_allclose(res.gradient, [[0, 0, 1], [0, 0, 1], [0.6, 0.8, 0]], atol=1e-15)
    # Sphere Hessian (I - n n)/|x - c| at (4, 6, 3): |x - c| = 5.
    np.testing.assert_allclose(res.hessian[2], (np.eye(3) - np.outer([0.6, 0.8, 0], [0.6, 0.8, 0])) / 5, atol=1e-15)

    cap = CapsuleObstacle([0, 0, 0], [0, 0, 4], 1.0)
    res = cap.compute_signed_distance([[3, 0, 2], [0, 0, 7], [0, 0.5, 2], [0, 0, -0.5], [3, 4, -3]])
    np.testing.assert_allclose(res.value, [2, 2, -0.5, -0.5, np.sqrt(34) - 1], atol=1e-14)

    inf_cyl = CylinderObstacle([0, 0, 0], [0, 0, 1], 2.0)
    np.testing.assert_allclose(inf_cyl.compute_signed_distance([[5, 0, 100], [1, 0, -7]]).value, [3, -1])
    tilted = CylinderObstacle([0, 0, 0], [1, 1, 0], 2.0)
    np.testing.assert_allclose(
        tilted.compute_signed_distance([[0, 0, 3], [1, -1, 50]]).value, [1, np.sqrt(2502) - 2], atol=1e-12
    )


def test_capped_cylinder_singular_axis_only_when_radial_needed() -> None:
    tall = CylinderObstacle([0, 0, 0], [0, 0, 1], 0.5, height=4.0)
    with pytest.raises(ValueError):
        tall.compute_signed_distance([[0, 0, 0]])  # inside, nearest the barrel -> needs e_r
    res = tall.compute_signed_distance([[0, 0, 2.5], [0, 0, -7]])
    np.testing.assert_allclose(res.value, [0.5, 5.0])
    np.testing.assert_allclose(res.gradient, [[0, 0, 1], [0, 0, -1]])
    assert np.all(np.isfinite(res.hessian))


def test_singular_points_raise() -> None:
    with pytest.raises(ValueError):
        SphereObstacle([1, 2, 3], 0.5).compute_signed_distance([[1, 2, 3]])
    cap = CapsuleObstacle([0, 0, 0], [0, 0, 2], 0.3)
    for p in ([0, 0, 1], [0, 0, 0], [0, 0, 2]):
        with pytest.raises(ValueError):
            cap.compute_signed_distance([p])
    with pytest.raises(ValueError):
        CylinderObstacle([0, 0, 0], [0, 1, 0], 1.0).compute_signed_distance([[0, 5, 0]])
    # Moved obstacle: singularity follows the pose.
    s = SphereObstacle([0, 0, 0], 1.0)
    s.set_pose([1, 2, 3])
    with pytest.raises(ValueError):
        s.compute_signed_distance([[1, 2, 3]])


def test_invalid_construction() -> None:
    with pytest.raises(ValueError):
        SphereObstacle([0, 0, 0], 0.0)
    with pytest.raises(ValueError):
        CapsuleObstacle([1, 1, 1], [1, 1, 1], 0.5)
    with pytest.raises(ValueError):
        PlaneObstacle([0, 0, 0], [0, 0, 0])
    with pytest.raises(ValueError):
        CylinderObstacle([0, 0, 0], [0, 0, 1], 1.0, height=-1.0)
    s = SphereObstacle([0, 0, 0], 1.0)
    with pytest.raises(ValueError):
        s.set_pose([0, 0, 0], np.diag([1.0, 1.0, -1.0]))  # reflection
    with pytest.raises(ValueError):
        s.set_pose([0, 0, 0], 2 * np.eye(3))


# ---------------------------------------------------------------------------
# Pose
# ---------------------------------------------------------------------------


def _posed_pairs(R: np.ndarray, t: np.ndarray):
    """(obstacle with pose, reference built from transformed parameters)."""
    T = lambda p: R @ np.asarray(p, float) + t  # noqa: E731
    axis = np.array([0.3, -0.5, 0.8])
    out = []
    o = PlaneObstacle([0.1, 0.2, -0.3], [0.2, 0.4, 1.0])
    o.set_pose(t, R)
    out.append((o, RefPlane(T([0.1, 0.2, -0.3]), R @ np.array([0.2, 0.4, 1.0]))))
    o = SphereObstacle([0.2, -0.1, 0.3], 0.7)
    o.set_pose(t, R)
    out.append((o, RefSphere(T([0.2, -0.1, 0.3]), 0.7)))
    o = CapsuleObstacle([-0.4, 0.1, 0.0], [0.5, 0.3, 0.6], 0.3)
    o.set_pose(t, R)
    out.append((o, RefCapsule(T([-0.4, 0.1, 0.0]), T([0.5, 0.3, 0.6]), 0.3)))
    o = CylinderObstacle([0.1, 0.0, -0.2], axis, 0.6)
    o.set_pose(t, R)
    out.append((o, RefCylinder(T([0.1, 0.0, -0.2]), R @ axis, 0.6)))
    o = CylinderObstacle([0.1, 0.0, -0.2], axis, 0.6, height=1.4)
    o.set_pose(t, R)
    out.append((o, RefCylinder(T([0.1, 0.0, -0.2]), R @ axis, 0.6, 1.4)))
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_set_pose_matches_transformed_geometry(seed: int) -> None:
    rng = np.random.default_rng(seed)
    R = _random_rotation(seed)
    t = rng.normal(size=3) * 2.0
    for obstacle, ref in _posed_pairs(R, t):
        x = t + rng.uniform(-1.6, 1.6, size=(1500, 3))
        g_err, H_err, clean, _, res = _fd_obstacle(obstacle, ref, x, 1e-6)
        np.testing.assert_allclose(res.value, ref.phi(x), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(ref.phi(res.closest), 0.0, atol=1e-11)
        assert np.max(g_err[clean]) < FD_RTOL and np.max(H_err[clean]) < FD_RTOL
        # Gradient vs FD of the *reference* field (fully independent of the code).
        h = 1e-6
        g_ref = np.column_stack([(ref.phi(x + h * e) - ref.phi(x - h * e)) / (2 * h) for e in np.eye(3)])
        assert np.max(np.linalg.norm(g_ref - res.gradient, axis=1)[clean]) < 1e-6
    # Pose round trip.
    o = SphereObstacle([0, 0, 0], 1.0)
    o.set_pose(t, R)
    t2, R2 = o.get_pose()
    np.testing.assert_array_equal(t2, t)
    np.testing.assert_array_equal(R2, R)


def test_mesh_pose_matches_transformed_vertices() -> None:
    V, F = _icosphere()
    R = _random_rotation(7)
    t = np.array([0.3, -1.2, 2.0])
    posed = MeshObstacle(V, F)
    posed.set_pose(t, R)
    moved = MeshObstacle(V @ R.T + t, F)
    rng = np.random.default_rng(8)
    x = t + rng.uniform(-1.5, 1.5, size=(800, 3))
    a, b = posed.compute_signed_distance(x), moved.compute_signed_distance(x)
    np.testing.assert_allclose(a.value, b.value, atol=1e-12)
    np.testing.assert_allclose(a.gradient, b.gradient, atol=1e-9)
    np.testing.assert_allclose(a.closest, b.closest, atol=1e-12)


# ---------------------------------------------------------------------------
# Mesh obstacle
# ---------------------------------------------------------------------------


def _icosphere(nsub: int = 2):
    m = pv.Icosphere(radius=1.0, nsub=nsub)
    return np.asarray(m.points, float), m.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def _star_mesh():
    """Non-convex closed surface, star-shaped w.r.t. the origin (radial bumps on an icosphere)."""
    V, F = _icosphere(3)
    u = V / np.linalg.norm(V, axis=1, keepdims=True)
    r = 1.0 + 0.25 * np.sin(3 * u[:, 0]) * np.cos(2 * u[:, 1]) + 0.15 * np.sin(4 * u[:, 2])
    V = u * r[:, None]
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert np.all(np.einsum("ij,ij->i", n, tri[:, 0]) > 0), "mesh must stay star-shaped w.r.t. origin"
    return V, F


def _ref_mesh_distance(P: np.ndarray, V: np.ndarray, F: np.ndarray):
    """Brute force over all triangles: unsigned distance, closest-feature key, closest point."""
    nV, nF = len(V), len(F)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    g11, g12, g22 = np.sum(e1 * e1, 1), np.sum(e1 * e2, 1), np.sum(e2 * e2, 1)
    det = g11 * g22 - g12 * g12
    d_out = np.empty(len(P))
    key_out = np.empty(len(P), dtype=np.int64)
    cp_out = np.empty((len(P), 3))
    for s in range(0, len(P), 256):
        p = P[s : s + 256]
        w = p[:, None, :] - A[None]
        r1, r2 = np.sum(w * e1, 2), np.sum(w * e2, 2)
        u = (g22 * r1 - g12 * r2) / det
        v = (g11 * r2 - g12 * r1) / det
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        cp_face = A[None] + u[..., None] * e1 + v[..., None] * e2
        best_d = np.where(inside, np.linalg.norm(p[:, None] - cp_face, axis=2), np.inf)
        best_key = np.broadcast_to(np.arange(nF), best_d.shape).copy()
        best_cp = cp_face.copy()
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            P0, P1 = V[F[:, i0]], V[F[:, i1]]
            dseg = P1 - P0
            t = np.clip(np.sum((p[:, None] - P0) * dseg, 2) / np.sum(dseg * dseg, 1), 0, 1)
            cp = P0 + t[..., None] * dseg
            dist = np.linalg.norm(p[:, None] - cp, axis=2)
            lo, hi = np.minimum(F[:, i0], F[:, i1]), np.maximum(F[:, i0], F[:, i1])
            key = np.where(
                t <= 0, nF + nV * nV + F[:, i0], np.where(t >= 1, nF + nV * nV + F[:, i1], nF + lo * nV + hi)
            )
            better = dist < best_d * (1 - 1e-13)
            best_d = np.where(better, dist, best_d)
            best_key = np.where(better, key, best_key)
            best_cp = np.where(better[..., None], cp, best_cp)
        j = np.argmin(best_d, axis=1)
        k = np.arange(len(p))
        d_out[s : s + 256] = best_d[k, j]
        key_out[s : s + 256] = best_key[k, j]
        cp_out[s : s + 256] = best_cp[k, j]
    return d_out, key_out, cp_out


def _ray_parity_outside(P: np.ndarray, V: np.ndarray, F: np.ndarray, origin=np.zeros(3)):
    """Segment origin->P crosses the surface an odd number of times => P outside (origin inside).

    Möller–Trumbore; returns (outside, ambiguous) where ambiguous marks hits within
    1e-9 of a triangle edge (parity undefined numerically).
    """
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    outside = np.zeros(len(P), dtype=bool)
    ambiguous = np.zeros(len(P), dtype=bool)
    for s in range(0, len(P), 256):
        d = P[s : s + 256] - origin
        pvec = np.cross(d[:, None], e2[None])
        det = np.sum(e1[None] * pvec, 2)
        inv = 1.0 / det
        tvec = origin - A
        u = np.sum(tvec[None] * pvec, 2) * inv
        qvec = np.cross(tvec, e1)
        v = np.sum(d[:, None] * qvec[None], 2) * inv
        t = np.sum(e2 * qvec, 1)[None] * inv
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
        near = (np.abs(u) < 1e-9) | (np.abs(v) < 1e-9) | (np.abs(1 - u - v) < 1e-9)
        cand = (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & (t > 0) & (t < 1)
        outside[s : s + 256] = hit.sum(1) % 2 == 1
        ambiguous[s : s + 256] = np.any(cand & near, axis=1)
    return outside, ambiguous


def _near_feature_points(V: np.ndarray, F: np.ndarray, rng: np.random.Generator, offsets=(1e-3, 1e-5)):
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    pts = []
    for delta in offsets:
        u = rng.normal(size=(len(V), 3))
        pts.append(V + delta * u / np.linalg.norm(u, axis=1, keepdims=True))
        tt = rng.uniform(0.05, 0.95, size=(len(edges), 1))
        base = V[edges[:, 0]] + tt * (V[edges[:, 1]] - V[edges[:, 0]])
        u = rng.normal(size=(len(edges), 3))
        pts.append(base + delta * u / np.linalg.norm(u, axis=1, keepdims=True))
    return np.vstack(pts)


def test_icosphere_sign_and_distance() -> None:
    V, F = _icosphere(2)
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(71)
    P = np.vstack([rng.uniform(-1.4, 1.4, size=(2500, 3)), _near_feature_points(V, F, rng)])
    # Exact inside test for a convex polyhedron: inside iff below every face plane.
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    margin = np.max(np.einsum("fa,nfa->nf", n, P[:, None] - tri[None, :, 0]), axis=1)
    keep = np.abs(margin) > 1e-12
    P, margin = P[keep], margin[keep]
    res = obstacle.compute_signed_distance(P)
    d_ref, _, _ = _ref_mesh_distance(P, V, F)
    wrong = np.sign(res.value) != np.sign(margin)
    assert not wrong.any(), f"{wrong.sum()} sign errors, e.g. x={P[wrong][:3]}, phi={res.value[wrong][:3]}"
    np.testing.assert_allclose(np.abs(res.value), d_ref, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(res.gradient, axis=1), 1.0, atol=1e-12)
    assert len(P) > 3500


def test_star_mesh_sign_by_ray_parity() -> None:
    V, F = _star_mesh()
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(72)
    P = np.vstack([rng.uniform(-1.4, 1.4, size=(2000, 3)), _near_feature_points(V, F, rng)])
    P = P[np.linalg.norm(P, axis=1) > 1e-3]
    outside, ambiguous = _ray_parity_outside(P, V, F)
    P, outside = P[~ambiguous], outside[~ambiguous]
    res = obstacle.compute_signed_distance(P)
    d_ref, _, _ = _ref_mesh_distance(P, V, F)
    np.testing.assert_allclose(np.abs(res.value), d_ref, rtol=1e-10, atol=1e-14)
    wrong = (res.value > 0) != outside
    assert not wrong.any(), f"{wrong.sum()} sign errors, e.g. x={P[wrong][:3]}, phi={res.value[wrong][:3]}"
    assert len(P) > 7000


def test_mesh_sign_against_vtk_interior_points() -> None:
    """Second independent inside test (VTK) on the non-convex mesh, away from the surface."""
    V, F = _star_mesh()
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(73)
    P = rng.uniform(-1.4, 1.4, size=(3000, 3))
    surf = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
    sel = pv.PolyData(P).select_interior_points(surf)
    inside_vtk = np.asarray(sel["selected_points"]).astype(bool)
    res = obstacle.compute_signed_distance(P)
    far = np.abs(res.value) > 1e-4
    assert np.all((res.value[far] < 0) == inside_vtk[far])


def test_mesh_with_very_different_triangle_sizes() -> None:
    """The closest-face search groups faces by size; every group must be searched with its own radius."""
    V, F = _icosphere(3)
    for factor, cap in ((3.0, V[:, 2] > 0.95), (15.0, V[:, 0] < -0.95)):
        V[cap] *= factor  # two spikes, whose side faces are far larger than the rest
    obstacle = MeshObstacle(V, F)
    assert len(obstacle._face_groups) > 2
    assert np.array_equal(np.sort(np.concatenate([g for g, _, _ in obstacle._face_groups])), np.arange(len(F)))
    rng = np.random.default_rng(74)
    P = np.vstack(
        [
            rng.uniform(-1.5, 1.5, size=(1500, 3)),
            rng.uniform([-16, -3, -3], [2, 3, 4], size=(1500, 3)),
            _near_feature_points(V, F, rng),
        ]
    )
    d_ref, _, _ = _ref_mesh_distance(P, V, F)
    res = obstacle.compute_signed_distance(P)
    np.testing.assert_allclose(np.abs(res.value), d_ref, rtol=1e-10, atol=1e-14)


def test_mesh_flipped_winding_is_reoriented() -> None:
    V, F = _star_mesh()
    rng = np.random.default_rng(74)
    P = rng.uniform(-1.4, 1.4, size=(1500, 3))
    a = MeshObstacle(V, F).compute_signed_distance(P)
    b = MeshObstacle(V, F[:, ::-1]).compute_signed_distance(P)
    np.testing.assert_allclose(b.value, a.value, atol=1e-14)
    np.testing.assert_allclose(b.gradient, a.gradient, atol=1e-12)
    np.testing.assert_allclose(b.hessian, a.hessian, atol=1e-10)
    # Center is inside.
    assert MeshObstacle(V, F[:, ::-1]).compute_signed_distance([[0.0, 0.0, 0.0]]).value[0] < 0


def test_mesh_inconsistent_winding_raises() -> None:
    V, F = _icosphere(2)
    F = F.copy()
    F[5] = F[5, ::-1]
    with pytest.raises(ValueError):
        MeshObstacle(V, F)


def test_mesh_degenerate_triangle_raises() -> None:
    V = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    with pytest.raises(ValueError):
        MeshObstacle(V, np.array([[0, 1, 2], [0, 1, 3]]))


def test_mesh_fd_with_region_exclusion() -> None:
    V, F = _star_mesh()
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(75)
    u = rng.normal(size=(1500, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    P = u * rng.uniform(0.6, 1.6, size=(1500, 1))
    w = rng.normal(size=(len(V), 3))
    radial = V / np.linalg.norm(V, axis=1, keepdims=True)
    # Along ±radial: vertex Voronoi regions of convex (outside) and concave (inside) vertices.
    near_vertex = np.vstack([V + 3e-2 * radial + 3e-3 * w, V - 3e-2 * radial + 3e-3 * w])
    P = np.vstack([P[:1000], _near_feature_points(V, F, rng, offsets=(2e-2,))[len(V) :: 4], near_vertex])
    h = 1e-6
    res = obstacle.compute_signed_distance(P)
    _, key0, cp0 = _ref_mesh_distance(P, V, F)
    np.testing.assert_allclose(res.closest, cp0, atol=1e-12)
    g_fd = np.zeros_like(P)
    H_fd = np.zeros((len(P), 3, 3))
    clean = np.abs(res.value) > 1e-4
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        rp, rm = obstacle.compute_signed_distance(P + e), obstacle.compute_signed_distance(P - e)
        g_fd[:, k] = (rp.value - rm.value) / (2 * h)
        H_fd[:, :, k] = (rp.gradient - rm.gradient) / (2 * h)
        clean &= (_ref_mesh_distance(P + e, V, F)[1] == key0) & (_ref_mesh_distance(P - e, V, F)[1] == key0)
    nF, nV = len(F), len(V)
    kinds = np.where(key0 < nF, 0, np.where(key0 < nF + nV * nV, 1, 2))
    for kind in (0, 1, 2):
        assert np.sum(clean & (kinds == kind)) >= 50, f"feature kind {kind} under-sampled"
    g_err = np.linalg.norm(g_fd - res.gradient, axis=1)
    H_norm = np.linalg.norm(res.hessian, axis=(1, 2))
    H_err = np.linalg.norm(H_fd - res.hessian, axis=(1, 2)) / np.where(H_norm > 0.0, H_norm, 1.0)
    assert np.max(g_err[clean]) < FD_RTOL, np.max(g_err[clean])
    assert np.max(H_err[clean]) < FD_RTOL, np.max(H_err[clean])
    np.testing.assert_allclose(np.linalg.norm(res.gradient, axis=1), 1.0, atol=1e-12)


def _plane_mesh(n: int = 5, size: float = 2.0):
    g = np.linspace(0.0, size, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            F += [[a, b, c], [a, c, d]]  # counter-clockwise seen from +z
    return V, np.array(F)


def test_open_plane_mesh_phi_equals_z() -> None:
    V, F = _plane_mesh()
    obstacle = MeshObstacle(V, F)
    assert not obstacle.is_closed
    rng = np.random.default_rng(76)
    P = np.column_stack(
        [rng.uniform(0.05, 1.95, size=(2000, 2)), rng.choice([-1, 1], 2000) * rng.uniform(1e-6, 0.8, 2000)]
    )
    res = obstacle.compute_signed_distance(P)
    np.testing.assert_allclose(res.value, P[:, 2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(res.gradient, np.tile([0, 0, 1.0], (len(P), 1)), atol=1e-12)
    np.testing.assert_allclose(res.hessian, 0.0, atol=1e-12)


def test_open_plane_mesh_above_edges_and_vertices() -> None:
    """φ = z is affine, so ∇²φ = 0 also where the projection lands exactly on a mesh edge or vertex."""
    V, F = _plane_mesh()
    obstacle = MeshObstacle(V, F)
    P = np.array(
        [
            [0.5, 0.5, 0.3],  # above an interior vertex
            [1.0, 1.0, -0.2],  # below an interior vertex
            [0.25, 0.5, 0.4],  # above an axis-aligned interior edge
            [0.25, 0.25, 0.4],  # above a diagonal interior edge
            [0.5, 0.75, -0.1],  # below an axis-aligned interior edge
        ]
    )
    res = obstacle.compute_signed_distance(P)
    np.testing.assert_allclose(res.value, P[:, 2], atol=1e-15)
    np.testing.assert_allclose(res.gradient, np.tile([0, 0, 1.0], (len(P), 1)), atol=1e-14)
    # FD of the gradient confirms the true Hessian is zero there.
    h = 1e-6
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        fd = (obstacle.compute_signed_distance(P + e).gradient - obstacle.compute_signed_distance(P - e).gradient) / (
            2 * h
        )
        np.testing.assert_allclose(fd, 0.0, atol=1e-9)
    np.testing.assert_allclose(
        res.hessian, 0.0, atol=1e-12, err_msg="MeshObstacle Hessian on coplanar-face edge/vertex is not zero"
    )


def test_closed_box_mesh_above_face_diagonal() -> None:
    """Closed triangulated cube: above the diagonal shared by two coplanar triangles, φ is affine (∇²φ = 0)."""
    cube = pv.Cube(x_length=1.0, y_length=1.0, z_length=1.0).triangulate().clean()
    V = np.asarray(cube.points, float)
    F = cube.faces.reshape(-1, 4)[:, 1:].astype(np.int64)
    obstacle = MeshObstacle(V, F)
    assert obstacle.is_closed
    top = [f for f in F if np.allclose(V[f, 2], 0.5)]
    assert len(top) == 2
    shared = sorted(set(top[0]) & set(top[1]))
    mid = V[shared].mean(axis=0)
    P = np.array([mid + [0, 0, 0.3], mid - [0, 0, 0.2]])  # outside above, inside below
    res = obstacle.compute_signed_distance(P)
    np.testing.assert_allclose(res.value, [0.3, -0.2], atol=1e-14)
    np.testing.assert_allclose(res.gradient, [[0, 0, 1.0], [0, 0, 1.0]], atol=1e-14)
    np.testing.assert_allclose(
        res.hessian, 0.0, atol=1e-12, err_msg="MeshObstacle Hessian above a coplanar diagonal edge is not zero"
    )


# ---------------------------------------------------------------------------
# Open meshes: face winding defines the free side (no reorientation)
# ---------------------------------------------------------------------------


def test_open_plane_mesh_winding_flip_and_beyond_boundary() -> None:
    V, F = _plane_mesh()
    up, down = MeshObstacle(V, F), MeshObstacle(V, F[:, ::-1])
    assert not up.is_closed and not down.is_closed
    rng = np.random.default_rng(77)
    # Footprint interior and well beyond the boundary edges/corners of the 2x2 patch.
    xy = rng.uniform(-1.5, 3.5, size=(3000, 2))
    z = rng.choice([-1, 1], 3000) * rng.uniform(1e-3, 1.0, 3000)
    P = np.column_stack([xy, z])
    a, b = up.compute_signed_distance(P), down.compute_signed_distance(P)
    d_ref, _, cp_ref = _ref_mesh_distance(P, V, F)
    np.testing.assert_allclose(np.abs(a.value), d_ref, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a.closest, cp_ref, atol=1e-12)
    # Winding +z: sign is sign(z) everywhere (the nearest feature's pseudonormal is +z).
    assert np.all(np.sign(a.value) == np.sign(z))
    # Flipped winding: the free side is -z; the field is exactly negated.
    np.testing.assert_allclose(b.value, -a.value, atol=1e-15)
    np.testing.assert_allclose(b.gradient, -a.gradient, atol=1e-12)
    np.testing.assert_allclose(b.hessian, -a.hessian, atol=1e-10)
    # Beyond the boundary the field is a (signed) point/line distance: |∇φ| = 1, ∇²φ ∇φ = 0.
    np.testing.assert_allclose(np.linalg.norm(a.gradient, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("nab,nb->na", a.hessian, a.gradient), 0.0, atol=1e-9)


def _icosphere_cap():
    """Open cap: icosphere faces with centroid z > 0.2 (a subset of a convex closed surface)."""
    V, F = _icosphere(2)
    keep = V[F].mean(axis=1)[:, 2] > 0.2
    return V, F, F[keep]


def test_open_curved_mesh_sign_follows_winding() -> None:
    """Away from the cap boundary, the open cap must reproduce the closed polyhedron's sign;
    with flipped winding (open meshes are not reoriented) the sign must flip."""
    V, F_closed, F_cap = _icosphere_cap()
    cap, cap_flipped = MeshObstacle(V, F_cap), MeshObstacle(V, F_cap[:, ::-1])
    assert not cap.is_closed
    rng = np.random.default_rng(78)
    P = np.vstack([rng.uniform(-1.4, 1.4, size=(4000, 3)), _near_feature_points(V, F_cap, rng)])
    # Closed-polyhedron side by exact half-space test (convex).
    tri = V[F_closed]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    margin = np.max(np.einsum("fa,nfa->nf", n, P[:, None] - tri[None, :, 0]), axis=1)
    # Only points whose closest cap feature is not on the cap boundary and whose closest
    # point on the cap is also the closest point on the closed surface.
    d_cap, key_cap, _ = _ref_mesh_distance(P, V, F_cap)
    d_closed, _, _ = _ref_mesh_distance(P, V, F_closed)
    boundary_vertices = np.unique(
        [
            e
            for e, c in zip(
                *np.unique(
                    np.sort(np.concatenate([F_cap[:, [0, 1]], F_cap[:, [1, 2]], F_cap[:, [2, 0]]]), axis=1),
                    axis=0,
                    return_counts=True,
                )
            )
            if c == 1
        ]
    )
    res = cap.compute_signed_distance(P)
    closest_on_boundary = (
        np.min(np.linalg.norm(res.closest[:, None] - V[boundary_vertices][None], axis=2), axis=1) < 0.35
    )  # generous: exclude everything whose closest point is near the rim
    sel = (np.abs(d_cap - d_closed) < 1e-12) & ~closest_on_boundary & (np.abs(margin) > 1e-12)
    assert sel.sum() > 800
    np.testing.assert_allclose(np.abs(res.value), d_cap, rtol=1e-10, atol=1e-14)
    wrong = np.sign(res.value[sel]) != np.sign(margin[sel])
    assert not wrong.any(), f"{wrong.sum()} sign errors on the open cap"
    flipped = cap_flipped.compute_signed_distance(P)
    np.testing.assert_allclose(flipped.value, -res.value, atol=1e-14)
    del key_cap


# ---------------------------------------------------------------------------
# Closed meshes with several components
# ---------------------------------------------------------------------------


def test_hollow_shell_sign() -> None:
    """Outer sphere (outward winding) + inner cavity (winding pointing into the cavity).

    The material is the shell 0.5 < |x| < 1: φ < 0 there, φ > 0 in the cavity and outside.
    Also with every face flipped (total signed volume < 0 -> auto-reoriented)."""
    V, F = _icosphere(2)
    Vs = np.vstack([V, 0.5 * V])
    Fs = np.vstack([F, (F + len(V))[:, ::-1]])
    P = np.array([[0.0, 0.0, 0.0], [0.1, -0.1, 0.2], [0.75, 0.0, 0.0], [0.0, -0.7, 0.1], [2.0, 0.0, 0.0]])
    expected = np.array([1, 1, -1, -1, 1])
    for faces in (Fs, Fs[:, ::-1]):
        obstacle = MeshObstacle(Vs, faces)
        assert obstacle.is_closed
        res = obstacle.compute_signed_distance(P)
        assert np.all(np.sign(res.value) == expected), res.value
        d_ref, _, _ = _ref_mesh_distance(P, Vs, Fs)
        np.testing.assert_allclose(np.abs(res.value), d_ref, rtol=1e-12)


def test_two_component_mesh_with_inverted_component() -> None:
    V, F = _icosphere(2)
    V2 = np.vstack([V, V + [3.0, 0.0, 0.0]])
    F2 = np.vstack([F, (F + len(V))[:, ::-1]])  # second sphere wound inward
    # Contract §1.4 / MeshObstacle docstring: closed components are reoriented, not rejected.
    obstacle = MeshObstacle(V2, F2)
    res = obstacle.compute_signed_distance([[0, 0, 0], [3, 0, 0], [1.5, 0, 0], [6, 0, 0]])
    assert np.all(np.sign(res.value) == [-1, -1, 1, 1]), res.value


def test_inverted_larger_component_and_three_level_nesting() -> None:
    """Per-component orientation: the inverted component is the larger one, and a solid
    ball sits inside the cavity of a hollow shell (nesting depth 0, 1, 2), with every
    combination of component windings."""
    V, F = _icosphere(2)
    # Small correct sphere at the origin, large (radius 2) inverted sphere at x = 5.
    V2 = np.vstack([V, 2.0 * V + [5.0, 0.0, 0.0]])
    F2 = np.vstack([F, (F + len(V))[:, ::-1]])
    res = MeshObstacle(V2, F2).compute_signed_distance([[0, 0, 0], [5, 0, 0], [2, 0, 0], [8, 0, 0]])
    assert np.all(np.sign(res.value) == [-1, -1, 1, 1]), res.value

    # Shell 0.6 < |x| < 1 with a solid ball |x| < 0.3 in its cavity.
    Vn = np.vstack([V, 0.6 * V, 0.3 * V])
    P = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.8, 0.0, 0.0], [1.5, 0.0, 0.0]])
    expected = np.array([-1, 1, -1, 1])
    for flips in np.ndindex(2, 2, 2):
        Fn = np.vstack([(F + k * len(V))[:, ::-1] if f else F + k * len(V) for k, f in enumerate(flips)])
        obstacle = MeshObstacle(Vn, Fn)
        assert obstacle.is_closed
        res = obstacle.compute_signed_distance(P)
        assert np.all(np.sign(res.value) == expected), (flips, res.value)


# ---------------------------------------------------------------------------
# Sign and FD very close to mesh edges and vertices
# ---------------------------------------------------------------------------


def test_star_mesh_sign_tiny_offsets_near_features() -> None:
    """Offsets 1e-8 around every vertex and edge of a non-convex mesh (convex and concave features)."""
    V, F = _star_mesh()
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(79)
    P = _near_feature_points(V, F, rng, offsets=(1e-8,))
    # Independent side test: for a star-shaped mesh, x is outside iff |x| exceeds the surface
    # radius along x/|x| (ray from the origin, exact intersection with the closest-hit triangle).
    outside, ambiguous = _ray_parity_outside(P, V, F)
    P, outside = P[~ambiguous], outside[~ambiguous]
    res = obstacle.compute_signed_distance(P)
    d_ref, _, _ = _ref_mesh_distance(P, V, F)
    np.testing.assert_allclose(np.abs(res.value), d_ref, rtol=1e-6, atol=1e-15)
    far_enough = d_ref > 1e-10  # sign undefined for points numerically on the surface
    wrong = (res.value > 0) != outside
    assert not (wrong & far_enough).any(), f"{(wrong & far_enough).sum()} sign errors at 1e-8 offsets"
    assert far_enough.sum() > 0.9 * len(P)


def test_mesh_fd_close_to_edges_and_vertices() -> None:
    """∇φ and ∇²φ by FD at distance 1e-3 from edges and vertices (Hessian ~ 1/d = 1e3)."""
    V, F = _star_mesh()
    obstacle = MeshObstacle(V, F)
    rng = np.random.default_rng(80)
    # Offsets along ± the (independently computed) mean normal of each edge and vertex
    # land in the edge/vertex Voronoi regions on the convex side (+) and concave side (-).
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True)
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges, inv = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    en = np.zeros((len(edges), 3))
    np.add.at(en, inv.ravel(), np.tile(fn, (3, 1)))
    en /= np.linalg.norm(en, axis=1, keepdims=True)
    mid = 0.5 * (V[edges[:, 0]] + V[edges[:, 1]])
    d0 = 1e-3
    jitter = lambda n: 0.2 * d0 * rng.normal(size=(n, 3))  # noqa: E731
    P = np.vstack(
        [
            V + d0 * vn,
            V - d0 * vn,  # vertex cones are narrow on a fine mesh: no jitter
            mid + d0 * en + jitter(len(mid)),
            mid - d0 * en + jitter(len(mid)),
        ]
    )
    P = P[rng.choice(len(P), 1500, replace=False)]
    h = 1e-7
    res = obstacle.compute_signed_distance(P)
    d0_ref, key0, cp0 = _ref_mesh_distance(P, V, F)
    # Points on the medial axis (e.g. inside a convex vertex) have tied closest points;
    # the distance must match everywhere, the closest point only where it is unique (clean).
    np.testing.assert_allclose(np.linalg.norm(P - res.closest, axis=1), d0_ref, rtol=1e-10)
    g_fd = np.zeros_like(P)
    H_fd = np.zeros((len(P), 3, 3))
    clean = np.ones(len(P), dtype=bool)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        rp, rm = obstacle.compute_signed_distance(P + e), obstacle.compute_signed_distance(P - e)
        g_fd[:, k] = (rp.value - rm.value) / (2 * h)
        H_fd[:, :, k] = (rp.gradient - rm.gradient) / (2 * h)
        clean &= (_ref_mesh_distance(P + e, V, F)[1] == key0) & (_ref_mesh_distance(P - e, V, F)[1] == key0)
    nF, nV = len(F), len(V)
    kinds = np.where(key0 < nF, 0, np.where(key0 < nF + nV * nV, 1, 2))
    for kind in (1, 2):
        assert np.sum(clean & (kinds == kind)) >= 100, f"feature kind {kind} under-sampled"
    np.testing.assert_allclose(res.closest[clean], cp0[clean], atol=1e-12)
    curved = clean & (kinds > 0)
    flat = clean & (kinds == 0)
    g_err = np.linalg.norm(g_fd - res.gradient, axis=1)
    H_err = np.linalg.norm(H_fd[curved] - res.hessian[curved], axis=(1, 2)) / np.linalg.norm(
        res.hessian[curved], axis=(1, 2)
    )
    assert np.max(g_err[clean]) < FD_RTOL, np.max(g_err[clean])
    assert np.max(H_err) < FD_RTOL, np.max(H_err)
    # Face regions: φ is affine, ∇²φ = 0 (relative to the 1/d0 = 1e3 curvature scale).
    np.testing.assert_array_equal(res.hessian[flat], 0.0)
    assert np.max(np.linalg.norm(H_fd[flat], axis=(1, 2))) < FD_RTOL / d0


# ---------------------------------------------------------------------------
# Review of the per-component orientation by nesting depth
# ---------------------------------------------------------------------------


def _torus(R: float = 2.0, r: float = 0.5, nu: int = 48, nv: int = 24):
    """Closed torus about the z axis, outward winding (positive signed volume)."""
    u, v = np.meshgrid(np.arange(nu) * 2 * np.pi / nu, np.arange(nv) * 2 * np.pi / nv, indexing="ij")
    V = np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    i, j = i.ravel(), j.ravel()

    def idx(a, b):
        return (a % nu) * nv + (b % nv)

    F = np.vstack(
        [
            np.column_stack([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)]),
            np.column_stack([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)]),
        ]
    )
    return V, F


def _signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    t = V[F]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _assemble(parts, flips):
    Vs, Fs, ranges, offset, start = [], [], [], 0, 0
    for (V, F), flip in zip(parts, flips):
        Vs.append(V)
        Fs.append((F[:, ::-1] if flip else F) + offset)
        ranges.append(slice(start, start + len(F)))
        offset += len(V)
        start += len(F)
    return np.vstack(Vs), np.vstack(Fs), ranges


def _check_component_orientation(parts, depths, P, expected_sign) -> None:
    """For every combination of input windings: the reoriented faces of component c have
    signed volume of sign (-1)^depth_c, and φ has the expected sign at the probe points."""
    for flips in np.ndindex(*(2,) * len(parts)):
        V, F, ranges = _assemble(parts, flips)
        obstacle = MeshObstacle(V, F)
        assert obstacle.is_closed
        for c, (rng_c, depth) in enumerate(zip(ranges, depths)):
            vol = _signed_volume(obstacle.vertices, obstacle.faces[rng_c])
            assert np.sign(vol) == (-1) ** depth, (flips, c, vol)
            # The component's face set is kept; only the winding may change.
            np.testing.assert_array_equal(np.sort(obstacle.faces[rng_c], axis=1), np.sort(F[rng_c], axis=1))
        res = obstacle.compute_signed_distance(P)
        assert np.all(np.sign(res.value) == expected_sign), (flips, res.value)


def test_torus_with_ball_in_hole_and_ball_in_tube() -> None:
    """Non-convex nesting: a ball in the torus hole is NOT nested (depth 0, even though it is
    inside the torus' bounding box and convex hull); a ball inside the solid tube is a
    cavity (depth 1). The generalized winding number must tell the two apart."""
    torus = _torus()
    Vb, Fb = _icosphere(2)
    hole_ball = (0.5 * Vb, Fb)
    tube_ball = (0.2 * Vb + [2.0, 0.0, 0.0], Fb)
    P = np.array([[0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [2.35, 0, 0], [3.0, 0, 0], [0, 0, 1.0]], dtype=float)
    expected = np.array([-1, 1, 1, -1, 1, 1])  # hole ball, gap, cavity in tube, tube material, outside, above
    _check_component_orientation([torus, hole_ball, tube_ball], [0, 0, 1], P, expected)


def test_sibling_cavities_and_ball_in_one_cavity() -> None:
    """Shell with two separate cavities (siblings, depth 1 each) and a solid ball in one
    cavity (depth 2). Depth is counted over containing components, not over siblings."""
    V, F = _icosphere(2)
    parts = [(3.0 * V, F), (V + [1.5, 0, 0], F), (V + [-1.5, 0, 0], F), (0.4 * V + [1.5, 0, 0], F)]
    P = np.array([[0, 0, 0], [1.5, 0, 0], [2.2, 0, 0], [-1.5, 0, 0], [-2.2, 0, 0], [0, 2.5, 0], [4, 0, 0]], dtype=float)
    expected = np.array([-1, -1, 1, 1, 1, -1, 1])
    _check_component_orientation(parts, [0, 1, 1, 2], P, expected)


@pytest.mark.parametrize("gap", [1e-3, 1e-9])
def test_thin_shell_nearly_coincident_components(gap: float) -> None:
    """Inner box offset by `gap` from the outer one: every probe vertex lies within ~gap of the
    other component, where the winding number must still be 0 or ±1 (not ~1/2)."""
    m = pv.Box(bounds=(-1, 1, -1, 1, -1, 1), level=2).triangulate().clean()
    V = np.asarray(m.points, np.float64)  # pyvista stores float32: scale in float64 below
    F = m.faces.reshape(-1, 4)[:, 1:].astype(np.int64)
    np.testing.assert_array_equal(np.max(np.abs(V), axis=1), 1.0)
    P = np.array([[0, 0, 0], [0, 0, 1.0 - 0.5 * gap], [0.3, 0.2, -(1.0 - 0.5 * gap)], [0, 0, 1.5]])
    _check_component_orientation([(V, F), ((1.0 - gap) * V, F)], [0, 1], P, np.array([1, -1, -1, 1]))


def test_single_component_and_open_mesh_faces_unchanged() -> None:
    """Single closed component: faces kept if wound outward, exactly reversed if inward.
    Open mesh: faces never touched."""
    V, F = _icosphere(2)
    np.testing.assert_array_equal(MeshObstacle(V, F).faces, F)
    flipped = F[:, ::-1]
    np.testing.assert_array_equal(MeshObstacle(V, flipped).faces, flipped[:, [0, 2, 1]])
    Vp, Fp = _plane_mesh()
    for faces in (Fp, Fp[:, ::-1]):
        obstacle = MeshObstacle(Vp, faces)
        assert not obstacle.is_closed
        np.testing.assert_array_equal(obstacle.faces, faces)


def test_orientation_memory_does_not_scale_with_component_count() -> None:
    import tracemalloc

    V, F = _icosphere(4)  # 5120 faces
    Vi, Fi = _icosphere(1)  # 80 faces
    rng = np.random.default_rng(310)

    def peak(n_islands: int) -> int:
        parts = [(10.0 * V, F)] + [(0.05 * Vi + rng.uniform(15, 30, 3), Fi) for _ in range(n_islands)]
        Vs, Fs, _ = _assemble(parts, [0] * len(parts))
        tracemalloc.start()
        MeshObstacle._orient_closed_components(Vs, Fs)
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return p

    p10, p80 = peak(10), peak(80)
    # Input grows by 1.1x (5920 -> 11520 faces); an O(F) algorithm stays within ~3x.
    assert p80 < 3.0 * p10, f"peak {p10 / 1e6:.0f} MB (10 islands) -> {p80 / 1e6:.0f} MB (80 islands)"


# ---------------------------------------------------------------------------
# Third review: bounding-box pruning and chunking of the nesting test
# ---------------------------------------------------------------------------
# The winding number of a closed component vanishes outside the solid, and every
# interior point of a closed polyhedron lies strictly inside its (closed) bounding
# box, so testing only probes inside the box is exact. These tests put probes where
# the pruning matters: inside the box but outside the solid (box corners of a
# sphere), on the box boundary, and many probes inside one large component.


def _random_islands(rng: np.random.Generator, n_cavity: int, n_corner: int, big_radius: float = 10.0):
    """Small balls inside a big ball (cavities, depth 1) and in the corners of its
    bounding box but outside it (depth 0)."""
    Vi, Fi = _icosphere(1)
    islands, depths = [], []
    for _ in range(n_cavity):
        d = _unit_vector(rng)
        islands.append((0.2 * Vi + d * rng.uniform(0.0, 0.85 * big_radius), Fi))
        depths.append(1)
    for _ in range(n_corner):
        corner = rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.75, 0.95, size=3) * big_radius
        assert np.linalg.norm(corner) > big_radius + 0.5  # outside the big ball, inside its box
        islands.append((0.2 * Vi + corner, Fi))
        depths.append(0)
    return islands, depths


def _unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def test_orientation_islands_inside_bounding_box() -> None:
    """Cavities inside a big ball must be wound inward and balls in the corners of its
    bounding box (inside the box, outside the solid) outward, for random input windings."""
    rng = np.random.default_rng(320)
    V, F = _icosphere(3)
    islands, depths = _random_islands(rng, 25, 25)
    parts = [(10.0 * V, F)] + islands
    depths = [0] + depths
    flips = rng.integers(0, 2, size=len(parts))
    Vs, Fs, ranges = _assemble(parts, flips)
    obstacle = MeshObstacle(Vs, Fs)
    for c, (rng_c, depth) in enumerate(zip(ranges, depths)):
        assert np.sign(_signed_volume(obstacle.vertices, obstacle.faces[rng_c])) == (-1) ** depth, c
    centers = np.array([Vp.mean(axis=0) for Vp, _ in islands])
    phi = obstacle.compute_signed_distance(centers).value
    # Cavity centers are free space (phi > 0); corner-ball centers are solid (phi < 0).
    np.testing.assert_array_equal(np.sign(phi), np.where(np.array(depths[1:]) == 1, 1.0, -1.0))


def test_orientation_probe_on_bounding_box_boundary() -> None:
    """A component whose probe vertex lies exactly on the bounding box of another (in the
    plane of one of its faces, outside that face) is not nested in it."""
    tet_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tet_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])  # outward
    small = (0.2 * tet_V + [1.0, 1.0, 0.0], tet_F)  # vertex 0 at (1, 1, 0): box corner of the big tet
    for order in ((small, (tet_V, tet_F)), ((tet_V, tet_F), small)):
        for flips in np.ndindex(2, 2):
            Vs, Fs, ranges = _assemble(list(order), flips)
            obstacle = MeshObstacle(Vs, Fs)
            for rng_c in ranges:
                assert _signed_volume(obstacle.vertices, obstacle.faces[rng_c]) > 0.0, (flips, order[0][0][0])


def test_orientation_memory_bounded_for_many_probes_inside_one_component() -> None:
    """All probes inside one large component's bounding box: peak memory of the nesting
    test must not grow with (probes x faces of the big component), only with the total
    face count. More islands add both probes and faces, so the check is that peak
    memory per face does not increase (the old O(C * F_k) workspace grew 4x for 3.1x faces)."""
    import tracemalloc

    V, F = _icosphere(4)  # 5120 faces
    rng = np.random.default_rng(321)

    def peak(n_islands: int) -> tuple[int, int]:
        islands, _ = _random_islands(rng, n_islands, 0)
        Vs, Fs, _ = _assemble([(10.0 * V, F)] + islands, [0] * (n_islands + 1))
        tracemalloc.start()
        MeshObstacle._orient_closed_components(Vs, Fs)
        _, p = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return p, len(Fs)

    (p_small, f_small), (p_large, f_large) = peak(150), peak(600)
    assert p_large / f_large <= 1.1 * p_small / f_small, (
        f"peak {p_small / 1e6:.0f} MB ({f_small} faces, 150 probes) -> "
        f"{p_large / 1e6:.0f} MB ({f_large} faces, 600 probes)"
    )


def test_zero_volume_closed_component_rejected_or_unsigned() -> None:
    import warnings

    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    F = np.array([[0, 1, 2], [0, 2, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            obstacle = MeshObstacle(V, F)
        except ValueError:
            return
    assert np.all(np.isfinite(obstacle.edge_pseudonormals))
    phi = obstacle.compute_signed_distance(np.array([[0.2, 0.2, 0.1], [0.2, 0.2, -0.1]])).value
    np.testing.assert_allclose(phi, [0.1, 0.1])
