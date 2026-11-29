"""Independent reference geometry for the contact v2 Phase 2 tests.

Nothing here imports ``psierra.contact``: the distances are written from the
textbook closest-point constructions so the tests do not inherit a bug from
the implementation under test.

- point–segment: clamped orthogonal projection.
- point–triangle: orthogonal projection onto the plane when it falls inside
  (barycentric coordinates >= 0), otherwise the minimum over the three edges
  (Ericson, *Real-Time Collision Detection*, §5.1.5).
- segment–segment: the unconstrained critical point of |a(u) - b(v)|^2 when it
  lies in [0, 1]^2, otherwise the minimum of the four endpoint–segment
  distances (the minimum of a convex quadratic over a square is interior or on
  its boundary). Exact for parallel segments as well (Ericson §5.1.9).
"""

from __future__ import annotations

import numpy as np


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points p (N, 3) to segments [a, b] (N, 3)."""
    ab = b - a
    t = np.einsum("na,na->n", p - a, ab) / np.einsum("na,na->n", ab, ab)
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1)


def point_triangle_distance(p: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    """Distance of points p (N, 3) to triangles (t0, t1, t2), each (N, 3)."""
    p, t0, t1, t2 = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (p, t0, t1, t2))
    e1, e2 = t1 - t0, t2 - t0
    n = np.cross(e1, e2)
    nn = np.einsum("na,na->n", n, n)
    w = p - t0
    # Barycentric coordinates of the projection (Cramer's rule with the normal).
    b1 = np.einsum("na,na->n", np.cross(w, e2), n) / nn
    b2 = np.einsum("na,na->n", np.cross(e1, w), n) / nn
    inside = (b1 >= 0.0) & (b2 >= 0.0) & (b1 + b2 <= 1.0)
    plane = np.abs(np.einsum("na,na->n", w, n)) / np.sqrt(nn)
    edges = np.minimum.reduce(
        [point_segment_distance(p, t0, t1), point_segment_distance(p, t1, t2), point_segment_distance(p, t2, t0)]
    )
    return np.where(inside, np.minimum(plane, edges), edges)


def segment_segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> np.ndarray:
    """Distance between segments [a0, a1] and [b0, b1], each (N, 3)."""
    a0, a1, b0, b1 = (np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (a0, a1, b0, b1))
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.einsum("na,na->n", d1, d1)
    e = np.einsum("na,na->n", d2, d2)
    b = np.einsum("na,na->n", d1, d2)
    c = np.einsum("na,na->n", d1, r)
    f = np.einsum("na,na->n", d2, r)
    den = a * e - b * b
    ok = den > 1e-14 * a * e
    safe = np.where(ok, den, 1.0)
    u = (b * f - c * e) / safe
    v = (a * f - b * c) / safe
    interior = ok & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    d_int = np.linalg.norm(a0 + u[:, None] * d1 - b0 - v[:, None] * d2, axis=1)
    d_bnd = np.minimum.reduce(
        [
            point_segment_distance(a0, b0, b1),
            point_segment_distance(a1, b0, b1),
            point_segment_distance(b0, a0, a1),
            point_segment_distance(b1, a0, a1),
        ]
    )
    return np.where(interior, np.minimum(d_int, d_bnd), d_bnd)


def grid_sheet(nx: int, ny: int, h: float, *, diagonal: str = "alternate") -> tuple[np.ndarray, np.ndarray]:
    """Flat (nx+1) x (ny+1) vertex grid in z = 0 with spacing h, triangles wound +z."""
    gx, gy = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h, indexing="ij")
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    idx = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    faces = []
    for i in range(nx):
        for j in range(ny):
            v00, v10, v11, v01 = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            if diagonal == "alternate" and (i + j) % 2:
                faces += [[v00, v10, v01], [v10, v11, v01]]
            else:
                faces += [[v00, v10, v11], [v00, v11, v01]]
    return X, np.array(faces, dtype=np.int64)


def triangle_areas(X: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = X[F]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def barrier(s: np.ndarray, s_hat: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contract §1.3: b(s) = -(s - ŝ)^2 ln(s/ŝ) for s < ŝ, and b', b'' (written out independently)."""
    s = np.asarray(s, dtype=np.float64)
    act = s < s_hat
    b = np.where(act, -((s - s_hat) ** 2) * np.log(np.where(act, s, s_hat) / s_hat), 0.0)
    db = np.where(act, -2.0 * (s - s_hat) * np.log(np.where(act, s, s_hat) / s_hat) - (s - s_hat) ** 2 / s, 0.0)
    d2b = np.where(
        act,
        -2.0 * np.log(np.where(act, s, s_hat) / s_hat) - 4.0 * (s - s_hat) / s + (s - s_hat) ** 2 / s**2,
        0.0,
    )
    return b, db, d2b
