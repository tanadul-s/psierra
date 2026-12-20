"""Robust intersection test between segments and triangles.

With the signed volume

    o(p; q, r, s) = (q - p) . ((r - p) x (s - p))      [L^3]

the segment p0 p1 meets the triangle abc if p0 and p1 are not strictly on one side of its plane,
o(p0; a, b, c) o(p1; a, b, c) <= 0, and the line p0 p1 does not pass outside the triangle:
o(p0; p1, a, b), o(p0; p1, b, c), o(p0; p1, c, a) contain no two opposite signs. If both end points
lie in the plane, the test is done in 2D with the separating axis theorem. Touching counts.

Rounding: for nearly coplanar pairs the computed signs are noise, so triangles in one flat face
would appear to cross. Signs are therefore accepted in float64 only if |o| exceeds a forward error
bound; undecided pairs are repeated in exact integer arithmetic on the stored coordinates.

Acceleration: both stages are vectorized over the pairs, and the exact stage only runs on the
undecided ones.

References:
- Ericson (2005), Real-Time Collision Detection, §5.2 (separating axes) and §5.3 (segment-triangle).
- Shewchuk (1997), Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
  Predicates, Discrete & Computational Geometry 18 (error-bounded orientation tests).
"""

from __future__ import annotations

import numpy as np


class SegmentTriangleIntersection:
    """Closed segment-triangle intersection test; zero-area triangles are never hit."""

    # Shewchuk's bound for o() is (7 + 56 u) u times the permanent, u = 2^-53; 16 u leaves a margin.
    _RELATIVE_ERROR = 16.0 * 2.0**-53

    @classmethod
    def compute(cls, x: np.ndarray, segments: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """
        Tests n pairs of a segment and a triangle.

        Parameters:
        -----------
        x : np.ndarray of shape (N, 3)
            Coordinates [L].
        segments : np.ndarray of shape (n, 2)
            Rows of x for the end points p0, p1 of each segment.
        triangles : np.ndarray of shape (n, 3)
            Rows of x for the corners a, b, c of each triangle.

        Returns:
        --------
        np.ndarray of shape (n,)
            True where the segment and the triangle have a common point.
        """
        corners = np.concatenate([segments, triangles], axis=1)
        p0, p1, a, b, c = np.moveaxis(x[corners], 1, 0)
        side = np.stack([cls.compute_sign(p0, a, b, c), cls.compute_sign(p1, a, b, c)])
        turn = np.stack([cls.compute_sign(p0, p1, u, v) for u, v in ((a, b), (b, c), (c, a))])
        # Sign 0 means undecided. A single pair of certain opposite turns already rules a hit out.
        miss = (np.abs(side.sum(axis=0)) == 2) | (np.any(turn > 0, axis=0) & np.any(turn < 0, axis=0))
        meets = ~miss & np.all(side != 0, axis=0) & np.all(turn != 0, axis=0)

        undecided = np.flatnonzero(~miss & ~meets)
        if undecided.size:
            meets[undecided] = cls._compute_exact(*cls.compute_exact_coordinates(x, corners[undecided]))
        return meets

    @classmethod
    def compute_sign(cls, p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Sign of o(p; q, r, s) if it is certain in float64, otherwise 0."""
        u, v, w = q - p, r - p, s - p
        value = np.einsum("ij,ij->i", u, np.cross(v, w))
        u, v, w = np.abs(u), np.abs(v), np.abs(w)
        permanent = np.zeros(len(u))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            permanent += u[:, i] * (v[:, j] * w[:, k] + v[:, k] * w[:, j])
        return np.where(np.abs(value) > cls._RELATIVE_ERROR * permanent, np.sign(value), 0.0).astype(np.int64)

    @staticmethod
    def compute_exact_coordinates(x: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Coordinates of (n, k) node indices as Python integers on one common scale, shape (k, n, 3)."""
        used, local = np.unique(corners, return_inverse=True)
        mantissa, exponent = np.frexp(x[used])
        mantissa = (mantissa * 2.0**53).astype(np.int64)  # exact: float64 has 53 significant bits
        nonzero = mantissa != 0
        lowest = exponent[nonzero].min() if np.any(nonzero) else 0
        shift = np.where(nonzero, exponent - lowest, 0)
        integers = mantissa.astype(object) * np.array([1 << int(k) for k in shift.ravel()], object).reshape(shift.shape)
        return np.moveaxis(integers[local.reshape(corners.shape)], 1, 0)

    @staticmethod
    def cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Row-wise cross product that also works for integer objects."""
        return np.stack(
            [u[:, (k + 1) % 3] * v[:, (k + 2) % 3] - u[:, (k + 2) % 3] * v[:, (k + 1) % 3] for k in range(3)], 1
        )

    @staticmethod
    def dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Row-wise dot product that also works for integer objects."""
        return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]

    @classmethod
    def _compute_exact(cls, p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Exact closed segment-triangle test on integer coordinates; False for zero-area triangles."""
        normal = cls.cross(b - a, c - a)
        side0, side1 = cls.dot(normal, p0 - a), cls.dot(normal, p1 - a)
        in_plane = (side0 == 0) & (side1 == 0)
        turn = np.stack([cls.dot(p1 - p0, cls.cross(u - p0, v - p0)) for u, v in ((a, b), (b, c), (c, a))])
        inside = np.all(turn >= 0, axis=0) | np.all(turn <= 0, axis=0)
        meets = ~in_plane & (side0 * side1 <= 0) & inside

        flat = np.flatnonzero(in_plane & np.any(normal != 0, axis=1))
        if flat.size:
            # Project along an axis with a non-zero normal component; this keeps the 2D topology.
            drop = np.argmax(normal[flat] != 0, axis=1)
            axes = np.array([[1, 2], [2, 0], [0, 1]])[drop]
            rows = np.arange(flat.size)[:, None]
            q0, q1, qa, qb, qc = (x[flat][rows, axes] for x in (p0, p1, a, b, c))

            def area(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
                """Twice the signed area of the 2D triangle uvw."""
                return (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[:, 0] - u[:, 0])

            winding = np.where(area(qa, qb, qc) > 0, 1, -1)
            separated = np.zeros(flat.size, dtype=bool)
            for u, v in ((qa, qb), (qb, qc), (qc, qa)):
                separated |= (winding * area(u, v, q0) < 0) & (winding * area(u, v, q1) < 0)
            across = np.stack([area(q0, q1, q) for q in (qa, qb, qc)])
            separated |= np.all(across > 0, axis=0) | np.all(across < 0, axis=0)
            meets[flat] = ~separated
        return meets
