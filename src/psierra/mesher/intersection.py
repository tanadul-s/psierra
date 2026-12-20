"""Self-intersection test for triangulated surfaces.

Two triangles intersect if they share a point that is not on a common node or edge; touching
counts. Three cases cover every pair of triangles with non-zero area:

1. No common node: an edge of one triangle meets the other triangle.
2. One common node v: take a second common point q and follow the ray from v through q. It leaves
   one of the triangles first, through the edge opposite v, so that edge meets the other triangle.
3. A common edge ab, with opposite nodes c and d: the triangles are coplanar and c, d lie on the
   same side of ab (a fold). Triangles with the same three nodes coincide.

Cases 1 and 2 need only pairs of an edge and a triangle without a common node. With the signed
volume

    o(p; q, r, s) = (q - p) . ((r - p) x (s - p))      [L^3]

the segment p0 p1 meets the triangle abc if p0 and p1 are not strictly on one side of its plane,
o(p0; a, b, c) o(p1; a, b, c) <= 0, and the line p0 p1 does not pass outside the triangle:
o(p0; p1, a, b), o(p0; p1, b, c), o(p0; p1, c, a) contain no two opposite signs. If both end points
lie in the plane, the test is done in 2D with the separating axis theorem.

Rounding: signs are first evaluated in float64 and accepted only if |o| exceeds a forward error
bound. Pairs that stay undecided, mostly coplanar ones, are repeated in exact integer arithmetic
on the stored coordinates.

Acceleration: candidate pairs come from the spatial hash of the contact broad phase; both stages
are vectorized over the pairs.

References:
- Ericson (2005), Real-Time Collision Detection, §5.2 (separating axes) and §5.3 (segment-triangle).
- Shewchuk (1997), Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric
  Predicates, Discrete & Computational Geometry 18 (error-bounded orientation tests).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, triu

from psierra.contact.broadphase import SpatialHashBroadPhase


class SelfIntersectionDetector:
    """
    Finds the triangles of one surface that intersect or touch each other.

    Triangles with exactly zero area are only tested through their edges.

    Parameters:
    -----------
    nodes : np.ndarray of shape (N, 3)
        Node coordinates [L]. Nodes at the same position must already be merged, otherwise
        neighbouring triangles count as touching.
    faces : np.ndarray of shape (F, 3)
        Triangles with three different nodes each.
    """

    # Shewchuk's bound for o() is (7 + 56 u) u times the permanent, u = 2^-53; 16 u leaves a margin.
    _RELATIVE_ERROR = 16.0 * 2.0**-53

    def __init__(self, nodes: np.ndarray, faces: np.ndarray) -> None:
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        directed = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        self.edges, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        self._face_edges = edge_of.reshape(3, -1).T  # (F, 3) edge indices of each face

    def find_intersecting_triangles(self) -> np.ndarray:
        """Returns the sorted indices of all triangles that intersect or touch another triangle."""
        hit = np.zeros(len(self.faces), dtype=bool)

        # Cases 1 and 2: every face at a piercing edge meets the pierced face as well
        edge, face = self._find_piercing_pairs()
        edge_hit = np.zeros(len(self.edges), dtype=bool)
        edge_hit[edge] = True
        hit[face] = True
        hit |= np.any(edge_hit[self._face_edges], axis=1)

        # Case 3
        hit[self._find_folded_pairs().ravel()] = True
        return np.flatnonzero(hit)

    # =========================================================================
    # Pair tests
    # =========================================================================

    def _find_piercing_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Edge and face indices of all pairs without a common node that meet."""
        pairs = SpatialHashBroadPhase(self.faces, self.edges).find_edge_face_overlaps(self.nodes)
        edge, face = pairs[:, 0], pairs[:, 1]
        separate = np.all(self.edges[edge][:, :, None] != self.faces[face][:, None, :], axis=(1, 2))
        edge, face = edge[separate], face[separate]

        corners = np.concatenate([self.edges[edge], self.faces[face]], axis=1)  # p0, p1, a, b, c
        p0, p1, a, b, c = np.moveaxis(self.nodes[corners], 1, 0)
        side = np.stack([self._compute_sign(p0, a, b, c), self._compute_sign(p1, a, b, c)])
        turn = np.stack([self._compute_sign(p0, p1, u, v) for u, v in ((a, b), (b, c), (c, a))])
        # Sign 0 means undecided. A single pair of certain opposite turns already rules a hit out.
        miss = (np.abs(side.sum(axis=0)) == 2) | (np.any(turn > 0, axis=0) & np.any(turn < 0, axis=0))
        meets = ~miss & np.all(side != 0, axis=0) & np.all(turn != 0, axis=0)

        undecided = np.flatnonzero(~miss & ~meets)
        if undecided.size:
            meets[undecided] = self._segment_meets_triangle(*self._get_exact_corners(corners[undecided]))
        return edge[meets], face[meets]

    def _find_folded_pairs(self) -> np.ndarray:
        """(n, 2) indices of faces with a common edge that coincide or are folded onto each other."""
        n_faces = len(self.faces)
        rows = np.repeat(np.arange(n_faces), 3)
        incidence = coo_matrix((np.ones(3 * n_faces, dtype=np.int64), (rows, self._face_edges.ravel()))).tocsr()
        shared = triu(incidence @ incidence.T, k=1).tocoo()
        pairs = np.column_stack([shared.row, shared.col]).astype(np.int64)
        coincident = pairs[shared.data == 3]
        pairs = pairs[shared.data == 1]
        if len(pairs) == 0:
            return coincident

        f, g = self.faces[pairs[:, 0]], self.faces[pairs[:, 1]]
        f_opposite = np.all(f[:, :, None] != g[:, None, :], axis=2)  # one True per row
        g_opposite = np.all(g[:, :, None] != f[:, None, :], axis=2)
        corners = np.column_stack([f[~f_opposite].reshape(-1, 2), f[f_opposite], g[g_opposite]])  # a, b, c, d
        undecided = np.flatnonzero(self._compute_sign(*np.moveaxis(self.nodes[corners], 1, 0)) == 0)
        if undecided.size == 0:
            return coincident
        a, b, c, d = self._get_exact_corners(corners[undecided])
        normal_c, normal_d = self._cross(b - a, c - a), self._cross(b - a, d - a)
        folded = (self._dot(normal_c, d - a) == 0) & (self._dot(normal_c, normal_d) > 0)
        return np.concatenate([coincident, pairs[undecided[folded]]])

    # =========================================================================
    # Float64 filter and exact arithmetic
    # =========================================================================

    @classmethod
    def _compute_sign(cls, p: np.ndarray, q: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Sign of o(p; q, r, s) if it is certain in float64, otherwise 0."""
        u, v, w = q - p, r - p, s - p
        value = np.einsum("ij,ij->i", u, np.cross(v, w))
        u, v, w = np.abs(u), np.abs(v), np.abs(w)
        permanent = np.zeros(len(u))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            permanent += u[:, i] * (v[:, j] * w[:, k] + v[:, k] * w[:, j])
        return np.where(np.abs(value) > cls._RELATIVE_ERROR * permanent, np.sign(value), 0.0).astype(np.int64)

    def _get_exact_corners(self, corners: np.ndarray) -> np.ndarray:
        """Coordinates of (n, k) node indices as Python integers on one common scale, shape (k, n, 3)."""
        used, local = np.unique(corners, return_inverse=True)
        mantissa, exponent = np.frexp(self.nodes[used])
        mantissa = (mantissa * 2.0**53).astype(np.int64)  # exact: float64 has 53 significant bits
        nonzero = mantissa != 0
        lowest = exponent[nonzero].min() if np.any(nonzero) else 0
        shift = np.where(nonzero, exponent - lowest, 0)
        integers = mantissa.astype(object) * np.array([1 << int(k) for k in shift.ravel()], object).reshape(shift.shape)
        return np.moveaxis(integers[local.reshape(corners.shape)], 1, 0)

    @staticmethod
    def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Row-wise cross product that also works for integer objects."""
        return np.stack(
            [u[:, (k + 1) % 3] * v[:, (k + 2) % 3] - u[:, (k + 2) % 3] * v[:, (k + 1) % 3] for k in range(3)], 1
        )

    @staticmethod
    def _dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Row-wise dot product that also works for integer objects."""
        return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]

    @classmethod
    def _segment_meets_triangle(
        cls, p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
    ) -> np.ndarray:
        """Exact closed segment-triangle test on integer coordinates; False for zero-area triangles."""
        normal = cls._cross(b - a, c - a)
        side0, side1 = cls._dot(normal, p0 - a), cls._dot(normal, p1 - a)
        in_plane = (side0 == 0) & (side1 == 0)
        turn = np.stack([cls._dot(p1 - p0, cls._cross(u - p0, v - p0)) for u, v in ((a, b), (b, c), (c, a))])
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
