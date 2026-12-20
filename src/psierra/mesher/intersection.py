"""Self-intersection test for triangulated surfaces.

Two triangles intersect if they share a point that is not on a common node or edge; touching
counts. Three cases cover every pair of triangles with non-zero area:

1. No common node: an edge of one triangle meets the other triangle.
2. One common node v: take a second common point q and follow the ray from v through q. It leaves
   one of the triangles first, through the edge opposite v, so that edge meets the other triangle.
3. A common edge ab, with opposite nodes c and d: the triangles are coplanar and c, d lie on the
   same side of ab (a fold). Triangles with the same three nodes coincide.

Cases 1 and 2 need only pairs of an edge and a triangle without a common node; they are tested by
`psierra.contact.intersection.SegmentTriangleIntersection`, which is exact for coplanar pairs.
Case 3 uses the same error-bounded signs with an exact fallback.

Acceleration: candidate pairs come from the spatial hash of the contact broad phase; both stages
are vectorized over the pairs.

Reference: Ericson (2005), Real-Time Collision Detection, §5.2-5.3.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, triu

from psierra.contact.broadphase import SpatialHashBroadPhase
from psierra.contact.intersection import SegmentTriangleIntersection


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

        meets = SegmentTriangleIntersection.compute(self.nodes, self.edges[edge], self.faces[face])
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
        kernel = SegmentTriangleIntersection
        undecided = np.flatnonzero(kernel.compute_sign(*np.moveaxis(self.nodes[corners], 1, 0)) == 0)
        if undecided.size == 0:
            return coincident
        a, b, c, d = kernel.compute_exact_coordinates(self.nodes, corners[undecided])
        normal_c, normal_d = kernel.cross(b - a, c - a), kernel.cross(b - a, d - a)
        folded = (kernel.dot(normal_c, d - a) == 0) & (kernel.dot(normal_c, normal_d) > 0)
        return np.concatenate([coincident, pairs[undecided[folded]]])
