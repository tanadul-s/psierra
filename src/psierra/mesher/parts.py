"""Connected parts of a closed surface and how they are nested."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csgraph

from psierra.contact.obstacle import MeshObstacle


@dataclass(frozen=True)
class SurfaceParts:
    """
    Edge-connected parts of a closed, consistently wound surface without self-intersections.

    Part k encloses the signed volume V_k = (1/6) sum_{f in k} x0 . (x1 x x2), positive if its
    normals point away from the enclosed space. Its parent is the innermost part that contains it.
    One node per part decides containment, by the sign of the pseudonormal distance to the other
    part; nodes outside the bounding box of a part are skipped.

    Attributes:
    -----------
    label : np.ndarray of shape (F,)
        Part index of each triangle. Parts are numbered by their first triangle.
    volume : np.ndarray of shape (C,)
        Signed volume V_k [L^3].
    parent : np.ndarray of shape (C,)
        Index of the parent, or -1 for a part that lies in no other part.
    depth : np.ndarray of shape (C,)
        Number of parts that contain the part.
    """

    label: np.ndarray
    volume: np.ndarray
    parent: np.ndarray
    depth: np.ndarray

    @classmethod
    def from_arrays(cls, nodes: np.ndarray, faces: np.ndarray) -> SurfaceParts:
        """Finds the parts of the triangles `faces` (F, 3) on `nodes` (N, 3)."""
        label, first_face = cls.compute_labels(faces)
        n_parts = len(first_face)
        tri = nodes[faces]
        face_volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
        volume = np.bincount(label, weights=face_volume, minlength=n_parts)

        inside = np.zeros((n_parts, n_parts), dtype=bool)  # inside[c, k]: part k contains part c
        if n_parts > 1:
            probe = nodes[faces[first_face, 0]]
            for k in range(n_parts):
                part_faces = faces[label == k]
                used, local = np.unique(part_faces, return_inverse=True)
                corners = nodes[used]
                in_box = np.all((probe >= corners.min(axis=0)) & (probe <= corners.max(axis=0)), axis=1)
                in_box[k] = False
                candidates = np.flatnonzero(in_box)
                if candidates.size == 0:
                    continue
                solid = MeshObstacle(corners, local.reshape(part_faces.shape))
                # A probe deep inside can need every face, so bound the pairs per query to about 2^19
                for chunk in np.array_split(candidates, 1 + candidates.size * len(part_faces) // (1 << 19)):
                    inside[chunk, k] = solid.compute_signed_distance(probe[chunk]).value < 0.0
        depth = inside.sum(axis=1)
        parent = np.where(depth > 0, np.argmax(np.where(inside, depth[None, :], -1), axis=1), -1)
        return cls(label=label, volume=volume, parent=parent, depth=depth)

    @staticmethod
    def compute_labels(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Part index of each triangle (F,) and the first triangle of each part (C,), for any
        triangles (F, 3), closed or not. Parts are edge-connected and numbered by first triangle.
        """
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, edge_of = np.unique(edges, axis=0, return_inverse=True)
        rows = np.tile(np.arange(len(faces)), 3)
        incidence = coo_matrix((np.ones(len(rows)), (rows, edge_of.ravel()))).tocsr()
        label = csgraph.connected_components(incidence @ incidence.T, directed=False)[1]
        _, first_face, label = np.unique(label, return_index=True, return_inverse=True)
        order = np.argsort(first_face)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return rank[label], first_face[order]

    @property
    def in_solid(self) -> np.ndarray:
        """True for parts that lie directly inside a part with V > 0, shape (C,)."""
        return (self.parent >= 0) & (self.volume[self.parent] > 0.0)
