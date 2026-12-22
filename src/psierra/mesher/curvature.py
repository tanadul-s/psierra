"""Discrete curvature of a triangulated surface at its nodes.

With θ_j^f the angle of triangle f at node j, and α_ij, β_ij the two angles opposite edge ij
(Meyer, Desbrun, Schröder & Barr 2003):

    mean curvature normal    **K**_i = 1/(2 A_i) sum_j (cot α_ij + cot β_ij) (x_i - x_j) = 2 H_i n_i
    mean curvature           H_i = |**K**_i| / 2                                   [1/L]
    Gaussian curvature       K_i = (2π - sum_f θ_i^f) / A_i   (scalar; **K**_i is the vector)   [1/L^2]
    largest |curvature|      κ_i = |H_i| + sqrt(max(H_i^2 - K_i, 0))                 [1/L]

A_i is the mixed area: the Voronoi area of node i in each non-obtuse triangle,
(1/8) (|x_i - x_j|^2 cot θ_k + |x_i - x_k|^2 cot θ_j); half the triangle area at its obtuse
corner and a quarter at the other two corners of an obtuse triangle. The areas tile the surface.

κ is the larger principal curvature in magnitude: κ = 1/R on a sphere and on a cylinder of
radius R, where H alone gives only 1/(2R) for the cylinder. On a sharp edge the discrete H grows
like (dihedral angle) / h with h the local edge length, so sharp edges have large κ.

Nodes on an open edge get H = K = κ = 0: the angle defect is not defined there.

Acceleration: all triangles are processed at once and summed per node with `bincount`.

References:
- Meyer, Desbrun, Schröder & Barr (2003), Discrete Differential-Geometry Operators for
  Triangulated 2-Manifolds, Visualization and Mathematics III, §3.3-3.5 and §4.
- Botsch et al. (2010), Polygon Mesh Processing, ch. 3 (discrete curvature).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceCurvature:
    """
    Discrete mean, Gaussian and largest curvature at each node. Build it with `from_arrays`.

    Attributes:
    -----------
    mean : np.ndarray of shape (N,)
        |H| [1/L].
    gaussian : np.ndarray of shape (N,)
        K [1/L^2].
    largest : np.ndarray of shape (N,)
        κ = |H| + sqrt(max(H^2 - K, 0)) [1/L].
    area : np.ndarray of shape (N,)
        Mixed area A_i [L^2]; 0 at unused nodes.
    """

    mean: np.ndarray
    gaussian: np.ndarray
    largest: np.ndarray
    area: np.ndarray

    @classmethod
    def from_arrays(cls, nodes: np.ndarray, faces: np.ndarray) -> SurfaceCurvature:
        """Curvature of the triangles `faces` (F, 3) on `nodes` (N, 3)."""
        n = len(nodes)
        x = nodes[faces]  # (F, 3, 3) corners
        # Edge opposite corner c: e[:, c] = x[c+2] - x[c+1]
        e = np.roll(x, -2, axis=1) - np.roll(x, -1, axis=1)
        twice_area = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
        # Angle at corner c between the edges to the other two corners
        to_next, to_prev = np.roll(x, -1, axis=1) - x, np.roll(x, -2, axis=1) - x
        dot = np.einsum("fcd,fcd->fc", to_next, to_prev)
        cross = np.linalg.norm(np.cross(to_next, to_prev), axis=2)
        theta = np.arctan2(cross, dot)  # (F, 3)
        cot = dot / np.maximum(cross, np.finfo(float).tiny)

        # Mixed area per corner
        sq = np.einsum("fcd,fcd->fc", e, e)  # |edge opposite c|^2
        voronoi = (
            np.roll(sq, -1, axis=1) * np.roll(cot, -1, axis=1) + np.roll(sq, -2, axis=1) * np.roll(cot, -2, axis=1)
        ) / 8.0
        area = twice_area / 2.0
        obtuse = theta > np.pi / 2.0
        corner_area = np.where(
            obtuse.any(axis=1, keepdims=True), np.where(obtuse, area[:, None] / 2.0, area[:, None] / 4.0), voronoi
        )
        A = np.bincount(faces.ravel(), weights=corner_area.ravel(), minlength=n)

        # Cotangent Laplacian: edge opposite corner c joins corners c+1 and c+2, weight cot θ_c
        a, b = np.roll(faces, -1, axis=1).ravel(), np.roll(faces, -2, axis=1).ravel()
        w = cot.ravel()[:, None] * (nodes[a] - nodes[b])  # contribution to node a; minus to node b
        Lx = np.zeros((n, 3))
        for d in range(3):
            Lx[:, d] = np.bincount(a, weights=w[:, d], minlength=n) - np.bincount(b, weights=w[:, d], minlength=n)
        angle_sum = np.bincount(faces.ravel(), weights=theta.ravel(), minlength=n)

        used = A > 0.0
        safe_A = np.where(used, A, 1.0)
        H = np.where(used, np.linalg.norm(Lx, axis=1) / (4.0 * safe_A), 0.0)
        K = np.where(used, (2.0 * np.pi - angle_sum) / safe_A, 0.0)

        # Nodes on open edges: angle defect and Laplacian are not defined
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        unique, count = np.unique(edges, axis=0, return_counts=True)
        border = np.zeros(n, dtype=bool)
        border[unique[count == 1].ravel()] = True
        H[border], K[border] = 0.0, 0.0
        largest = H + np.sqrt(np.maximum(H * H - K, 0.0))
        return cls(mean=H, gaussian=K, largest=largest, area=A)
