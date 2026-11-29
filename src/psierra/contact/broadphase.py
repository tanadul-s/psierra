"""Broad phase: candidate primitive pairs from axis-aligned boxes in a uniform spatial hash.

Contact v2, Phase 2 (see ``.agents/contracts/contact_v2.md`` §2.4).

Each primitive (vertex, edge, triangle) gets an axis-aligned box that contains
it at x and, when a step dx is given, along the whole linear path x + t dx,
t ∈ [0, 1] (the hull of the vertex boxes at x and x + dx contains every convex
combination of the vertices at every t). Every box is inflated by half the
query distance δ on each side, so two primitives whose Euclidean distance is
< δ at some t have overlapping boxes (|Δ_axis| <= distance on each axis). The
returned pairs are therefore a superset of

    {pairs with distance < δ at x}                 (dx = None)
    {pairs that come within δ for some t ∈ [0, 1]}  (dx given).

Box overlaps are found with a uniform hash grid: each box is registered in
every cell it covers, pairs are formed inside each cell, deduplicated, and the
exact box-overlap test removes hash false positives.

Cost: each box is registered in (extent / cell + 1)^3 cells, so a very large
swept box (a fast vertex) or a cell much smaller than the boxes grows the
number of entries cubically. The default cell is the larger of δ and the mean
box extent.

Vectorization: all box/cell enumeration, per-cell pairing and deduplication use
NumPy sort/repeat/unique; there are no Python loops over primitives.

Reference: Ericson, *Real-Time Collision Detection*, §7.1 (uniform grids).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidatePairs:
    """Candidate primitive pairs (indices into the broad phase's vertices, faces, edges).

    Attributes:
        point_triangle: (n_pt, 2) rows [vertex, face].
        edge_edge: (n_ee, 2) rows [edge a, edge b] with a < b.
    """

    point_triangle: np.ndarray
    edge_edge: np.ndarray


class SpatialHashBroadPhase:
    """Uniform spatial hash over primitive boxes.

    Args:
        faces: (n_f, 3) triangle vertex indices.
        edges: (n_e, 2) edge vertex indices.
        cell_size: hash cell size [L]. Default: the larger of the query
            distance δ and the mean box extent, chosen per query.
    """

    def __init__(self, faces: np.ndarray, edges: np.ndarray, cell_size: float | None = None) -> None:
        self.faces = np.asarray(faces, dtype=np.int64)
        self.edges = np.asarray(edges, dtype=np.int64)
        if cell_size is not None and (not np.isfinite(cell_size) or cell_size <= 0.0):
            raise ValueError("cell_size must be finite and positive")
        self.cell_size = cell_size

    def find_candidates(self, x: np.ndarray, dx: np.ndarray | None, inflation: float) -> CandidatePairs:
        """Candidate vertex–face and edge–edge pairs.

        Args:
            x: (n_v, 3) vertex positions [L].
            dx: (n_v, 3) step, or None for a static query.
            inflation: query distance δ >= 0 [L].
        """
        x = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(x)) or (dx is not None and not np.all(np.isfinite(dx))):
            raise ValueError("x and dx must be finite")
        if not np.isfinite(inflation) or inflation < 0.0:
            raise ValueError("inflation must be finite and nonnegative")
        lo_v, hi_v = x.copy(), x.copy()
        if dx is not None:
            y = x + np.asarray(dx, dtype=np.float64)
            lo_v, hi_v = np.minimum(x, y), np.maximum(x, y)
        half = 0.5 * inflation
        lo_v, hi_v = lo_v - half, hi_v + half
        lo_f, hi_f = lo_v[self.faces].min(axis=1), hi_v[self.faces].max(axis=1)
        lo_e, hi_e = lo_v[self.edges].min(axis=1), hi_v[self.edges].max(axis=1)

        if self.cell_size is not None:
            cell = self.cell_size
        else:
            extents = np.concatenate([hi_f - lo_f, hi_e - lo_e]).max(axis=1)
            cell = max(float(inflation), float(extents.mean()) if extents.size else 0.0)
            if cell <= 0.0:
                cell = 1.0
        origin = np.minimum.reduce([lo_v.min(axis=0), lo_f.min(axis=0), lo_e.min(axis=0)])

        pt = self._overlapping_pairs((lo_v, hi_v), (lo_f, hi_f), origin, cell, same_set=False)
        ee = self._overlapping_pairs((lo_e, hi_e), (lo_e, hi_e), origin, cell, same_set=True)
        return CandidatePairs(point_triangle=pt, edge_edge=ee)

    def find_edge_face_overlaps(self, x: np.ndarray) -> np.ndarray:
        """(n, 2) rows [edge, face] whose static boxes at x overlap (for intersection tests)."""
        x = np.asarray(x, dtype=np.float64)
        lo_f, hi_f = x[self.faces].min(axis=1), x[self.faces].max(axis=1)
        lo_e, hi_e = x[self.edges].min(axis=1), x[self.edges].max(axis=1)
        if self.cell_size is not None:
            cell = self.cell_size
        else:
            extents = np.concatenate([hi_f - lo_f, hi_e - lo_e]).max(axis=1)
            cell = float(extents.mean()) if extents.size and extents.mean() > 0.0 else 1.0
        origin = np.minimum(lo_f.min(axis=0), lo_e.min(axis=0))
        return self._overlapping_pairs((lo_e, hi_e), (lo_f, hi_f), origin, cell, same_set=False)

    @staticmethod
    def _cell_entries(lo: np.ndarray, hi: np.ndarray, origin: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
        """(box id, cell coordinates) for every cell each box covers."""
        c0 = np.floor((lo - origin) / cell).astype(np.int64)
        c1 = np.floor((hi - origin) / cell).astype(np.int64)
        span = c1 - c0 + 1  # (n, 3)
        counts = span.prod(axis=1)
        box = np.repeat(np.arange(len(lo)), counts)
        local = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        sy, sz = span[box, 1], span[box, 2]
        ix = local // (sy * sz)
        iy = (local // sz) % sy
        iz = local % sz
        coords = c0[box] + np.column_stack([ix, iy, iz])
        return box, coords

    @classmethod
    def _overlapping_pairs(
        cls,
        boxes_a: tuple[np.ndarray, np.ndarray],
        boxes_b: tuple[np.ndarray, np.ndarray],
        origin: np.ndarray,
        cell: float,
        same_set: bool,
    ) -> np.ndarray:
        lo_a, hi_a = boxes_a
        lo_b, hi_b = boxes_b
        if len(lo_a) == 0 or len(lo_b) == 0:
            return np.zeros((0, 2), dtype=np.int64)
        box_a, cells_a = cls._cell_entries(lo_a, hi_a, origin, cell)
        box_b, cells_b = cls._cell_entries(lo_b, hi_b, origin, cell)
        # Label cells consistently across both sets.
        _, label = np.unique(np.vstack([cells_a, cells_b]), axis=0, return_inverse=True)
        label = label.ravel()
        label_a, label_b = label[: len(box_a)], label[len(box_a):]
        n_cells = int(label.max()) + 1

        order_b = np.argsort(label_b, kind="stable")
        box_b, label_b = box_b[order_b], label_b[order_b]
        count_b = np.bincount(label_b, minlength=n_cells)
        start_b = np.cumsum(count_b) - count_b

        # Each A entry pairs with every B entry of its cell.
        reps = count_b[label_a]
        first = np.repeat(box_a, reps)
        offset = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        second = box_b[np.repeat(start_b[label_a], reps) + offset]
        if same_set:
            keep = first < second
            first, second = first[keep], second[keep]
        if first.size == 0:
            return np.zeros((0, 2), dtype=np.int64)
        key = first * np.int64(len(lo_b)) + second
        key = np.unique(key)
        first, second = key // len(lo_b), key % len(lo_b)
        # Exact AABB overlap test (removes pairs that only share a hash cell).
        overlap = np.all((lo_a[first] <= hi_b[second]) & (lo_b[second] <= hi_a[first]), axis=1)
        return np.column_stack([first[overlap], second[overlap]])
