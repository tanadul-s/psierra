"""Squared distances between surface primitives with exact derivatives.

Contact (see ``.claude/memory/contracts/contact.md`` §1.2).

Four pair types are supported, with local coordinates q = [x0, ..., x_{k-1}]
(k vertices, 3k DOFs):

- point–triangle (k = 4): ``x0`` = point, ``x1..x3`` = triangle vertices
- edge–edge      (k = 4): ``x0, x1`` = edge a,  ``x2, x3`` = edge b
- point–edge     (k = 3): ``x0`` = point, ``x1, x2`` = edge vertices
- point–point    (k = 2): ``x0``, ``x1``

Point–edge and point–point pairs are the correction terms of the improved max
approximator (contract §1.3a).

The distance is evaluated on the branch selected by the closest features
(point–point, point–edge, point–triangle, edge–edge). On every branch the
residual between the two closest points is affine in the projection
parameters z (dimension 0, 1 or 2) and linear in q:

    r(q, z) = sum_i w_i(z) x_i,   w(z) = w0 + W z

so one formula gives value, gradient and Hessian of the squared distance
s(q) = min_z |r|^2 for all branches. With f(q, z) = |r|^2 and z* the
stationary point (envelope theorem / implicit differentiation):

    grad s = f_q = 2 w ⊗ r                        (12,)
    Hess s = f_qq - f_qz f_zz^{-1} f_zq           (12, 12)
    f_qq = 2 (w w^T) ⊗ I3,   f_zz = 2 D D^T,
    f_qz[(i,a), j] = 2 (W_ij r_a + w_i D_ja),   D_j = sum_i W_ij x_i

Squared distance is C^1 across branch boundaries (distance to a convex set);
the Hessian is piecewise smooth. Exception: for edge pairs with
sin^2(angle) below ``EdgeEdgeDistance.parallel_tolerance`` (1e-20) the edges
are treated as parallel and a boundary branch is used; there the gradient is
not ds/dq if the exact minimizer is interior. Exactly parallel overlapping
edges have a non-unique minimizer and s is not twice differentiable there. Everything is vectorized over pairs.

Units: coordinates [L], s [L^2], gradient [L], Hessian [-].

References: Ericson, *Real-Time Collision Detection*, §5.1.5 (closest point
on triangle) and §5.1.9 (closest points of two segments); Li et al. (2020),
*Incremental Potential Contact*, §4 and supplement (distance branches and
edge–edge mollifier).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class TriangleRegion(IntEnum):
    """Voronoi region of a triangle containing the closest point (Ericson §5.1.5)."""

    FACE = 0
    VERTEX_0 = 1
    VERTEX_1 = 2
    VERTEX_2 = 3
    EDGE_01 = 4
    EDGE_12 = 5
    EDGE_20 = 6


class PointTriangleBranch(IntEnum):
    """Distance branch of a point–triangle pair (point = x0, triangle = x1, x2, x3)."""

    POINT_POINT_0 = 0  # closest to triangle vertex x1
    POINT_POINT_1 = 1  # closest to triangle vertex x2
    POINT_POINT_2 = 2  # closest to triangle vertex x3
    POINT_EDGE_01 = 3  # closest to edge (x1, x2)
    POINT_EDGE_12 = 4  # closest to edge (x2, x3)
    POINT_EDGE_20 = 5  # closest to edge (x3, x1)
    POINT_TRIANGLE = 6  # closest to the face interior


class EdgeEdgeBranch(IntEnum):
    """Distance branch of an edge–edge pair (edge a = x0, x1; edge b = x2, x3)."""

    A0_B0 = 0
    A0_B1 = 1
    A1_B0 = 2
    A1_B1 = 3
    A0_EDGE_B = 4
    A1_EDGE_B = 5
    B0_EDGE_A = 6
    B1_EDGE_A = 7
    EDGE_EDGE = 8


class PointEdgeBranch(IntEnum):
    """Distance branch of a point–edge pair (point = x0, edge = x1, x2)."""

    POINT_POINT_0 = 0  # closest to edge vertex x1
    POINT_POINT_1 = 1  # closest to edge vertex x2
    POINT_EDGE = 2  # closest to the edge interior


def _unit(i: int, k: int = 4) -> np.ndarray:
    e = np.zeros(k)
    e[i] = 1.0
    return e


# Branch tables: residual weights w(z) = w0 + W z over the four local vertices.
_PT_BRANCHES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    PointTriangleBranch.POINT_POINT_0: (_unit(0) - _unit(1), np.zeros((4, 0))),
    PointTriangleBranch.POINT_POINT_1: (_unit(0) - _unit(2), np.zeros((4, 0))),
    PointTriangleBranch.POINT_POINT_2: (_unit(0) - _unit(3), np.zeros((4, 0))),
    # r = p - t_i - u (t_j - t_i)
    PointTriangleBranch.POINT_EDGE_01: (_unit(0) - _unit(1), (_unit(1) - _unit(2))[:, None]),
    PointTriangleBranch.POINT_EDGE_12: (_unit(0) - _unit(2), (_unit(2) - _unit(3))[:, None]),
    PointTriangleBranch.POINT_EDGE_20: (_unit(0) - _unit(3), (_unit(3) - _unit(1))[:, None]),
    # r = p - t0 - u (t1 - t0) - v (t2 - t0)
    PointTriangleBranch.POINT_TRIANGLE: (
        _unit(0) - _unit(1),
        np.column_stack([_unit(1) - _unit(2), _unit(1) - _unit(3)]),
    ),
}

_EE_BRANCHES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    EdgeEdgeBranch.A0_B0: (_unit(0) - _unit(2), np.zeros((4, 0))),
    EdgeEdgeBranch.A0_B1: (_unit(0) - _unit(3), np.zeros((4, 0))),
    EdgeEdgeBranch.A1_B0: (_unit(1) - _unit(2), np.zeros((4, 0))),
    EdgeEdgeBranch.A1_B1: (_unit(1) - _unit(3), np.zeros((4, 0))),
    # r = a_i - b0 - v (b1 - b0)
    EdgeEdgeBranch.A0_EDGE_B: (_unit(0) - _unit(2), (_unit(2) - _unit(3))[:, None]),
    EdgeEdgeBranch.A1_EDGE_B: (_unit(1) - _unit(2), (_unit(2) - _unit(3))[:, None]),
    # r = b_j - a0 - u (a1 - a0)
    EdgeEdgeBranch.B0_EDGE_A: (_unit(2) - _unit(0), (_unit(0) - _unit(1))[:, None]),
    EdgeEdgeBranch.B1_EDGE_A: (_unit(3) - _unit(0), (_unit(0) - _unit(1))[:, None]),
    # r = a0 + u (a1 - a0) - b0 - v (b1 - b0)
    EdgeEdgeBranch.EDGE_EDGE: (
        _unit(0) - _unit(2),
        np.column_stack([_unit(1) - _unit(0), _unit(2) - _unit(3)]),
    ),
}


_PE_BRANCHES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    PointEdgeBranch.POINT_POINT_0: (_unit(0, 3) - _unit(1, 3), np.zeros((3, 0))),
    PointEdgeBranch.POINT_POINT_1: (_unit(0, 3) - _unit(2, 3), np.zeros((3, 0))),
    # r = p - e0 - u (e1 - e0)
    PointEdgeBranch.POINT_EDGE: (_unit(0, 3) - _unit(1, 3), (_unit(1, 3) - _unit(2, 3))[:, None]),
}

# r = p - q
_PP_BRANCHES: dict[int, tuple[np.ndarray, np.ndarray]] = {0: (np.array([1.0, -1.0]), np.zeros((2, 0)))}


@dataclass(frozen=True)
class SquaredDistance:
    """Squared distance of N primitive pairs and its derivatives.

    Attributes:
        value: (N,) squared distance s [L^2].
        gradient: (N, 3k) ds/dq [L] (see the module note on nearly parallel edges);
            k = 4 (point–triangle, edge–edge), 3 (point–edge), 2 (point–point).
        hessian: (N, 3k, 3k) d^2 s / dq^2 [-], symmetric.
        branch: (N,) branch id (``PointTriangleBranch``, ``EdgeEdgeBranch``,
            ``PointEdgeBranch``; 0 for point–point).
    """

    value: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray
    branch: np.ndarray


class _AffineBranchKernel:
    """Value, gradient and Hessian of s = min_z |sum_i w_i(z) x_i|^2 on one branch.

    Works for any number k of local vertices (k = len(w0)): 4 for point–triangle
    and edge–edge, 3 for point–edge, 2 for point–point. Local DOFs are 3k.
    """

    @staticmethod
    def compute(x: np.ndarray, w0: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate s, grad s, Hess s for pairs ``x`` of shape (N, k, 3)."""
        n, k = x.shape[0], len(w0)
        nz = W.shape[1]
        r0 = np.einsum("i,nia->na", w0, x)  # (N, 3)
        if nz:
            D = np.einsum("ij,nia->nja", W, x)  # (N, nz, 3), D_j = sum_i W_ij x_i
            A = np.einsum("nja,nka->njk", D, D)  # (N, nz, nz)
            if nz == 2:
                # Nearly parallel D0, D1 (thin triangle, nearly parallel edges) make the
                # normal equations A z = -D r0 ill-conditioned. Instead of inverting A,
                # use the dual basis of span(D0, D1), n = D0 x D1, |n|^2 = det A:
                #     D0* = (D1 x n)/|n|^2,  D1* = (n x D0)/|n|^2,  D_j* . D_k = delta_jk,
                # so z = -D* r0 (Binet-Cauchy), followed by one refinement step
                # z <- z - D* r that removes the in-plane residual left by roundoff.
                nvec = np.cross(D[:, 0], D[:, 1])
                det = np.einsum("na,na->n", nvec, nvec)
                D_dual = (
                    np.stack([np.cross(D[:, 1], nvec), np.cross(nvec, D[:, 0])], axis=1) / det[:, None, None]
                )  # (N, 2, 3)
                z = -np.einsum("nja,na->nj", D_dual, r0)
                r = r0 + np.einsum("nj,nja->na", z, D)
                z = z - np.einsum("nja,na->nj", D_dual, r)
                n_hat = nvec / np.sqrt(det)[:, None]
                Q = np.einsum("na,nb->nab", n_hat, n_hat)  # I - P_plane = n^ n^T
            else:
                D_dual = D / A  # (N, 1, 3), D* = D / |D|^2
                z = -np.einsum("nja,na->nj", D_dual, r0)
                Q = np.eye(3)[None] - np.einsum("na,nb->nab", D[:, 0], D_dual[:, 0])
            w = w0[None, :] + z @ W.T  # (N, 4)
            r = r0 + np.einsum("nj,nja->na", z, D)
        else:
            w = np.broadcast_to(w0, (n, k))
            r = r0
        s = np.einsum("na,na->n", r, r)
        gradient = (2.0 * w[:, :, None] * r[:, None, :]).reshape(n, 3 * k)

        if not nz:
            eye3 = np.eye(3)
            return s, gradient, 2.0 * np.einsum("ni,nj,ab->niajb", w, w, eye3).reshape(n, 3 * k, 3 * k)
        # Hess s = f_qq - f_qz f_zz^{-1} f_zq with f_qq = 2 (w w^T) (x) I3,
        # f_qz[(i,a), j] = 2 (W_ij r_a + w_i D_ja), f_zz^{-1} = A^{-1}/2 and A^{-1} D = D*.
        # Expanding the product analytically avoids the cancellation of
        # f_qq - (w D-part) in floating point:
        #   Hess s = 2 (w w^T) (x) Q - 2 (W M W^T) (x) r r^T - 2 (C + C^T),
        #   Q = I - D^T D*  (= n^ n^T for nz = 2),  M = D* D*^T = A^{-1},
        #   C[(i,a),(l,b)] = (W D*)_{ib} r_a w_l.
        M = np.einsum("nja,nka->njk", D_dual, D_dual)
        WD = np.einsum("ij,njb->nib", W, D_dual)  # (N, k, 3)
        H = 2.0 * np.einsum("ni,nl,nab->nialb", w, w, Q)
        H -= 2.0 * np.einsum("ij,njk,lk,na,nb->nialb", W, M, W, r, r)
        C = np.einsum("nib,na,nl->nialb", WD, r, w)
        H -= 2.0 * (C + np.einsum("nialb->nlbia", C))
        hessian = H.reshape(n, 3 * k, 3 * k)
        hessian = 0.5 * (hessian + np.swapaxes(hessian, 1, 2))
        return s, gradient, hessian

    @staticmethod
    def compute_residual(x: np.ndarray, w0: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weights w(z*) (N, k) and residual r = sum_i w_i x_i (N, 3), same z as ``compute``."""
        n, nz = x.shape[0], W.shape[1]
        r = np.einsum("i,nia->na", w0, x)
        if not nz:
            return np.broadcast_to(w0, (n, len(w0))).copy(), r
        r0 = r
        D = np.einsum("ij,nia->nja", W, x)
        if nz == 2:
            nvec = np.cross(D[:, 0], D[:, 1])
            det = np.einsum("na,na->n", nvec, nvec)
            D_dual = np.stack([np.cross(D[:, 1], nvec), np.cross(nvec, D[:, 0])], axis=1) / det[:, None, None]
            z = -np.einsum("nja,na->nj", D_dual, r0)
            r = r0 + np.einsum("nj,nja->na", z, D)
            z = z - np.einsum("nja,na->nj", D_dual, r)
        else:
            D_dual = D / np.einsum("nja,nka->njk", D, D)
            z = -np.einsum("nja,na->nj", D_dual, r0)
        return w0[None, :] + z @ W.T, r0 + np.einsum("nj,nja->na", z, D)

    @staticmethod
    def compute_value(x: np.ndarray, w0: np.ndarray, W: np.ndarray) -> np.ndarray:
        """Squared distance s only (same z as ``compute``; no derivatives)."""
        _, r = _AffineBranchKernel.compute_residual(x, w0, W)
        return np.einsum("na,na->n", r, r)


def _as_pairs(points: np.ndarray, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == len(shape) - 1:
        array = array[None]
    if array.shape[1:] != shape[1:] or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite with shape (N, {', '.join(map(str, shape[1:]))})")
    return array


class PointTriangleDistance:
    """Point–triangle squared distance, closest points, and exact derivatives."""

    # Relative tolerance for rejecting degenerate (zero-area) triangles.
    degenerate_tolerance: float = 1e-12

    @classmethod
    def compute_closest_points(
        cls, points: np.ndarray, triangles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest point on each triangle to each point.

        Face interior if the in-plane projection lies inside the triangle
        (dual-basis coordinates, robust for thin triangles), otherwise the
        nearest point of the three edges (cf. Ericson §5.1.5).

        Limitation: for very thin triangles the region is limited by the
        conditioning of the input itself. Rounding the vertices tilts the plane
        by about eps / a_rel (a_rel = 2·area / longest edge^2), which shifts the
        projection of a point at height h by about h·eps / a_rel. When that is
        comparable to the triangle width a_rel·L, the face/boundary decision for
        the intended (unrounded) geometry is no longer determined by the float
        data; the result is backward stable (exact for an input within a few ulp),
        tested against exact arithmetic down to a_rel = 1e-11. Likewise the
        face-branch gradient has a condition number of about h·eps / a_rel^2, so
        the 1e-6 accuracy target needs a_rel >~ 5e-6 at h = 0.1 L. Triangles with
        a_rel below ``degenerate_tolerance`` (1e-12) are rejected; thin triangles
        above it are accepted with this reduced accuracy.

        Args:
            points: (N, 3) query points [L].
            triangles: (N, 3, 3) triangle vertices [L].

        Returns:
            closest: (N, 3) closest points [L].
            barycentric: (N, 3) weights of the closest point (nonnegative, sum 1).
            region: (N,) ``TriangleRegion`` of the closest point.

        Raises:
            ValueError: for non-finite input or a degenerate triangle.
        """
        p = _as_pairs(points, "points", (0, 3))
        tri = _as_pairs(triangles, "triangles", (0, 3, 3))
        if len(p) != len(tri):
            raise ValueError("points and triangles must have the same length")
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b - a, c - a
        twice_area = np.linalg.norm(np.cross(ab, ac), axis=1)
        scale = np.maximum.reduce(
            [
                np.einsum("ij,ij->i", ab, ab),
                np.einsum("ij,ij->i", ac, ac),
                np.einsum("ij,ij->i", c - b, c - b),
            ]
        )
        if np.any(twice_area <= cls.degenerate_tolerance * scale) or np.any(scale == 0.0):
            raise ValueError("Degenerate triangle: nonzero relative area required")

        def dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return np.einsum("ij,ij->i", u, v)

        # Face test with the dual basis of span(ab, ac) instead of Ericson's
        # va, vb, vc (differences of products that cancel for thin triangles):
        # n = ab x ac, ab* = (ac x n)/|n|^2, ac* = (n x ab)/|n|^2, and the
        # in-plane coordinates of p are v = ab*.(p - a), w = ac*.(p - a), refined
        # once with the in-plane residual. The triangle is convex, so if the
        # projection lies outside it the closest point is on the boundary: the
        # nearest of the three point-segment problems.
        ap = p - a
        nvec = np.cross(ab, ac)
        nn = dot(nvec, nvec)
        ab_dual = np.cross(ac, nvec) / nn[:, None]
        ac_dual = np.cross(nvec, ab) / nn[:, None]
        v, w = dot(ab_dual, ap), dot(ac_dual, ap)
        res = ap - v[:, None] * ab - w[:, None] * ac
        v, w = v + dot(ab_dual, res), w + dot(ac_dual, res)
        face = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)

        n = len(p)
        bary = np.column_stack([1.0 - v - w, v, w])
        region = np.full(n, int(TriangleRegion.FACE), dtype=np.int64)

        def point_segment(s0: np.ndarray, s1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d = s1 - s0
            t = np.clip(dot(p - s0, d) / dot(d, d), 0.0, 1.0)
            e = p - s0 - t[:, None] * d
            return dot(e, e), t

        # (start vertex, end vertex, edge region, start/end barycentric slots)
        edges = [
            (a, b, TriangleRegion.VERTEX_0, TriangleRegion.VERTEX_1, TriangleRegion.EDGE_01, 0, 1),
            (b, c, TriangleRegion.VERTEX_1, TriangleRegion.VERTEX_2, TriangleRegion.EDGE_12, 1, 2),
            (c, a, TriangleRegion.VERTEX_2, TriangleRegion.VERTEX_0, TriangleRegion.EDGE_20, 2, 0),
        ]
        results = [point_segment(e[0], e[1]) for e in edges]
        best = np.argmin(np.column_stack([r[0] for r in results]), axis=1)
        for k, (_, _, start, end, on_edge, i0, i1) in enumerate(edges):
            sel = ~face & (best == k)
            t = results[k][1][sel]
            weights = np.zeros((sel.sum(), 3))
            weights[:, i0], weights[:, i1] = 1.0 - t, t
            bary[sel] = weights
            region[sel] = np.where(t <= 0.0, int(start), np.where(t >= 1.0, int(end), int(on_edge)))

        closest = np.einsum("ni,nia->na", bary, tri)
        return closest, bary, region

    @classmethod
    def compute_branch(cls, points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Return the ``PointTriangleBranch`` of each pair."""
        _, _, region = cls.compute_closest_points(points, triangles)
        mapping = np.empty(7, dtype=np.int64)
        mapping[TriangleRegion.FACE] = PointTriangleBranch.POINT_TRIANGLE
        mapping[TriangleRegion.VERTEX_0] = PointTriangleBranch.POINT_POINT_0
        mapping[TriangleRegion.VERTEX_1] = PointTriangleBranch.POINT_POINT_1
        mapping[TriangleRegion.VERTEX_2] = PointTriangleBranch.POINT_POINT_2
        mapping[TriangleRegion.EDGE_01] = PointTriangleBranch.POINT_EDGE_01
        mapping[TriangleRegion.EDGE_12] = PointTriangleBranch.POINT_EDGE_12
        mapping[TriangleRegion.EDGE_20] = PointTriangleBranch.POINT_EDGE_20
        return mapping[region]

    @classmethod
    def compute_squared_distance(cls, points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
        """Squared distance s [L^2] only, for N point–triangle pairs (same branch and z as ``compute``)."""
        p = _as_pairs(points, "points", (0, 3))
        tri = _as_pairs(triangles, "triangles", (0, 3, 3))
        branch = cls.compute_branch(p, tri)
        x = np.concatenate([p[:, None, :], tri], axis=1)
        return _evaluate_branch_values(x, branch, _PT_BRANCHES)

    @classmethod
    def compute_residual(cls, points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest-feature weights w (N, 4) and residual r = sum_i w_i x_i (N, 3), |r|^2 = s.

        x = [point, t0, t1, t2]; the weights on the triangle vertices sum to the
        negative of the point weight (r is a difference of closest points).
        """
        p = _as_pairs(points, "points", (0, 3))
        tri = _as_pairs(triangles, "triangles", (0, 3, 3))
        branch = cls.compute_branch(p, tri)
        x = np.concatenate([p[:, None, :], tri], axis=1)
        return _evaluate_branch_residuals(x, branch, _PT_BRANCHES)

    @classmethod
    def compute(cls, points: np.ndarray, triangles: np.ndarray) -> SquaredDistance:
        """Squared distance, gradient and Hessian for N point–triangle pairs.

        Args:
            points: (N, 3) points [L].
            triangles: (N, 3, 3) triangle vertices [L].

        Returns:
            ``SquaredDistance`` with local DOF order [point, t0, t1, t2].
        """
        p = _as_pairs(points, "points", (0, 3))
        tri = _as_pairs(triangles, "triangles", (0, 3, 3))
        branch = cls.compute_branch(p, tri)
        x = np.concatenate([p[:, None, :], tri], axis=1)  # (N, 4, 3)
        return _evaluate_branches(x, branch, _PT_BRANCHES)


class EdgeEdgeDistance:
    """Edge–edge squared distance and exact derivatives."""

    # Relative tolerance on sin^2(angle) = |da x db|^2 / (|da|^2 |db|^2) below which
    # edges are treated as parallel for branch selection (the minimum is then taken on
    # the segment boundary). |da x db| is computed directly, so it is accurate to about
    # eps / sin(angle) relative; 1e-20 (angle ~ 1e-10 rad) is where that accuracy is
    # lost. Below it, the boundary branch is used even if the exact minimizer is
    # interior, and ``gradient`` is not ds/dq; the edge-edge mollifier (m ~ sin^2/1e-3)
    # makes the contribution of this error to the contact potential negligible.
    parallel_tolerance: float = 1e-20

    @classmethod
    def compute_branch(cls, edges_a: np.ndarray, edges_b: np.ndarray) -> np.ndarray:
        """Return the ``EdgeEdgeBranch`` of each pair (Ericson §5.1.9).

        The interior (edge–edge) branch is used when the unconstrained closest
        points of the two lines lie strictly inside both segments and the edges
        are not parallel. Otherwise the minimum lies on the boundary of the
        parameter square, i.e. one of the four point–segment problems.
        """
        ea = _as_pairs(edges_a, "edges_a", (0, 2, 3))
        eb = _as_pairs(edges_b, "edges_b", (0, 2, 3))
        if len(ea) != len(eb):
            raise ValueError("edges_a and edges_b must have the same length")
        a0, a1, b0, b1 = ea[:, 0], ea[:, 1], eb[:, 0], eb[:, 1]
        da, db, r = a1 - a0, b1 - b0, a0 - b0
        aa = np.einsum("ij,ij->i", da, da)
        bb = np.einsum("ij,ij->i", db, db)
        if np.any(aa == 0.0) or np.any(bb == 0.0):
            raise ValueError("Degenerate edge: nonzero length required")
        # Line-line parameters via cross products (no cancellation in the determinant):
        # n = da x db, |n|^2 = aa bb - (da.db)^2, w = b0 - a0 = -r,
        # u = n.(w x db) / |n|^2,  v = n.(w x da) / |n|^2.
        nvec = np.cross(da, db)
        denom = np.einsum("ij,ij->i", nvec, nvec)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.einsum("ij,ij->i", nvec, np.cross(-r, db)) / denom
            v = np.einsum("ij,ij->i", nvec, np.cross(-r, da)) / denom
        interior = (denom > cls.parallel_tolerance * aa * bb) & (u > 0) & (u < 1) & (v > 0) & (v < 1)

        # Boundary: four point–segment problems; pick the smallest squared distance.
        def point_segment(p: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d = s1 - s0
            t = np.clip(np.einsum("ij,ij->i", p - s0, d) / np.einsum("ij,ij->i", d, d), 0.0, 1.0)
            res = p - s0 - t[:, None] * d
            return np.einsum("ij,ij->i", res, res), t

        candidates = [
            (point_segment(a0, b0, b1), EdgeEdgeBranch.A0_B0, EdgeEdgeBranch.A0_B1, EdgeEdgeBranch.A0_EDGE_B),
            (point_segment(a1, b0, b1), EdgeEdgeBranch.A1_B0, EdgeEdgeBranch.A1_B1, EdgeEdgeBranch.A1_EDGE_B),
            (point_segment(b0, a0, a1), EdgeEdgeBranch.A0_B0, EdgeEdgeBranch.A1_B0, EdgeEdgeBranch.B0_EDGE_A),
            (point_segment(b1, a0, a1), EdgeEdgeBranch.A0_B1, EdgeEdgeBranch.A1_B1, EdgeEdgeBranch.B1_EDGE_A),
        ]
        values = np.column_stack([c[0][0] for c in candidates])
        best = np.argmin(values, axis=1)
        branch = np.empty(len(ea), dtype=np.int64)
        for k, ((_, t), at_start, at_end, on_edge) in enumerate(candidates):
            sel = best == k
            tk = t[sel]
            branch[sel] = np.where(tk <= 0.0, at_start, np.where(tk >= 1.0, at_end, on_edge))
        branch[interior] = EdgeEdgeBranch.EDGE_EDGE
        return branch

    @classmethod
    def compute_squared_distance(cls, edges_a: np.ndarray, edges_b: np.ndarray) -> np.ndarray:
        """Squared distance s [L^2] only, for N edge–edge pairs (same branch and z as ``compute``)."""
        ea = _as_pairs(edges_a, "edges_a", (0, 2, 3))
        eb = _as_pairs(edges_b, "edges_b", (0, 2, 3))
        branch = cls.compute_branch(ea, eb)
        x = np.concatenate([ea, eb], axis=1)
        return _evaluate_branch_values(x, branch, _EE_BRANCHES)

    @classmethod
    def compute_residual(cls, edges_a: np.ndarray, edges_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest-feature weights w (N, 4) and residual r = sum_i w_i x_i (N, 3), |r|^2 = s.

        x = [a0, a1, b0, b1]; the weights on edge a sum to ±1 and on edge b to ∓1.
        """
        ea = _as_pairs(edges_a, "edges_a", (0, 2, 3))
        eb = _as_pairs(edges_b, "edges_b", (0, 2, 3))
        branch = cls.compute_branch(ea, eb)
        x = np.concatenate([ea, eb], axis=1)
        return _evaluate_branch_residuals(x, branch, _EE_BRANCHES)

    @classmethod
    def compute(cls, edges_a: np.ndarray, edges_b: np.ndarray) -> SquaredDistance:
        """Squared distance, gradient and Hessian for N edge–edge pairs.

        Args:
            edges_a: (N, 2, 3) edge a vertices [L].
            edges_b: (N, 2, 3) edge b vertices [L].

        Returns:
            ``SquaredDistance`` with local DOF order [a0, a1, b0, b1].
        """
        ea = _as_pairs(edges_a, "edges_a", (0, 2, 3))
        eb = _as_pairs(edges_b, "edges_b", (0, 2, 3))
        branch = cls.compute_branch(ea, eb)
        x = np.concatenate([ea, eb], axis=1)  # (N, 4, 3)
        return _evaluate_branches(x, branch, _EE_BRANCHES)


class PointEdgeDistance:
    """Point–segment squared distance and exact derivatives, local DOFs [p, e0, e1] (9)."""

    @classmethod
    def compute_branch(cls, points: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Return the ``PointEdgeBranch`` of each pair: t = (p - e0).d / |d|^2 clipped to [0, 1]."""
        p = _as_pairs(points, "points", (0, 3))
        e = _as_pairs(edges, "edges", (0, 2, 3))
        if len(p) != len(e):
            raise ValueError("points and edges must have the same length")
        d = e[:, 1] - e[:, 0]
        dd = np.einsum("ij,ij->i", d, d)
        if np.any(dd == 0.0):
            raise ValueError("Degenerate edge: nonzero length required")
        t = np.einsum("ij,ij->i", p - e[:, 0], d) / dd
        return np.where(
            t <= 0.0,
            int(PointEdgeBranch.POINT_POINT_0),
            np.where(t >= 1.0, int(PointEdgeBranch.POINT_POINT_1), int(PointEdgeBranch.POINT_EDGE)),
        ).astype(np.int64)

    @classmethod
    def compute_squared_distance(cls, points: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Squared distance s [L^2] only (same branch and z as ``compute``)."""
        p = _as_pairs(points, "points", (0, 3))
        e = _as_pairs(edges, "edges", (0, 2, 3))
        branch = cls.compute_branch(p, e)
        return _evaluate_branch_values(np.concatenate([p[:, None, :], e], axis=1), branch, _PE_BRANCHES)

    @classmethod
    def compute_residual(cls, points: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Closest-point weights w (N, 3) over [p, e0, e1] and r = Σ w_i x_i (N, 3), |r|² = s."""
        p = _as_pairs(points, "points", (0, 3))
        e = _as_pairs(edges, "edges", (0, 2, 3))
        branch = cls.compute_branch(p, e)
        return _evaluate_branch_residuals(np.concatenate([p[:, None, :], e], axis=1), branch, _PE_BRANCHES)

    @classmethod
    def compute(cls, points: np.ndarray, edges: np.ndarray) -> SquaredDistance:
        """Squared distance, gradient (N, 9) and Hessian (N, 9, 9) for N point–edge pairs.

        Args:
            points: (N, 3) points [L].
            edges: (N, 2, 3) edge vertices [L].
        """
        p = _as_pairs(points, "points", (0, 3))
        e = _as_pairs(edges, "edges", (0, 2, 3))
        branch = cls.compute_branch(p, e)
        return _evaluate_branches(np.concatenate([p[:, None, :], e], axis=1), branch, _PE_BRANCHES)


class PointPointDistance:
    """Point–point squared distance s = |p - q|^2 with derivatives, local DOFs [p, q] (6)."""

    @classmethod
    def compute_squared_distance(cls, points_a: np.ndarray, points_b: np.ndarray) -> np.ndarray:
        """Squared distance s [L^2] only."""
        p = _as_pairs(points_a, "points_a", (0, 3))
        q = _as_pairs(points_b, "points_b", (0, 3))
        if len(p) != len(q):
            raise ValueError("points_a and points_b must have the same length")
        return np.einsum("na,na->n", p - q, p - q)

    @classmethod
    def compute_residual(cls, points_a: np.ndarray, points_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Weights w = [1, −1] (N, 2) and r = p − q (N, 3)."""
        p = _as_pairs(points_a, "points_a", (0, 3))
        q = _as_pairs(points_b, "points_b", (0, 3))
        if len(p) != len(q):
            raise ValueError("points_a and points_b must have the same length")
        return np.tile([1.0, -1.0], (len(p), 1)), p - q

    @classmethod
    def compute(cls, points_a: np.ndarray, points_b: np.ndarray) -> SquaredDistance:
        """Squared distance, gradient (N, 6) and Hessian (N, 6, 6) for N point–point pairs."""
        p = _as_pairs(points_a, "points_a", (0, 3))
        q = _as_pairs(points_b, "points_b", (0, 3))
        if len(p) != len(q):
            raise ValueError("points_a and points_b must have the same length")
        branch = np.zeros(len(p), dtype=np.int64)
        return _evaluate_branches(np.stack([p, q], axis=1), branch, _PP_BRANCHES)


def _evaluate_branches(
    x: np.ndarray, branch: np.ndarray, table: dict[int, tuple[np.ndarray, np.ndarray]]
) -> SquaredDistance:
    n, m = len(x), 3 * x.shape[1]
    value = np.zeros(n)
    gradient = np.zeros((n, m))
    hessian = np.zeros((n, m, m))
    for code, (w0, W) in table.items():
        sel = np.flatnonzero(branch == code)
        if sel.size == 0:
            continue
        s, g, h = _AffineBranchKernel.compute(x[sel], w0, W)
        value[sel], gradient[sel], hessian[sel] = s, g, h
    return SquaredDistance(value, gradient, hessian, branch.copy())


def _evaluate_branch_values(
    x: np.ndarray, branch: np.ndarray, table: dict[int, tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    value = np.zeros(len(x))
    for code, (w0, W) in table.items():
        sel = np.flatnonzero(branch == code)
        if sel.size:
            value[sel] = _AffineBranchKernel.compute_value(x[sel], w0, W)
    return value


def _evaluate_branch_residuals(
    x: np.ndarray, branch: np.ndarray, table: dict[int, tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    w = np.zeros((len(x), x.shape[1]))
    r = np.zeros((len(x), 3))
    for code, (w0, W) in table.items():
        sel = np.flatnonzero(branch == code)
        if sel.size:
            w[sel], r[sel] = _AffineBranchKernel.compute_residual(x[sel], w0, W)
    return w, r


@dataclass(frozen=True)
class MollifierValue:
    """Edge–edge mollifier m(c(q)) and its derivatives for N pairs.

    Attributes:
        value: (N,) m in [0, 1].
        gradient: (N, 12) dm/dq [1/L].
        hessian: (N, 12, 12) d^2 m/dq^2 [1/L^2].
    """

    value: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray


class EdgeEdgeMollifier:
    """C^1 mollifier that switches off edge–edge contact as edges become parallel.

    With c = |(x1 - x0) x (x3 - x2)|^2 [L^4] and threshold eps_x [L^4]
    (Li et al. 2020: eps_x = 1e-3 |a_ref|^2 |b_ref|^2 in the reference state):

        m(c) = (2 - c/eps_x) c/eps_x  for c < eps_x,   m = 1 otherwise.

    m, m' are continuous at c = eps_x; m'' jumps there (C^1 potential).
    """

    @staticmethod
    def compute_threshold(
        edges_a_reference: np.ndarray, edges_b_reference: np.ndarray, ratio: float = 1e-3
    ) -> np.ndarray:
        """eps_x = ratio * |a|^2 |b|^2 from reference edge geometry [L^4]."""
        ea = _as_pairs(edges_a_reference, "edges_a_reference", (0, 2, 3))
        eb = _as_pairs(edges_b_reference, "edges_b_reference", (0, 2, 3))
        la = np.sum((ea[:, 1] - ea[:, 0]) ** 2, axis=1)
        lb = np.sum((eb[:, 1] - eb[:, 0]) ** 2, axis=1)
        return ratio * la * lb

    @staticmethod
    def compute(edges_a: np.ndarray, edges_b: np.ndarray, threshold: np.ndarray) -> MollifierValue:
        """Mollifier value and derivatives w.r.t. q = [a0, a1, b0, b1]."""
        ea = _as_pairs(edges_a, "edges_a", (0, 2, 3))
        eb = _as_pairs(edges_b, "edges_b", (0, 2, 3))
        eps = np.broadcast_to(np.asarray(threshold, dtype=np.float64), (len(ea),))
        if np.any(eps <= 0.0):
            raise ValueError("Mollifier threshold must be positive")
        n = len(ea)
        da = ea[:, 1] - ea[:, 0]
        db = eb[:, 1] - eb[:, 0]
        w = np.cross(da, db)  # (N, 3)
        c = np.einsum("na,na->n", w, w)

        # dw/d(da) = -S(db), dw/d(db) = S(da); L maps q -> (da, db).
        def skew(v: np.ndarray) -> np.ndarray:
            S = np.zeros((len(v), 3, 3))
            S[:, 0, 1], S[:, 0, 2] = -v[:, 2], v[:, 1]
            S[:, 1, 0], S[:, 1, 2] = v[:, 2], -v[:, 0]
            S[:, 2, 0], S[:, 2, 1] = -v[:, 1], v[:, 0]
            return S

        J = np.concatenate([skew(db), -skew(db), -skew(da), skew(da)], axis=2)  # (N, 3, 12)
        grad_c = 2.0 * np.einsum("nak,na->nk", J, w)
        # Second derivative of w is the bilinear cross product: sum_i w_i d2 w_i/(d da d db) = -S(w).
        C = -skew(w)  # (N, 3, 3), block (da, db)
        L = np.zeros((6, 12))
        L[0:3, 0:3], L[0:3, 3:6] = -np.eye(3), np.eye(3)
        L[3:6, 6:9], L[3:6, 9:12] = -np.eye(3), np.eye(3)
        B = np.zeros((n, 6, 6))
        B[:, 0:3, 3:6] = C
        B[:, 3:6, 0:3] = np.swapaxes(C, 1, 2)
        hess_c = 2.0 * np.einsum("nak,nal->nkl", J, J) + 2.0 * np.einsum("ik,nij,jl->nkl", L, B, L)

        ratio = c / eps
        inside = ratio < 1.0
        m = np.where(inside, (2.0 - ratio) * ratio, 1.0)
        dm = np.where(inside, (2.0 - 2.0 * ratio) / eps, 0.0)
        d2m = np.where(inside, -2.0 / eps**2, 0.0)
        gradient = dm[:, None] * grad_c
        hessian = d2m[:, None, None] * np.einsum("nk,nl->nkl", grad_c, grad_c) + dm[:, None, None] * hess_c
        return MollifierValue(m, gradient, hessian)
