"""Rigid obstacles as signed distance fields with exact derivatives.

Contact (see ``.claude/memory/contracts/contact.md`` §1.4).

Every obstacle returns, for N query points x [L]:

    φ(x)      signed distance, > 0 outside, < 0 inside         [L]
    ∇φ(x)     unit outward direction (|∇φ| = 1 where smooth)    [-]
    ∇²φ(x)    Hessian                                           [1/L]
    closest   closest point on the obstacle surface              [L]

Obstacles are rigid with a pose (rotation R, translation t) relative to their
reference placement. Queries are evaluated in the local frame,
y = R^T (x - t), and mapped back: ∇φ = R ∇_y φ, ∇²φ = R ∇²_y φ R^T.
Poses change between solver steps, never inside a Newton solve.

Hessians of distances to points, lines and circles follow from
∇|r| = r/|r| and ∇²|r| = (I - n n^T)/|r| with the projector restricted to the
directions in which the closest point does not move.

References: Ericson, *Real-Time Collision Detection*, §5.1;
Bærentzen & Aanæs (2005), *Signed distance computation using the angle
weighted pseudonormal*, IEEE TVCG 11(3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from psierra.contact.distance import PointTriangleDistance, TriangleRegion


@dataclass(frozen=True)
class ObstacleDistance:
    """Signed distance of N points to an obstacle and its derivatives.

    Attributes:
        value: (N,) φ [L].
        gradient: (N, 3) ∇φ [-].
        hessian: (N, 3, 3) ∇²φ [1/L], symmetric.
        closest: (N, 3) closest surface points [L].
    """

    value: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray
    closest: np.ndarray


def _as_points(points: np.ndarray) -> np.ndarray:
    x = np.asarray(points, dtype=np.float64)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("points must be finite with shape (N, 3)")
    return x


def _as_vector(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64).reshape(-1)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return v


def _as_unit(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    v = _as_vector(value, name)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return v / norm


def _as_positive(value: float, name: str) -> float:
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")
    return float(value)


def _outer(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("na,nb->nab", u, v)


def _point_distance_hessian(normal: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Hessian of |x - c| for a fixed point c: (I - n n^T) / d."""
    return (np.eye(3)[None] - _outer(normal, normal)) / distance[:, None, None]


def _line_distance_hessian(normal: np.ndarray, tangent: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Hessian of the distance to a fixed line: (I - t t^T - n n^T) / d."""
    return (np.eye(3)[None] - _outer(tangent, tangent) - _outer(normal, normal)) / distance[:, None, None]


def _orthonormal_frame(axis: np.ndarray) -> np.ndarray:
    """Rotation Q whose third column is ``axis`` (unit)."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    return np.column_stack([e1, e2, axis])


class Obstacle(ABC):
    """Rigid obstacle with a signed distance field and a rigid pose."""

    def __init__(self) -> None:
        self._rotation = np.eye(3)
        self._translation = np.zeros(3)

    def set_pose(
        self,
        translation: Sequence[float] | np.ndarray,
        rotation: np.ndarray | None = None,
    ) -> None:
        """Place the obstacle: x_world = R x_reference + t.

        Args:
            translation: t [L].
            rotation: R, proper orthogonal 3x3 (identity if None).
        """
        t = _as_vector(translation, "translation")
        R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-10) or np.linalg.det(R) <= 0.0:
            raise ValueError("rotation must be a proper orthogonal 3x3 matrix")
        self._rotation = R.copy()
        self._translation = t

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (translation, rotation) copies."""
        return self._translation.copy(), self._rotation.copy()

    def compute_signed_distance(self, points: np.ndarray) -> ObstacleDistance:
        """Signed distance and derivatives at world points (N, 3)."""
        x = _as_points(points)
        R = self._rotation
        y = (x - self._translation) @ R  # y_n = R^T (x_n - t)
        local = self._compute_local(y)
        return ObstacleDistance(
            value=local.value,
            gradient=local.gradient @ R.T,
            hessian=np.einsum("ab,nbc,dc->nad", R, local.hessian, R),
            closest=local.closest @ R.T + self._translation,
        )

    @abstractmethod
    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        """Signed distance in the reference frame."""


class PlaneObstacle(Obstacle):
    """Half-space boundary φ = (x - o) · n; the free side is +n."""

    def __init__(self, origin: Sequence[float] | np.ndarray, normal: Sequence[float] | np.ndarray) -> None:
        super().__init__()
        self.origin = _as_vector(origin, "origin")
        self.normal = _as_unit(normal, "normal")

    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        n = len(points)
        value = (points - self.origin) @ self.normal
        gradient = np.broadcast_to(self.normal, (n, 3)).copy()
        closest = points - value[:, None] * self.normal
        return ObstacleDistance(value, gradient, np.zeros((n, 3, 3)), closest)


class SphereObstacle(Obstacle):
    """Solid sphere φ = |x - c| - R."""

    def __init__(self, center: Sequence[float] | np.ndarray, radius: float) -> None:
        super().__init__()
        self.center = _as_vector(center, "center")
        self.radius = _as_positive(radius, "radius")

    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        r = points - self.center
        rho = np.linalg.norm(r, axis=1)
        if np.any(rho <= 1e-12 * self.radius):
            raise ValueError("Signed distance is not differentiable at the sphere center")
        normal = r / rho[:, None]
        value = rho - self.radius
        closest = self.center + self.radius * normal
        return ObstacleDistance(value, normal, _point_distance_hessian(normal, rho), closest)


class CapsuleObstacle(Obstacle):
    """Solid capsule: all points within ``radius`` of segment [p0, p1] (probe tip + shaft)."""

    def __init__(
        self,
        endpoint_0: Sequence[float] | np.ndarray,
        endpoint_1: Sequence[float] | np.ndarray,
        radius: float,
    ) -> None:
        super().__init__()
        self.endpoint_0 = _as_vector(endpoint_0, "endpoint_0")
        self.endpoint_1 = _as_vector(endpoint_1, "endpoint_1")
        self.radius = _as_positive(radius, "radius")
        axis = self.endpoint_1 - self.endpoint_0
        length = float(np.linalg.norm(axis))
        if length == 0.0:
            raise ValueError("Capsule endpoints must differ (use SphereObstacle)")
        self._axis = axis / length
        self._length = length

    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        t = np.clip((points - self.endpoint_0) @ self._axis, 0.0, self._length)
        on_axis = self.endpoint_0 + t[:, None] * self._axis
        r = points - on_axis
        rho = np.linalg.norm(r, axis=1)
        if np.any(rho <= 1e-12 * self.radius):
            raise ValueError("Signed distance is not differentiable on the capsule axis")
        normal = r / rho[:, None]
        interior = (t > 0.0) & (t < self._length)
        hessian = _point_distance_hessian(normal, rho)
        if np.any(interior):
            tangent = np.broadcast_to(self._axis, (int(interior.sum()), 3))
            hessian[interior] = _line_distance_hessian(normal[interior], tangent, rho[interior])
        closest = on_axis + self.radius * normal
        return ObstacleDistance(rho - self.radius, normal, hessian, closest)


class CylinderObstacle(Obstacle):
    """Solid circular cylinder, infinite (``height=None``) or capped with flat ends.

    Args:
        center: point on the axis (mid-height for a capped cylinder) [L].
        axis: axis direction.
        radius: R [L].
        height: total height [L], or None for an infinite cylinder.
    """

    def __init__(
        self,
        center: Sequence[float] | np.ndarray,
        axis: Sequence[float] | np.ndarray,
        radius: float,
        height: float | None = None,
    ) -> None:
        super().__init__()
        self.center = _as_vector(center, "center")
        self.axis = _as_unit(axis, "axis")
        self.radius = _as_positive(radius, "radius")
        self.height = None if height is None else _as_positive(height, "height")
        self._frame = _orthonormal_frame(self.axis)

    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        Q = self._frame
        y = (points - self.center) @ Q  # cylinder frame, axis = e_z
        n = len(y)
        rho = np.linalg.norm(y[:, :2], axis=1)
        R = self.radius
        on_axis = rho <= 1e-12 * R
        safe_rho = np.where(on_axis, 1.0, rho)
        e_r = np.column_stack([y[:, 0] / safe_rho, y[:, 1] / safe_rho, np.zeros(n)])
        e_r[on_axis] = [1.0, 0.0, 0.0]  # any radial direction; rejected below if it is used
        e_z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (n, 3))
        value = rho - R
        gradient = e_r.copy()
        hessian = _line_distance_hessian(e_r, e_z, safe_rho)
        closest = np.column_stack([R * e_r[:, 0], R * e_r[:, 1], y[:, 2]])
        uses_radial = np.ones(n, dtype=bool)

        if self.height is not None:
            h = 0.5 * self.height
            z = y[:, 2]
            sgn = np.where(z >= 0.0, 1.0, -1.0)
            dz = np.abs(z) - h  # > 0 beyond a cap plane
            dr = rho - R  # > 0 outside the barrel surface
            cap = (dz > 0.0) & (dr <= 0.0)
            rim = (dz > 0.0) & (dr > 0.0)
            inside = (dz <= 0.0) & (dr <= 0.0)
            inside_cap = inside & (dz > dr)  # nearer to a cap plane than to the barrel

            for mask in (cap, inside_cap):
                uses_radial[mask] = False
                value[mask] = dz[mask]
                gradient[mask] = sgn[mask, None] * e_z[mask]
                hessian[mask] = 0.0
                closest[mask] = np.column_stack([y[mask, 0], y[mask, 1], sgn[mask] * h])

            if np.any(rim):
                a, b = dr[rim], dz[rim]
                d = np.hypot(a, b)
                er, ez = e_r[rim], sgn[rim, None] * e_z[rim]
                nrm = (a[:, None] * er + b[:, None] * ez) / d[:, None]
                p_theta = np.eye(3)[None] - _outer(er, er) - _outer(ez, ez)
                value[rim] = d
                gradient[rim] = nrm
                hessian[rim] = (_outer(er, er) + _outer(ez, ez) - _outer(nrm, nrm)) / d[:, None, None] + (
                    a / (d * rho[rim])
                )[:, None, None] * p_theta
                closest[rim] = np.column_stack([R * er[:, 0], R * er[:, 1], sgn[rim] * h])

        if np.any(on_axis & uses_radial):
            raise ValueError("Signed distance is not differentiable on the cylinder axis")
        return ObstacleDistance(
            value=value,
            gradient=gradient @ Q.T,
            hessian=np.einsum("ab,nbc,dc->nad", Q, hessian, Q),
            closest=closest @ Q.T + self.center,
        )


class MeshObstacle(Obstacle):
    """Triangulated rigid obstacle (e.g. skull) with exact Euclidean signed distance.

    Distance is the exact Euclidean distance to the closest triangle. The sign
    comes from the angle-weighted pseudonormal of the closest feature (face,
    edge or vertex), which is correct everywhere for a closed, consistently
    oriented surface (Bærentzen & Aanæs 2005). A closed mesh is reoriented on
    construction, one connected component at a time: a component nested inside
    an even number of other components faces outward, an odd number inward
    (so a hollow shell's cavity faces into the cavity). Components must not
    intersect, touch or share vertices (a shared reflex vertex can be chosen
    as the nesting probe and flip the inner component). For an open surface the face winding defines the free
    side (+normal) and is not changed; signs far beyond the boundary edges then
    follow the nearest boundary feature.

    Args:
        vertices: (V, 3) vertex coordinates [L].
        faces: (F, 3) triangle vertex indices.

    Raises:
        ValueError: degenerate triangles, inconsistent face orientation (an
            edge traversed twice in the same direction), or two faces sharing
            an edge with opposite normals (zero-thickness sheet or fold).
    """

    @staticmethod
    def _orient_closed_components(V: np.ndarray, F: np.ndarray) -> np.ndarray:
        """Return faces with each closed component wound outward of the solid.

        Components are the connected sets of faces sharing an edge, with signed
        volume vol_k = (1/6) sum_f x0 . (x1 x x2). The nesting depth of component c
        is the number of other components k that contain one of its vertices
        (its probe). Containment is decided by the sign of the pseudonormal signed
        distance to component k alone, which is exact for a closed, consistently
        oriented surface; probes outside k's bounding box are skipped. The target
        sign of vol_c is (-1)^depth.

        Cost: O(C log C) for the bounding-box candidates plus O(F_k log F_k) for
        each component that has candidate probes inside its box.
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        face_of = np.tile(np.arange(len(F)), 3)
        # Face-edge incidence; faces sharing an edge are adjacent.
        incidence = coo_matrix((np.ones(len(directed)), (face_of, edge_of.ravel()))).tocsr()
        n_comp, label = connected_components(incidence @ incidence.T, directed=False)

        tri = V[F]
        face_volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
        volume = np.bincount(label, weights=face_volume, minlength=n_comp)
        if n_comp == 1:
            return F[:, [0, 2, 1]] if volume[0] < 0.0 else F

        # Faces grouped by component (one argsort instead of a mask per component).
        order = np.argsort(label, kind="stable")
        bounds = np.searchsorted(label[order], np.arange(n_comp + 1))
        probe = V[F[order[bounds[:-1]], 0]]  # one vertex per component, (C, 3)
        comp_vertices = [V[F[order[bounds[k] : bounds[k + 1]]]].reshape(-1, 3) for k in range(n_comp)]
        lo = np.array([cv.min(axis=0) for cv in comp_vertices])
        hi = np.array([cv.max(axis=0) for cv in comp_vertices])
        # Candidate probes per component: inside its (closed) bounding box, found with a
        # k-d tree over the probes (Chebyshev ball around the box centre, then the box test).
        # A point outside the box of a closed component is outside the solid.
        probe_tree = cKDTree(probe)
        candidates = probe_tree.query_ball_point(0.5 * (lo + hi), 0.5 * np.max(hi - lo, axis=1), p=np.inf)
        depth = np.zeros(n_comp, dtype=np.int64)
        for k in range(n_comp):
            cand = np.array([c for c in candidates[k] if c != k], dtype=np.int64)
            if cand.size == 0:
                continue
            cand = cand[np.all((probe[cand] >= lo[k]) & (probe[cand] <= hi[k]), axis=1)]
            if cand.size == 0:
                continue
            # Inside test with the pseudonormal sign of component k on its own: a
            # single closed component is oriented outward by its signed volume, and
            # the angle-weighted pseudonormal sign is exact for it (Bærentzen & Aanæs).
            # Cost O(F_k log F_k) to build, O(log F_k) per probe.
            faces_k = F[order[bounds[k] : bounds[k + 1]]]
            used, local = np.unique(faces_k, return_inverse=True)
            component = MeshObstacle(V[used], local.reshape(faces_k.shape))
            # Probes far inside k can have every face of k as a closest-face candidate,
            # so query in chunks of at most ~2^19 (probe, face) pairs to bound memory.
            chunk = max(1, (1 << 19) // len(faces_k))
            for start in range(0, cand.size, chunk):
                idx = cand[start : start + chunk]
                depth[idx] += component.compute_signed_distance(probe[idx]).value < 0.0
        flip = volume * np.where(depth % 2 == 0, 1.0, -1.0) < 0.0
        F = F.copy()
        F[flip[label]] = F[flip[label]][:, [0, 2, 1]]
        return F

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        super().__init__()
        V = np.asarray(vertices, dtype=np.float64)
        F = np.asarray(faces, dtype=np.int64)
        if V.ndim != 2 or V.shape[1] != 3 or not np.all(np.isfinite(V)):
            raise ValueError("vertices must be finite with shape (V, 3)")
        if F.ndim != 2 or F.shape[1] != 3 or F.size == 0 or F.min() < 0 or F.max() >= len(V):
            raise ValueError("faces must be a nonempty (F, 3) array of valid vertex indices")

        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        if len(np.unique(directed, axis=0)) != len(directed):
            raise ValueError("Inconsistent face orientation: an edge is traversed twice in the same direction")
        _, edge_counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        self.is_closed = bool(np.all(edge_counts == 2))

        # Two faces sharing an edge with opposite normals (a zero-thickness sheet,
        # e.g. a double-sided CAD surface, or a fold) have no inside and no edge
        # pseudonormal. Flipping whole components does not change this, so check first.
        tri = V[F]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        if np.any(twice_area <= 1e-12 * np.max(np.ptp(V, axis=0)) ** 2):
            raise ValueError("Degenerate triangle in obstacle mesh")
        _, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        edge_sum = np.zeros((int(edge_of.max()) + 1, 3))
        np.add.at(edge_sum, edge_of.ravel(), np.tile(cross / twice_area[:, None], (3, 1)))
        if np.any(np.linalg.norm(edge_sum, axis=1) <= 1e-12):
            raise ValueError(
                "Faces sharing an edge have opposite normals (zero-thickness sheet or fold); "
                "the signed distance is undefined there"
            )
        if self.is_closed:
            F = self._orient_closed_components(V, F)

        self.vertices = V.copy()
        self.faces = F.copy()
        tri = V[F]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        self.face_normals = cross / twice_area[:, None]

        # Edge ids per face, matching TriangleRegion EDGE_01, EDGE_12, EDGE_20.
        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        edges, edge_inverse = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        self.edges = edges
        self.face_edges = edge_inverse.reshape(3, len(F)).T  # columns: EDGE_01, EDGE_12, EDGE_20

        edge_normals = np.zeros((len(edges), 3))
        for k in range(3):
            np.add.at(edge_normals, self.face_edges[:, k], self.face_normals)
        self.edge_pseudonormals = edge_normals / np.linalg.norm(edge_normals, axis=1, keepdims=True)

        vertex_normals = np.zeros_like(V)
        for k in range(3):
            u = tri[:, (k + 1) % 3] - tri[:, k]
            w = tri[:, (k + 2) % 3] - tri[:, k]
            angle = np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.einsum("ij,ij->i", u, w))
            np.add.at(vertex_normals, F[:, k], angle[:, None] * self.face_normals)
        norms = np.linalg.norm(vertex_normals, axis=1)
        used = norms > 0.0
        self.vertex_pseudonormals = np.zeros_like(V)
        self.vertex_pseudonormals[used] = vertex_normals[used] / norms[used, None]

        # Bounding spheres for exact closest-triangle pruning.
        self._centroids = tri.mean(axis=1)
        self._face_radii = np.max(np.linalg.norm(tri - self._centroids[:, None, :], axis=2), axis=1)
        self._vertex_tree = cKDTree(V[np.unique(F)])
        # Size groups (face ids, centroid tree, largest radius): up to twice the median radius, then doubling,
        # so that a few large faces do not widen the search among the small ones.
        size = np.ceil(np.log2(np.maximum(self._face_radii / np.median(self._face_radii), 1.0)) - 1.0).clip(min=0.0)
        groups = [np.flatnonzero(size == k) for k in np.unique(size)]
        self._face_groups = [(g, cKDTree(self._centroids[g]), float(self._face_radii[g].max())) for g in groups]
        self._length_scale = float(np.mean(np.linalg.norm(V[edges[:, 1]] - V[edges[:, 0]], axis=1)))

    def _find_closest_faces(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact closest triangle per point via upper/lower distance bounds."""
        upper, _ = self._vertex_tree.query(points)  # distance to nearest vertex >= true distance
        point_parts, face_parts = [], []
        for group, tree, max_radius in self._face_groups:
            lists = tree.query_ball_point(points, upper + max_radius)
            counts = np.fromiter((len(c) for c in lists), dtype=np.int64, count=len(points))
            point_parts.append(np.repeat(np.arange(len(points)), counts))
            face_parts.append(group[np.fromiter((f for c in lists for f in c), dtype=np.int64, count=counts.sum())])
        point_ids, face_ids = np.concatenate(point_parts), np.concatenate(face_parts)
        # Lower bound |x - c_t| - r_t must not exceed the upper bound.
        lower = np.linalg.norm(points[point_ids] - self._centroids[face_ids], axis=1) - self._face_radii[face_ids]
        keep = lower <= upper[point_ids] * (1.0 + 1e-12) + 1e-300
        point_ids, face_ids = point_ids[keep], face_ids[keep]

        closest, bary, region = PointTriangleDistance.compute_closest_points(
            points[point_ids], self.vertices[self.faces[face_ids]]
        )
        d2 = np.sum((points[point_ids] - closest) ** 2, axis=1)
        order = np.lexsort((face_ids, d2, point_ids))  # per point: smallest distance, then lowest face id
        first = np.ones(len(order), dtype=bool)
        first[1:] = point_ids[order][1:] != point_ids[order][:-1]
        best = order[first]
        if len(best) != len(points):
            raise RuntimeError("Closest-triangle search failed to cover every point")
        return face_ids[best], closest[best], bary[best], region[best]

    def _compute_local(self, points: np.ndarray) -> ObstacleDistance:
        face, closest, _, region = self._find_closest_faces(points)
        r = points - closest
        d = np.linalg.norm(r, axis=1)
        n = len(points)
        face_normal = self.face_normals[face]

        sign_normal = face_normal.copy()
        hessian = np.zeros((n, 3, 3))
        edge_code = {TriangleRegion.EDGE_01: 0, TriangleRegion.EDGE_12: 1, TriangleRegion.EDGE_20: 2}
        vertex_code = {TriangleRegion.VERTEX_0: 0, TriangleRegion.VERTEX_1: 1, TriangleRegion.VERTEX_2: 2}
        for code, k in edge_code.items():
            sel = region == code
            sign_normal[sel] = self.edge_pseudonormals[self.face_edges[face[sel], k]]
        for code, k in vertex_code.items():
            sel = region == code
            sign_normal[sel] = self.vertex_pseudonormals[self.faces[face[sel], k]]

        sign = np.where(np.einsum("ij,ij->i", r, sign_normal) < 0.0, -1.0, 1.0)
        on_feature = d <= 1e-12 * self._length_scale
        # A closest point on an edge/vertex with r parallel to the face normal lies over the
        # closed face (e.g. a feature shared by coplanar triangles): the field is planar there.
        normal_aligned = np.abs(np.einsum("ij,ij->i", r, face_normal)) >= (1.0 - 1e-10) * d
        plane = (region == TriangleRegion.FACE) | on_feature | normal_aligned
        value = np.where(plane, np.einsum("ij,ij->i", r, face_normal), sign * d)
        gradient = face_normal.copy()
        curved = ~plane
        if np.any(curved):
            nrm = r[curved] / d[curved, None]
            gradient[curved] = sign[curved, None] * nrm
            h = _point_distance_hessian(nrm, d[curved])
            edge_mask = np.isin(region[curved], list(edge_code))
            if np.any(edge_mask):
                idx = np.flatnonzero(curved)[edge_mask]
                ks = np.array([edge_code[TriangleRegion(c)] for c in region[idx]])
                e = self.edges[self.face_edges[face[idx], ks]]
                tangent = self.vertices[e[:, 1]] - self.vertices[e[:, 0]]
                tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
                h[edge_mask] = _line_distance_hessian(nrm[edge_mask], tangent, d[idx])
            hessian[curved] = sign[curved, None, None] * h
        return ObstacleDistance(value, gradient, hessian, closest)
