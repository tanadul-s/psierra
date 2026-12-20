"""Checks that a triangulated surface is ready for volume meshing and contact.

Topology is read from the edges. With n(e) faces at edge e, each traversing it in one direction:

    open edge            n(e) = 1           (border of a hole)
    non-manifold edge    n(e) > 2           (sheets joined along an edge)
    misoriented edge     n(e) = 2, both faces traverse e in the same direction

If none of these occur, the surface is closed and consistently wound, and each edge-connected
component k encloses the signed volume

    V_k = (1/6) sum_{f in k} x0 . (x1 x x2)      [L^3]

Normals point out of the solid if sign(V_k) = (-1)^depth, where depth is the number of components
that contain k: an outer skin has V_k > 0, a cavity inside it has V_k < 0. A nested component
with V_k > 0 is either a cavity wound the wrong way or an embedded region such as a tumor; the
geometry alone cannot tell which.

Triangle shape is measured by the smallest altitude relative to the mean edge length h̄:

    r_f = a_f / h̄,    a_f = 2 |f| / (longest edge of f)      [-]

Contact activates at d̂ = ρ_d h̄ and needs a_f > d̂ (Li et al. 2023, Def. 1), so min r_f is an
upper bound for `dhat_ratio` (ρ_d) on this surface.

Self-intersections are found by `psierra.mesher.intersection.SelfIntersectionDetector`.

Acceleration: edges are deduplicated with one sort and classified with `bincount`, O(F log F).

References:
- Botsch et al. (2010), Polygon Mesh Processing, ch. 1 (manifold surfaces) and ch. 8 (repair).
- Li et al. (2023), improved max approximator for Incremental Potential Contact, Def. 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csgraph

from psierra.contact.obstacle import MeshObstacle
from psierra.mesh.surface import SurfaceMesh
from psierra.mesher.intersection import SelfIntersectionDetector


@dataclass(frozen=True)
class SurfaceReport:
    """
    Result of checking one surface. Build it with `SurfaceReport.from_surface`.

    Indices refer to the nodes and elements of the checked SurfaceMesh, so faulty parts can be
    located and repaired.

    Not checked: separate sheets that touch at a single common node, and the clearance to other
    surfaces.

    Attributes:
    -----------
    n_triangles : int
        Number of triangles in the surface.
    n_duplicate_nodes : int
        Nodes with the same coordinates as another node. They are merged for the checks and are
        not an error (an STL file stores every triangle corner separately).
    open_edges, nonmanifold_edges, misoriented_edges : np.ndarray of shape (n, 2)
        Node indices of the faulty edges.
    collapsed_triangles : np.ndarray
        Triangles that use the same position twice. They are left out of all other checks.
    inward_triangles : np.ndarray
        Triangles of outer components with V_k < 0: their normals point into the solid.
    nested_triangles : np.ndarray
        Triangles of nested components with V_k > 0: a cavity wound the wrong way, or an embedded
        region. Contact would treat them as a cavity.
    intersecting_triangles : np.ndarray
        Triangles that cross, touch or overlap another triangle away from their common nodes and
        edges.
    orientation_error : str
        Why the outward direction could not be determined; empty if it was.
    thin_triangles : np.ndarray
        Triangles with altitude ratio r_f below `altitude_threshold`.
    altitude_threshold : float
        Smallest accepted r_f [-].
    min_altitude_ratio : float
        Smallest r_f on the surface [-]; contact needs `dhat_ratio` below it.
    mean_edge_length : float
        h̄ [L], mean over unique edges.
    """

    n_triangles: int
    n_duplicate_nodes: int
    open_edges: np.ndarray
    nonmanifold_edges: np.ndarray
    misoriented_edges: np.ndarray
    collapsed_triangles: np.ndarray
    inward_triangles: np.ndarray
    nested_triangles: np.ndarray
    intersecting_triangles: np.ndarray
    orientation_error: str
    thin_triangles: np.ndarray
    altitude_threshold: float
    min_altitude_ratio: float
    mean_edge_length: float

    @classmethod
    def from_surface(cls, surface: SurfaceMesh, altitude_threshold: float = 0.1) -> SurfaceReport:
        """
        Checks a surface without changing it.

        A surface that contains an embedded region (a tumor inside the brain) does not pass,
        because the region cannot be told apart from a cavity. Check each region on its own.

        Parameters:
        -----------
        surface : SurfaceMesh
            Surface to check. For 6-node triangles only the corner nodes are used.
        altitude_threshold : float, default=0.1
            Smallest accepted altitude ratio r_f [-]. The default matches the default contact
            `dhat_ratio`.

        Raises:
        -------
        ValueError
            If the surface has no triangles or non-finite coordinates, or the threshold is
            negative or not finite.
        """
        if not np.isfinite(altitude_threshold) or altitude_threshold < 0.0:
            raise ValueError(f"altitude_threshold must be finite and non-negative, got {altitude_threshold}.")
        if surface.n_nodes == 0 or surface.n_elements == 0:
            raise ValueError("Surface has no triangles. If it came from a file, the file may be damaged.")
        nodes = surface.nodes
        if not np.all(np.isfinite(nodes)):
            raise ValueError("Surface has non-finite node coordinates.")

        # Merge nodes at identical positions; `original` maps back to the input numbering.
        X, original, merged = np.unique(nodes, axis=0, return_index=True, return_inverse=True)
        all_faces = merged.ravel()[surface.elements[:, :3]]
        collapsed = (
            (all_faces[:, 0] == all_faces[:, 1])
            | (all_faces[:, 1] == all_faces[:, 2])
            | (all_faces[:, 2] == all_faces[:, 0])
        )
        face_ids = np.flatnonzero(~collapsed)
        F = all_faces[face_ids]
        if len(F) == 0:
            raise ValueError("Every triangle of the surface is collapsed to a line or a point.")

        # Edge topology
        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        edges, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        edge_of = edge_of.ravel()
        n_faces = np.bincount(edge_of, minlength=len(edges))
        n_forward = np.bincount(edge_of[directed[:, 0] < directed[:, 1]], minlength=len(edges))
        is_open = n_faces == 1
        is_nonmanifold = n_faces > 2
        is_misoriented = (n_faces == 2) & (n_forward != 1)

        # Outward direction, only defined for a closed and consistently wound surface
        inward = nested = np.empty(0, dtype=np.int64)
        orientation_error = ""
        if np.any(is_open | is_nonmanifold | is_misoriented):
            orientation_error = "the surface is not closed, manifold and consistently wound"
        else:
            try:
                outward_faces = MeshObstacle._orient_closed_components(X, F)
                flipped = np.any(outward_faces != F, axis=1)
                component_volume = cls._compute_component_volumes(X, F, edge_of)
                inward = face_ids[flipped & (component_volume < 0.0)]
                nested = face_ids[flipped & (component_volume > 0.0)]
            except ValueError as error:
                orientation_error = str(error)

        # Triangle shape
        mean_edge_length = float(np.mean(np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)))
        tri = X[F]
        twice_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        longest = np.max(np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2), axis=1)
        altitude_ratio = twice_area / longest / mean_edge_length

        return cls(
            n_triangles=surface.n_elements,
            n_duplicate_nodes=len(nodes) - len(X),
            open_edges=original[edges[is_open]],
            nonmanifold_edges=original[edges[is_nonmanifold]],
            misoriented_edges=original[edges[is_misoriented]],
            collapsed_triangles=np.flatnonzero(collapsed),
            inward_triangles=inward,
            nested_triangles=nested,
            intersecting_triangles=face_ids[SelfIntersectionDetector(X, F).find_intersecting_triangles()],
            orientation_error=orientation_error,
            thin_triangles=face_ids[altitude_ratio < altitude_threshold],
            altitude_threshold=float(altitude_threshold),
            min_altitude_ratio=float(altitude_ratio.min()),
            mean_edge_length=mean_edge_length,
        )

    @staticmethod
    def _compute_component_volumes(X: np.ndarray, F: np.ndarray, edge_of: np.ndarray) -> np.ndarray:
        """Signed volume V_k [L^3] of the edge-connected component that each triangle belongs to, (F,)."""
        incidence = coo_matrix((np.ones(len(edge_of)), (np.tile(np.arange(len(F)), 3), edge_of))).tocsr()
        _, label = csgraph.connected_components(incidence @ incidence.T, directed=False)
        tri = X[F]
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
        return np.bincount(label, weights=volume)[label]

    @property
    def is_closed(self) -> bool:
        """True if no edge is open and no edge has more than two faces."""
        return len(self.open_edges) == 0 and len(self.nonmanifold_edges) == 0

    @property
    def is_oriented(self) -> bool:
        """True if the surface is consistently wound with normals pointing out of the solid."""
        return not (
            len(self.misoriented_edges)
            or len(self.inward_triangles)
            or len(self.nested_triangles)
            or self.orientation_error
        )

    @property
    def issues(self) -> list[str]:
        """One sentence per problem found; empty if the surface passes every check."""
        found = []
        if len(self.open_edges):
            found.append(f"{len(self.open_edges)} open edge(s): the surface has holes")
        if len(self.nonmanifold_edges):
            found.append(f"{len(self.nonmanifold_edges)} edge(s) shared by more than two triangles")
        if len(self.misoriented_edges):
            found.append(f"{len(self.misoriented_edges)} edge(s) between triangles with opposite winding")
        if len(self.collapsed_triangles):
            found.append(f"{len(self.collapsed_triangles)} triangle(s) collapsed to a line or a point")
        if len(self.inward_triangles):
            found.append(f"{len(self.inward_triangles)} triangle(s) with normals pointing into the solid")
        if len(self.nested_triangles):
            found.append(
                f"{len(self.nested_triangles)} triangle(s) of a nested part wound like an outer surface: "
                "a cavity with flipped normals, or an embedded region that belongs in its own surface"
            )
        if self.is_closed and len(self.misoriented_edges) == 0 and self.orientation_error:
            found.append(f"normal direction could not be determined: {self.orientation_error}")
        if len(self.intersecting_triangles):
            found.append(f"{len(self.intersecting_triangles)} triangle(s) intersecting or touching each other")
        if len(self.thin_triangles):
            found.append(
                f"{len(self.thin_triangles)} thin triangle(s) with altitude below {self.altitude_threshold:g} h̄ "
                f"(smallest {self.min_altitude_ratio:.3g} h̄)"
            )
        return found

    @property
    def passed(self) -> bool:
        """True if no check found a problem."""
        return not self.issues
