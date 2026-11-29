"""Triangulated contact surface of one body, mapped into global coordinates and DOFs.

Contact v2, Phase 2 (see ``.agents/contracts/contact_v2.md`` §2.1).

A ``ContactSurface`` is the boundary triangulation that the contact potentials
act on. It stores, per surface vertex, the row of the global stacked coordinate
array ``x`` (shape ``(n_nodes_total, 3)``) and the three global translational
DOFs, plus reference-configuration area weights (§1.3):

    A_v = (1/3) sum_{faces f ∋ v} |f|,     A_e = (1/3) sum_{faces f ∋ e} |f|     [L^2]

and the mean reference edge length h̄ [L], which sets the default activation
distance d̂ = ρ_d h̄.

Quadratic (6-node) surface triangles are split into four linear triangles
(corner–midside sub-triangles), so contact acts on every surface node.

Reference: Li et al. (2020), *Incremental Potential Contact*, §4 (area weights).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from psierra.contact.obstacle import MeshObstacle

# Sub-triangles of a VTK quadratic triangle (corners 0, 1, 2; midsides 3 = 01, 4 = 12, 5 = 20).
_QUADRATIC_SPLIT = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]], dtype=np.int64)


@dataclass(frozen=True)
class ContactSurface:
    """Triangulated boundary of one body, mapped into global coordinates and DOFs.

    Attributes:
        body_index: index of the body in a multi-body system (0 for a single body).
        vertex_ids: (n_v,) node indices within the body's own mesh.
        vertex_nodes: (n_v,) rows of the global stacked coordinate array ``x``.
        faces: (n_f, 3) indices into the surface vertices; outward winding for
            closed surfaces, consistent winding otherwise.
        edges: (n_e, 2) indices into the surface vertices, unique, sorted per row.
        vertex_dofs: (n_v, 3) global translational DOF indices.
        reference_positions: (n_v, 3) reference coordinates [L].
        vertex_areas: (n_v,) A_v [L^2].
        edge_areas: (n_e,) A_e [L^2].
        mean_edge_length: h̄ [L].
    """

    body_index: int
    vertex_ids: np.ndarray
    vertex_nodes: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    vertex_dofs: np.ndarray
    reference_positions: np.ndarray
    vertex_areas: np.ndarray
    edge_areas: np.ndarray
    mean_edge_length: float

    # Relative area a_rel = 2|f| / longest edge^2 below which a warning is issued.
    thin_triangle_warning = 1e-6

    @property
    def n_vertices(self) -> int:
        return len(self.vertex_ids)

    @classmethod
    def from_arrays(
        cls,
        reference_positions: np.ndarray,
        faces: np.ndarray,
        vertex_nodes: np.ndarray | None = None,
        vertex_dofs: np.ndarray | None = None,
        *,
        vertex_ids: np.ndarray | None = None,
        body_index: int = 0,
    ) -> ContactSurface:
        """Build a surface from vertex coordinates and linear triangles.

        Args:
            reference_positions: (n_v, 3) reference coordinates [L].
            faces: (n_f, 3) triangles indexing ``reference_positions``.
            vertex_nodes: (n_v,) rows of global ``x``; default ``arange(n_v)``.
            vertex_dofs: (n_v, 3) global DOFs; default ``3 * vertex_nodes + [0, 1, 2]``.
            vertex_ids: (n_v,) body-local node ids; default ``vertex_nodes``.
            body_index: body index.

        Raises:
            ValueError: non-finite coordinates, invalid indices, unused vertices,
                degenerate triangles (a_rel <= 1e-12), an edge shared by more
                than two faces, or inconsistent orientation (an edge traversed
                twice in the same direction).

        Warns:
            UserWarning: triangles with a_rel < ``thin_triangle_warning`` (1e-6).
        """
        X = np.array(reference_positions, dtype=np.float64)
        F = np.array(faces, dtype=np.int64)
        if X.ndim != 2 or X.shape[1] != 3 or not np.all(np.isfinite(X)):
            raise ValueError("reference_positions must be finite with shape (n_v, 3)")
        if F.ndim != 2 or F.shape[1] != 3 or F.size == 0 or F.min() < 0 or F.max() >= len(X):
            raise ValueError("faces must be a nonempty (n_f, 3) array of valid vertex indices")
        if len(np.unique(F)) != len(X):
            raise ValueError("Every surface vertex must belong to at least one face")
        n_v = len(X)
        nodes = np.arange(n_v, dtype=np.int64) if vertex_nodes is None else np.array(vertex_nodes, dtype=np.int64)
        if nodes.shape != (n_v,):
            raise ValueError("vertex_nodes must have shape (n_v,)")
        if len(np.unique(nodes)) != n_v:
            raise ValueError("vertex_nodes must be unique")
        dofs = (
            3 * nodes[:, None] + np.arange(3)[None, :]
            if vertex_dofs is None
            else np.array(vertex_dofs, dtype=np.int64)
        )
        if dofs.shape != (n_v, 3):
            raise ValueError("vertex_dofs must have shape (n_v, 3)")
        ids = nodes.copy() if vertex_ids is None else np.array(vertex_ids, dtype=np.int64)

        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, undirected_counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        if np.any(undirected_counts > 2):
            raise ValueError("Non-manifold surface: an edge is shared by more than two faces")
        if len(np.unique(directed, axis=0)) != len(directed):
            raise ValueError("Inconsistent face orientation: an edge is traversed twice in the same direction")
        tri = X[F]
        twice_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        longest_sq = np.max(
            np.stack([np.sum((tri[:, (k + 1) % 3] - tri[:, k]) ** 2, axis=1) for k in range(3)]), axis=0
        )
        relative_area = twice_area / longest_sq  # a_rel = 2|f| / longest edge^2
        if np.any(relative_area <= 1e-12):
            raise ValueError("Degenerate surface triangle: nonzero relative area required")
        if np.any(relative_area < cls.thin_triangle_warning):
            # Distance derivatives on very thin triangles are ill-conditioned (about
            # h·eps / a_rel^2 relative; see PointTriangleDistance.compute_closest_points).
            warnings.warn(
                f"{int(np.sum(relative_area < cls.thin_triangle_warning))} surface triangle(s) with relative "
                f"area below {cls.thin_triangle_warning:g} (min {relative_area.min():.2e}); contact "
                "derivatives lose accuracy on such triangles",
                UserWarning,
                stacklevel=2,
            )

        edges, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
        edge_counts = np.bincount(edge_of.ravel(), minlength=len(edges))
        if np.all(edge_counts == 2):
            # Closed surface: orient each component outward (cavities inward), Phase 1 rule.
            F = MeshObstacle._orient_closed_components(X, F)

        area = 0.5 * twice_area
        vertex_areas = np.bincount(F.ravel(), weights=np.repeat(area / 3.0, 3), minlength=n_v)
        edge_areas = np.bincount(edge_of.ravel(), weights=np.tile(area / 3.0, 3), minlength=len(edges))
        mean_edge_length = float(np.mean(np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)))
        return cls(
            body_index=int(body_index),
            vertex_ids=ids,
            vertex_nodes=nodes,
            faces=F,
            edges=edges,
            vertex_dofs=dofs,
            reference_positions=X,
            vertex_areas=vertex_areas,
            edge_areas=edge_areas,
            mean_edge_length=mean_edge_length,
        )

    @classmethod
    def from_domain(
        cls, domain: object, body_index: int = 0, dof_offset: int = 0, node_offset: int = 0
    ) -> ContactSurface:
        """Boundary surface of a ``SolidDomain`` or the mid-surface of a ``ShellDomain``.

        Args:
            domain: ``SolidDomain`` (3 DOFs/node) or ``ShellDomain`` (6 DOFs/node;
                contact acts on the translations only).
            body_index: body index in a multi-body system.
            dof_offset: first global DOF of this body.
            node_offset: first row of this body in the global stacked ``x``.
        """
        from psierra.domain.shell import ShellDomain
        from psierra.domain.solid import SolidDomain

        if isinstance(domain, SolidDomain):
            surface = domain.mesh.surface
            local_faces = np.asarray(surface.elements, dtype=np.int64)
            body_nodes = np.asarray(surface.node_indices, dtype=np.int64)
            dofs_per_node = 3
        elif isinstance(domain, ShellDomain):
            local_faces = np.asarray(domain.mesh.elements, dtype=np.int64)
            body_nodes = np.arange(domain.mesh.n_nodes, dtype=np.int64)
            dofs_per_node = domain.element.dofs_per_node
        else:
            raise TypeError(f"Unsupported domain type for contact: {type(domain).__name__}")

        if local_faces.shape[1] == 6:
            local_faces = local_faces[:, _QUADRATIC_SPLIT].reshape(-1, 3)
        elif local_faces.shape[1] != 3:
            raise ValueError(f"Unsupported surface element with {local_faces.shape[1]} nodes")

        # Keep only nodes used by faces, renumbered compactly.
        used, compact = np.unique(local_faces, return_inverse=True)
        ids = body_nodes[used]
        X = domain.mesh.nodes[ids]
        dofs = dof_offset + dofs_per_node * ids[:, None] + np.arange(3)[None, :]
        return cls.from_arrays(
            X,
            compact.reshape(-1, 3),
            vertex_nodes=node_offset + ids,
            vertex_dofs=dofs,
            vertex_ids=ids,
            body_index=body_index,
        )
