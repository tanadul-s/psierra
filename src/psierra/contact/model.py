"""Contact potentials used by every analysis: surface (barrier) and obstacle contact.

Contact (see ``.claude/memory/contracts/contact.md`` §1.3, §1.4, §2.2–§2.5).

Surface contact (deformable–deformable and self-contact), barrier potential,
improved max approximator (contract §1.3a; Li et al. 2023, §4.2–4.3):

    E_c(x) = κ/d̂² [ α Σ_x (A_x/2) Ψ_s(x) + (1 − α) Σ_e (A_e/2) Ψ_w(e) ]     [F·L]

    Ψ_s(x)  Σ point–triangle barriers − Σ point–edge (interior edges)
            + Σ point–point (interior vertices): ≈ max over triangles
    Ψ_w(e)  Σ edge–edge barriers − Σ (valence − 1) point–edge barriers
    b       log barrier on squared distance, activation ŝ = d̂² (``BarrierPotential``)
    A_x, A_e  reference vertex / edge areas (``ContactSurface``)
    d̂     = ρ_d h̄, h̄ mean reference surface edge length
    κ      = κ̂ E_ref / d̂ (contact pressure scale ≈ κ̂ E_ref)
    α      = ``point_fraction`` (default 1: point term only; see ``SurfaceContact``)

Obstacle contact (rigid obstacles with signed distance φ, |∇φ| = 1):

    barrier:  E = κ Σ_i A_i b(φ_i²) / d̂²,      requires φ_i > 0
    penalty:  E = ½ k_n Σ_i A_i ⟨−φ_i⟩²,  k_n = κ̂ E_ref / h̄

Hessians are projected to positive semi-definite (eigenvalues clamped at 0)
before assembly: ``SurfaceContact`` projects the summed Hessian of each point
term (``_point_projected_hessian``, so negative improved-max terms are kept),
edge–edge terms per term; ``ObstacleContact`` per vertex. ``compute_*`` methods are pure: for the same x and the
same cached candidate set they return identical results and change no state.

Units: x [L], energy [F·L], gradient [F], Hessian [F/L].

Vectorization: pair kernels are batched over all candidates; global assembly
uses ``np.add.at`` (gradient) and COO → CSR with summed duplicates (Hessian).

References: Li et al. (2020), *Incremental Potential Contact*, §4–5;
Li, Kaufman, Jiang (2021), *Codimensional IPC*, §5 (CCD).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import scipy.sparse as spsp

from psierra.contact.barrier import BarrierPotential, ScalarChainRule
from psierra.contact.broadphase import SpatialHashBroadPhase
from psierra.contact.ccd import ObstacleCCD, SurfaceCCD
from psierra.contact.distance import (
    EdgeEdgeDistance,
    PointEdgeDistance,
    PointPointDistance,
    PointTriangleDistance,
)
from psierra.contact.friction import LaggedFriction, LaggedFrictionTerms, SmoothedCoulomb
from psierra.contact.obstacle import Obstacle
from psierra.contact.surface import ContactSurface


@dataclass(frozen=True)
class ContactDiagnostics:
    """Summary of a contact state.

    Attributes:
        n_candidates: candidate pairs (surface) or candidate vertex–obstacle pairs.
        n_active: pairs with d < d̂ (barrier) or φ < 0 (penalty).
        min_distance: smallest distance over candidates [L] (inf if none;
            negative for a penetrating penalty obstacle).
        max_penetration: largest penetration −φ of penalty obstacles [L] (0 for barrier).
        energy: contact energy [F·L].
        total_normal_force: Σ over active terms of −∂E_k/∂d_k [F] (surface
            contact: signed, the subtracted correction terms count negatively).
        total_friction_force: Σ of friction force magnitudes [F] (0 without friction).
    """

    n_candidates: int
    n_active: int
    min_distance: float
    max_penetration: float
    energy: float
    total_normal_force: float
    total_friction_force: float


class ContactPotential(Protocol):
    """Interface every contact object implements; analyses use nothing else."""

    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None: ...
    def compute_energy(self, x: np.ndarray) -> float: ...
    def compute_gradient(self, x: np.ndarray) -> np.ndarray: ...
    def compute_hessian(self, x: np.ndarray, project: bool = True) -> spsp.csr_matrix: ...
    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float: ...
    def compute_min_distance(self, x: np.ndarray) -> float: ...
    def update_lagged_state(self, x: np.ndarray, x_start: np.ndarray | None = None) -> float: ...
    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics: ...


class _Assembly:
    """PSD projection and global assembly of per-pair terms."""

    @staticmethod
    def clamp_psd(H: np.ndarray) -> np.ndarray:
        """Clamp negative eigenvalues of symmetric (N, k, k) matrices to zero."""
        if len(H) == 0:
            return H
        w, V = np.linalg.eigh(0.5 * (H + np.swapaxes(H, 1, 2)))
        return np.einsum("nij,nj,nkj->nik", V, np.maximum(w, 0.0), V)

    @staticmethod
    def gradient(n_dofs: int, dofs: np.ndarray, local: np.ndarray) -> np.ndarray:
        g = np.zeros(n_dofs)
        np.add.at(g, dofs.ravel(), local.ravel())
        return g

    @staticmethod
    def hessian(n_dofs: int, dofs: np.ndarray, local: np.ndarray) -> spsp.csr_matrix:
        k = dofs.shape[1]
        rows = np.repeat(dofs, k, axis=1).ravel()
        cols = np.tile(dofs, (1, k)).ravel()
        H = spsp.coo_matrix((local.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        H.sum_duplicates()
        return H


def _check_positions(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("x must have shape (n_nodes_total, 3)")
    if rows.size and rows.max() >= len(x):
        raise ValueError("x has fewer rows than the contact surfaces reference")
    if not np.all(np.isfinite(x[rows])):
        raise ValueError("x must be finite on contact vertices")
    return x


def _check_smoothing_velocity(value: float | None) -> float | None:
    if value is not None and (not np.isfinite(value) or value <= 0.0):
        raise ValueError("friction_smoothing_velocity must be finite and positive")
    return None if value is None else float(value)


def _set_friction_time_step(contact: object, dt: float | None) -> None:
    """ε_u = ε_v Δt for a frictional contact (dynamics); dt = None restores the static ε_u = ρ_f h̄."""
    if contact.friction is None:
        return
    if dt is None:
        contact.friction.smoothing = SmoothedCoulomb(contact.static_smoothing_distance)
        return
    if contact.friction_smoothing_velocity is None:
        raise ValueError(
            "Frictional contact dynamics need friction_smoothing_velocity ε_v [L/T] (slip rate below which "
            "friction is smoothed; IPC uses about 1e-3 of the expected sliding speed)"
        )
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    contact.friction.smoothing = SmoothedCoulomb(contact.friction_smoothing_velocity * dt)


def _check_parameters(
    youngs_modulus: float,
    n_dofs: int,
    dhat_ratio: float,
    stiffness_ratio: float,
    friction: float,
    friction_smoothing_ratio: float = 1e-3,
) -> None:
    if not np.isfinite(friction_smoothing_ratio) or friction_smoothing_ratio <= 0.0:
        raise ValueError("friction_smoothing_ratio must be finite and positive")
    if not np.isfinite(youngs_modulus) or youngs_modulus <= 0.0:
        raise ValueError("youngs_modulus must be finite and positive")
    if n_dofs <= 0:
        raise ValueError("n_dofs must be positive")
    if not np.isfinite(dhat_ratio) or dhat_ratio <= 0.0:
        raise ValueError("dhat_ratio must be finite and positive")
    if not np.isfinite(stiffness_ratio) or stiffness_ratio <= 0.0:
        raise ValueError("stiffness_ratio must be finite and positive")
    if not np.isfinite(friction) or friction < 0.0:
        raise ValueError("friction must be finite and nonnegative")


@dataclass(frozen=True)
class _TermGroup:
    """Scaled energies and derivatives of the active terms of one pair type."""

    value: np.ndarray  # (N,)
    gradient: np.ndarray  # (N, 3k)
    hessian: np.ndarray | None  # (N, 3k, 3k)
    dofs: np.ndarray  # (N, 3k)
    distance: np.ndarray  # (N,)
    normal_force: np.ndarray  # (N,) signed -∂E_k/∂d_k
    vertices: np.ndarray | None = None  # (N, k) local surface vertices (first = the point x for point terms)
    point_term: bool = False  # PT / PE / PP term of Ψ_s(x) (first vertex is x), not an edge–edge term


class SurfaceContact:
    """Barrier contact between deformable surfaces, optionally including self-contact.

    Energy (contract §1.3a, improved max approximator of Li et al. 2023):

        E_c = κ/d̂² [ α Σ_x (A_x/2) Ψ_s(x) + (1 − α) Σ_e (A_e/2) Ψ_w(e) ]

        Ψ_s(x) = Σ_{t ∌ x} b(x,t) − Σ_{e ∈ E_int, e ⊄ St(x)} b(x,e) + Σ_{y ∈ V_int, y ∉ St(x)} b(x,y)
        Ψ_w(e) = Σ_{e′ ∩ e = ∅} b(e,e′) − Σ_{y ∉ e} (ρ(y) − 1) b(y,e)

    b(·,·) = b(s) of the squared distance of the pair, E_int the edges shared by
    two faces, V_int the vertices on no boundary edge, ρ(y) the number of edges
    at y, St(x) the closed star of x (faces containing x, their edges and
    vertices; it only matters for self-contact). α = ``point_fraction``.

    Ψ_s approximates max_t b(x,t) by inclusion–exclusion: on a flat or locally
    convex patch the triangle, edge and vertex barriers that see the same
    closest point cancel to one barrier (tested). The edge term Ψ_w (α < 1)
    repels crossing edges that have no vertex near the other surface, but it
    is not uniform for flat contact: an edge lying above a flat sheet gets one
    barrier per crossed sheet edge (1–3× per edge depending on direction and
    lateral offset; α = 1/2 blend 1.5–1.7× the one-barrier energy density,
    tests/test_contact_improved_max.py). The default α = 1 therefore uses
    Ψ_s only; edge–edge pairs then still limit the step (CCD), so edges cannot
    cross, but exert no force. No edge–edge mollifier is used (Li et al. 2023,
    §4.3); as a consequence, for α < 1 the energy is not differentiable at
    exactly parallel overlapping edge pairs (strict xfail
    ``test_parallel_edge_pair_energy_is_differentiable_for_blend``).

    Measured (tests): Ψ_s is C¹ along probe paths across edges and vertices,
    exact (= max_t b) on convex ridges, and over-estimates in a concave crease
    (2 b(g² cos²θ) − b(g²) vs b(g² cos²θ); e.g. 15 % at half-angle 30°, g = 0.3 d̂).

    The approximation assumes an "acceptable" d̂ (Li et al. 2023, Def. 1): every
    connected component of the boundary inside the d̂-ball around x contains at
    most one vertex. It is not checked at run time. When it fails, e.g. in
    self-contact with edges shorter than d̂, an undeformed flat sheet already has
    nonzero energy and in-plane forces from point–triangle terms one ring
    outside St(x) (strict xfail
    ``test_flat_sheet_with_short_edges_has_no_self_contact_energy``).
    Correction terms have negative weights. The Newton matrix therefore
    projects the summed point terms per point, not each term (see
    ``compute_hessian``): it is symmetric PSD and never below the exact
    Hessian (tested). At α = 1 its curvature along random directions is within
    ~1.0–1.4× of finite differences (per-term projection: 1.6–12.7×,
    tests/test_contact_point_hessian.py). Known limitations (strict xfails):
    for α < 1 the Ψ_w corrections are grouped with the point y instead of
    their edge, so the matrix is much coarser (relative error ~3 vs 0.2–0.3
    at α = 1); and the exact Hessian is wrong laterally when a point lies
    exactly above a vertex or edge midpoint of the other surface (each term
    picks its distance branch independently at the tie; gradient unaffected).

    Args:
        surfaces: contact surfaces (one per body), with global vertex rows and DOFs.
        self_contact: also consider pairs within the same surface.
        youngs_modulus: E_ref, the larger Young's modulus of the bodies [F/L²].
        n_dofs: total number of global DOFs (length of gradient vectors).
        dhat_ratio: ρ_d, d̂ = ρ_d h̄.
        stiffness_ratio: κ̂, κ = κ̂ E_ref / d̂.
        point_fraction: α ∈ (0, 1]; 1 = point term only (default), 1/2 = the
            blend of Li et al. (2023, §4.3.1).
        friction: Coulomb coefficient μ >= 0 (lagged smoothed Coulomb friction, contract §1.6;
            requires ``update_lagged_state`` before the friction terms act).
        friction_smoothing_ratio: ρ_f, slip smoothing ε_u = ρ_f h̄ (statics, quasi-statics).
        friction_smoothing_velocity: ε_v [L/T] for dynamics (IPC): the analysis
            calls ``set_time_step(Δt)`` and ε_u = ε_v Δt, so the full-slip
            threshold is the slip rate ε_v independently of Δt. Required for
            frictional dynamics (no absolute default, project rule 4).
        eta: CCD fraction η of the current distance a step may consume.

    Pair exclusion is topological: a point–triangle pair is excluded when the
    point is a vertex of the triangle, an edge–edge pair when the edges share a
    vertex (vertices are identified by their row in x).

    Raises:
        ValueError: from ``update_candidates`` if an edge crosses a triangle at x
            (intersecting surfaces), and from ``compute_*`` if a candidate pair
            has zero distance.
    """

    def __init__(
        self,
        surfaces: Sequence[ContactSurface],
        *,
        self_contact: bool,
        youngs_modulus: float,
        n_dofs: int,
        dhat_ratio: float = 0.1,
        stiffness_ratio: float = 1.0,
        point_fraction: float = 1.0,
        friction: float = 0.0,
        friction_smoothing_ratio: float = 1e-3,
        friction_smoothing_velocity: float | None = None,
        eta: float = 0.9,
    ) -> None:
        if len(surfaces) == 0:
            raise ValueError("At least one contact surface is required")
        if not self_contact and len(surfaces) < 2:
            raise ValueError("Without self_contact at least two surfaces are required")
        _check_parameters(youngs_modulus, n_dofs, dhat_ratio, stiffness_ratio, friction, friction_smoothing_ratio)
        if not np.isfinite(point_fraction) or not 0.0 < point_fraction <= 1.0:
            raise ValueError("point_fraction must lie in (0, 1]")
        self.surfaces = tuple(surfaces)
        self.self_contact = bool(self_contact)
        self.n_dofs = int(n_dofs)
        self.point_fraction = float(point_fraction)

        v_off = np.cumsum([0] + [s.n_vertices for s in surfaces])
        self.vertex_nodes = np.concatenate([s.vertex_nodes for s in surfaces])
        self.vertex_dofs = np.concatenate([s.vertex_dofs for s in surfaces])
        if self.vertex_dofs.max() >= self.n_dofs or self.vertex_dofs.min() < 0:
            raise ValueError("Surface DOFs exceed n_dofs")
        self.reference_positions = np.concatenate([s.reference_positions for s in surfaces])
        self.faces = np.concatenate([s.faces + v_off[i] for i, s in enumerate(surfaces)])
        self.edges = np.concatenate([s.edges + v_off[i] for i, s in enumerate(surfaces)])
        self.vertex_areas = np.concatenate([s.vertex_areas for s in surfaces])
        self.edge_areas = np.concatenate([s.edge_areas for s in surfaces])
        self._vertex_surface = np.repeat(np.arange(len(surfaces)), [s.n_vertices for s in surfaces])
        self._face_surface = np.repeat(np.arange(len(surfaces)), [len(s.faces) for s in surfaces])
        self._edge_surface = np.repeat(np.arange(len(surfaces)), [len(s.edges) for s in surfaces])
        self._build_topology()

        X = self.reference_positions
        self.mean_edge_length = float(np.mean(np.linalg.norm(X[self.edges[:, 1]] - X[self.edges[:, 0]], axis=1)))
        self.activation_distance = float(dhat_ratio) * self.mean_edge_length
        self.stiffness = float(stiffness_ratio) * float(youngs_modulus) / self.activation_distance
        self.barrier = BarrierPotential(self.activation_distance)
        self.broad_phase = SpatialHashBroadPhase(self.faces, self.edges)
        self.ccd = SurfaceCCD(eta=eta)
        self.friction = (
            LaggedFriction(friction, friction_smoothing_ratio * self.mean_edge_length) if friction > 0.0 else None
        )
        self._friction_anchor: np.ndarray | None = None
        self._lagged_normal_force: np.ndarray | None = None
        self.friction_smoothing_velocity = _check_smoothing_velocity(friction_smoothing_velocity)
        self.static_smoothing_distance = friction_smoothing_ratio * self.mean_edge_length

        empty = np.zeros((0, 2), dtype=np.int64)
        self._pt, self._ee, self._pe, self._pp = empty, empty, empty, empty
        self._pt_weight, self._ee_weight, self._pe_weight, self._pp_weight = (np.zeros(0) for _ in range(4))
        self._warned_dhat = False

    # ------------------------------------------------------------------ topology

    def _build_topology(self) -> None:
        """Face–edge map, interior edges/vertices, valence and closed-star keys (local indices)."""
        n_v, n_e = len(self.vertex_nodes), len(self.edges)
        # Edges are sorted per surface and surfaces are offset, so the keys are sorted.
        edge_key = self.edges[:, 0] * n_v + self.edges[:, 1]
        local = np.stack([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]], axis=1)
        local = np.sort(local, axis=2)
        self._face_edges = np.searchsorted(edge_key, local[..., 0] * n_v + local[..., 1])  # (n_f, 3)
        faces_per_edge = np.bincount(self._face_edges.ravel(), minlength=n_e)
        self._edge_interior = faces_per_edge == 2
        on_boundary = np.zeros(n_v, dtype=bool)
        on_boundary[self.edges[~self._edge_interior].ravel()] = True
        self._vertex_interior = ~on_boundary
        self._valence = np.bincount(self.edges.ravel(), minlength=n_v)
        # Closed star St(x): the edge opposite x in each face containing x, and x's neighbours.
        opposite = self._face_edges[:, [1, 2, 0]]  # edge opposite local vertex 0, 1, 2
        self._star_edge_keys = np.unique(self.faces.ravel() * n_e + opposite.ravel())
        self._neighbour_keys = np.unique(
            np.concatenate([self.edges[:, 0] * n_v + self.edges[:, 1], self.edges[:, 1] * n_v + self.edges[:, 0]])
        )

    # ------------------------------------------------------------------ candidates

    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None:
        """Candidate pairs within d̂ at x, or along x → x + dx when dx is given.

        Point–triangle and edge–edge candidates come from the broad phase.
        The point–edge and point–point correction terms are derived from them:
        a feature within d̂ of x is part of a triangle (or edge) within d̂ of x.
        """
        x = _check_positions(x, self.vertex_nodes)
        xs = x[self.vertex_nodes]
        dxs = None if dx is None else np.asarray(dx, dtype=np.float64)[self.vertex_nodes]
        pairs = self.broad_phase.find_candidates(xs, dxs, self.activation_distance)

        node = self.vertex_nodes
        pt = pairs.point_triangle
        v, f = pt[:, 0], pt[:, 1]
        keep = np.all(node[self.faces[f]] != node[v][:, None], axis=1)
        if not self.self_contact:
            keep &= self._vertex_surface[v] != self._face_surface[f]
        self._pt = pt[keep]

        ee = pairs.edge_edge
        ea, eb = node[self.edges[ee[:, 0]]], node[self.edges[ee[:, 1]]]
        keep = np.all(ea[:, :, None] != eb[:, None, :], axis=(1, 2))
        if not self.self_contact:
            keep &= self._edge_surface[ee[:, 0]] != self._edge_surface[ee[:, 1]]
        self._ee = ee[keep]
        self._check_intersections(xs)
        self._check_acceptable_dhat(xs)
        self._build_terms()

    def _check_acceptable_dhat(self, xs: np.ndarray) -> None:
        """Warn (once per instance) if d̂ is not "acceptable" near the candidates.

        Li et al. (2023, Def. 1) need every connected component of the surface
        inside the d̂-ball around a point to contain at most one vertex. A
        candidate face whose smallest altitude 2|f| / (longest edge) is below d̂
        at xs violates that near its vertices (the altitude is never longer
        than the shortest edge, so short edges are included). There the
        approximator over-counts, and with self-contact an undeformed surface
        already has energy and in-plane forces. The check is a sufficient
        indicator, not a full test of Def. 1, and costs O(candidate faces).
        """
        if self._warned_dhat or len(self._pt) == 0:
            return
        faces = self.faces[np.unique(self._pt[:, 1])]
        tri = xs[faces]
        twice_area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        longest = np.sqrt(
            np.max(np.stack([np.sum((tri[:, (k + 1) % 3] - tri[:, k]) ** 2, axis=1) for k in range(3)]), axis=0)
        )
        altitude = twice_area / longest
        short = altitude < self.activation_distance
        if np.any(short):
            self._warned_dhat = True
            warnings.warn(
                f"Activation distance d̂ = {self.activation_distance:.3g} is not acceptable (Li et al. 2023, Def. 1) "
                f"near {int(short.sum())} candidate face(s) with altitude below d̂ (min altitude / d̂ = "
                f"{altitude.min() / self.activation_distance:.2f}): the contact energy over-counts there"
                + (", and an undeformed surface has spurious self-contact energy" if self.self_contact else "")
                + ". Reduce dhat_ratio below the smallest face altitude / mean edge length. Shown once per contact.",
                UserWarning,
                stacklevel=3,
            )

    def _build_terms(self) -> None:
        """Topological weights of every term (contract §1.3a), without the factor κ/d̂²."""
        alpha = self.point_fraction
        n_v, n_e = len(self.vertex_nodes), len(self.edges)
        node = self.vertex_nodes
        x_pt = self._pt[:, 0]
        self._pt_weight = alpha * 0.5 * self.vertex_areas[x_pt]

        # Ψ_s corrections from the edges and vertices of candidate triangles.
        pe_x = np.repeat(x_pt, 3)
        pe_e = self._face_edges[self._pt[:, 1]].ravel()
        keep = self._edge_interior[pe_e] & np.all(node[self.edges[pe_e]] != node[pe_x][:, None], axis=1)
        keep &= ~np.isin(pe_x * n_e + pe_e, self._star_edge_keys)
        pe_x, pe_e = pe_x[keep], pe_e[keep]
        # One term per (point, edge): an interior edge belongs to two candidate faces.
        _, first = np.unique(pe_x * n_e + pe_e, return_index=True)
        pe_x, pe_e = pe_x[first], pe_e[first]
        pe_w = -alpha * 0.5 * self.vertex_areas[pe_x]

        pp_x = np.repeat(x_pt, 3)
        pp_y = self.faces[self._pt[:, 1]].ravel()
        keep = self._vertex_interior[pp_y] & (node[pp_y] != node[pp_x])
        keep &= ~np.isin(pp_x * n_v + pp_y, self._neighbour_keys)
        pp_x, pp_y = pp_x[keep], pp_y[keep]
        pp_key, pp_first = np.unique(pp_x * n_v + pp_y, return_index=True)
        self._pp = np.column_stack([pp_x[pp_first], pp_y[pp_first]]).reshape(-1, 2)
        self._pp_weight = alpha * 0.5 * self.vertex_areas[self._pp[:, 0]]

        if alpha < 1.0:
            ea, eb = self._ee[:, 0], self._ee[:, 1]
            self._ee_weight = (1.0 - alpha) * 0.5 * (self.edge_areas[ea] + self.edge_areas[eb])
            # Ψ_w corrections: endpoints y of one edge against the other edge, weight (ρ(y) − 1).
            y = np.concatenate([self.edges[eb].ravel(), self.edges[ea].ravel()])
            e = np.concatenate([np.repeat(ea, 2), np.repeat(eb, 2)])
            keep = np.all(node[self.edges[e]] != node[y][:, None], axis=1)
            y, e = y[keep], e[keep]
            key, first = np.unique(y * n_e + e, return_index=True)
            y, e = y[first], e[first]
            pe_x = np.concatenate([pe_x, y])
            pe_e = np.concatenate([pe_e, e])
            pe_w = np.concatenate([pe_w, -(1.0 - alpha) * 0.5 * self.edge_areas[e] * (self._valence[y] - 1)])
        else:
            self._ee_weight = np.zeros(len(self._ee))

        # Merge a Ψ_s and a Ψ_w term on the same (point, edge) pair into one weight.
        key, inverse = np.unique(pe_x * n_e + pe_e, return_inverse=True)
        weight = np.bincount(inverse.ravel(), weights=pe_w, minlength=len(key)) if len(key) else np.zeros(0)
        nonzero = weight != 0.0
        self._pe = np.column_stack([key // n_e, key % n_e])[nonzero].reshape(-1, 2)
        self._pe_weight = weight[nonzero]

    def _check_intersections(self, xs: np.ndarray) -> None:
        """Raise if an edge crosses a triangle at xs (surfaces already intersect).

        A transversal intersection need not produce any point–triangle or
        edge–edge pair at zero distance, so it is tested directly: segment
        p0p1 crosses triangle abc when p0, p1 lie on opposite sides of (or on)
        the plane of abc, V(a,b,c,p0) V(a,b,c,p1) <= 0 with V the signed volume,
        and the line p0p1 passes inside abc (the three triple products
        (p1−p0)·((a−p0)×(b−p0)), ... have one sign). Coplanar pairs are left to
        the zero-distance check of the pair kernels.
        """
        ef = self.broad_phase.find_edge_face_overlaps(xs)
        if len(ef) == 0:
            return
        node = self.vertex_nodes
        e, f = ef[:, 0], ef[:, 1]
        keep = np.all(node[self.edges[e]][:, :, None] != node[self.faces[f]][:, None, :], axis=(1, 2))
        if not self.self_contact:
            keep &= self._edge_surface[e] != self._face_surface[f]
        e, f = e[keep], f[keep]
        p0, p1 = xs[self.edges[e, 0]], xs[self.edges[e, 1]]
        a, b, c = (xs[self.faces[f, k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        side0 = np.einsum("na,na->n", normal, p0 - a)
        side1 = np.einsum("na,na->n", normal, p1 - a)
        straddle = (side0 * side1 <= 0.0) & ~((side0 == 0.0) & (side1 == 0.0))
        d = p1 - p0
        t = np.stack([np.einsum("na,na->n", d, np.cross(u - p0, v - p0)) for u, v in ((a, b), (b, c), (c, a))], axis=1)
        inside = np.all(t >= 0.0, axis=1) | np.all(t <= 0.0, axis=1)
        n_cross = int(np.sum(straddle & inside))
        if n_cross:
            raise ValueError(f"Contact surfaces intersect: {n_cross} edge–triangle crossing(s) at x")

    @property
    def n_candidates(self) -> int:
        """Point–triangle plus edge–edge candidate pairs (the correction terms are not counted)."""
        return len(self._pt) + len(self._ee)

    # ------------------------------------------------------------------ pair terms

    def _pair_positions(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Local vertex indices (N, 4) and positions (N, 4, 3) of PT and EE candidates."""
        pt_v = np.column_stack([self._pt[:, 0], self.faces[self._pt[:, 1]]])
        ee_v = np.column_stack([self.edges[self._ee[:, 0]], self.edges[self._ee[:, 1]]])
        xs = x[self.vertex_nodes]
        return pt_v, xs[pt_v], ee_v, xs[ee_v]

    def _term_vertices(self) -> list[tuple[np.ndarray, np.ndarray, type]]:
        """(local vertices (N, k), weights (N,), distance class) of every term type."""
        ee_used = self._ee_weight != 0.0
        return [
            (np.column_stack([self._pt[:, 0], self.faces[self._pt[:, 1]]]), self._pt_weight, PointTriangleDistance),
            (
                np.column_stack([self.edges[self._ee[ee_used, 0]], self.edges[self._ee[ee_used, 1]]]),
                self._ee_weight[ee_used],
                EdgeEdgeDistance,
            ),
            (np.column_stack([self._pe[:, 0], self.edges[self._pe[:, 1]]]), self._pe_weight, PointEdgeDistance),
            (self._pp, self._pp_weight, PointPointDistance),
        ]

    @staticmethod
    def _split(kind: type, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Kernel arguments of a (N, k, 3) position block."""
        if kind is EdgeEdgeDistance:
            return pos[:, :2], pos[:, 2:]
        if kind is PointPointDistance:
            return pos[:, 0], pos[:, 1]
        return pos[:, 0], pos[:, 1:]

    def _pair_terms(self, x: np.ndarray, with_hessian: bool) -> list[_TermGroup]:
        """Scaled energies, derivatives, DOFs, distances and normal forces of the active terms."""
        x = _check_positions(x, self.vertex_nodes)
        xs = x[self.vertex_nodes]
        s_hat = self.barrier.activation_squared
        scale = self.stiffness / s_hat
        groups = []
        for verts, weight, kind in self._term_vertices():
            k = verts.shape[1]
            if len(verts) == 0:
                continue
            args = self._split(kind, xs[verts])
            s = kind.compute_squared_distance(*args)
            self._check_distance(s)
            act = np.flatnonzero(s < s_hat)
            if act.size == 0:
                continue
            sq = kind.compute(*(a[act] for a in args))
            b = self.barrier.compute(sq.value)
            e = ScalarChainRule.compose(b, sq.gradient, sq.hessian)
            w = scale * weight[act]
            d = np.sqrt(sq.value)
            groups.append(
                _TermGroup(
                    value=w * e.value,
                    gradient=w[:, None] * e.gradient,
                    hessian=w[:, None, None] * e.hessian if with_hessian else None,
                    dofs=self.vertex_dofs[verts[act]].reshape(-1, 3 * k),
                    distance=d,
                    normal_force=-w * b.first * 2.0 * d,  # -∂(w b)/∂d, b' = db/ds <= 0
                    vertices=verts[act],
                    point_term=kind is not EdgeEdgeDistance,
                )
            )
        return groups

    @staticmethod
    def _check_distance(s: np.ndarray) -> None:
        if np.any(s <= 0.0):
            raise ValueError("Contact surfaces intersect (a candidate pair has zero distance)")

    # ------------------------------------------------------------------ potential

    def compute_energy(self, x: np.ndarray) -> float:
        """E_c(x) + E_f(x) [F·L] over the cached candidate set and lagged friction state."""
        value = float(sum(g.value.sum() for g in self._pair_terms(x, with_hessian=False)))
        if self.friction is not None:
            value += self.friction.compute_energy(np.asarray(x, dtype=np.float64))
        return value

    def compute_gradient(self, x: np.ndarray) -> np.ndarray:
        """∇(E_c + E_f) (n_dofs,) [F]; the contact force is f_c = −∇E."""
        grad = self._compute_normal_gradient(x)
        if self.friction is not None:
            grad += self.friction.compute_gradient(np.asarray(x, dtype=np.float64), self.n_dofs)
        return grad

    def _compute_normal_gradient(self, x: np.ndarray) -> np.ndarray:
        grad = np.zeros(self.n_dofs)
        for g in self._pair_terms(x, with_hessian=False):
            grad += _Assembly.gradient(self.n_dofs, g.dofs, g.gradient)
        return grad

    def compute_hessian(self, x: np.ndarray, project: bool = True) -> spsp.csr_matrix:
        """Contact Hessian (n_dofs, n_dofs) [F/L], friction included; PSD-projected by default.

        ``project=False`` returns the exact ∇²(E_c + E_f) = Σ_k ∇²E_k (indefinite
        in general: the barrier term b′∇²s with b′ < 0 makes the energy concave in
        some directions near d̂). ``IncrementalPotentialSolver`` tries it first and
        falls back to the projected matrix when it gives no descent direction
        (contract §3.2).

        With ``project=True`` (default) point terms (point–triangle, point–edge, point–point; all terms of
        Ψ_s(x), plus for α < 1 the merged Ψ_w point–edge corrections) are summed
        per point x over the union of their vertices, and each per-point sum
        ∇²(Σ_k w_k b_k) is projected to PSD (eigenvalues clamped at zero).
        Edge–edge terms (α < 1) are projected one by one.

        Why per point: Ψ_s contains negative-weight correction terms. Projecting
        each term separately clamps their (negative) Hessians to about zero
        while the positive terms stay, so the matrix over-estimates the
        curvature (measured 1.84× along the Newton direction on a self-contact
        slit closure, with linear Newton convergence and a failed step). The
        sum per point cancels as the energy does; where that sum is PSD the
        projection leaves it exact (contract §1.3a caveat iv).

        Numerics: points are bucketed by their number of distinct vertices m,
        each bucket is assembled into padded (P, 3m, 3m) blocks with
        ``np.add.at`` and projected with one batched ``eigh``.
        """
        H = spsp.csr_matrix((self.n_dofs, self.n_dofs))
        point_groups = []
        for g in self._pair_terms(x, with_hessian=True):
            if not project:
                H = H + _Assembly.hessian(self.n_dofs, g.dofs, g.hessian)
            elif g.point_term:
                point_groups.append(g)
            else:
                H = H + _Assembly.hessian(self.n_dofs, g.dofs, _Assembly.clamp_psd(g.hessian))
        if point_groups:
            H = H + self._point_projected_hessian(point_groups)
        if self.friction is not None:
            H = H + self.friction.compute_hessian(np.asarray(x, dtype=np.float64), self.n_dofs, project=project)
        return H.tocsr()

    def _point_projected_hessian(self, groups: list[_TermGroup]) -> spsp.csr_matrix:
        """Σ_x P(Σ_{k ∋ x} ∇²E_k): per-point sums of point-term Hessians, each projected to PSD."""
        n_v = len(self.vertex_nodes)
        term_vertices = [g.vertices for g in groups]
        term_hessians = [g.hessian for g in groups]
        # Distinct (point, vertex) pairs give each point its local vertex list.
        pv_point = np.concatenate([np.repeat(v[:, 0], v.shape[1]) for v in term_vertices])
        pv_vertex = np.concatenate([v.ravel() for v in term_vertices])
        pv_keys = np.unique(pv_point * n_v + pv_vertex)
        key_point = pv_keys // n_v
        unique_points, first, counts = np.unique(key_point, return_index=True, return_counts=True)
        rows, cols, vals = [], [], []
        for m in np.unique(counts):
            sel = np.flatnonzero(counts == m)  # points with m distinct vertices
            P = len(sel)
            block = np.zeros((P, 3 * m, 3 * m))
            slot_of_point = np.full(n_v, -1, dtype=np.int64)
            slot_of_point[unique_points[sel]] = np.arange(P)
            for verts, hess in zip(term_vertices, term_hessians):
                k = verts.shape[1]
                pidx = slot_of_point[verts[:, 0]]
                mask = pidx >= 0
                if np.any(mask):
                    v, h, pi = verts[mask], hess[mask], pidx[mask]
                    # Local index of each term vertex inside its point's sorted vertex list.
                    local = np.searchsorted(pv_keys, v[:, :1] * n_v + v) - first[sel][pi][:, None]
                    comp = (3 * local[:, :, None] + np.arange(3)).reshape(len(v), 3 * k)
                    np.add.at(block, (pi[:, None, None], comp[:, :, None], comp[:, None, :]), h)
            block = _Assembly.clamp_psd(block)
            # Global DOFs of each point's local vertex list.
            local_vertices = pv_keys[first[sel][:, None] + np.arange(m)] % n_v
            dofs = self.vertex_dofs[local_vertices].reshape(P, 3 * m)
            rows.append(np.repeat(dofs, 3 * m, axis=1).ravel())
            cols.append(np.tile(dofs, (1, 3 * m)).ravel())
            vals.append(block.ravel())
        Hp = spsp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n_dofs, self.n_dofs)
        ).tocsr()
        Hp.sum_duplicates()
        return Hp

    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float:
        """Largest α ∈ (0, 1] keeping every PT and EE candidate at distance >= (1 − η) d(0).

        Point–edge and point–point terms need no separate bound: their distance
        is never below that of a point–triangle candidate containing the feature.
        """
        x = _check_positions(x, self.vertex_nodes)
        dx = np.asarray(dx, dtype=np.float64)
        if dx.shape != x.shape:
            raise ValueError("dx must have the same shape as x")
        pt_v, pt_x, ee_v, ee_x = self._pair_positions(x)
        dxs = dx[self.vertex_nodes]
        alpha = 1.0
        if len(pt_v):
            alpha = min(alpha, float(self.ccd.compute_point_triangle(pt_x, dxs[pt_v]).min()))
        if len(ee_v):
            alpha = min(alpha, float(self.ccd.compute_edge_edge(ee_x, dxs[ee_v]).min()))
        return alpha

    def compute_min_distance(self, x: np.ndarray) -> float:
        """Smallest distance over candidate pairs [L] (inf without candidates)."""
        x = _check_positions(x, self.vertex_nodes)
        pt_v, pt_x, ee_v, ee_x = self._pair_positions(x)
        s = [np.inf]
        if len(pt_v):
            s.append(PointTriangleDistance.compute_squared_distance(pt_x[:, 0], pt_x[:, 1:]).min())
        if len(ee_v):
            s.append(EdgeEdgeDistance.compute_squared_distance(ee_x[:, :2], ee_x[:, 2:]).min())
        return float(np.sqrt(min(s)))

    def set_time_step(self, dt: float | None) -> None:
        """Dynamics: friction smoothing ε_u = ε_v Δt; None restores ε_u = ρ_f h̄ (no-op without friction)."""
        _set_friction_time_step(self, dt)

    def update_lagged_state(self, x: np.ndarray, x_start: np.ndarray | None = None) -> float:
        """Freeze friction data at x (contract §1.6); returns the relative change of the lagged state.

        λ_k (signed normal force of every active term), the tangent projector
        P_k = I − n_k n_kᵀ (n_k = r_k/|r_k|) and the closest-point weights w_k
        are taken at x. ``x_start`` (the state at the start of the step) sets the
        slip anchor r_k^n = Σ w_ki x_i^n; without it the previous anchor is kept
        (the first call uses x). The returned value is
        ‖f_n(x) − f_n,previous‖ / ‖f_n(x)‖ for the normal contact force vector
        f_n = −∇E_c (inf on the first call, 0 if both are zero). Without
        friction nothing is stored and 0 is returned.
        """
        if self.friction is None:
            return 0.0
        x = _check_positions(x, self.vertex_nodes)
        if x_start is not None:
            self._friction_anchor = _check_positions(x_start, self.vertex_nodes).copy()
        elif self._friction_anchor is None:
            self._friction_anchor = x.copy()
        anchor = self._friction_anchor
        xs, xa = x[self.vertex_nodes], anchor[self.vertex_nodes]
        s_hat = self.barrier.activation_squared
        scale = self.stiffness / s_hat
        terms = []
        for verts, weight, kind in self._term_vertices():
            if len(verts) == 0:
                continue
            args = self._split(kind, xs[verts])
            s = kind.compute_squared_distance(*args)
            self._check_distance(s)
            act = np.flatnonzero(s < s_hat)
            if act.size == 0:
                continue
            w, r = kind.compute_residual(*(a[act] for a in args))
            d = np.linalg.norm(r, axis=1)
            b = self.barrier.compute(d**2)
            n = r / d[:, None]
            k = verts.shape[1]
            terms.append(
                LaggedFrictionTerms(
                    rows=self.vertex_nodes[verts[act]],
                    dofs=self.vertex_dofs[verts[act]].reshape(-1, 3 * k),
                    weights=w,
                    projector=np.eye(3)[None] - np.einsum("na,nb->nab", n, n),
                    normal_force=-scale * weight[act] * b.first * 2.0 * d,
                    anchor=np.einsum("nk,nka->na", w, xa[verts[act]]),
                )
            )
        self.friction.terms = terms
        return self._lag_change(self._compute_normal_gradient(x))

    def _lag_change(self, normal_gradient: np.ndarray) -> float:
        previous, self._lagged_normal_force = self._lagged_normal_force, normal_gradient
        if previous is None:
            return np.inf
        norm = float(np.linalg.norm(normal_gradient))
        diff = float(np.linalg.norm(normal_gradient - previous))
        if norm == 0.0:
            return 0.0 if diff == 0.0 else np.inf
        return diff / norm

    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics:
        groups = self._pair_terms(x, with_hessian=False)
        return ContactDiagnostics(
            n_candidates=self.n_candidates,
            n_active=int(sum(len(g.value) for g in groups)),
            min_distance=self.compute_min_distance(x),
            max_penetration=0.0,
            energy=float(sum(g.value.sum() for g in groups)),
            total_normal_force=float(sum(g.normal_force.sum() for g in groups)),
            total_friction_force=(
                0.0 if self.friction is None else self.friction.compute_force_magnitude(np.asarray(x, dtype=np.float64))
            ),
        )


class ObstacleContact:
    """Contact of one deformable surface with rigid obstacles.

    Args:
        surface: contact surface of the deformable body.
        obstacles: rigid obstacles (signed distance φ, positive outside).
        youngs_modulus: E_ref [F/L²].
        n_dofs: total number of global DOFs.
        potential: ``"barrier"`` (requires φ > 0 at every state; an open
            ``MeshObstacle`` is two-sided and requires |φ| > 0) or ``"penalty"``
            (allows penetration; no force for φ >= 0, so an open mesh pushes
            only towards its +normal side).
        dhat_ratio: ρ_d, d̂ = ρ_d h̄ (barrier).
        stiffness_ratio: κ̂: κ = κ̂ E_ref / d̂ (barrier), k_n = κ̂ E_ref / h̄ (penalty).
        friction: Coulomb coefficient μ >= 0 (lagged smoothed Coulomb friction, contract §1.6;
            requires ``update_lagged_state`` before the friction terms act).
        friction_smoothing_ratio: ρ_f, slip smoothing ε_u = ρ_f h̄ (statics, quasi-statics).
        friction_smoothing_velocity: ε_v [L/T] for dynamics (IPC): the analysis
            calls ``set_time_step(Δt)`` and ε_u = ε_v Δt, so the full-slip
            threshold is the slip rate ε_v independently of Δt. Required for
            frictional dynamics (no absolute default, project rule 4).
        eta: CCD fraction η (barrier only; penalty obstacles do not limit the step).

    Obstacles may be moved with ``Obstacle.set_pose`` between solves; call
    ``update_candidates`` afterwards. Their shape must not change after
    construction (``update_candidates`` reuses earlier distances).
    """

    def __init__(
        self,
        surface: ContactSurface,
        obstacles: Sequence[Obstacle],
        *,
        youngs_modulus: float,
        n_dofs: int,
        potential: Literal["barrier", "penalty"] = "barrier",
        dhat_ratio: float = 0.1,
        stiffness_ratio: float = 1.0,
        friction: float = 0.0,
        friction_smoothing_ratio: float = 1e-3,
        friction_smoothing_velocity: float | None = None,
        eta: float = 0.9,
    ) -> None:
        if potential not in ("barrier", "penalty"):
            raise ValueError("potential must be 'barrier' or 'penalty'")
        if len(obstacles) == 0:
            raise ValueError("At least one obstacle is required")
        _check_parameters(youngs_modulus, n_dofs, dhat_ratio, stiffness_ratio, friction, friction_smoothing_ratio)
        self.surface = surface
        self.obstacles = tuple(obstacles)
        self.potential = potential
        self.n_dofs = int(n_dofs)
        if surface.vertex_dofs.max() >= self.n_dofs:
            raise ValueError("Surface DOFs exceed n_dofs")
        self.mean_edge_length = surface.mean_edge_length
        self.activation_distance = float(dhat_ratio) * self.mean_edge_length
        if potential == "barrier":
            self.stiffness = float(stiffness_ratio) * float(youngs_modulus) / self.activation_distance
            self.barrier: BarrierPotential | None = BarrierPotential(self.activation_distance)
        else:
            self.stiffness = float(stiffness_ratio) * float(youngs_modulus) / self.mean_edge_length
            self.barrier = None
        self.ccd = ObstacleCCD(eta=eta)
        self._candidates: list[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in self.obstacles]
        # Per obstacle: last queried position of each vertex in the obstacle frame (n_s, 3) and φ there (n_s,).
        self._last_queries: list[tuple[np.ndarray, np.ndarray] | None] = [None for _ in self.obstacles]
        self.friction = (
            LaggedFriction(friction, friction_smoothing_ratio * self.mean_edge_length) if friction > 0.0 else None
        )
        self._friction_anchor: np.ndarray | None = None
        self._lagged_normal_force: np.ndarray | None = None
        self.friction_smoothing_velocity = _check_smoothing_velocity(friction_smoothing_velocity)
        self.static_smoothing_distance = friction_smoothing_ratio * self.mean_edge_length

    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None:
        """Vertices that can be active at x or along x → x + dx.

        φ is 1-Lipschitz, so a vertex with φ(x) − |dx| >= threshold (d̂ for the
        barrier, 0 for the penalty) cannot become active on the path.

        Acceleration: the same bound avoids most distance queries. With y the
        vertex position in the obstacle frame and y₀ its position at its last
        query, φ(y) >= φ(y₀) − |y − y₀|; a vertex whose bound still clears the
        threshold is skipped, the others are queried again. Rigid obstacle
        motion is contained in y, so moving an obstacle needs no reset. An open
        mesh is always queried in full (its signed φ jumps across the surface
        extension).
        """
        x = _check_positions(x, self.surface.vertex_nodes)
        xs = x[self.surface.vertex_nodes]
        reach = np.zeros(len(xs)) if dx is None else np.linalg.norm(np.asarray(dx)[self.surface.vertex_nodes], axis=1)
        self._candidates = [self._find_obstacle_candidates(k, xs, reach) for k in range(len(self.obstacles))]

    def _find_obstacle_candidates(self, k: int, xs: np.ndarray, reach: np.ndarray) -> np.ndarray:
        """Candidate vertices of obstacle k for surface positions xs (n_s, 3) and path lengths reach (n_s,)."""
        ob = self.obstacles[k]
        threshold = self.activation_distance if self.potential == "barrier" else 0.0
        if ObstacleCCD.is_two_sided(ob):
            phi = ob.compute_signed_distance(xs).value
            if self.potential == "barrier":
                phi = np.abs(phi)  # |φ| is 1-Lipschitz for an open mesh, φ is not
            return np.flatnonzero(phi - reach < threshold)

        translation, rotation = ob.get_pose()
        y = (xs - translation) @ rotation  # obstacle frame, y_i = Rᵀ(x_i − t)
        last = self._last_queries[k]
        if last is None:
            y_last, phi = y.copy(), np.empty(len(y))
            query = np.arange(len(y))
        else:
            y_last, phi = last
            bound = phi - np.linalg.norm(y - y_last, axis=1) - reach
            # Small margin against round-off; written so that a NaN position is queried (and rejected there).
            query = np.flatnonzero(~(bound >= threshold + 1e-9 * self.mean_edge_length))
        if query.size:
            phi[query] = ob.compute_signed_distance(xs[query]).value
            y_last[query] = y[query]
        self._last_queries[k] = (y_last, phi)
        return query[phi[query] - reach[query] < threshold]

    @property
    def n_candidates(self) -> int:
        return int(sum(len(c) for c in self._candidates))

    def _vertex_terms(
        self, x: np.ndarray, with_hessian: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        """Energies, 3-gradients, 3×3 Hessians, DOFs, φ and |∂E/∂φ| of active vertex–obstacle pairs."""
        x = _check_positions(x, self.surface.vertex_nodes)
        xs = x[self.surface.vertex_nodes]
        values, grads, hessians, dofs, phis, forces = [], [], [], [], [], []
        for ob, cand in zip(self.obstacles, self._candidates):
            if cand.size == 0:
                continue
            res = ob.compute_signed_distance(xs[cand])
            phi, n, Hphi = res.value, res.gradient, res.hessian
            A = self.surface.vertex_areas[cand]
            if self.barrier is not None:
                # s = φ² is the squared unsigned distance, so the same expressions hold on
                # both sides of a two-sided (open mesh) obstacle.
                if ObstacleCCD.is_two_sided(ob):
                    if np.any(phi == 0.0):
                        raise ValueError("Barrier obstacle contact requires |φ| > 0 (surface touches an open mesh)")
                elif np.any(phi <= 0.0):
                    raise ValueError("Barrier obstacle contact requires φ > 0 (surface penetrates the obstacle)")
                s = phi**2
                act = s < self.barrier.activation_squared
                b = self.barrier.compute(s[act])
                ds = 2.0 * phi[act, None] * n[act]
                d2s = 2.0 * np.einsum("na,nb->nab", n[act], n[act]) + 2.0 * phi[act, None, None] * Hphi[act]
                e = ScalarChainRule.compose(b, ds, d2s)
                w = self.stiffness * A[act] / self.barrier.activation_squared
                values.append(w * e.value)
                grads.append(w[:, None] * e.gradient)
                if with_hessian:
                    hessians.append(w[:, None, None] * e.hessian)
                forces.append(w * np.abs(b.first) * 2.0 * phi[act])
            else:
                act = phi < 0.0
                k = self.stiffness * A[act]
                p = phi[act]
                values.append(0.5 * k * p**2)
                grads.append((k * p)[:, None] * n[act])
                if with_hessian:
                    hessians.append(
                        k[:, None, None] * (np.einsum("na,nb->nab", n[act], n[act]) + p[:, None, None] * Hphi[act])
                    )
                forces.append(k * np.abs(p))
            dofs.append(self.surface.vertex_dofs[cand[act]])
            phis.append(phi[act])

        def cat(parts: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.zeros((0, *shape))

        return (
            cat(values, ()),
            cat(grads, (3,)),
            cat(hessians, (3, 3)) if with_hessian else None,
            cat(dofs, (3,)).astype(np.int64),
            cat(phis, ()),
            cat(forces, ()),
        )

    def compute_energy(self, x: np.ndarray) -> float:
        """E_c(x) + E_f(x) [F·L]."""
        value = float(self._vertex_terms(x, with_hessian=False)[0].sum())
        if self.friction is not None:
            value += self.friction.compute_energy(np.asarray(x, dtype=np.float64))
        return value

    def compute_gradient(self, x: np.ndarray) -> np.ndarray:
        """∇(E_c + E_f) (n_dofs,) [F]."""
        grad = self._compute_normal_gradient(x)
        if self.friction is not None:
            grad += self.friction.compute_gradient(np.asarray(x, dtype=np.float64), self.n_dofs)
        return grad

    def _compute_normal_gradient(self, x: np.ndarray) -> np.ndarray:
        _, g, _, dofs, _, _ = self._vertex_terms(x, with_hessian=False)
        return _Assembly.gradient(self.n_dofs, dofs, g)

    def compute_hessian(self, x: np.ndarray, project: bool = True) -> spsp.csr_matrix:
        """Hessian (n_dofs, n_dofs) [F/L], friction included.

        ``project=True`` (default): each 3×3 vertex block is projected to PSD.
        ``project=False``: the exact ∇²(E_c + E_f) (barrier: b′∇²s may be
        negative; penalty: the kAφ∇²φ = −kA⟨−φ⟩∇²φ term on curved obstacles).
        """
        _, _, H, dofs, _, _ = self._vertex_terms(x, with_hessian=True)
        K = _Assembly.hessian(self.n_dofs, dofs, _Assembly.clamp_psd(H) if project else H)
        if self.friction is not None:
            K = K + self.friction.compute_hessian(np.asarray(x, dtype=np.float64), self.n_dofs, project=project)
        return K

    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float:
        """Barrier: largest α keeping φ >= (1 − η) φ(0) for candidates. Penalty: 1."""
        if self.potential == "penalty":
            return 1.0
        x = _check_positions(x, self.surface.vertex_nodes)
        dx = np.asarray(dx, dtype=np.float64)
        if dx.shape != x.shape:
            raise ValueError("dx must have the same shape as x")
        xs, dxs = x[self.surface.vertex_nodes], dx[self.surface.vertex_nodes]
        alpha = 1.0
        for ob, cand in zip(self.obstacles, self._candidates):
            if cand.size:
                alpha = min(alpha, float(self.ccd.compute(ob, xs[cand], dxs[cand]).min()))
        return alpha

    def compute_min_distance(self, x: np.ndarray) -> float:
        """Smallest φ over candidate vertices [L] (inf without candidates)."""
        x = _check_positions(x, self.surface.vertex_nodes)
        xs = x[self.surface.vertex_nodes]
        values = [np.inf]
        for ob, c in zip(self.obstacles, self._candidates):
            if c.size:
                phi = ob.compute_signed_distance(xs[c]).value
                if self.potential == "barrier" and ObstacleCCD.is_two_sided(ob):
                    phi = np.abs(phi)
                values.append(float(phi.min()))
        return float(min(values))

    def set_time_step(self, dt: float | None) -> None:
        """Dynamics: friction smoothing ε_u = ε_v Δt; None restores ε_u = ρ_f h̄ (no-op without friction)."""
        _set_friction_time_step(self, dt)

    def update_lagged_state(self, x: np.ndarray, x_start: np.ndarray | None = None) -> float:
        """Freeze friction data at x; see ``SurfaceContact.update_lagged_state``.

        Per active vertex: λ = normal force, P = I − n nᵀ with n = ∇φ(x), weight 1,
        anchor x^n of the vertex. Limitation: the slip is measured relative to
        the fixed world frame, so an obstacle moved with ``set_pose`` between
        steps does not drag the surface in stick (its motion counts as slip).
        """
        if self.friction is None:
            return 0.0
        x = _check_positions(x, self.surface.vertex_nodes)
        if x_start is not None:
            self._friction_anchor = _check_positions(x_start, self.surface.vertex_nodes).copy()
        elif self._friction_anchor is None:
            self._friction_anchor = x.copy()
        xs = x[self.surface.vertex_nodes]
        xa = self._friction_anchor[self.surface.vertex_nodes]
        terms = []
        for ob, cand in zip(self.obstacles, self._candidates):
            if cand.size == 0:
                continue
            res = ob.compute_signed_distance(xs[cand])
            phi, n = res.value, res.gradient
            A = self.surface.vertex_areas[cand]
            if self.barrier is not None:
                if ObstacleCCD.is_two_sided(ob):
                    n = np.sign(phi)[:, None] * n
                    phi = np.abs(phi)
                s = phi**2
                act = s < self.barrier.activation_squared
                b = self.barrier.compute(s[act])
                lam = -(self.stiffness * A[act] / self.barrier.activation_squared) * b.first * 2.0 * phi[act]
            else:
                act = phi < 0.0
                lam = self.stiffness * A[act] * (-phi[act])
            v = cand[act]
            terms.append(
                LaggedFrictionTerms(
                    rows=self.surface.vertex_nodes[v][:, None],
                    dofs=self.surface.vertex_dofs[v],
                    weights=np.ones((len(v), 1)),
                    projector=np.eye(3)[None] - np.einsum("na,nb->nab", n[act], n[act]),
                    normal_force=lam,
                    anchor=xa[v],
                )
            )
        self.friction.terms = terms
        previous, self._lagged_normal_force = self._lagged_normal_force, self._compute_normal_gradient(x)
        if previous is None:
            return np.inf
        norm = float(np.linalg.norm(self._lagged_normal_force))
        diff = float(np.linalg.norm(self._lagged_normal_force - previous))
        if norm == 0.0:
            return 0.0 if diff == 0.0 else np.inf
        return diff / norm

    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics:
        e, _, _, _, phi, f = self._vertex_terms(x, with_hessian=False)
        min_d = self.compute_min_distance(x)
        return ContactDiagnostics(
            n_candidates=self.n_candidates,
            n_active=len(e),
            min_distance=min_d,
            max_penetration=max(0.0, -min_d) if self.potential == "penalty" else 0.0,
            energy=float(e.sum()),
            total_normal_force=float(f.sum()),
            total_friction_force=(
                0.0 if self.friction is None else self.friction.compute_force_magnitude(np.asarray(x, dtype=np.float64))
            ),
        )


__all__ = [
    "ContactDiagnostics",
    "ContactPotential",
    "ObstacleContact",
    "SurfaceContact",
]
