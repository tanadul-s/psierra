"""Contact potentials used by every analysis: surface (barrier) and obstacle contact.

Contact v2, Phase 2 (see ``.agents/contracts/contact_v2.md`` §1.3, §1.4, §2.2–§2.5).

Surface contact (deformable–deformable and self-contact), barrier potential:

    E_c(x) = κ Σ_k w_k m_k(x) b(s_k(x)) / d̂²        [F·L]

    s_k   squared distance of primitive pair k (point–triangle or edge–edge)
    b     log barrier with activation ŝ = d̂² (``BarrierPotential``)
    m_k   edge–edge mollifier (1 for point–triangle pairs)
    w_k   area weight: A_v / 2 for a point–triangle pair (vertex area; each
          body pair is seen from both sides), (A_a + A_b) / 2 for an edge–edge
          pair (each unordered edge pair appears once)
    d̂    = ρ_d h̄, h̄ mean reference surface edge length
    κ    = κ̂ E_ref / d̂ (contact pressure scale ≈ κ̂ E_ref)

Every candidate pair contributes on its own closest-feature branch; pairs that
see the same feature (a vertex near an edge shared by two triangles, for
example) are not merged. Known limitation (strict xfail
``test_flat_contact_force_is_independent_of_lateral_position``): the normal
force on a point at fixed gap above a flat triangulated surface depends on its
lateral position (measured 87× larger above a mesh vertex than above a face
centroid), and a tangential force appears on a frictionless flat surface. The
formulation is under review (contract §1.3).

Obstacle contact (rigid obstacles with signed distance φ, |∇φ| = 1):

    barrier:  E = κ Σ_i A_i b(φ_i²) / d̂²,      requires φ_i > 0
    penalty:  E = ½ k_n Σ_i A_i ⟨−φ_i⟩²,  k_n = κ̂ E_ref / h̄

Per-pair Hessians are projected to positive semi-definite (eigenvalues clamped
at 0) before assembly. ``compute_*`` methods are pure: for the same x and the
same cached candidate set they return identical results and change no state.

Units: x [L], energy [F·L], gradient [F], Hessian [F/L].

Vectorization: pair kernels are batched over all candidates; global assembly
uses ``np.add.at`` (gradient) and COO → CSR with summed duplicates (Hessian).

References: Li et al. (2020), *Incremental Potential Contact*, §4–5;
Li, Kaufman, Jiang (2021), *Codimensional IPC*, §5 (CCD).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import scipy.sparse as spsp

from psierra.contact.barrier import BarrierPotential, PairEnergy, ScalarChainRule
from psierra.contact.broadphase import SpatialHashBroadPhase
from psierra.contact.ccd import ObstacleCCD, SurfaceCCD
from psierra.contact.distance import EdgeEdgeDistance, EdgeEdgeMollifier, PointTriangleDistance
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
        total_normal_force: Σ over active pairs of |∂E/∂d| [F].
        total_friction_force: Σ of friction force magnitudes [F] (0 until friction lands).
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
    def compute_hessian(self, x: np.ndarray) -> spsp.csr_matrix: ...
    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float: ...
    def compute_min_distance(self, x: np.ndarray) -> float: ...
    def update_lagged_state(self, x: np.ndarray) -> None: ...
    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics: ...


class _Assembly:
    """PSD projection and global assembly of per-pair terms."""

    @staticmethod
    def project_psd(H: np.ndarray) -> np.ndarray:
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


def _check_parameters(youngs_modulus: float, n_dofs: int, dhat_ratio: float, stiffness_ratio: float, friction: float) -> None:
    if not np.isfinite(youngs_modulus) or youngs_modulus <= 0.0:
        raise ValueError("youngs_modulus must be finite and positive")
    if n_dofs <= 0:
        raise ValueError("n_dofs must be positive")
    if not np.isfinite(dhat_ratio) or dhat_ratio <= 0.0:
        raise ValueError("dhat_ratio must be finite and positive")
    if not np.isfinite(stiffness_ratio) or stiffness_ratio <= 0.0:
        raise ValueError("stiffness_ratio must be finite and positive")
    if friction != 0.0:
        raise NotImplementedError("Friction is implemented in contact v2 Phase 3; use friction=0.0")


class SurfaceContact:
    """Barrier contact between deformable surfaces, optionally including self-contact.

    Args:
        surfaces: contact surfaces (one per body), with global vertex rows and DOFs.
        self_contact: also consider pairs within the same surface.
        youngs_modulus: E_ref, the larger Young's modulus of the bodies [F/L²].
        n_dofs: total number of global DOFs (length of gradient vectors).
        dhat_ratio: ρ_d, d̂ = ρ_d h̄.
        stiffness_ratio: κ̂, κ = κ̂ E_ref / d̂.
        friction: Coulomb coefficient μ (Phase 3; must be 0 for now).
        friction_smoothing_ratio: ρ_f, ε_u = ρ_f h̄ (Phase 3).
        eta: CCD fraction η of the current distance a step may consume.

    Pair exclusion is purely topological: a point–triangle pair is excluded when
    the point is a vertex of the triangle, an edge–edge pair when the edges share
    a vertex (vertices are identified by their row in x).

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
        friction: float = 0.0,
        friction_smoothing_ratio: float = 1e-3,
        eta: float = 0.9,
    ) -> None:
        if len(surfaces) == 0:
            raise ValueError("At least one contact surface is required")
        if not self_contact and len(surfaces) < 2:
            raise ValueError("Without self_contact at least two surfaces are required")
        _check_parameters(youngs_modulus, n_dofs, dhat_ratio, stiffness_ratio, friction)
        self.surfaces = tuple(surfaces)
        self.self_contact = bool(self_contact)
        self.n_dofs = int(n_dofs)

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

        X = self.reference_positions
        self.mean_edge_length = float(np.mean(np.linalg.norm(X[self.edges[:, 1]] - X[self.edges[:, 0]], axis=1)))
        self.activation_distance = float(dhat_ratio) * self.mean_edge_length
        self.stiffness = float(stiffness_ratio) * float(youngs_modulus) / self.activation_distance
        self.barrier = BarrierPotential(self.activation_distance)
        self.broad_phase = SpatialHashBroadPhase(self.faces, self.edges)
        self.ccd = SurfaceCCD(eta=eta)

        self._pt = np.zeros((0, 2), dtype=np.int64)
        self._ee = np.zeros((0, 2), dtype=np.int64)
        self._ee_threshold = np.zeros(0)

    # ------------------------------------------------------------------ candidates

    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None:
        """Candidate pairs within d̂ at x, or along x → x + dx when dx is given."""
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
        X = self.reference_positions
        self._ee_threshold = EdgeEdgeMollifier.compute_threshold(
            X[self.edges[self._ee[:, 0]]], X[self.edges[self._ee[:, 1]]]
        )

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
        t = np.stack(
            [np.einsum("na,na->n", d, np.cross(u - p0, v - p0)) for u, v in ((a, b), (b, c), (c, a))], axis=1
        )
        inside = np.all(t >= 0.0, axis=1) | np.all(t <= 0.0, axis=1)
        n_cross = int(np.sum(straddle & inside))
        if n_cross:
            raise ValueError(f"Contact surfaces intersect: {n_cross} edge–triangle crossing(s) at x")

    @property
    def n_candidates(self) -> int:
        return len(self._pt) + len(self._ee)

    # ------------------------------------------------------------------ pair terms

    def _pair_positions(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Local vertex indices (N, 4) and positions (N, 4, 3) of PT and EE candidates."""
        pt_v = np.column_stack([self._pt[:, 0], self.faces[self._pt[:, 1]]])
        ee_v = np.column_stack([self.edges[self._ee[:, 0]], self.edges[self._ee[:, 1]]])
        xs = x[self.vertex_nodes]
        return pt_v, xs[pt_v], ee_v, xs[ee_v]

    def _pair_terms(
        self, x: np.ndarray, with_hessian: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
        """Scaled energies, gradients, Hessians, DOFs, distances and |∂E/∂d| of active pairs."""
        x = _check_positions(x, self.vertex_nodes)
        pt_v, pt_x, ee_v, ee_x = self._pair_positions(x)
        s_hat = self.barrier.activation_squared
        scale = self.stiffness / s_hat

        values, grads, hessians, dofs, dists, forces = [], [], [], [], [], []
        if len(pt_v):
            sq = PointTriangleDistance.compute(pt_x[:, 0], pt_x[:, 1:])
            self._check_distance(sq.value)
            act = sq.value < s_hat
            b = self.barrier.compute(sq.value[act])
            e = ScalarChainRule.compose(b, sq.gradient[act], sq.hessian[act])
            w = scale * 0.5 * self.vertex_areas[pt_v[act, 0]]
            values.append(w * e.value)
            grads.append(w[:, None] * e.gradient)
            if with_hessian:
                hessians.append(w[:, None, None] * e.hessian)
            dofs.append(self.vertex_dofs[pt_v[act]].reshape(-1, 12))
            d = np.sqrt(sq.value[act])
            dists.append(d)
            forces.append(w * np.abs(b.first) * 2.0 * d)
        if len(ee_v):
            sq = EdgeEdgeDistance.compute(ee_x[:, :2], ee_x[:, 2:])
            self._check_distance(sq.value)
            act = sq.value < s_hat
            b = self.barrier.compute(sq.value[act])
            e_b = ScalarChainRule.compose(b, sq.gradient[act], sq.hessian[act])
            m = EdgeEdgeMollifier.compute(ee_x[act, :2], ee_x[act, 2:], self._ee_threshold[act])
            e = ScalarChainRule.multiply(PairEnergy(m.value, m.gradient, m.hessian), e_b)
            w = scale * 0.5 * (self.edge_areas[self._ee[act, 0]] + self.edge_areas[self._ee[act, 1]])
            values.append(w * e.value)
            grads.append(w[:, None] * e.gradient)
            if with_hessian:
                hessians.append(w[:, None, None] * e.hessian)
            dofs.append(self.vertex_dofs[ee_v[act]].reshape(-1, 12))
            d = np.sqrt(sq.value[act])
            dists.append(d)
            forces.append(w * m.value * np.abs(b.first) * 2.0 * d)

        def cat(parts: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.zeros((0, *shape))

        return (
            cat(values, ()),
            cat(grads, (12,)),
            cat(hessians, (12, 12)) if with_hessian else None,
            cat(dofs, (12,)).astype(np.int64),
            cat(dists, ()),
            cat(forces, ()),
        )

    @staticmethod
    def _check_distance(s: np.ndarray) -> None:
        if np.any(s <= 0.0):
            raise ValueError("Contact surfaces intersect (a candidate pair has zero distance)")

    # ------------------------------------------------------------------ potential

    def compute_energy(self, x: np.ndarray) -> float:
        """E_c(x) [F·L] over the cached candidate set."""
        return float(self._pair_terms(x, with_hessian=False)[0].sum())

    def compute_gradient(self, x: np.ndarray) -> np.ndarray:
        """∇E_c (n_dofs,) [F]; the contact force is f_c = −∇E_c."""
        _, g, _, dofs, _, _ = self._pair_terms(x, with_hessian=False)
        return _Assembly.gradient(self.n_dofs, dofs, g)

    def compute_hessian(self, x: np.ndarray) -> spsp.csr_matrix:
        """Sum of PSD-projected pair Hessians (n_dofs, n_dofs) [F/L]."""
        _, _, H, dofs, _, _ = self._pair_terms(x, with_hessian=True)
        return _Assembly.hessian(self.n_dofs, dofs, _Assembly.project_psd(H))

    def compute_max_step(self, x: np.ndarray, dx: np.ndarray) -> float:
        """Largest α ∈ (0, 1] keeping every candidate pair at distance >= (1 − η) d(0)."""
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

    def update_lagged_state(self, x: np.ndarray) -> None:
        """Friction lagging (Phase 3). No state without friction."""

    def compute_diagnostics(self, x: np.ndarray) -> ContactDiagnostics:
        e, _, _, _, d, f = self._pair_terms(x, with_hessian=False)
        return ContactDiagnostics(
            n_candidates=self.n_candidates,
            n_active=len(e),
            min_distance=self.compute_min_distance(x),
            max_penetration=0.0,
            energy=float(e.sum()),
            total_normal_force=float(f.sum()),
            total_friction_force=0.0,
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
        friction: Coulomb coefficient μ (Phase 3; must be 0 for now).
        friction_smoothing_ratio: ρ_f (Phase 3).
        eta: CCD fraction η (barrier only; penalty obstacles do not limit the step).

    Obstacles may be moved with ``Obstacle.set_pose`` between solves; call
    ``update_candidates`` afterwards.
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
        eta: float = 0.9,
    ) -> None:
        if potential not in ("barrier", "penalty"):
            raise ValueError("potential must be 'barrier' or 'penalty'")
        if len(obstacles) == 0:
            raise ValueError("At least one obstacle is required")
        _check_parameters(youngs_modulus, n_dofs, dhat_ratio, stiffness_ratio, friction)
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

    def update_candidates(self, x: np.ndarray, dx: np.ndarray | None = None) -> None:
        """Vertices that can be active at x or along x → x + dx.

        φ is 1-Lipschitz, so a vertex with φ(x) − |dx| >= threshold (d̂ for the
        barrier, 0 for the penalty) cannot become active on the path.
        """
        x = _check_positions(x, self.surface.vertex_nodes)
        xs = x[self.surface.vertex_nodes]
        reach = np.zeros(len(xs)) if dx is None else np.linalg.norm(np.asarray(dx)[self.surface.vertex_nodes], axis=1)
        threshold = self.activation_distance if self.potential == "barrier" else 0.0
        self._candidates = []
        for ob in self.obstacles:
            phi = ob.compute_signed_distance(xs).value
            if self.potential == "barrier" and ObstacleCCD.is_two_sided(ob):
                phi = np.abs(phi)  # |φ| is 1-Lipschitz for an open mesh, φ is not
            self._candidates.append(np.flatnonzero(phi - reach < threshold))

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
        return float(self._vertex_terms(x, with_hessian=False)[0].sum())

    def compute_gradient(self, x: np.ndarray) -> np.ndarray:
        _, g, _, dofs, _, _ = self._vertex_terms(x, with_hessian=False)
        return _Assembly.gradient(self.n_dofs, dofs, g)

    def compute_hessian(self, x: np.ndarray) -> spsp.csr_matrix:
        _, _, H, dofs, _, _ = self._vertex_terms(x, with_hessian=True)
        return _Assembly.hessian(self.n_dofs, dofs, _Assembly.project_psd(H))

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

    def update_lagged_state(self, x: np.ndarray) -> None:
        """Friction lagging (Phase 3). No state without friction."""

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
            total_friction_force=0.0,
        )


__all__ = [
    "ContactDiagnostics",
    "ContactPotential",
    "ObstacleContact",
    "SurfaceContact",
]
