"""Independent verification of ``ReducedObstacleContact`` (contact contract §1.4, §3.5).

Reduced penalty obstacle contact on the reconstructed surface:

    x_s(u_r) = X_s + Φ_s u_r + u_p,s
    E        = ½ k_n Σ_i A_i ⟨−φ_i⟩²,   k_n = κ̂ E_ref / h̄
    f_r,c    = −Φ_sᵀ ∇E,   K_r,c = Φ_sᵀ ∇²E Φ_s

Expected values are derived independently of the implementation:

* Galerkin projection of the full-order ``ObstacleContact`` evaluated at
  x = X + reconstruct_displacement(u_r), projected with the *free-DOF* basis
  Φ_f (admissible variations vanish on prescribed DOFs).
* A one-mode rigid translation of a block onto a plane: E = ½ k_n A δ², so
  f_r = k_n A δ / √N and K_r = k_n A / N in closed form.
* Central differences of −f_r. For a plane ∇²φ = 0 and the projected Hessian
  is exact. For a sphere, ∇²φ = (I − n nᵀ)/ρ (ρ = R + φ), so the exact penalty
  Hessian per active vertex is k A (n nᵀ + (φ/ρ)(I − n nᵀ)); with φ < 0 the
  tangential eigenvalue k A φ/ρ is negative and the PSD projection clamps it.
  Hence  K − K_FD = Φᵀ D Φ  with  D = Σ_i k A_i (|φ_i|/ρ_i)(I − n_i n_iᵀ),
  which is checked as an identity (it quantifies the gap exactly).
* Minimum potential energy for the reduced static solve: the reduced solution
  minimises Π = Π_int + E_c over span(Φ), so
  Π(u_full) ≤ Π(u_rom) ≤ Π(Φ Φᵀ u_full).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv

sys.path.insert(0, str(Path(__file__).parent))
from _contact_solver_helpers import neohookean_block  # noqa: E402

from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis  # noqa: E402
from psierra.boundary.dirichlet import DirichletManager  # noqa: E402
from psierra.contact.model import ObstacleContact  # noqa: E402
from psierra.contact.obstacle import MeshObstacle, PlaneObstacle, SphereObstacle  # noqa: E402
from psierra.contact.surface import ContactSurface  # noqa: E402
from psierra.domain.shell import ShellDomain  # noqa: E402
from psierra.element import Shell3Linear  # noqa: E402
from psierra.hyperreduction import (  # noqa: E402
    HyperReducedDynamicRelaxationSolver,
    HyperReducedECSWModel,
    HyperReducedStaticSolver,
    ReducedIntegrationDomain,
    ReducedObstacleContact,
)
from psierra.material.hookean import Hookean  # noqa: E402
from psierra.material.parameters import IsotropicElasticParameters  # noqa: E402
from psierra.mesh.surface import SurfaceMesh  # noqa: E402
from psierra.reduction.basis import PODBasis  # noqa: E402
from psierra.reduction.snapshots import SnapshotManager  # noqa: E402

E_REF = 1.0e3


# ---------------------------------------------------------------------------- builders


def _full_rid(domain) -> ReducedIntegrationDomain:  # noqa: ANN001
    """All elements with weight 1: the hyper-reduced model equals the Galerkin ROM."""
    n = domain.mesh.n_elements
    return ReducedIntegrationDomain(np.arange(n), np.ones(n), n, 0.0)


def _pod(Phi: np.ndarray) -> PODBasis:
    r = Phi.shape[1]
    return PODBasis(basis=Phi, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=float(r))


def _model(domain, Phi: np.ndarray, mgr: DirichletManager | None) -> HyperReducedECSWModel:  # noqa: ANN001
    # A single element is enough for the contact kernel tests (the contact does not
    # use the cubature); the static-solve tests use the full RID.
    rid = ReducedIntegrationDomain(np.array([0]), np.array([1.0]), domain.mesh.n_elements, 0.0)
    return HyperReducedECSWModel(domain, _pod(Phi), rid, dirichlet=mgr)


def _dirichlet(domain, case: str) -> DirichletManager | None:  # noqa: ANN001
    """'none' or 'nonzero': top face fully prescribed to (0.02, −0.01, −0.03), bottom face
    x/y prescribed to (0.03, −0.02) (z free), so prescribed values move contact vertices."""
    if case == "none":
        return None
    X = domain.mesh.nodes
    top = np.flatnonzero(np.isclose(X[:, 2], X[:, 2].max()))
    bot = np.flatnonzero(np.isclose(X[:, 2], X[:, 2].min()))
    m = DirichletManager(domain.n_dofs)
    m.prescribe_dofs(3 * top, 0.02)
    m.prescribe_dofs(3 * top + 1, -0.01)
    m.prescribe_dofs(3 * top + 2, -0.03)
    m.prescribe_dofs(3 * bot, 0.03)
    m.prescribe_dofs(3 * bot + 1, -0.02)
    return m


def _basis(n_dofs: int, prescribed: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Orthonormal basis with zero rows at prescribed DOFs."""
    free = np.setdiff1d(np.arange(n_dofs), prescribed)
    if kind == "complete":  # Φ = I[:, free]: the reduced operators are the full-order ones on free DOFs
        Phi = np.zeros((n_dofs, len(free)))
        Phi[free, np.arange(len(free))] = 1.0
        return Phi
    r = {"random_r4": 4, "random_r12": 12}[kind]
    raw = rng.standard_normal((n_dofs, r))
    raw[prescribed] = 0.0
    Q, _ = np.linalg.qr(raw)
    return Q


def _box_mesh_obstacle(top: float) -> MeshObstacle:
    box = pv.Box(bounds=(-1.0, 2.0, -1.0, 2.0, -1.0, top), level=2).triangulate().clean()
    return MeshObstacle(np.asarray(box.points), np.asarray(box.faces).reshape(-1, 4)[:, 1:])


def _sphere_mesh_obstacle(center: tuple[float, float, float], radius: float) -> MeshObstacle:
    s = pv.Sphere(radius=radius, center=center, theta_resolution=24, phi_resolution=24).triangulate().clean()
    return MeshObstacle(np.asarray(s.points), np.asarray(s.faces).reshape(-1, 4)[:, 1:])


OBSTACLES = {
    # Unit cube block (bottom z = 0, top z = 1); each obstacle penetrates it.
    "plane": lambda: [PlaneObstacle([0.0, 0.0, 0.06], [0.0, 0.0, 1.0])],
    "tilted_plane": lambda: [PlaneObstacle([0.5, 0.5, 0.03], [0.2, 0.1, 1.0])],
    "sphere": lambda: [SphereObstacle([0.4, 0.55, -0.5 + 0.08], 0.5)],
    "plane_and_top_sphere": lambda: [
        PlaneObstacle([0.0, 0.0, 0.04], [0.0, 0.0, 1.0]),
        SphereObstacle([0.5, 0.5, 1.0 + 0.4 - 0.06], 0.4),
    ],
    "mesh_box": lambda: [_box_mesh_obstacle(0.05)],
    "mesh_sphere": lambda: [_sphere_mesh_obstacle((0.45, 0.5, -0.5 + 0.09), 0.5)],
}


def _positions(domain, u: np.ndarray) -> np.ndarray:  # noqa: ANN001
    """Current node coordinates (translations only for shells)."""
    X = domain.mesh.nodes
    dpn = domain.n_dofs // len(X)
    return X + u.reshape(-1, dpn)[:, :3]


def _full_order_reference(domain, model, oc: ObstacleContact, u_r: np.ndarray):  # noqa: ANN001, ANN201
    """Galerkin projection of the full-order contact on admissible (free) variations."""
    u = model.reconstruct_displacement(u_r)
    x = _positions(domain, u)
    oc.update_candidates(x)
    g = oc.compute_gradient(x)
    H = oc.compute_hessian(x).toarray()
    free, Phi_f = model.free_dofs, model.Phi_f
    f_r = -Phi_f.T @ g[free]
    K_r = Phi_f.T @ H[np.ix_(free, free)] @ Phi_f
    return f_r, K_r, x, g, H


def _fd_stiffness(rc: ReducedObstacleContact, u_r: np.ndarray, h: float) -> np.ndarray:
    """Central difference of −f_r: K_FD[:, j] = −(f(u + h e_j) − f(u − h e_j)) / 2h."""
    r = len(u_r)
    K = np.zeros((r, r))
    for j in range(r):
        e = np.zeros(r)
        e[j] = h
        K[:, j] = -(
            rc.evaluate_reduced_forces_and_stiffness(u_r + e)[0] - rc.evaluate_reduced_forces_and_stiffness(u_r - e)[0]
        ) / (2 * h)
    return K


def _block_case(obstacle_key: str, dirichlet_case: str, basis_kind: str, seed: int = 0):  # noqa: ANN201
    rng = np.random.default_rng(seed)
    dom = neohookean_block((3, 3, 3))
    mgr = _dirichlet(dom, dirichlet_case)
    prescribed = np.array([], dtype=np.int64) if mgr is None else mgr.prescribed_dofs
    Phi = _basis(dom.n_dofs, prescribed, basis_kind, rng)
    model = _model(dom, Phi, mgr)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        OBSTACLES[obstacle_key](),
        youngs_modulus=E_REF,
        n_dofs=dom.n_dofs,
        potential="penalty",
    )
    rc = ReducedObstacleContact(model, oc)
    # Physical displacement magnitude ~0.01 on every DOF, independent of r.
    u_r = model.Phi_f.T @ (0.01 * rng.standard_normal(len(model.free_dofs)))
    return dom, model, oc, rc, u_r


# ---------------------------------------------------------------------------- A. projection


@pytest.mark.parametrize("basis_kind", ["random_r4", "random_r12", "complete"])
@pytest.mark.parametrize("dirichlet_case", ["none", "nonzero"])
@pytest.mark.parametrize("obstacle_key", list(OBSTACLES))
def test_matches_projected_full_order(obstacle_key: str, dirichlet_case: str, basis_kind: str) -> None:
    dom, model, oc, rc, u_r = _block_case(obstacle_key, dirichlet_case, basis_kind)

    f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(u_r)
    f_ref, K_ref, x, g, _ = _full_order_reference(dom, model, oc, u_r)

    assert oc.compute_diagnostics(x).n_active > 0, "configuration must be in contact"
    scale_f = max(np.linalg.norm(f_ref), 1e-300)
    scale_K = max(np.linalg.norm(K_ref), 1e-300)
    assert np.linalg.norm(f_r - f_ref) <= 1e-12 * scale_f
    assert np.linalg.norm(K_r - K_ref) <= 1e-12 * scale_K

    # Reconstructed surface, per-vertex forces and diagnostics include u_p (prescribed values).
    s = oc.surface
    np.testing.assert_allclose(rc.reconstruct_surface(u_r), x[s.vertex_nodes], rtol=0, atol=1e-14)
    np.testing.assert_allclose(rc.compute_surface_forces(u_r), -g[s.vertex_dofs], rtol=0, atol=1e-12 * np.abs(g).max())
    d_red, d_full = rc.compute_diagnostics(u_r), oc.compute_diagnostics(x)
    assert d_red.n_active == d_full.n_active
    assert d_red.energy == pytest.approx(d_full.energy, rel=1e-12)
    assert d_red.total_normal_force == pytest.approx(d_full.total_normal_force, rel=1e-12)
    assert d_red.max_penetration == pytest.approx(d_full.max_penetration, rel=1e-12)


def test_complete_basis_equals_full_order_operators() -> None:
    """Φ = I[:, free]: f_r = −g_f and K_r = H_ff entry by entry (no projection at all)."""
    dom, model, oc, rc, u_r = _block_case("plane_and_top_sphere", "nonzero", "complete")
    f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(u_r)
    _, _, x, g, H = _full_order_reference(dom, model, oc, u_r)
    free = model.free_dofs
    np.testing.assert_allclose(f_r, -g[free], rtol=0, atol=1e-12 * np.abs(g).max())
    np.testing.assert_allclose(K_r, H[np.ix_(free, free)], rtol=0, atol=1e-12 * np.abs(H).max())


def test_rigid_translation_onto_plane_closed_form() -> None:
    """One mode = uniform z-translation t/√N. Moving the block down by δ onto the plane z = 0:
    E = ½ k_n A_0 δ² with A_0 = Σ_{z_i=0} A_i (lumped vertex areas, A_i = Σ_faces |f|/3),
    so f_r = k_n A_0 δ / √N and K_r = k_n A_0 / N; k_n = E_ref / h̄ (κ̂ = 1)."""
    dom = neohookean_block((3, 3, 3))
    N = dom.mesh.n_nodes
    Phi = np.zeros((dom.n_dofs, 1))
    Phi[2::3, 0] = 1.0 / np.sqrt(N)
    model = _model(dom, Phi, None)
    surf = ContactSurface.from_domain(dom)
    oc = ObstacleContact(
        surf, [PlaneObstacle([0, 0, 0], [0, 0, 1])], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
    )
    rc = ReducedObstacleContact(model, oc)

    # Independent h̄ and lumped areas from the surface triangles.
    P, F = surf.reference_positions, surf.faces
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    h_bar = np.linalg.norm(P[edges[:, 1]] - P[edges[:, 0]], axis=1).mean()
    tri_area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    A = np.zeros(len(P))
    np.add.at(A, F.ravel(), np.repeat(tri_area / 3.0, 3))
    A0 = A[np.isclose(P[:, 2], 0.0)].sum()
    k_n = E_REF / h_bar

    for delta in (1e-3, 0.02, 0.1):
        f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(np.array([-delta * np.sqrt(N)]))
        assert f_r[0] == pytest.approx(k_n * A0 * delta / np.sqrt(N), rel=1e-12)
        assert K_r[0, 0] == pytest.approx(k_n * A0 / N, rel=1e-12)
        d = rc.compute_diagnostics(np.array([-delta * np.sqrt(N)]))
        assert d.energy == pytest.approx(0.5 * k_n * A0 * delta**2, rel=1e-12)
        assert d.max_penetration == pytest.approx(delta, rel=1e-12)


def test_shell_domain_six_dof_nodes() -> None:
    """ShellDomain (6 DOFs/node): contact acts on translations; rotation rows of Φ must not leak."""
    rng = np.random.default_rng(3)
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E_REF, poissons_ratio=0.3, mass_density=1.0)
    mat = Hookean(p)
    plate = pv.Plane(
        center=(0.5, 0.5, 0.0), direction=(0, 0, 1), i_size=1.0, j_size=1.0, i_resolution=4, j_resolution=4
    ).triangulate()
    dom = ShellDomain(SurfaceMesh(plate), mat, Shell3Linear(mat, thickness=0.01))
    assert dom.n_dofs == 6 * dom.mesh.n_nodes
    X = dom.mesh.nodes
    clamped = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].min()))
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs((6 * clamped[:, None] + np.arange(6)).ravel(), 0.0)
    raw = rng.standard_normal((dom.n_dofs, 6))
    raw[mgr.prescribed_dofs] = 0.0
    Phi, _ = np.linalg.qr(raw)
    model = _model(dom, Phi, mgr)
    sphere = SphereObstacle([0.6, 0.5, -0.4 + 0.03], 0.4)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [sphere], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
    )
    rc = ReducedObstacleContact(model, oc)
    u_r = Phi.T @ (0.01 * rng.standard_normal(dom.n_dofs))

    f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(u_r)
    f_ref, K_ref, x, _, _ = _full_order_reference(dom, model, oc, u_r)
    assert oc.compute_diagnostics(x).n_active > 0
    assert np.linalg.norm(f_r - f_ref) <= 1e-12 * np.linalg.norm(f_ref)
    assert np.linalg.norm(K_r - K_ref) <= 1e-12 * np.linalg.norm(K_ref)


def test_reconstruction_consistent_with_model_when_basis_has_prescribed_rows() -> None:
    """The contact must see the same body as the model: x_s = X_s + reconstruct_displacement(u_r)[s],
    and f_r must be the work on admissible variations (Φ_fᵀ, variations vanish on prescribed DOFs).

    The model reconstructs u[prescribed] = u_p regardless of Φ's prescribed rows
    (``HyperReducedECSWModel.reconstruct_displacement``). A POD basis built from snapshots
    with nonzero prescribed values has nonzero rows there.
    """
    rng = np.random.default_rng(5)
    dom = neohookean_block((3, 3, 3))
    mgr = _dirichlet(dom, "nonzero")
    Phi, _ = np.linalg.qr(rng.standard_normal((dom.n_dofs, 6)))  # rows at prescribed DOFs nonzero
    model = _model(dom, Phi, mgr)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        OBSTACLES["sphere"](),
        youngs_modulus=E_REF,
        n_dofs=dom.n_dofs,
        potential="penalty",
    )
    rc = ReducedObstacleContact(model, oc)
    u_r = 0.3 * rng.standard_normal(6)

    f_ref, K_ref, x, _, _ = _full_order_reference(dom, model, oc, u_r)
    np.testing.assert_allclose(rc.reconstruct_surface(u_r), x[oc.surface.vertex_nodes], rtol=0, atol=1e-12)
    f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(u_r)
    np.testing.assert_allclose(f_r, f_ref, rtol=1e-10, atol=1e-12 * np.linalg.norm(f_ref))
    np.testing.assert_allclose(K_r, K_ref, rtol=1e-10, atol=1e-12 * np.linalg.norm(K_ref))


# ---------------------------------------------------------------------------- B. stiffness properties


@pytest.mark.parametrize("basis_kind", ["random_r4", "random_r12", "complete"])
@pytest.mark.parametrize("obstacle_key", list(OBSTACLES))
def test_stiffness_symmetric_psd(obstacle_key: str, basis_kind: str) -> None:
    _, _, _, rc, u_r = _block_case(obstacle_key, "nonzero", basis_kind, seed=11)
    _, K = rc.evaluate_reduced_forces_and_stiffness(u_r)
    assert np.array_equal(K, K.T)
    lam = np.linalg.eigvalsh(K)
    assert lam.min() >= -1e-12 * max(abs(lam).max(), 1e-300)


@pytest.mark.parametrize("basis_kind", ["random_r4", "complete"])
@pytest.mark.parametrize("obstacle_key", ["plane", "tilted_plane", "mesh_box"])
def test_stiffness_equals_fd_for_flat_obstacles(obstacle_key: str, basis_kind: str) -> None:
    """∇²φ = 0 on a plane / flat mesh face: the projected Hessian is the exact one (full and reduced)."""
    _, _, oc, rc, u_r = _block_case(obstacle_key, "nonzero", basis_kind, seed=2)
    K = rc.evaluate_reduced_forces_and_stiffness(u_r)[1]
    K_fd = _fd_stiffness(rc, u_r, h=1e-6)
    assert np.linalg.norm(K) > 0.0
    assert np.linalg.norm(K - K_fd) <= 1e-6 * np.linalg.norm(K_fd)


def _sphere_case(delta_over_R: float, basis_kind: str, seed: int = 4):  # noqa: ANN201
    """Sphere R = 0.5 pressed into the bottom face by δ = (δ/R)·R; random small deformation."""
    R = 0.5
    rng = np.random.default_rng(seed)
    dom = neohookean_block((4, 4, 2), size=(1.0, 1.0, 0.5))
    Phi = _basis(dom.n_dofs, np.array([], dtype=np.int64), basis_kind, rng)
    model = _model(dom, Phi, None)
    sphere = SphereObstacle([0.43, 0.52, -R + delta_over_R * R], R)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [sphere], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
    )
    rc = ReducedObstacleContact(model, oc)
    u_r = Phi.T @ (1e-3 * rng.standard_normal(dom.n_dofs))
    return dom, model, oc, rc, u_r, sphere


def _dropped_curvature_term(dom, model, oc, sphere, u_r) -> np.ndarray:  # noqa: ANN001
    """Φᵀ D Φ, D = Σ_active k_n A_i (|φ_i|/ρ_i)(I − n_i n_iᵀ): the Hessian part clamped by the PSD projection."""
    x = _positions(dom, model.reconstruct_displacement(u_r))
    s = oc.surface
    res = sphere.compute_signed_distance(x[s.vertex_nodes])
    D = np.zeros((dom.n_dofs, dom.n_dofs))
    for i in np.flatnonzero(res.value < 0.0):
        phi, n = res.value[i], res.gradient[i]
        rho = sphere.radius + phi
        dofs = s.vertex_dofs[i]
        D[np.ix_(dofs, dofs)] += oc.stiffness * s.vertex_areas[i] * (-phi / rho) * (np.eye(3) - np.outer(n, n))
    Phi = model.Phi_f
    return Phi.T @ D @ Phi


@pytest.mark.parametrize("basis_kind", ["random_r4", "complete"])
@pytest.mark.parametrize("delta_over_R", [0.02, 0.05, 0.1, 0.2])
def test_sphere_stiffness_gap_is_exactly_the_clamped_curvature_term(delta_over_R: float, basis_kind: str) -> None:
    """K − K_FD = Φᵀ D Φ (relative error < 1e-5): the K-vs-FD difference is entirely the
    PSD projection of the convex-obstacle term k A φ ∇²φ, not the reduced projection.
    'complete' is the full-order statement (H_ff − H_FD = D_ff)."""
    dom, model, oc, rc, u_r, sphere = _sphere_case(delta_over_R, basis_kind)
    K = rc.evaluate_reduced_forces_and_stiffness(u_r)[1]
    K_fd = _fd_stiffness(rc, u_r, h=1e-7)
    gap = _dropped_curvature_term(dom, model, oc, sphere, u_r)
    assert np.linalg.norm(gap) > 0.0
    assert np.linalg.norm((K - K_fd) - gap) <= 1e-5 * np.linalg.norm(K_fd)
    # The projected matrix is a majorant of the exact Hessian (K − K_FD PSD).
    assert np.linalg.eigvalsh(0.5 * (K - K_fd + (K - K_fd).T)).min() >= -1e-6 * np.linalg.norm(K_fd)


def test_sphere_single_vertex_relative_gap_closed_form() -> None:
    """One active vertex directly below the sphere centre, 3 translation modes of that vertex:
    exact Hessian k A diag(t, t, 1) with t = φ/ρ < 0; projected k A diag(0, 0, 1).
    ‖K − K_FD‖_F / ‖K_FD‖_F = √2 |t| / √(1 + 2 t²)."""
    dom = neohookean_block((4, 4, 2), size=(1.0, 1.0, 0.5))
    X = dom.mesh.nodes
    v = int(np.flatnonzero(np.isclose(X[:, 0], 0.5) & np.isclose(X[:, 1], 0.5) & np.isclose(X[:, 2], 0.0))[0])
    Phi = np.zeros((dom.n_dofs, 3))
    Phi[3 * v + np.arange(3), np.arange(3)] = 1.0
    model = _model(dom, Phi, None)
    R = 0.2  # small enough that the neighbouring vertices (spacing 0.25) stay outside
    for dR in (0.02, 0.1, 0.2, 0.4):
        sphere = SphereObstacle([0.5, 0.5, -R + dR * R], R)
        oc = ObstacleContact(
            ContactSurface.from_domain(dom), [sphere], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
        )
        rc = ReducedObstacleContact(model, oc)
        u_r = np.zeros(3)
        assert rc.compute_diagnostics(u_r).n_active == 1
        K = rc.evaluate_reduced_forces_and_stiffness(u_r)[1]
        K_fd = _fd_stiffness(rc, u_r, h=1e-7)
        t = -dR * R / (R - dR * R)
        expected = np.sqrt(2.0) * abs(t) / np.sqrt(1.0 + 2.0 * t * t)
        assert np.linalg.norm(K - K_fd) / np.linalg.norm(K_fd) == pytest.approx(expected, rel=1e-5)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known limitation, not a reduced-projection bug: ObstacleContact.compute_hessian projects each "
        "vertex Hessian k A (n nᵀ + (φ/ρ)(I − n nᵀ)) to PSD, dropping the negative tangential term for a "
        "convex obstacle (contact/model.py:964). Relative Frobenius gap ≈ √2|t|/√(1+2t²), t = φ/ρ."
    ),
)
@pytest.mark.parametrize("delta_over_R", [0.05, 0.2])
def test_sphere_stiffness_equals_fd(delta_over_R: float) -> None:
    _, _, _, rc, u_r, _ = _sphere_case(delta_over_R, "random_r4")
    K = rc.evaluate_reduced_forces_and_stiffness(u_r)[1]
    K_fd = _fd_stiffness(rc, u_r, h=1e-7)
    assert np.linalg.norm(K - K_fd) <= 1e-5 * np.linalg.norm(K_fd)


# ---------------------------------------------------------------------------- C. stiffness bound


@pytest.mark.parametrize("obstacle_key", ["plane", "tilted_plane", "sphere"])
@pytest.mark.parametrize("basis_kind", ["random_r4", "random_r12"])
def test_stiffness_bound_dominates_contact_stiffness(obstacle_key: str, basis_kind: str) -> None:
    """K̄ = k_n Σ_i A_i Φ_iᵀΦ_i ≥ K_r,c: per vertex the projected Hessian is k A n nᵀ ≤ k A I (|n| = 1).
    K̄ is also checked against the formula computed here from the surface areas."""
    dom, model, oc, rc, u_r = _block_case(obstacle_key, "none", basis_kind, seed=8)
    s = oc.surface
    Phi_s = model.basis.basis_matrix[s.vertex_dofs.ravel()]
    A = np.repeat(s.vertex_areas, 3)
    expected = oc.stiffness * Phi_s.T @ (A[:, None] * Phi_s)
    bound = rc.compute_stiffness_bound()
    np.testing.assert_allclose(bound, expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())
    for scale in (0.0, 1.0, 5.0):  # deeper penetrations activate more vertices
        _, K = rc.evaluate_reduced_forces_and_stiffness(scale * u_r)
        lam = np.linalg.eigvalsh(bound - K)
        assert lam.min() >= -1e-12 * np.abs(bound).max()


# ---------------------------------------------------------------------------- D. state, poses, errors


def test_no_penetration_gives_exact_zero() -> None:
    """Penalty: no force for φ ≥ 0 (contract §1.4), including exact touching φ = 0."""
    dom = neohookean_block((3, 3, 3))
    rng = np.random.default_rng(1)
    Phi = _basis(dom.n_dofs, np.array([], dtype=np.int64), "random_r4", rng)
    model = _model(dom, Phi, None)
    plane = PlaneObstacle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    sphere = SphereObstacle([0.5, 0.5, -0.3], 0.3)  # touches the bottom-face centre node
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [plane, sphere], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
    )
    rc = ReducedObstacleContact(model, oc)
    for tz in (0.0, -1e-9, -0.5):
        plane.set_pose([0.0, 0.0, tz])
        sphere.set_pose([0.0, 0.0, tz])
        f, K = rc.evaluate_reduced_forces_and_stiffness(np.zeros(4))
        assert np.all(f == 0.0) and np.all(K == 0.0)
        d = rc.compute_diagnostics(np.zeros(4))
        assert d.n_active == 0 and d.energy == 0.0 and d.max_penetration == 0.0
        assert np.all(rc.compute_surface_forces(np.zeros(4)) == 0.0)


def test_shared_obstacles_follow_set_pose() -> None:
    """``Obstacle.set_pose`` on the full-order contact's obstacle moves the reduced contact too."""
    dom, model, oc, rc, u_r = _block_case("sphere", "none", "random_r4", seed=6)
    sphere = oc.obstacles[0]
    f0 = rc.evaluate_reduced_forces_and_stiffness(u_r)[0]
    for t in ([0.1, -0.05, 0.02], [0.0, 0.0, 0.05], [-0.2, 0.1, 0.0]):
        sphere.set_pose(t)
        f_r, K_r = rc.evaluate_reduced_forces_and_stiffness(u_r)
        f_ref, K_ref, _, _, _ = _full_order_reference(dom, model, oc, u_r)
        assert np.linalg.norm(f_r - f_ref) <= 1e-12 * np.linalg.norm(f_ref)
        assert np.linalg.norm(K_r - K_ref) <= 1e-12 * np.linalg.norm(K_ref)
        assert np.linalg.norm(f_r - f0) > 1e-6 * np.linalg.norm(f0)
    sphere.set_pose([0.0, 0.0, -1.0])  # far below: no contact
    f, K = rc.evaluate_reduced_forces_and_stiffness(u_r)
    assert np.all(f == 0.0) and np.all(K == 0.0)


def test_evaluation_is_pure() -> None:
    """Repeated evaluation gives bit-identical results and leaves the full-order contact untouched."""
    dom, model, oc, rc, u_r = _block_case("plane_and_top_sphere", "nonzero", "random_r12", seed=9)
    x0 = _positions(dom, np.zeros(dom.n_dofs))
    oc.update_candidates(x0)
    n_cand = oc.n_candidates
    a = rc.evaluate_reduced_forces_and_stiffness(u_r)
    rc.evaluate_reduced_forces_and_stiffness(2.0 * u_r)
    b = rc.evaluate_reduced_forces_and_stiffness(u_r)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert oc.n_candidates == n_cand
    # v_r and a1 are documented as ignored (no contact damping).
    c = rc.evaluate_reduced_forces_and_stiffness(u_r, v_r=np.ones_like(u_r), a1=3.0)
    assert np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1])


def test_rejects_barrier_friction_and_mismatched_dofs() -> None:
    dom = neohookean_block((2, 2, 2))
    surf = ContactSurface.from_domain(dom)
    rng = np.random.default_rng(0)
    model = _model(dom, _basis(dom.n_dofs, np.array([], dtype=np.int64), "random_r4", rng), None)
    plane = PlaneObstacle([0, 0, -0.5], [0, 0, 1])
    barrier = ObstacleContact(surf, [plane], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="barrier")
    with pytest.raises(ValueError):
        ReducedObstacleContact(model, barrier)
    friction = ObstacleContact(
        surf, [plane], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty", friction=0.3
    )
    with pytest.raises(ValueError):
        ReducedObstacleContact(model, friction)
    small = SimpleNamespace(
        basis=SimpleNamespace(basis_matrix=np.eye(dom.n_dofs - 3, 4)),
        r=4,
        prescribed_dofs=np.array([], dtype=np.int64),
        prescribed_values=np.array([]),
    )
    ok = ObstacleContact(surf, [plane], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty")
    with pytest.raises(ValueError):
        ReducedObstacleContact(small, ok)


def test_penalty_stiffness_scales_with_kappa() -> None:
    """k_n = κ̂ E_ref / h̄ is carried over to the compact copy for κ̂ ≠ 1 (forces scale linearly)."""
    dom, model, _, _, u_r = _block_case("plane", "none", "random_r4", seed=12)
    surf = ContactSurface.from_domain(dom)
    f = []
    for kappa in (1.0, 37.0):
        oc = ObstacleContact(
            surf,
            [PlaneObstacle([0, 0, 0.06], [0, 0, 1])],
            youngs_modulus=E_REF,
            n_dofs=dom.n_dofs,
            potential="penalty",
            stiffness_ratio=kappa,
        )
        f.append(ReducedObstacleContact(model, oc).evaluate_reduced_forces_and_stiffness(u_r)[0])
    np.testing.assert_allclose(f[1], 37.0 * f[0], rtol=1e-12)


# ---------------------------------------------------------------------------- E. reduced static solve


R_PROBE, DELTA = 0.3, 0.04
TRAIN_X = (0.3, 0.4, 0.5, 0.6, 0.7)


@pytest.fixture(scope="module")
def probe_rom() -> SimpleNamespace:
    """Block 1×1×0.5 clamped at the bottom, rigid sphere R = 0.3 indenting the top by δ = 0.04
    (penalty, κ̂ = 1) along y = 0.5. Training: full-order solves at 5 probe positions;
    POD keeps all modes; RID = all elements with weight 1 (no cubature error)."""
    dom = neohookean_block((6, 6, 2), size=(1.0, 1.0, 0.5))
    X = dom.mesh.nodes
    bot = np.flatnonzero(np.isclose(X[:, 2], 0.0))
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1, 3 * bot + 2]), 0.0)
    sphere = SphereObstacle([0.0, 0.0, 0.5 + R_PROBE], R_PROBE)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [sphere], youngs_modulus=E_REF, n_dofs=dom.n_dofs, potential="penalty"
    )

    cache: dict[tuple[float, float], np.ndarray] = {}

    def full_solve(p: tuple[float, float]) -> np.ndarray:
        if p not in cache:
            sphere.set_pose([p[0], p[1], -DELTA])
            dom.update_state(u=np.zeros(dom.n_dofs))
            res = NonlinearStaticAnalysis(dom).solve(
                mgr, contact=[oc], n_steps=1, nr_iterations=60, nr_tol=1e-10, verbose=False, save_history=False
            )
            assert res.converged, res.failure_reason
            cache[p] = dom.u.copy()
        return cache[p]

    snaps = SnapshotManager(n_dofs=dom.n_dofs)
    snaps.add_snapshots(np.column_stack([full_solve((x, 0.5)) for x in TRAIN_X]))
    basis = snaps.compute_basis(energy_threshold=1.0)
    model = HyperReducedECSWModel(dom, basis, _full_rid(dom), dirichlet=mgr)
    rc = ReducedObstacleContact(model, oc)

    def rom_solve(p: tuple[float, float]) -> np.ndarray:
        sphere.set_pose([p[0], p[1], -DELTA])
        solver = HyperReducedStaticSolver(model, max_iter=60, tol=1e-10, contact=rc)
        return solver.solve(np.zeros(model.r)).copy()

    def potential(u: np.ndarray) -> float:
        dom.update_state(u=u)
        x = X + u.reshape(-1, 3)
        oc.update_candidates(x)
        return dom.compute_strain_energy() + oc.compute_energy(x)

    def contact_force(u: np.ndarray) -> np.ndarray:
        x = X + u.reshape(-1, 3)
        oc.update_candidates(x)
        return -oc.compute_gradient(x).reshape(-1, 3).sum(axis=0)

    return SimpleNamespace(
        dom=dom,
        model=model,
        rc=rc,
        sphere=sphere,
        full_solve=full_solve,
        rom_solve=rom_solve,
        potential=potential,
        contact_force=contact_force,
        basis=basis,
    )


@pytest.mark.parametrize("px", [0.3, 0.5, 0.7])
def test_reduced_static_solve_reproduces_trained_probe(probe_rom: SimpleNamespace, px: float) -> None:
    """u_full ∈ span(Φ) and is an equilibrium, so the reduced Newton solution must reproduce it."""
    p = (px, 0.5)
    u_full = probe_rom.full_solve(p)
    u_r = probe_rom.rom_solve(p)
    u_rom = probe_rom.model.reconstruct_displacement(u_r)
    assert np.linalg.norm(u_rom - u_full) <= 1e-8 * np.linalg.norm(u_full)
    F_full, F_rom = probe_rom.contact_force(u_full), probe_rom.contact_force(u_rom)
    assert np.linalg.norm(F_rom - F_full) <= 1e-8 * np.linalg.norm(F_full)
    # Reduced force consistency: f_r,c at the solution balances the projected internal force.
    f_int, _ = probe_rom.model.evaluate_forces_and_stiffness(u_r)
    f_c, _ = probe_rom.rc.evaluate_reduced_forces_and_stiffness(u_r)
    assert np.linalg.norm(f_int - f_c) <= 1e-9 * np.linalg.norm(f_c)


@pytest.mark.parametrize("px", [0.35, 0.45, 0.55, 0.62])
def test_reduced_static_solve_untrained_probe(probe_rom: SimpleNamespace, px: float) -> None:
    """Untrained probe positions.

    * Minimum potential energy: Π(u_full) ≤ Π(u_rom) ≤ Π(ΦΦᵀu_full) (rel. slack 1e-10).
    * Phase 5 gate (contract §5): peak displacement and total contact force within 10 %.
      Measured on this mesh: ≤ 1.4 % (peak |u|) and ≤ 0.9 % (F_z); the L2 field error is
      7–21 % (the indentation pattern between training positions is not in span(Φ)).
    """
    p = (px, 0.5)
    u_full = probe_rom.full_solve(p)
    u_r = probe_rom.rom_solve(p)
    model = probe_rom.model
    u_rom = model.reconstruct_displacement(u_r)
    u_proj = model.reconstruct_displacement(probe_rom.basis.basis_matrix.T @ u_full)

    pi_full, pi_rom, pi_proj = (probe_rom.potential(u) for u in (u_full, u_rom, u_proj))
    slack = 1e-10 * abs(pi_full)
    assert pi_full <= pi_rom + slack
    assert pi_rom <= pi_proj + slack

    peak_full, peak_rom = np.abs(u_full).max(), np.abs(u_rom).max()
    assert abs(peak_rom / peak_full - 1.0) <= 0.10
    Fz_full, Fz_rom = probe_rom.contact_force(u_full)[2], probe_rom.contact_force(u_rom)[2]
    assert abs(Fz_rom / Fz_full - 1.0) <= 0.10


def test_dynamic_relaxation_reaches_newton_equilibrium(probe_rom: SimpleNamespace) -> None:
    """Explicit DR (fictitious mass from ``compute_stiffness_bound``) converges to the same
    equilibrium as the reduced Newton solve at an untrained probe position."""
    p = (0.45, 0.5)
    u_newton = probe_rom.rom_solve(p)
    dr = HyperReducedDynamicRelaxationSolver(
        probe_rom.model, damping_type="kinetic", tol=1e-8, max_steps=20000, contact=probe_rom.rc
    )
    u_dr = dr.relax(np.zeros(probe_rom.model.r)).copy()
    assert dr.converged, f"DR did not converge (steps {dr.get_stats().steps_completed})"
    assert np.linalg.norm(u_dr - u_newton) <= 1e-4 * np.linalg.norm(u_newton)
