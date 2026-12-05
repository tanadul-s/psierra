"""Newton matrix of the improved max approximator: per-point PSD projection (contract §1.3a caveat iv).

``SurfaceContact.compute_hessian`` sums the Hessians of all point terms
(point–triangle, point–edge, point–point; first local vertex = the point x)
per point x and projects each per-point sum to PSD; edge–edge terms are
projected one by one. The energy E_c is not changed, so the matrix must satisfy:

    K = Σ_x P(Σ_{k ∈ T(x)} ∇²E_k) + Σ_{k ∈ EE} P(∇²E_k),     P(H) = V max(Λ, 0) Vᵀ.

Independent references used here:
- per-point Hessians from central second differences of the *reference*
  energy (``ImprovedMaxReference.terms`` of ``_contact_reference``: brute
  force term list, independent distances and barrier), one point at a time,
  projected with ``numpy.linalg.eigh`` and assembled with dense indexing;
- the exact (unprojected) Hessian of E_c from finite differences of the
  gradient (curvature along a direction d: dᵀ(∇E(x+εd) − ∇E(x−εd))/(2ε));
- a per-term projection Σ_k P(∇²E_k) rebuilt in the test (the previous
  implementation) as the baseline the change has to beat;
- the analytical one-barrier Hessian of a point over a flat sheet,
  ∂²/∂x² [c b(z²)] = c (4 z² b''(z²) + 2 b'(z²)) e_z e_zᵀ, c = κ/d̂² · A_x/2.

Properties that follow from the definition and are checked exactly:
- K is symmetric PSD, and K − ∇²E_c = Σ_groups (negative part) is PSD, so K
  never under-estimates the curvature (dᵀKd ≥ dᵀ∇²E_c d);
- K scales with κ: P(λH) = λ P(H) for λ > 0;
- if every group sum is PSD, K = ∇²E_c (checked on synthetic groups, because
  a single active barrier term always has negative tangential curvature
  b'∇²s < 0 and physical per-point sums are practically never PSD).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as spsp

import psierra.contact.model as model_module
from _contact_reference import (
    barrier,
    grid_sheet,
    point_segment_distance,
    point_triangle_distance,
    segment_segment_distance,
)
from _contact_solver_helpers import iso
from psierra.contact.model import SurfaceContact, _TermGroup
from psierra.contact.surface import ContactSurface
from test_contact_model import E_REF, _patch, _surface_contact

RHO = 0.3  # dhat_ratio of the shared patches (test_contact_model._surface_contact)
ALPHAS = [1.0, 0.5]
PATCHES = ["rotated", "partial_overlap", "near_vertex", "near_edge", "edge_dominated", "self_contact"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _project(H: np.ndarray) -> np.ndarray:
    """Eigenvalue clamp of one symmetric matrix (reference, numpy.linalg.eigh)."""
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    return (V * np.maximum(w, 0.0)) @ V.T


def _unprojected_hessian(sc: SurfaceContact, x: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    with monkeypatch.context() as m:
        m.setattr(model_module._Assembly, "project_psd", staticmethod(lambda H: H))
        return sc.compute_hessian(x).toarray()


def _per_term_hessian(sc: SurfaceContact, x: np.ndarray) -> np.ndarray:
    """Baseline (previous implementation): Σ_k P(∇²E_k), every term projected separately."""
    H = np.zeros((sc.n_dofs, sc.n_dofs))
    for g in sc._pair_terms(x, with_hessian=True):
        for dofs, h in zip(g.dofs, g.hessian):
            H[np.ix_(dofs, dofs)] += _project(h)
    return H


def _fd_curvature(sc: SurfaceContact, x: np.ndarray, d: np.ndarray, eps: float = 1e-6) -> float:
    """dᵀ∇²E_c d from central differences of the gradient (exact Hessian, no projection)."""
    return float(d.ravel() @ (sc.compute_gradient(x + eps * d) - sc.compute_gradient(x - eps * d)) / (2.0 * eps))


def _term_distance(kind: str, P: np.ndarray) -> np.ndarray:
    """Distance of a term from its local vertex positions P (N, k, 3), reference geometry."""
    if kind == "PT":
        return point_triangle_distance(P[:, 0], P[:, 1], P[:, 2], P[:, 3])
    if kind == "PE":
        return point_segment_distance(P[:, 0], P[:, 1], P[:, 2])
    if kind == "PP":
        return np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    return segment_segment_distance(P[:, 0], P[:, 1], P[:, 2], P[:, 3])


def _fd_group_hessian(
    y: np.ndarray, members: list, s_hat: float, scale: float, h: float
) -> tuple[np.ndarray, np.ndarray]:
    """Central second differences of E_G = scale Σ_k w_k b(d_k²) over the union of the group's vertices.

    Returns (local vertex indices (m,), Hessian (3m, 3m)). All perturbed states
    are evaluated in one batch: H_ij = [E(+i+j) − E(+i−j) − E(−i+j) + E(−i−j)] / (4h²).
    """
    verts = np.unique(np.concatenate([np.asarray(v) for _, _, v in members]))
    n = 3 * len(verts)
    pos = {int(v): i for i, v in enumerate(verts)}
    i_idx, j_idx = np.triu_indices(n)
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)
    U = np.zeros((4, len(i_idx), n))
    for s, (si, sj) in enumerate(signs):
        U[s, np.arange(len(i_idx)), i_idx] += si * h
        U[s, np.arange(len(i_idx)), j_idx] += sj * h
    U = U.reshape(-1, len(verts), 3)
    base = y[verts]
    E = np.zeros(len(U))
    for kind, w, v in members:
        loc = np.array([pos[int(q)] for q in v])
        P = base[loc][None] + U[:, loc]
        d = _term_distance(kind, P)
        E += scale * w * barrier(d * d, s_hat)[0]
    E = E.reshape(4, -1)
    upper = (E[0] - E[1] - E[2] + E[3]) / (4.0 * h * h)
    H = np.zeros((n, n))
    H[i_idx, j_idx] = upper
    H[j_idx, i_idx] = upper
    return verts, H


def _reference_newton_matrix(ref, x: np.ndarray, self_contact: bool, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """(Σ_x P(H_x) + Σ_EE P(H_ee), Σ of the unprojected group Hessians), dense, from reference energies."""
    dhat, kappa = ref.parameters(RHO, 1.0, E_REF)
    scale = kappa / dhat**2
    terms = ref.terms(x, self_contact, alpha, dhat)
    groups: dict = {}
    for (kind, key), (w, _, verts) in terms.items():
        gid = ("EE", key) if kind == "EE" else ("x", int(verts[0]))  # PT/PE/PP: first vertex is the point
        groups.setdefault(gid, []).append((kind, w, verts))
    y = np.asarray(x, dtype=np.float64)[ref.rows]
    n_dofs = 3 * len(x)
    K = np.zeros((n_dofs, n_dofs))
    H = np.zeros((n_dofs, n_dofs))
    for members in groups.values():
        verts, Hg = _fd_group_hessian(y, members, dhat * dhat, scale, h=1e-4 * dhat)
        dofs = (3 * ref.rows[verts][:, None] + np.arange(3)).ravel()
        K[np.ix_(dofs, dofs)] += _project(Hg)
        H[np.ix_(dofs, dofs)] += Hg
    return K, H


def _rel(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def _two_sheets(alpha: float, seed: int = 0):
    """Noisy, laterally offset parallel sheets (6x6 below, 4x4 above, gap ~0.5 d̂): many PE/PP terms."""
    rng = np.random.default_rng(seed)
    XL, FL = grid_sheet(6, 6, 1.0, diagonal="alternate")
    XU, FU = grid_sheet(4, 4, 1.0, diagonal="alternate")
    FU = FU[:, [0, 2, 1]]
    XU = XU + [1.0, 1.0, 0.0]
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(len(XU)), body_index=1)
    sc = SurfaceContact(
        [sl, su],
        self_contact=False,
        youngs_modulus=1.0,
        n_dofs=3 * (len(XL) + len(XU)),
        dhat_ratio=RHO,
        point_fraction=alpha,
    )
    dhat = sc.activation_distance
    XL[:, :2] += 0.02 * rng.standard_normal((len(XL), 2))
    XU[:, :2] += 0.02 * rng.standard_normal((len(XU), 2))
    XL[:, 2] += 0.05 * dhat * rng.standard_normal(len(XL))
    XU[:, 2] = 0.5 * dhat + 0.05 * dhat * rng.standard_normal(len(XU))
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    return sc, x


def _config(name: str, alpha: float):
    if name == "two_sheets":
        return _two_sheets(alpha)
    surfaces, x, _, self_contact = _patch(name)
    return _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha), x


def _n_negative_terms(sc: SurfaceContact, x: np.ndarray) -> int:
    return sum(int(np.sum(g.value < 0.0)) for g in sc._pair_terms(x, with_hessian=False))


# ---------------------------------------------------------------------------
# 1. Matrix = Σ_x P(per-point sum) against an independent FD reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "near_vertex", "near_edge", "self_contact"])
def test_newton_matrix_matches_independent_per_point_projection(name: str, alpha: float) -> None:
    """K = Σ_x P(H_x) + Σ_EE P(H_ee) with every H from FD of the brute-force reference energy.

    The unprojected sum of the FD group Hessians is also compared with the
    model's unprojected Hessian (the groups partition the energy). Tolerance:
    FD truncation O((h/g)²) ≈ 1e-8 with h = 1e-4 d̂, g ≳ 0.1 d̂; P is
    1-Lipschitz in the Frobenius norm, so the projected matrices inherit it.
    """
    surfaces, x, ref, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    assert _n_negative_terms(sc, x) > 0, "patch must have active negative-weight correction terms"
    K_ref, H_ref = _reference_newton_matrix(ref.improved, x, self_contact, alpha)
    K = sc.compute_hessian(x).toarray()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(model_module._Assembly, "project_psd", staticmethod(lambda H: H))
        H = sc.compute_hessian(x).toarray()
    assert _rel(H, H_ref) < 1e-5, f"unprojected: {_rel(H, H_ref):.2e}"
    assert _rel(K, K_ref) < 1e-5, f"per-point projected: {_rel(K, K_ref):.2e}"
    # The projection is not a no-op here (otherwise the comparison would not test it).
    assert _rel(K_ref, H_ref) > 1e-3


# ---------------------------------------------------------------------------
# 2. Symmetric PSD majorant of the exact Hessian; κ homogeneity
# ---------------------------------------------------------------------------


def _probe_over_sheet(where: tuple[float, float], gap_fraction: float = 0.4, rho: float = 0.1, seed: int = 1):
    """Noisy 8x8 sheet and a probe triangle whose vertex 0 is gap_fraction·d̂ above (where, 0)."""
    XL, FL = grid_sheet(8, 8, 1.0, diagonal="same")
    XL[:, 2] += 0.005 * np.random.default_rng(seed).standard_normal(len(XL))
    p = np.array([where[0], where[1], 0.0])
    XU, FU = np.array([p, p + [0.7, 0.0, 2.0], p + [0.0, 0.7, 2.0]]), np.array([[0, 2, 1]])
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(3), body_index=1)
    sc = SurfaceContact([sl, su], self_contact=False, youngs_modulus=1.0, n_dofs=3 * (len(XL) + 3), dhat_ratio=rho)
    XU[:, 2] += 0.02 + gap_fraction * sc.activation_distance
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    return sc, x


_PSD_CASES = [(name, a) for name in PATCHES + ["two_sheets"] for a in ALPHAS]


@pytest.mark.parametrize(("name", "alpha"), _PSD_CASES)
def test_newton_matrix_is_symmetric_psd_majorant(name: str, alpha: float, monkeypatch: pytest.MonkeyPatch) -> None:
    sc, x = _config(name, alpha)
    K = sc.compute_hessian(x).toarray()
    H = _unprojected_hessian(sc, x, monkeypatch)
    scale = np.linalg.norm(H, 2)
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * scale)
    assert np.linalg.eigvalsh(K).min() >= -1e-10 * scale
    # K − ∇²E_c = Σ_groups (negative part of the group sum) ⪰ 0.
    assert np.linalg.eigvalsh(K - H).min() >= -1e-10 * scale
    assert np.linalg.eigvalsh(H).min() < -1e-6 * scale, "exact Hessian must be indefinite (projection active)"


@pytest.mark.parametrize("where", [(4.0, 4.0), (4.5, 4.0), (4.3, 4.02), (4.03, 3.98), (4.4, 4.43), (4.17, 4.61)])
def test_probe_near_edges_and_vertices_gives_psd_majorant(where: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    sc, x = _probe_over_sheet(where)
    K = sc.compute_hessian(x).toarray()
    H = _unprojected_hessian(sc, x, monkeypatch)
    scale = np.linalg.norm(H, 2)
    assert scale > 0.0
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * scale)
    assert np.linalg.eigvalsh(K).min() >= -1e-10 * scale
    assert np.linalg.eigvalsh(K - H).min() >= -1e-10 * scale


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("lam", [1e-3, 7.0])
def test_newton_matrix_is_positively_homogeneous_in_stiffness(alpha: float, lam: float) -> None:
    """κ → λκ scales every term, every group sum, and P(λH) = λ P(H) (λ > 0)."""
    surfaces, x, _, self_contact = _patch("near_vertex")
    a = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    b = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha, stiffness_ratio=lam)
    Ka, Kb = a.compute_hessian(x).toarray(), b.compute_hessian(x).toarray()
    np.testing.assert_allclose(Kb, lam * Ka, rtol=0, atol=1e-12 * lam * np.abs(Ka).max())


# ---------------------------------------------------------------------------
# 3. Grouping / bucketing / DOF scatter on synthetic groups
# ---------------------------------------------------------------------------


def _synthetic_groups(n_v: int, rng: np.random.Generator, psd: bool) -> list[_TermGroup]:
    """Term groups with k = 4, 3, 2 vertices (distinct within a term), random symmetric 3k×3k Hessians.

    Points get different numbers of distinct vertices (several buckets m), and
    the same (point, vertex) pair appears in several terms and groups.
    """
    groups = []
    for k, n_terms in ((4, 25), (3, 30), (2, 12)):
        pts = rng.integers(0, max(3, n_v // 3), n_terms)  # few points, many terms each
        verts = np.empty((n_terms, k), dtype=np.int64)
        for t, p in enumerate(pts):
            others = rng.choice(np.setdiff1d(np.arange(min(n_v, 12)), [p]), size=k - 1, replace=False)
            verts[t] = np.concatenate([[p], others])
        A = rng.standard_normal((n_terms, 3 * k, 3 * k))
        Hs = np.einsum("nij,nkj->nik", A, A) if psd else A + np.swapaxes(A, 1, 2)
        z = np.zeros(n_terms)
        groups.append(
            _TermGroup(
                value=z,
                gradient=np.zeros((n_terms, 3 * k)),
                hessian=Hs,
                dofs=np.zeros((n_terms, 3 * k), int),
                distance=z + 1.0,
                normal_force=z,
                vertices=verts,
                point_term=True,
            )
        )
    return groups


def _dense_per_point(sc: SurfaceContact, groups: list[_TermGroup], project: bool) -> np.ndarray:
    """Reference: dense per-point sum in global DOFs over the point's vertex union, projected."""
    K = np.zeros((sc.n_dofs, sc.n_dofs))
    by_point: dict = {}
    for g in groups:
        for verts, h in zip(g.vertices, g.hessian):
            by_point.setdefault(int(verts[0]), []).append((verts, h))
    for members in by_point.values():
        union = np.unique(np.concatenate([v for v, _ in members]))
        dofs = sc.vertex_dofs[union].ravel()
        loc = {int(v): i for i, v in enumerate(union)}
        B = np.zeros((len(dofs), len(dofs)))
        for v, h in members:
            idx = (3 * np.array([loc[int(q)] for q in v])[:, None] + np.arange(3)).ravel()
            B[np.ix_(idx, idx)] += h
        K[np.ix_(dofs, dofs)] += _project(B) if project else B
    return K


def _shell_contact() -> SurfaceContact:
    """Two surfaces with 6-DOF numbering and a row offset (DOFs 6 r + {0,1,2}, r ≥ 5)."""
    surfaces, x, _, _ = _patch("near_vertex")
    pad = 5
    shell = [
        ContactSurface.from_arrays(
            s.reference_positions,
            s.faces,
            vertex_nodes=s.vertex_nodes + pad,
            vertex_dofs=6 * (s.vertex_nodes + pad)[:, None] + np.arange(3),
            body_index=s.body_index,
        )
        for s in surfaces
    ]
    return SurfaceContact(shell, self_contact=False, youngs_modulus=E_REF, n_dofs=6 * (len(x) + pad), dhat_ratio=RHO)


@pytest.mark.parametrize("dofs", ["solid", "shell6"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_point_grouping_matches_dense_reference(dofs: str, seed: int) -> None:
    if dofs == "solid":
        surfaces, x, _, _ = _patch("near_vertex")
        sc = _surface_contact(surfaces, x, self_contact=False)
    else:
        sc = _shell_contact()
    rng = np.random.default_rng(seed)
    groups = _synthetic_groups(len(sc.vertex_nodes), rng, psd=False)
    K = sc._point_projected_hessian(groups).toarray()
    K_ref = _dense_per_point(sc, groups, project=True)
    np.testing.assert_allclose(K, K_ref, rtol=0, atol=1e-11 * np.abs(K_ref).max())
    # Several buckets were exercised (points with different numbers of distinct vertices).
    counts = {
        len(np.unique(np.concatenate([v for g in groups for v in g.vertices if v[0] == p])))
        for p in {int(v[0]) for g in groups for v in g.vertices}
    }
    assert len(counts) >= 2
    if dofs == "shell6":
        used = np.unique(np.nonzero(K)[0])
        assert np.all(used % 6 < 3), "rotational DOFs must stay empty"
        assert used.min() >= 6 * 5, "padding rows must stay empty"


@pytest.mark.parametrize("seed", [0, 1])
def test_point_grouping_is_exact_when_every_group_sum_is_psd(seed: int) -> None:
    """P(H) = H for H ⪰ 0, so with PSD groups K is the plain assembly Σ_k H_k."""
    surfaces, x, _, _ = _patch("near_vertex")
    sc = _surface_contact(surfaces, x, self_contact=False)
    groups = _synthetic_groups(len(sc.vertex_nodes), np.random.default_rng(seed), psd=True)
    K = sc._point_projected_hessian(groups).toarray()
    plain = np.zeros_like(K)
    for g in groups:
        for verts, h in zip(g.vertices, g.hessian):
            d = sc.vertex_dofs[verts].ravel()
            plain[np.ix_(d, d)] += h
    np.testing.assert_allclose(K, plain, rtol=0, atol=1e-11 * np.abs(plain).max())
    np.testing.assert_allclose(
        _dense_per_point(sc, groups, project=False), plain, rtol=0, atol=1e-12 * np.abs(plain).max()
    )


# ---------------------------------------------------------------------------
# 4. DOF maps, several surfaces, empty active set
# ---------------------------------------------------------------------------


def test_newton_matrix_with_offsets_and_shell_dofs() -> None:
    surfaces, x, _, _ = _patch("near_vertex")
    pad = 5
    sc6 = _shell_contact()
    y = np.vstack([np.full((pad, 3), 1e3), x])
    sc6.update_candidates(y)
    sc3 = _surface_contact(surfaces, x, self_contact=False)
    K6 = sc6.compute_hessian(y).toarray()
    K3 = sc3.compute_hessian(x).toarray()
    assert K6.shape == (sc6.n_dofs, sc6.n_dofs)
    trans = (6 * (pad + np.arange(len(x)))[:, None] + np.arange(3)).ravel()
    np.testing.assert_allclose(K6[np.ix_(trans, trans)], K3, rtol=0, atol=1e-12 * np.abs(K3).max())
    rest = np.setdiff1d(np.arange(sc6.n_dofs), trans)
    assert not np.any(K6[rest]) and not np.any(K6[:, rest])


def test_newton_matrix_three_surfaces_matches_reference() -> None:
    """Lower sheet + two upper patches (three bodies): each body's points group separately."""
    from test_contact_model import _Combined

    rng = np.random.default_rng(4)
    XL, FL = grid_sheet(5, 4, 1.0)
    XL[:, 2] += 0.02 * rng.standard_normal(len(XL))
    parts, x_parts, off = [(XL, FL, np.arange(len(XL)))], [XL], len(XL)
    for shift in ([0.37, 0.21, 0.11], [2.63, 1.42, 0.09]):
        XU, FU = grid_sheet(2, 2, 1.0)
        FU = FU[:, [0, 2, 1]]
        XU = XU + shift
        XU[:, 2] += 0.02 * rng.uniform(-1, 1, len(XU))
        parts.append((XU, FU, off + np.arange(len(XU))))
        x_parts.append(XU)
        off += len(XU)
    x = np.vstack(x_parts)
    surfaces = [ContactSurface.from_arrays(X, F, vertex_nodes=r, body_index=k) for k, (X, F, r) in enumerate(parts)]
    sc = _surface_contact(surfaces, x, self_contact=False)
    ref = _Combined(parts).improved
    K_ref, _ = _reference_newton_matrix(ref, x, False, 1.0)
    K = sc.compute_hessian(x).toarray()
    assert np.abs(K_ref).max() > 0.0
    assert _rel(K, K_ref) < 1e-5
    # Both upper bodies are in contact.
    for X_rows in (parts[1][2], parts[2][2]):
        d = (3 * X_rows[:, None] + np.arange(3)).ravel()
        assert np.abs(K[np.ix_(d, d)]).max() > 0.0


def test_newton_matrix_empty_active_set() -> None:
    """No candidates, and candidates (swept) with no active term: an all-zero (n_dofs, n_dofs) matrix."""
    surfaces, x, _, _ = _patch("rotated")
    nl = surfaces[0].n_vertices
    far = x.copy()
    far[nl:, 2] += 10.0
    sc = SurfaceContact(surfaces, self_contact=False, youngs_modulus=E_REF, n_dofs=3 * len(x), dhat_ratio=RHO)
    sc.update_candidates(far)
    assert sc.n_candidates == 0
    K = sc.compute_hessian(far)
    assert spsp.issparse(K) and K.shape == (3 * len(x), 3 * len(x)) and K.count_nonzero() == 0
    dx = np.zeros_like(far)
    dx[nl:] = x[nl:] - far[nl:]
    sc.update_candidates(far, dx)
    assert sc.n_candidates > 0
    K = sc.compute_hessian(far)
    assert K.shape == (3 * len(x), 3 * len(x)) and K.count_nonzero() == 0


# ---------------------------------------------------------------------------
# 5. Curvature quality: per-point projection vs per-term projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["rotated", "near_vertex", "near_edge", "partial_overlap", "self_contact", "two_sheets"]
)
def test_per_point_curvature_is_closer_to_exact_than_per_term(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """α = 1 (default). Curvature ratio r(d) = dᵀKd / dᵀ∇²E_c d (FD of the gradient) over 20 random
    directions on the loaded vertices.

    Measured with the change (per-point / per-term): median r 1.03–1.37 / 1.6–12.7, max |ln r|
    0.13–1.24 / 0.63–3.2; relative Frobenius distance to the exact Hessian 0.03–0.31 / 0.68–7.8.
    Asserted: r ≥ 1 for both (both are PSD majorants), per-point strictly better in median r,
    in max |ln r| and in Frobenius distance, and per-point median r ≤ 1.5 (regression bound from
    the measurement above).
    """
    sc, x = _config(name, 1.0)
    assert _n_negative_terms(sc, x) > 0
    K = sc.compute_hessian(x).toarray()
    K_term = _per_term_hessian(sc, x)
    H = _unprojected_hessian(sc, x, monkeypatch)
    loaded = np.linalg.norm(sc.compute_gradient(x).reshape(-1, 3), axis=1) > 0
    rng = np.random.default_rng(3)
    r_point, r_term = [], []
    for _ in range(20):
        d = rng.standard_normal(x.shape) * loaded[:, None]
        c = _fd_curvature(sc, x, d)
        v = d.ravel()
        r_point.append(v @ K @ v / c)
        r_term.append(v @ K_term @ v / c)
    r_point, r_term = np.array(r_point), np.array(r_term)
    assert np.all(r_point >= 1.0 - 1e-6) and np.all(r_term >= 1.0 - 1e-6)
    assert np.median(r_point) < np.median(r_term)
    assert np.abs(np.log(r_point)).max() < np.abs(np.log(r_term)).max()
    assert _rel(K, H) < _rel(K_term, H)
    assert np.median(r_point) <= 1.5, f"median curvature ratio {np.median(r_point):.3f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Per-point grouping is much weaker at α < 1: the (ρ(y) − 1)-weighted Ψ_w point–edge corrections "
        "(negative) are grouped with y's Ψ_s terms, while the edge–edge terms they are meant to cancel are "
        "projected one by one (model.py SurfaceContact.compute_hessian / _point_projected_hessian). "
        "Relative Frobenius distance to the exact Hessian at α = 1/2 (per-point / per-term): near_vertex "
        "3.05 / 5.27, two_sheets 2.96 / 5.03 (α = 1: 0.20 / 0.31). A test prototype that groups Ψ_w per edge "
        "e (EE term split A_e/2 : A_e'/2, PE(y, e) to e) gives 0.13 on near_vertex. Solver: the slit "
        "closure below at α = 1/2 fails at step 3 (60 iterations) with per-point grouping, and converges "
        "(4, 7, 28, 43 iterations) with the per-edge prototype."
    ),
)
@pytest.mark.parametrize("name", ["near_vertex", "two_sheets"])
def test_blend_newton_matrix_is_as_close_to_exact_as_point_term_only(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, x = _config(name, 0.5)
    K = sc.compute_hessian(x).toarray()
    H = _unprojected_hessian(sc, x, monkeypatch)
    assert _rel(K, H) < 1.0


# ---------------------------------------------------------------------------
# 6. Flat contact: one barrier per point
# ---------------------------------------------------------------------------


def _flat_probe(where: tuple[float, float], gap_fraction: float = 0.4):
    """Exactly flat 8x8 sheet, probe vertex at (where, g), g = gap_fraction · d̂, d̂ = 0.1 h."""
    XL, FL = grid_sheet(8, 8, 1.0, diagonal="same")
    p = np.array([where[0], where[1], 0.0])
    XU, FU = np.array([p, p + [0.7, 0.0, 2.0], p + [0.0, 0.7, 2.0]]), np.array([[0, 2, 1]])
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(3), body_index=1)
    sc = SurfaceContact([sl, su], self_contact=False, youngs_modulus=1.0, n_dofs=3 * (len(XL) + 3), dhat_ratio=0.1)
    g = gap_fraction * sc.activation_distance
    XU[:, 2] += g
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    return sc, x, len(XL), g


def _one_barrier_block(sc: SurfaceContact, i: int, g: float) -> np.ndarray:
    """∂²/∂x_i² of κ/d̂² (A_i/2) b(z²) at z = g: c (4 g² b'' + 2 b') e_z e_zᵀ (contract §1.3, §1.3a)."""
    dhat = sc.activation_distance
    _, db, d2b = barrier(np.array([g * g]), dhat * dhat)
    c = sc.stiffness / dhat**2 * 0.5 * sc.vertex_areas[i]
    B = np.zeros((3, 3))
    B[2, 2] = c * (4.0 * g * g * d2b[0] + 2.0 * db[0])
    return B


# Generic positions: no sheet vertex within d̂ of the probe vertex, no feature tie.
GENERIC = {
    "face_centroid": (4.0 + 2.0 / 3.0, 4.0 + 1.0 / 3.0),
    "near_edge": (4.3, 4.02),
    "near_diag_edge": (4.4, 4.43),
    "generic": (4.17, 4.61),
}


@pytest.mark.parametrize("where", list(GENERIC))
def test_flat_contact_point_block_is_one_barrier(where: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact Hessian: the probe's own 3×3 block equals the one-barrier Hessian (energy is b(z²) near x).

    Newton matrix: P only adds a PSD matrix supported on the point's group, so
    the normal stiffness is kept and the lateral stiffness added by the
    projection stays small: measured |K_zz/B_zz − 1| ≤ 2.3e-3, lateral entries
    ≤ 2.2 % of B_zz. Near an edge (two PT terms minus one PE term) the per-term
    projection keeps the PT terms and clamps the PE term: measured K_zz/B_zz − 1
    = 0.87–0.88 and lateral 38–72 % of B_zz. (With one PT term and no correction
    term, e.g. at a face centroid, both projections coincide.)
    """
    sc, x, i, g = _flat_probe(GENERIC[where])
    B = _one_barrier_block(sc, i, g)
    d = slice(3 * i, 3 * i + 3)
    H = _unprojected_hessian(sc, x, monkeypatch)
    np.testing.assert_allclose(H[d, d], B, rtol=0, atol=1e-9 * B[2, 2])
    K = sc.compute_hessian(x).toarray()
    assert K[d, d][2, 2] == pytest.approx(B[2, 2], rel=5e-3)
    assert np.abs(K[d, d][:2, :]).max() <= 0.05 * B[2, 2]
    if where in ("near_edge", "near_diag_edge"):
        assert _n_negative_terms(sc, x) > 0
        K_term = _per_term_hessian(sc, x)
        assert K_term[d, d][2, 2] > 1.5 * B[2, 2]  # per-term over-estimates the normal stiffness


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Pre-existing kernel issue, not caused by the per-point change: at exact feature ties (probe "
        "vertex exactly above a sheet vertex or edge midpoint) the analytical Hessian of Ψ_s is wrong, "
        "although Ψ_s(x) = b(z²) is smooth there. PointTriangleDistance resolves the tie to the face "
        "branch (closed test, contact/distance.py:351) for every adjacent face, PointEdgeDistance to the "
        "endpoint (t <= 0, distance.py:555) or line branch, so the per-term branch choices are not one "
        "common one-sided limit and the negative-weight terms do not cancel. Probe x-block, lateral "
        "diagonal (model / FD of gradient): vertex 46.1 / -65.9 (zz 108.8 / 108.8), x-edge midpoint "
        "22.4 / 0, diagonal-edge midpoint 11.2 / 0 (zz 27.6 / 27.6 everywhere). Relevant for aligned "
        "structured meshes (e.g. matching slit faces) and symmetric states that keep points on ties."
    ),
)
@pytest.mark.parametrize("where", [(4.0, 4.0), (4.5, 4.0), (4.5, 4.5)], ids=["vertex", "x_edge_mid", "diag_edge_mid"])
def test_exact_hessian_at_feature_ties_matches_fd(where: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    sc, x, i, _ = _flat_probe(where)
    H = _unprojected_hessian(sc, x, monkeypatch)
    eps = 1e-6 * sc.activation_distance
    H_fd = np.zeros((3, 3))
    for k in range(3):
        xp, xm = x.copy(), x.copy()
        xp[i, k] += eps
        xm[i, k] -= eps
        H_fd[:, k] = (sc.compute_gradient(xp) - sc.compute_gradient(xm))[3 * i : 3 * i + 3] / (2.0 * eps)
    d = slice(3 * i, 3 * i + 3)
    np.testing.assert_allclose(H[d, d], H_fd, rtol=0, atol=1e-5 * np.abs(H_fd).max())


# ---------------------------------------------------------------------------
# 7. Solver regression: self-contact slit closure
# ---------------------------------------------------------------------------


def _slit_block():
    """2x8x5 Tet4 block (1 x 4 x 1) with the cell layer z ∈ [0.6, 0.8] removed for y ∈ [0.5, 3.5]:
    a slit 0.2 high through the full width, closed by pushing the top down 0.3 (small 0803 analogue).
    Structured mesh: upper and lower slit faces have matching vertices.
    """
    import pyvista as pv

    from psierra.domain import SolidDomain
    from psierra.element import Tet4TotalLagrangian
    from psierra.material import NeoHookean
    from psierra.mesh import VolumetricMesh

    nx, ny, nz = 2, 8, 5
    grid = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=(0.5, 0.5, 0.2))
    keep = [
        i + nx * (j + ny * k) for k in range(nz) for j in range(ny) for i in range(nx) if not (k == 3 and 1 <= j < 7)
    ]
    ug = pv.UnstructuredGrid(grid.extract_cells(keep).triangulate()).clean()
    mesh = VolumetricMesh(ug)
    mat = NeoHookean(iso(1.0e3, 0.35))
    return SolidDomain(mesh, mat, Tet4TotalLagrangian(mat))


def test_slit_self_contact_closure_converges_in_few_newton_iterations() -> None:
    """Measured: per-point projection converges all 4 steps in 4, 7, 11, 9 iterations (~3 s); the
    per-term projection (previous implementation) took 46 iterations at step 2 and failed step 3
    after 60. Asserted: every step converges in ≤ 20 iterations; no interpenetration; the slit closes
    to within d̂; the self-contact forces are balanced (Σ f_c = 0, every term depends on relative
    positions only)."""
    from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
    from psierra.boundary.dirichlet import DirichletManager

    dom = _slit_block()
    X = dom.mesh.nodes
    surface = ContactSurface.from_domain(dom)
    sc = SurfaceContact([surface], self_contact=True, youngs_modulus=1.0e3, n_dofs=dom.n_dofs)
    base = np.flatnonzero(X[:, 2] < 1e-9)
    top = np.flatnonzero(X[:, 2] > X[:, 2].max() - 1e-9)
    upper = np.flatnonzero(np.isclose(X[:, 2], 0.8) & (np.abs(X[:, 1] - 2.0) < 0.6))
    lower = np.flatnonzero(np.isclose(X[:, 2], 0.6) & (np.abs(X[:, 1] - 2.0) < 0.6))
    assert len(upper) and len(lower)
    analysis = NonlinearStaticAnalysis(dom)
    iterations = []
    n_steps, press = 4, 0.3
    for k in range(1, n_steps + 1):
        m = DirichletManager(dom.n_dofs)
        m.prescribe_dofs((3 * base[:, None] + np.arange(3)).ravel(), 0.0)
        m.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
        m.prescribe_dofs(3 * top + 2, -press * k / n_steps)
        res = analysis.solve(m, contact=[sc], n_steps=1, nr_iterations=60, verbose=False, save_history=False)
        assert res.converged, f"step {k}: {res.failure_reason} (iterations so far {iterations})"
        iterations.append(sum(res.iteration_history))
    assert max(iterations) <= 20, iterations
    x = dom.current_nodes
    sc.update_candidates(x)
    diag = sc.compute_diagnostics(x)
    assert 0.0 < diag.min_distance < sc.activation_distance
    gap = float(x[upper, 2].mean() - x[lower, 2].mean())
    assert 0.0 < gap < sc.activation_distance
    f_c = -sc.compute_gradient(x).reshape(-1, 3)
    assert np.abs(f_c.sum(axis=0)).max() <= 1e-9 * np.abs(f_c).sum()
