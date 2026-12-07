"""Exact contact Hessian (``project=False``) and the exact-first Newton matrix (contract §3.2 amendment 2026-12-07).

Contract: ``compute_hessian(x, project=False)`` of ``SurfaceContact``, ``ObstacleContact``
and ``LaggedFriction`` returns the exact ∇²(E_c + E_f) (plain sum of the term Hessians);
``project=True`` (default) is unchanged. ``IncrementalPotentialSolver`` with
``NewtonSettings.exact_contact_hessian=True`` solves non-predictor iterations with the exact
contact Hessian and falls back to the projected one if the solve fails or g_fᵀd_f ≥ 0;
predictor iterations use the projected matrix; ``NewtonResult.hessian_history`` records
'exact' / 'projected' per solved iteration.

Independent references used here:
- central finite differences of the analytical gradient (whose own FD check against the
  energy, and the energy against a brute-force reference, live in test_contact_model.py);
- closed-form single-vertex Hessians on a sphere obstacle:
  barrier  ∇²[w b(φ²)] = w(4φ²b'' + 2b') nnᵀ + w 2φ b' (I − nnᵀ)/(R + φ),
  penalty  ∇²[½ k A φ²] = k A [nnᵀ + φ (I − nnᵀ)/(R + φ)]  (φ < 0: negative tangential curvature);
- invariances of the exact energy: translation t ⇒ H t = 0; rotation generator W ⇒
  H (W x) = W g (differentiate g(Rx) = R g(x) at R = I); about the sphere centre for a
  sphere obstacle, tangential translation for a plane obstacle. A PSD-projected matrix
  does not satisfy the rotation identity in general, so these separate the two matrices;
- the per-vertex / per-term clamp rebuilt here with numpy.linalg.eigh, and the friction
  term Hessian rebuilt from its formula B = μλ[(f1/y)P + c uuᵀ] with the lagged data;
- the linear-convergence rate of projected-only Newton predicted from the curvature ratio
  along its direction: rate ≈ 1 − (dᵀK_exact d)/(dᵀK_proj d).

The ``project=True`` output was also compared bitwise with the pre-change implementation
(``git archive HEAD``) on 34 configurations (all surface patches, all obstacles × barrier /
penalty, surface and obstacle friction): identical. That check is not part of the suite
(it needs the old source tree).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as spsp
import scipy.sparse.linalg as spspla
from _contact_solver_helpers import LineSearchRecorder, neohookean_block, scenario, top_bottom
from test_contact_friction import _lag_problem, _obstacle_case, _surface_case
from test_contact_model import E_REF, OBSTACLES, _obstacle_patch, _patch, _surface_contact
from test_contact_point_hessian import _reference_newton_matrix

import psierra.contact.model as model_module
from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.contact.model import ObstacleContact, SurfaceContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.multibody.system import MultiBodySystem

FD_RTOL = 1e-5  # CLAUDE.md §2.4 rule 2 (smooth branches)
# Feature ties (point exactly above a vertex / edge midpoint) are excluded: known defect,
# strict xfail in test_contact_point_hessian.py::test_exact_hessian_at_feature_ties_matches_fd.
# 'aligned' at α < 1 has exactly parallel edge pairs (kink, strict xfail in test_contact_model.py).
SURFACE_PATCHES = [
    "rotated",
    "near_parallel",
    "partial_overlap",
    "edge_dominated",
    "vertex_dominated",
    "near_vertex",
    "near_edge",
    "self_contact",
]
ALPHAS = [1.0, 0.5]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dense(H: spsp.spmatrix) -> np.ndarray:
    return H.toarray()


def _clamp(H: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    return (V * np.maximum(w, 0.0)) @ V.T


def _fd_hessian_columns(grad, x: np.ndarray, cols: np.ndarray, eps: float) -> np.ndarray:  # noqa: ANN001
    """Columns ``cols`` of ∂(grad)/∂x by central differences."""
    out = np.zeros((x.size, len(cols)))
    for k, c in enumerate(cols):
        xp, xm = x.copy(), x.copy()
        xp.flat[c] += eps
        xm.flat[c] -= eps
        out[:, k] = (grad(xp) - grad(xm)) / (2.0 * eps)
    return out


def _loaded_cols(g: np.ndarray) -> np.ndarray:
    nodes = np.flatnonzero(np.linalg.norm(g.reshape(-1, 3), axis=1) > 0)
    return (3 * nodes[:, None] + np.arange(3)).ravel()


def _rel(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _surface_config(name: str, alpha: float):  # noqa: ANN202
    surfaces, x, ref, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    return sc, x, ref, self_contact


def _obstacle_config(name: str, potential: str, seed: int = 1):  # noqa: ANN202
    ob, phi, s, P = _obstacle_patch(name, potential, seed=seed)
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential=potential, dhat_ratio=0.1)
    oc.update_candidates(P)
    return oc, ob, phi, P


# ---------------------------------------------------------------------------
# 1. project=False is the exact Hessian (central FD of the gradient)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", SURFACE_PATCHES)
def test_surface_exact_hessian_matches_fd(name: str, alpha: float) -> None:
    """Every column of a loaded node (two-body patches and the folded self-contact strip)."""
    sc, x, _, _ = _surface_config(name, alpha)
    g = sc.compute_gradient(x)
    assert np.linalg.norm(g) > 0.0
    H = _dense(sc.compute_hessian(x, project=False))
    cols = _loaded_cols(g)
    # Unloaded nodes carry no term: their columns vanish identically.
    assert np.all(np.delete(H, cols, axis=1) == 0.0)
    H_fd = _fd_hessian_columns(sc.compute_gradient, x, cols, eps=1e-7)
    err = _rel(H[:, cols], H_fd)
    assert err < FD_RTOL, f"exact Hessian vs FD: rel. error {err:.2e}"
    # The projection is active on these patches, so project=False is a different matrix.
    K = _dense(sc.compute_hessian(x, project=True))
    assert _rel(K, H) > 1e-3


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "near_vertex", "self_contact"])
def test_surface_exact_hessian_equals_identity_clamp(name: str, alpha: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """project=False equals the 'unprojected' matrix that earlier tests obtained by patching
    ``_Assembly.clamp_psd`` with the identity (same terms, other summation order)."""
    sc, x, _, _ = _surface_config(name, alpha)
    H = _dense(sc.compute_hessian(x, project=False))
    with monkeypatch.context() as m:
        m.setattr(model_module._Assembly, "clamp_psd", staticmethod(lambda A: A))
        H_id = _dense(sc.compute_hessian(x))
    np.testing.assert_allclose(H, H_id, rtol=0.0, atol=1e-12 * np.abs(H_id).max())


@pytest.mark.parametrize("potential", ["barrier", "penalty"])
@pytest.mark.parametrize("name", OBSTACLES)
def test_obstacle_exact_hessian_matches_fd(name: str, potential: str) -> None:
    oc, _, _, P = _obstacle_config(name, potential)
    g = oc.compute_gradient(P)
    assert np.linalg.norm(g) > 0.0
    H = _dense(oc.compute_hessian(P, project=False))
    cols = np.arange(P.size)
    H_fd = _fd_hessian_columns(oc.compute_gradient, P, cols, eps=1e-7)
    err = _rel(H, H_fd)
    assert err < FD_RTOL, f"exact obstacle Hessian vs FD: rel. error {err:.2e}"


@pytest.mark.parametrize("potential", ["barrier", "penalty"])
@pytest.mark.parametrize("name", OBSTACLES)
def test_obstacle_projection_changes_only_negative_curvature(name: str, potential: str) -> None:
    """Plane: per-vertex Hessian w·h(φ) nnᵀ is rank one and PSD ⇒ projected = exact.
    Curved obstacles: barrier b'2φ∇²φ (b' < 0) and penalty kAφ∇²φ (φ < 0) are negative on the
    convex side ⇒ projected ≠ exact and projected − exact ⪰ 0 (only negative parts removed).
    Faceted mesh, penalty: inside the mesh the closest feature of these vertices is a face, where
    φ is affine (∇²φ = 0), so the penalty Hessian is rank one and projected = exact (measured
    λ_min(H) = −6e-14 ‖H‖ ≈ 0). Mesh barrier: vertices outside near edges/vertices see a curved φ."""
    oc, _, _, P = _obstacle_config(name, potential)
    H = _dense(oc.compute_hessian(P, project=False))
    K = _dense(oc.compute_hessian(P, project=True))
    scale = np.linalg.norm(H, 2)
    np.testing.assert_allclose(H, H.T, rtol=0.0, atol=1e-13 * scale)
    assert np.linalg.eigvalsh(K - H).min() >= -1e-10 * scale
    if name == "plane" or (name == "mesh" and potential == "penalty"):
        np.testing.assert_allclose(K, H, rtol=0.0, atol=1e-10 * scale)
    elif name in ("sphere", "capsule", "mesh"):
        assert np.linalg.eigvalsh(H).min() < -1e-6 * scale, "exact Hessian must be indefinite here"
        assert _rel(K, H) > 1e-6


@pytest.mark.parametrize("potential", ["barrier", "penalty"])
def test_single_vertex_on_sphere_exact_closed_form(potential: str) -> None:
    """One vertex on the sphere axis at signed distance φ (n = e_z), radius R.

    barrier (φ = 0.4 d̂):  H = w(4φ²b'' + 2b') e_z e_zᵀ + w 2φb'/(R+φ) (I − e_z e_zᵀ), w = κA/d̂²
    penalty (φ = −0.3 h̄·0.1): H = kA [e_z e_zᵀ + φ/(R+φ) (I − e_z e_zᵀ)], k = E/h̄
    """
    from _contact_reference import barrier

    R = 1.0
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    s = ContactSurface.from_arrays(X, [[0, 1, 2]])
    oc = ObstacleContact(
        s, [SphereObstacle([0, 0, -10.0], R)], youngs_modulus=E_REF, n_dofs=9, dhat_ratio=0.1, potential=potential
    )
    dhat, hbar, A = 0.1 * s.mean_edge_length, s.mean_edge_length, s.vertex_areas[0]
    phi = 0.4 * dhat if potential == "barrier" else -0.3 * dhat
    x = X.copy()
    x[0] = [0.0, 0.0, -10.0 + R + phi]
    oc.update_candidates(x)
    if potential == "barrier":
        w = (E_REF / dhat) * A / dhat**2
        _, db, d2b = barrier(np.array([phi**2]), dhat**2)
        lam_n, lam_t = w * (4 * phi**2 * d2b[0] + 2 * db[0]), w * 2 * phi * db[0] / (R + phi)
    else:
        k = E_REF / hbar
        lam_n, lam_t = k * A, k * A * phi / (R + phi)
    assert lam_t < 0.0 < lam_n
    H = _dense(oc.compute_hessian(x, project=False))
    np.testing.assert_allclose(H[:3, :3], np.diag([lam_t, lam_t, lam_n]), rtol=0.0, atol=1e-10 * lam_n)
    np.testing.assert_array_equal(H[3:, :], 0.0)
    np.testing.assert_array_equal(H[:, 3:], 0.0)
    K = _dense(oc.compute_hessian(x, project=True))
    np.testing.assert_allclose(K[:3, :3], np.diag([0.0, 0.0, lam_n]), rtol=0.0, atol=1e-10 * lam_n)


@pytest.mark.parametrize("regime", ["smooth", "slip"])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_surface_friction_exact_hessian_matches_fd(alpha: float, regime: str) -> None:
    """LaggedFriction alone and SurfaceContact (normal + friction) with project=False vs FD.
    Negative-λ correction terms are present, so the friction clamp is active."""
    sc, x, eps = _surface_case(alpha, regime)
    fr, n = sc.friction, sc.n_dofs
    lam = np.concatenate([t.normal_force for t in fr.terms])
    assert np.any(lam < 0.0) and np.any(lam > 0.0)
    h = 1e-3 * eps
    Hf = _dense(fr.compute_hessian(x, n, project=False))
    Hf_fd = _fd_hessian_columns(lambda v: fr.compute_gradient(v.reshape(-1, 3), n), x, np.arange(n), h)
    assert _rel(Hf, Hf_fd) < FD_RTOL, f"friction: {_rel(Hf, Hf_fd):.2e}"
    assert _rel(_dense(fr.compute_hessian(x, n, project=True)), Hf) > 1e-6, "friction clamp must be active"
    g = sc.compute_gradient(x)
    cols = _loaded_cols(g)
    H = _dense(sc.compute_hessian(x, project=False))
    H_fd = _fd_hessian_columns(lambda v: sc.compute_gradient(v.reshape(-1, 3)), x, cols, h)
    assert _rel(H[:, cols], H_fd) < FD_RTOL, f"contact + friction: {_rel(H[:, cols], H_fd):.2e}"


@pytest.mark.parametrize("regime", ["smooth", "slip"])
@pytest.mark.parametrize("kind", ["plane", "sphere"])
def test_obstacle_friction_exact_hessian_matches_fd(kind: str, regime: str) -> None:
    oc, _, x, eps, _ = _obstacle_case(kind, regime)
    h = 1e-3 * eps
    H = _dense(oc.compute_hessian(x, project=False))
    H_fd = _fd_hessian_columns(lambda v: oc.compute_gradient(v.reshape(-1, 3)), x, np.arange(x.size), h)
    assert _rel(H, H_fd) < FD_RTOL, f"{_rel(H, H_fd):.2e}"
    Hf = _dense(oc.friction.compute_hessian(x, oc.n_dofs, project=False))
    Hf_fd = _fd_hessian_columns(
        lambda v: oc.friction.compute_gradient(v.reshape(-1, 3), oc.n_dofs), x, np.arange(x.size), h
    )
    assert _rel(Hf, Hf_fd) < FD_RTOL


# ---------------------------------------------------------------------------
# 2. project=True: unchanged default, independent references
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "near_edge", "self_contact"])
def test_default_is_projected_and_deterministic(name: str, alpha: float) -> None:
    sc, x, _, _ = _surface_config(name, alpha)
    a = sc.compute_hessian(x)
    b = sc.compute_hessian(x, project=True)
    assert (a != b).nnz == 0
    np.testing.assert_array_equal(a.toarray(), b.toarray())


@pytest.mark.parametrize("name", ["near_vertex", "near_edge", "self_contact"])
def test_surface_projected_matches_independent_per_point_reference(name: str) -> None:
    """α = 1: K = Σ_x P(H_x) with H_x from FD of the brute-force reference energy, and
    project=False = Σ_x H_x (the groups partition E_c). Tolerance from the FD truncation (see
    test_contact_point_hessian)."""
    sc, x, ref, self_contact = _surface_config(name, 1.0)
    K_ref, H_ref = _reference_newton_matrix(ref.improved, x, self_contact, 1.0)
    assert _rel(_dense(sc.compute_hessian(x, project=True)), K_ref) < 1e-5
    assert _rel(_dense(sc.compute_hessian(x, project=False)), H_ref) < 1e-5


@pytest.mark.parametrize("potential", ["barrier", "penalty"])
@pytest.mark.parametrize("name", OBSTACLES)
def test_obstacle_projected_is_per_vertex_clamp_of_exact(name: str, potential: str) -> None:
    """One obstacle, no friction: every term touches one vertex, so the exact Hessian is block
    diagonal by vertex and the projected one is the eigenvalue clamp of each 3×3 block."""
    oc, _, _, P = _obstacle_config(name, potential)
    H = _dense(oc.compute_hessian(P, project=False))
    K = _dense(oc.compute_hessian(P, project=True))
    K_ref = np.zeros_like(H)
    for i in range(len(P)):
        b = slice(3 * i, 3 * i + 3)
        K_ref[b, b] = _clamp(H[b, b])
    off = H.copy()
    for i in range(len(P)):
        off[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = 0.0
    assert np.all(off == 0.0)
    np.testing.assert_allclose(K, K_ref, rtol=0.0, atol=1e-12 * np.abs(H).max())


def _friction_reference(fr, x: np.ndarray, n: int, project: bool) -> np.ndarray:  # noqa: ANN001
    """Σ_k (w wᵀ) ⊗ B_k, B_k = μλ_k [(f1/y) P_k + c u uᵀ], f1/y and c from contract §1.6 directly."""
    eps = fr.smoothing.smoothing_distance
    H = np.zeros((n, n))
    for t in fr.terms:
        for k in range(len(t.normal_force)):
            r = t.weights[k] @ x[t.rows[k]]
            u = t.projector[k] @ (r - t.anchor[k])
            y = float(np.linalg.norm(u))
            if y < eps:
                f1y, c = 2.0 / eps - y / eps**2, (-1.0 / (eps**2 * y) if y > 0 else 0.0)
            else:
                f1y, c = 1.0 / y, -1.0 / y**3
            B = fr.coefficient * t.normal_force[k] * (f1y * t.projector[k] + c * np.outer(u, u))
            if project:
                B = _clamp(B)
            d = t.dofs[k]
            H[np.ix_(d, d)] += np.kron(np.outer(t.weights[k], t.weights[k]), B)
    return H


@pytest.mark.parametrize("project", [True, False])
@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_friction_hessian_matches_formula_reference(regime: str, project: bool) -> None:
    sc, x, _ = _surface_case(1.0, regime)
    fr, n = sc.friction, sc.n_dofs
    H = _dense(fr.compute_hessian(x, n, project=project))
    H_ref = _friction_reference(fr, x, n, project)
    np.testing.assert_allclose(H, H_ref, rtol=0.0, atol=1e-11 * np.abs(H_ref).max())


# ---------------------------------------------------------------------------
# 3. Structure: symmetry, majorant, invariances
# ---------------------------------------------------------------------------


_MAJORANT_CASES = [(n, a) for n in SURFACE_PATCHES for a in ALPHAS]


@pytest.mark.parametrize(("name", "alpha"), _MAJORANT_CASES)
def test_surface_exact_symmetric_and_projected_is_psd_majorant(name: str, alpha: float) -> None:
    sc, x, _, _ = _surface_config(name, alpha)
    H = _dense(sc.compute_hessian(x, project=False))
    K = _dense(sc.compute_hessian(x, project=True))
    scale = np.linalg.norm(H, 2)
    np.testing.assert_allclose(H, H.T, rtol=0.0, atol=1e-13 * scale)
    assert np.linalg.eigvalsh(K).min() >= -1e-10 * scale
    assert np.linalg.eigvalsh(K - H).min() >= -1e-10 * scale


@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_friction_contact_projected_is_psd_majorant(regime: str) -> None:
    sc, x, _ = _surface_case(1.0, regime)
    H = _dense(sc.compute_hessian(x, project=False))
    K = _dense(sc.compute_hessian(x, project=True))
    scale = np.linalg.norm(H, 2)
    np.testing.assert_allclose(H, H.T, rtol=0.0, atol=1e-12 * scale)
    assert np.linalg.eigvalsh(K - H).min() >= -1e-10 * scale


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "partial_overlap", "near_vertex", "near_edge", "self_contact"])
def test_surface_exact_hessian_translation_and_rotation_identities(name: str, alpha: float) -> None:
    """E_c depends on distances only: H t = 0 for a uniform translation t, and
    H (W x) = W g for every skew W (derivative of g(Rx) = R g(x) at R = I). The projected
    matrix does not satisfy the rotation identity (checked, so the identity discriminates)."""
    sc, x, _, _ = _surface_config(name, alpha)
    H = _dense(sc.compute_hessian(x, project=False))
    K = _dense(sc.compute_hessian(x, project=True))
    g = sc.compute_gradient(x).reshape(-1, 3)
    for t in np.eye(3):
        Ht = H @ np.tile(t, len(x))
        assert np.abs(Ht).max() <= 1e-10 * np.abs(H).max(), f"H·t = {np.abs(Ht).max():.2e}"
    c = x.mean(axis=0)
    worst_exact, worst_proj = 0.0, 0.0
    for w in np.eye(3):
        W = _skew(w)
        v = ((x - c) @ W.T).ravel()
        rhs = (g @ W.T).ravel()
        ref = np.abs(H).max() * np.abs(v).max() + np.abs(rhs).max()
        worst_exact = max(worst_exact, np.abs(H @ v - rhs).max() / ref)
        worst_proj = max(worst_proj, np.abs(K @ v - rhs).max() / ref)
    assert worst_exact < 1e-10, f"exact rotation identity: {worst_exact:.2e}"
    assert worst_proj > 1e-6, f"projected matrix unexpectedly satisfies the identity ({worst_proj:.2e})"


@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_surface_friction_exact_hessian_annihilates_translation(regime: str) -> None:
    """Closest-point weights sum to zero, so E_c + E_f (lagged anchor) is translation invariant."""
    sc, x, _ = _surface_case(1.0, regime)
    H = _dense(sc.compute_hessian(x, project=False))
    for t in np.eye(3):
        assert np.abs(H @ np.tile(t, len(x))).max() <= 1e-10 * np.abs(H).max()


@pytest.mark.parametrize("potential", ["barrier", "penalty"])
def test_obstacle_exact_hessian_rigid_symmetries(potential: str) -> None:
    """Sphere: E invariant under rotations about the centre c ⇒ H (W(x − c)) = W g.
    Plane: E invariant under translations t ⊥ n ⇒ H t = 0."""
    oc, ob, _, P = _obstacle_config("sphere", potential)
    c = np.array([0.1, 0.0, -1.0])  # SphereObstacle centre of test_contact_model._obstacle_setups
    H = _dense(oc.compute_hessian(P, project=False))
    g = oc.compute_gradient(P).reshape(-1, 3)
    for w in np.eye(3):
        W = _skew(w)
        v = ((P - c) @ W.T).ravel()
        res = H @ v - (g @ W.T).ravel()
        assert np.abs(res).max() <= 1e-9 * (np.abs(H).max() * np.abs(v).max() + np.abs(g).max())
    oc, _, _, P = _obstacle_config("plane", potential)
    n = np.array([0.2, -0.1, 1.0]) / np.linalg.norm([0.2, -0.1, 1.0])
    t1 = np.cross(n, [1.0, 0.0, 0.0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    H = _dense(oc.compute_hessian(P, project=False))
    for t in (t1, t2):
        assert np.abs(H @ np.tile(t, len(P))).max() <= 1e-10 * np.abs(H).max()


# ---------------------------------------------------------------------------
# 4. Purity
# ---------------------------------------------------------------------------


def test_exact_hessian_is_pure_surface_with_friction() -> None:
    sc, x, _ = _surface_case(1.0, "smooth")
    x0 = x.copy()
    pt0, ee0 = sc._pt.copy(), sc._ee.copy()
    terms0 = [
        (t.rows.copy(), t.weights.copy(), t.projector.copy(), t.normal_force.copy(), t.anchor.copy())
        for t in sc.friction.terms
    ]
    E0, g0 = sc.compute_energy(x), sc.compute_gradient(x)
    H1 = _dense(sc.compute_hessian(x, project=False))
    K1 = _dense(sc.compute_hessian(x, project=True))
    H2 = _dense(sc.compute_hessian(x, project=False))
    sc.compute_hessian(x + 1e-3, project=False)
    H3 = _dense(sc.compute_hessian(x, project=False))
    K2 = _dense(sc.compute_hessian(x, project=True))
    np.testing.assert_array_equal(H1, H2)
    np.testing.assert_array_equal(H1, H3)
    np.testing.assert_array_equal(K1, K2)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(sc._pt, pt0)
    np.testing.assert_array_equal(sc._ee, ee0)
    assert sc.compute_energy(x) == E0
    np.testing.assert_array_equal(sc.compute_gradient(x), g0)
    for t, (r, w, p, lam, a) in zip(sc.friction.terms, terms0, strict=True):
        np.testing.assert_array_equal(t.rows, r)
        np.testing.assert_array_equal(t.weights, w)
        np.testing.assert_array_equal(t.projector, p)
        np.testing.assert_array_equal(t.normal_force, lam)
        np.testing.assert_array_equal(t.anchor, a)


def test_exact_hessian_is_pure_obstacle_with_friction() -> None:
    oc, _, x, _, _ = _obstacle_case("sphere", "smooth")
    cand = [c.copy() for c in oc._candidates]
    lam0 = [t.normal_force.copy() for t in oc.friction.terms]
    H1 = _dense(oc.compute_hessian(x, project=False))
    oc.compute_hessian(x, project=True)
    H2 = _dense(oc.compute_hessian(x, project=False))
    np.testing.assert_array_equal(H1, H2)
    for a, b in zip(cand, oc._candidates, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, t in zip(lam0, oc.friction.terms, strict=True):
        np.testing.assert_array_equal(a, t.normal_force)


# ---------------------------------------------------------------------------
# 5. Solver: small cantilever sagging onto a deformable floor (0801 mechanism)
# ---------------------------------------------------------------------------


def _cantilever_on_floor():  # noqa: ANN202
    """NeoHookean cantilever 3 × 0.5 × 0.25 (6×1×1 cells, E = 1e3) clamped at x = 0, 0.02 above a
    deformable floor slab 3 × 1 × 0.25 (6×2×1 cells, bottom fixed); d̂ ≈ 0.051, so the beam starts
    inside d̂. Downward load −1 per beam node (scaled by the caller), barrier SurfaceContact."""
    floor = neohookean_block((6, 2, 1), size=(3.0, 1.0, 0.25), origin=(0.0, 0.0, -0.25))
    beam = neohookean_block((6, 1, 1), size=(3.0, 0.5, 0.25), origin=(0.0, 0.25, 0.02))
    body = MultiBodySystem([floor, beam])
    nf = floor.mesh.n_nodes
    s1 = ContactSurface.from_domain(floor, body_index=0)
    s2 = ContactSurface.from_domain(beam, body_index=1, dof_offset=floor.n_dofs, node_offset=nf)
    sc = SurfaceContact([s1, s2], self_contact=False, youngs_modulus=1.0e3, n_dofs=body.n_dofs)
    Xf, Xb = floor.mesh.nodes, beam.mesh.nodes
    bottom = np.flatnonzero(np.isclose(Xf[:, 2], Xf[:, 2].min()))
    clamp = nf + np.flatnonzero(np.isclose(Xb[:, 0], 0.0))
    fixed = np.sort(np.concatenate([(3 * v[:, None] + np.arange(3)).ravel() for v in (bottom, clamp)]))
    free = np.setdiff1d(np.arange(body.n_dofs), fixed)
    beam_nodes = nf + np.arange(beam.mesh.n_nodes)
    f = np.zeros(body.n_dofs)
    f[3 * beam_nodes + 2] = -1.0 / len(beam_nodes)
    return body, sc, free, fixed, f


def _load_steps(exact: bool, load: float, n_steps: int, total_steps: int = 8, **settings):  # noqa: ANN003, ANN202
    body, sc, free, fixed, f = _cantilever_on_floor()
    solver = IncrementalPotentialSolver(
        settings=NewtonSettings(exact_contact_hessian=exact, max_iterations=60, **settings)
    )
    u = np.zeros(body.n_dofs)
    results = []
    for k in range(1, n_steps + 1):
        pot = IncrementalPotential(body, [sc], linear_term=load * k / total_steps * f)
        r = solver.solve(pot, u, free, fixed, np.zeros(len(fixed)))
        results.append(r)
        if not r.converged:
            break
        u = r.u
    return results, body, sc, free, fixed, f


def test_exact_first_needs_fewer_iterations_than_projected() -> None:
    """Load 20 in 8 steps, first 4 steps. Measured iterations per step: exact-first [12, 6, 4, 4]
    (one 'projected' iteration, at the start of step 2, where the full exact step was rejected),
    projected-only [20, 10, 16, 21] (and 25, 28, 32, 35 for steps 5–8)."""
    exact, *_ = _load_steps(True, 20.0, 4)
    proj, *_ = _load_steps(False, 20.0, 4)
    assert all(r.converged for r in exact) and all(r.converged for r in proj)
    it_e = [r.iterations for r in exact]
    it_p = [r.iterations for r in proj]
    assert sum(it_e) <= 0.6 * sum(it_p), (it_e, it_p)
    assert all(e <= p for e, p in zip(it_e[1:], it_p[1:], strict=True)), (it_e, it_p)
    history = [h for r in exact for h in r.hessian_history]
    assert history.count("exact") >= 0.85 * len(history), history
    for r in exact:
        # One linear solve per iteration (the converged one included: contact gives a length scale).
        assert len(r.hessian_history) == r.iterations == len(r.step_history) + 1
    for r in proj:
        assert set(r.hessian_history) == {"projected"}


def test_exact_first_converges_quadratically_and_to_the_same_minimum() -> None:
    """Step 1 (load 2.5) to ‖g‖ ≤ 1e-12 scale with both matrices. Measured: exact-first 16
    iterations, projected-only 38; ‖u_E − u_P‖/‖u_E‖ = 5e-12. Exact-first, step 4 from the
    step-3 state: residuals 1, 1.7e-1, 1.3e-3, 1.0e-7 (order 1.9), full steps; then roundoff."""
    tight = dict(residual_tolerance=1e-12, displacement_tolerance=1e-12)
    (rE,), body, sc, free, fixed, f = _load_steps(True, 20.0, 1, **tight)
    (rP,), *_ = _load_steps(False, 20.0, 1, **tight)
    assert rE.converged and rP.converged
    assert np.linalg.norm(rE.u - rP.u) <= 1e-8 * np.linalg.norm(rE.u)
    # Stable equilibrium: the exact Newton matrix at the solution is positive definite on the free DOFs
    # (so exact-first did not stop at a saddle; measured λ_min = 0.137, λ_max = 9.6e3).
    pot = IncrementalPotential(body, [sc], linear_term=20.0 / 8 * f)
    x = pot.set_state(rE.u).copy()
    sc.update_candidates(x)
    K = pot.compute_hessian(rE.u, project=False)[free][:, free].toarray()
    assert np.linalg.eigvalsh(K).min() > 0.0
    # Quadratic convergence on a later step.
    results, *_ = _load_steps(True, 20.0, 4, **tight)
    r = results[-1]
    assert r.converged
    # Measured history 'eeepee': the full exact step is rejected once at the roundoff level (Π no
    # longer resolvable), after the quadratic phase.
    assert r.hessian_history[:3] == ["exact"] * 3
    e = np.array(r.residual_history) / r.residual_history[0]
    e = e[e > 1e-9]
    assert len(e) >= 4
    e1, e2, e3 = e[-3:]
    order = np.log(e3 / e2) / np.log(e2 / e1)
    assert order > 1.6, f"order {order:.2f}, residuals {e}"


def test_projected_newton_rate_is_explained_by_lost_negative_curvature() -> None:
    """Mechanism (docs/12 §7.2 step 1). From the step-3 state, 12 projected-only iterations of step 4:
    the asymptotic residual ratio is constant (measured 0.7345, full steps α = 1). Along the projected
    direction d the exact contact curvature is negative (measured −3.79e-13, FD −3.81e-13) while the
    projected one is positive (+7.4e-11); the total curvature ratio dᵀK_P d / dᵀ∇²Π d = 3.76 predicts
    the linear rate 1 − 1/3.76 = 0.734 of a Newton method with a too-stiff matrix."""
    results, body, sc, free, fixed, f = _load_steps(True, 20.0, 3)
    u = results[-1].u
    pot = IncrementalPotential(body, [sc], linear_term=20.0 * 4 / 8 * f)
    r = IncrementalPotentialSolver(settings=NewtonSettings(exact_contact_hessian=False, max_iterations=12)).solve(
        pot, u, free, fixed, np.zeros(len(fixed))
    )
    assert all(a == 1.0 for a in r.step_history)
    rate = r.residual_history[-1] / r.residual_history[-2]
    u = r.u
    x = pot.set_state(u).copy()
    sc.update_candidates(x)
    g, _ = pot.compute_gradient(u)
    KE, KP = pot.compute_hessian(u, project=False), pot.compute_hessian(u, project=True)
    d = np.zeros_like(u)
    d[free] = spspla.spsolve(KP[free][:, free].tocsc(), -g[free])
    eps = 1e-6
    xp = pot.set_state(u + eps * d).copy()
    xm = pot.set_state(u - eps * d).copy()
    gp, _ = pot.compute_gradient(u + eps * d)
    gm, _ = pot.compute_gradient(u - eps * d)
    pot.set_state(u)
    dx = (xp - xm).ravel() / (2 * eps)
    c_fd = dx @ (sc.compute_gradient(xp) - sc.compute_gradient(xm)) / (2 * eps)
    c_exact = dx @ _dense(sc.compute_hessian(x, project=False)) @ dx
    c_proj = dx @ _dense(sc.compute_hessian(x, project=True)) @ dx
    assert c_fd < 0.0 < c_proj
    assert c_exact == pytest.approx(c_fd, rel=1e-2)
    total_fd = d @ (gp - gm) / (2 * eps)
    assert d @ KE @ d == pytest.approx(total_fd, rel=1e-3)
    ratio = (d @ KP @ d) / total_fd
    assert ratio > 2.0
    assert rate == pytest.approx(1.0 - 1.0 / ratio, rel=0.05), (rate, ratio)


def test_fallback_to_projected_on_non_descent_physical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load 50, 5 of 8 steps: at step 5 the exact matrix is rejected in many iterations (measured
    before the full-step trust test was added: 17 non-descent exact directions; projected-only
    Newton fails this step after 60 iterations). Each rejection is checked independently:
    - ``_solve_exact`` → None only if K_ff d = rhs solved here gives g_fᵀd ≥ 0 or a non-finite d;
    - otherwise the full exact step α₀ was not accepted (``_line_search(full_step_only=True)`` → None);
    the number of 'projected' entries equals the number of rejections, and every step converges."""
    rejected_solve: list[bool] = []
    rejected_step: list[bool] = []
    original_exact = IncrementalPotentialSolver._solve_exact
    original_search = IncrementalPotentialSolver._line_search

    def spy_exact(self, K_ff, rhs, g_f):  # noqa: ANN001, ANN202
        d = original_exact(self, K_ff, rhs, g_f)
        with np.errstate(all="ignore"):
            d_ref = spspla.spsolve(K_ff.tocsc(), rhs)
        non_descent = (not np.all(np.isfinite(d_ref))) or float(g_f @ d_ref) >= 0.0
        assert (d is None) == non_descent
        rejected_solve.append(d is None)
        return d

    def spy_search(self, *args, full_step_only=False):  # noqa: ANN001, ANN002, ANN202
        alpha = original_search(self, *args, full_step_only=full_step_only)
        if full_step_only:
            rejected_step.append(alpha is None)
        return alpha

    monkeypatch.setattr(IncrementalPotentialSolver, "_solve_exact", spy_exact)
    monkeypatch.setattr(IncrementalPotentialSolver, "_line_search", spy_search)
    results, *_ = _load_steps(True, 50.0, 5)
    assert all(r.converged for r in results), [r.reason for r in results]
    history = [h for r in results for h in r.hessian_history]
    assert history.count("projected") == sum(rejected_solve) + sum(rejected_step)
    assert history.count("projected") > 0 and history.count("exact") > 0
    assert len(rejected_solve) == len(history)  # every non-predictor solve tried the exact matrix first


def test_rejected_full_exact_step_is_redone_with_projected_matrix() -> None:
    """If the 'exact' matrix is a descent matrix but 10⁴ times too soft (direction 10⁴× too long), the
    full CCD-limited step fails the acceptance test, the iteration is redone with the projected
    matrix, recorded as 'projected', and the solve converges to the projected-only solution.

    Tolerance 1e-10 (measured: exact-first 8 iterations 'pppppppe', projected-only 7). At 1e-12 the
    run does not converge in 50 iterations: at roundoff (‖g_f‖ ≈ 1e-16 ‖g_0‖) the 10⁴× too long
    direction passes Armijo (slope ≈ 0, Π unresolvable), ‖g_f‖ grows to 1e-12 and the displacement
    criterion never holds, so 'exact' / 'projected' alternate. A deliberately wrong matrix, but it
    shows that the full-step trust test cannot reject a bad exact matrix at the roundoff level."""

    def soft(pot, u):  # noqa: ANN001, ANN202
        return 1e-4 * IncrementalPotential.compute_hessian(pot, u, project=True)

    out = {}
    for exact in (True, False):
        dom, contacts, mgr, f = _plane_force_problem()
        pot = _SpyPotential(dom, contacts, linear_term=f, exact_override=soft)
        solver = IncrementalPotentialSolver(
            settings=NewtonSettings(exact_contact_hessian=exact, residual_tolerance=1e-10, displacement_tolerance=1e-10)
        )
        r = solver.solve(pot, np.zeros(dom.n_dofs), mgr.free_dofs, mgr.prescribed_dofs, mgr.prescribed_values)
        assert r.converged, r.reason
        out[exact] = r
    rE, rP = out[True], out[False]
    assert "projected" in rE.hessian_history
    np.testing.assert_allclose(rE.u, rP.u, rtol=0.0, atol=1e-8 * np.abs(rP.u).max())


def test_rejected_full_exact_step_is_replaced_by_projected_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trust rule (newton.py module docstring, step 1), on the cantilever (load 50, 5 steps).
    For every exact direction whose full step was rejected, checked independently:
    - the full CCD-limited step does not satisfy Armijo with a resolvable margin:
      Π(u + α₀d) > Π(u) + c₁α₀ g_fᵀd_f − 1e-12|Π(u)|, α₀ = min(1, min_c compute_max_step);
    - the next line search starts from the same u with d_f = −K_proj,ff⁻¹ g_f (projected matrix
      solved here), and that step is accepted;
    - the iteration is recorded as 'projected'. Measured: 4 of 31 full exact steps rejected; with the
      17 non-descent exact solves, 21 of 53 iterations are 'projected'."""
    calls: list[dict] = []
    original = IncrementalPotentialSolver._line_search

    def spy(self, potential, u, d, free, g_f, r_norm, predictor, use_energy, full_step_only=False):  # noqa: ANN001, ANN202
        alpha = original(self, potential, u, d, free, g_f, r_norm, predictor, use_energy, full_step_only=full_step_only)
        calls.append(
            dict(pot=potential, u=u.copy(), d=d.copy(), free=free, g_f=g_f.copy(), full=full_step_only, alpha=alpha)
        )
        return alpha

    monkeypatch.setattr(IncrementalPotentialSolver, "_line_search", spy)
    results, *_ = _load_steps(True, 50.0, 5)
    assert all(r.converged for r in results)
    rejected = [i for i, c in enumerate(calls) if c["full"] and c["alpha"] is None]
    assert len(rejected) >= 2
    history = [h for r in results for h in r.hessian_history]
    # Each rejected exact step turns its iteration into 'projected' (non-descent exact solves add more).
    assert history.count("projected") >= len(rejected)
    for i in rejected:
        c, nxt = calls[i], calls[i + 1]
        pot, u, d, free, g_f = c["pot"], c["u"], c["d"], c["free"], c["g_f"]
        x0 = pot.set_state(u).copy()
        _, dx = pot.compute_nodal_motion(u, d)
        a0 = 1.0
        for ct in pot.contacts:
            ct.update_candidates(x0, dx)
            a0 = min(a0, ct.compute_max_step(x0, dx))
        P0 = pot.compute_energy(u)
        P1 = pot.compute_energy(u + a0 * d)
        assert P1 > P0 + 1e-4 * a0 * float(g_f @ d[free]) - 1e-12 * abs(P0), (P0, P1, a0)
        # Next call: same u, projected direction, normal backtracking, accepted.
        assert not nxt["full"] and nxt["alpha"] is not None
        np.testing.assert_array_equal(nxt["u"], u)
        pot.set_state(u)
        g, _ = pot.compute_gradient(u)
        Kp = pot.compute_hessian(u, project=True)[free][:, free].tocsc()
        d_ref = spspla.spsolve(Kp, -g[free])
        np.testing.assert_allclose(nxt["d"][free], d_ref, rtol=0.0, atol=1e-8 * np.abs(d_ref).max())
        assert float(g_f @ nxt["d"][free]) < 0.0


class _SpyPotential(IncrementalPotential):
    """Records the ``project`` flag of every Hessian request; optional replacement of the exact matrix."""

    def __init__(self, *args, exact_override=None, **kwargs) -> None:  # noqa: ANN001, ANN002, ANN003
        super().__init__(*args, **kwargs)
        self.flags: list[bool] = []
        self.exact_override = exact_override

    def compute_hessian(self, u: np.ndarray, project: bool = True) -> spsp.csr_matrix:
        self.flags.append(project)
        if not project and self.exact_override is not None:
            return self.exact_override(self, u)
        return super().compute_hessian(u, project=project)


def _plane_force_problem():  # noqa: ANN202
    dom, contacts, mgr, f, _ = scenario("plane_force_in_contact")
    return dom, contacts, mgr, f


@pytest.mark.parametrize(
    "override",
    ["negated_projected", "zero_matrix"],
    ids=["non_descent", "singular"],
)
def test_fallback_is_projected_newton_exactly(override: str) -> None:
    """If the 'exact' matrix is replaced by −K_proj (g_fᵀd = g_fᵀK⁻¹g_f > 0: never descent) or by
    the zero matrix (singular), every iteration must fall back, and the result must be the
    projected-only Newton result bit for bit."""

    def neg(pot, u):  # noqa: ANN001, ANN202
        return -IncrementalPotential.compute_hessian(pot, u, project=True)

    def zero(pot, u):  # noqa: ANN001, ANN202
        return spsp.csr_matrix((pot.domain.n_dofs, pot.domain.n_dofs))

    fn = {"negated_projected": neg, "zero_matrix": zero}[override]
    out = {}
    for exact in (True, False):
        dom, contacts, mgr, f = _plane_force_problem()
        pot = _SpyPotential(dom, contacts, linear_term=f, exact_override=fn)
        solver = IncrementalPotentialSolver(settings=NewtonSettings(exact_contact_hessian=exact))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SuperLU singular-matrix warning of the zero 'exact' matrix
            r = solver.solve(pot, np.zeros(dom.n_dofs), mgr.free_dofs, mgr.prescribed_dofs, mgr.prescribed_values)
        out[exact] = (r, pot.flags)
    rE, flagsE = out[True]
    rP, flagsP = out[False]
    assert rE.converged and rP.converged
    assert rE.hessian_history == ["projected"] * len(rE.hessian_history) and rE.hessian_history
    assert rE.hessian_history == rP.hessian_history
    np.testing.assert_array_equal(rE.u, rP.u)
    assert rE.residual_history == rP.residual_history
    assert all(flagsP)  # exact_contact_hessian=False never asks for the exact matrix
    assert not all(flagsE)


def test_solve_exact_unit_cases() -> None:
    """_solve_exact: descent → d; g_fᵀd ≥ 0 → None; singular → None; g_f = 0 → d (= 0)."""
    solver = IncrementalPotentialSolver()
    K = spsp.csc_matrix(np.diag([1.0, -1.0]))
    g = np.array([1.0, 0.1])  # d = −K⁻¹g = (−1, 0.1): gᵀd = −0.99 < 0
    d = solver._solve_exact(K, -g, g)
    np.testing.assert_allclose(d, [-1.0, 0.1])
    g = np.array([0.1, 1.0])  # d = (−0.1, 1): gᵀd = 0.99 > 0
    assert solver._solve_exact(K, -g, g) is None
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert solver._solve_exact(spsp.csc_matrix((2, 2)), -g, g) is None
    z = np.zeros(2)
    np.testing.assert_array_equal(solver._solve_exact(K, z, z), z)


def test_no_contact_uses_projected_path_and_identical_results() -> None:
    """Without contacts the flag has no effect: same iterates bit for bit, history all 'projected',
    no exact-Hessian request."""
    out = {}
    for exact in (True, False):
        dom = neohookean_block((2, 2, 2))
        X = dom.mesh.nodes
        top, bottom = top_bottom(X)
        fixed = np.sort((3 * bottom[:, None] + np.arange(3)).ravel())
        free = np.setdiff1d(np.arange(dom.n_dofs), fixed)
        f = np.zeros(dom.n_dofs)
        f[3 * top + 0] = 30.0 / len(top)
        f[3 * top + 2] = -40.0 / len(top)
        pot = _SpyPotential(dom, [], linear_term=f)
        r = IncrementalPotentialSolver(settings=NewtonSettings(exact_contact_hessian=exact)).solve(
            pot, np.zeros(dom.n_dofs), free, fixed, np.zeros(len(fixed))
        )
        out[exact] = (r, pot.flags)
    (rE, fE), (rP, fP) = out[True], out[False]
    assert rE.converged and rP.converged and rE.iterations >= 3
    np.testing.assert_array_equal(rE.u, rP.u)
    assert rE.residual_history == rP.residual_history
    assert rE.hessian_history == rP.hessian_history == ["projected"] * len(rE.step_history)
    assert all(fE) and all(fP)


def test_predictor_iterations_use_projected_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Displacement control (plane_displacement: top pushed down 0.25/3 from u = 0): iterations with
    prescribed increments still to apply are solved with project=True only; the following
    equilibrium iterations try the exact matrix first."""
    recorder = LineSearchRecorder().install(monkeypatch)
    dom, contacts, mgr, _, n_steps = scenario("plane_displacement")
    pot = _SpyPotential(dom, contacts)
    solver = IncrementalPotentialSolver(settings=NewtonSettings())
    r = solver.solve(pot, np.zeros(dom.n_dofs), mgr.free_dofs, mgr.prescribed_dofs, mgr.prescribed_values / n_steps)
    assert r.converged, r.reason
    predictor = [rec.predictor for rec in recorder.records]
    assert any(predictor) and not all(predictor)
    # Accepted line searches and solved iterations correspond 1:1 (the last solve converged).
    assert len(r.hessian_history) == len(predictor) + 1
    for kind, pred in zip(r.hessian_history, predictor, strict=False):
        if pred:
            assert kind == "projected"
    assert r.hessian_history[len(predictor)] in ("exact", "projected")
    assert "exact" in r.hessian_history[predictor.index(False) :]
    # Every predictor iteration asked for a projected matrix after the (exact) first assembly.
    assert pot.flags.count(True) >= sum(predictor)


def test_frictional_lagged_solve_same_solution() -> None:
    """Block on a plane with friction μ = 0.5 under a tangential load: both Newton matrices give the
    same lagged solution (friction Hessian exact vs per-term clamped)."""
    sols = {}
    for exact in (True, False):
        dom, oc, _, free, fixed, f = _lag_problem()
        pot = IncrementalPotential(dom, [oc], linear_term=f)
        solver = IncrementalPotentialSolver(
            settings=NewtonSettings(exact_contact_hessian=exact, residual_tolerance=1e-11, displacement_tolerance=1e-11)
        )
        r = solver.solve_lagged(pot, np.zeros(dom.n_dofs), free, fixed, np.zeros(len(fixed)), max_lag_iterations=8)
        assert r.converged, r.reason
        sols[exact] = (r.u, r.friction_lag_converged)
    assert sols[True][1] == sols[False][1]
    np.testing.assert_allclose(sols[True][0], sols[False][0], rtol=0.0, atol=1e-7 * np.abs(sols[False][0]).max())


def test_solve_lagged_reports_hessian_history() -> None:
    """NewtonResult.hessian_history is documented per solved iteration; the analyses call
    ``solve_lagged`` (nonlinear_static.py, nonlinear_dynamic.py, quasi_static.py), so the history
    must survive the lagging wrapper."""
    body, sc, free, fixed, f = _cantilever_on_floor()
    pot = IncrementalPotential(body, [sc], linear_term=20.0 / 8 * f)
    solver = IncrementalPotentialSolver()
    r = solver.solve_lagged(pot, np.zeros(body.n_dofs), free, fixed, np.zeros(len(fixed)))
    assert r.converged
    assert len(r.hessian_history) == r.iterations, r.hessian_history


def test_static_analysis_newton_history_reports_hessian_kind() -> None:
    dom, contacts, mgr, f, _ = scenario("plane_force_in_contact")
    res = NonlinearStaticAnalysis(dom).solve(
        mgr, f_ext=f, contact=contacts, n_steps=1, nr_iterations=40, verbose=False, save_history=False
    )
    assert res.converged
    (nr,) = res.newton_history
    assert len(nr.hessian_history) == nr.iterations and "exact" in nr.hessian_history, nr.hessian_history


def test_plane_obstacle_helper_is_plane() -> None:
    """Guard for the plane-symmetry test: obstacle normal used there matches the fixture."""
    oc, ob, phi, P = _obstacle_config("plane", "barrier")
    assert isinstance(ob, PlaneObstacle)
    n = np.array([0.2, -0.1, 1.0]) / np.linalg.norm([0.2, -0.1, 1.0])
    t = np.cross(n, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(phi(P + t), phi(P), atol=1e-12)
