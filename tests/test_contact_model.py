"""Phase 2 gate: assembled contact potentials (contract §1.3–1.5, §2.2–2.5, §5).

Independent references used here:
- ``ImprovedMaxReference`` (``_contact_reference``): the contract §1.3a energy
  E_c = κ/d̂² [α Σ_x (A_x/2) Ψ_s(x) + (1 − α) Σ_e (A_e/2) Ψ_w(e)] rebuilt by brute
  force over *all* primitives (no broad phase), one vertex / edge at a time,
  with independent distances, areas, interior edges/vertices, valences, closed
  stars and barrier, topological exclusion by global node row, d̂ = ρ_d h̄,
  κ = κ̂ E/d̂; checked for α = 1 (default) and α = 1/2;
- closed-form single-pair configurations (one PT pair, one EE pair) and
  closed-form obstacle energies (plane/sphere/capsule/cylinder SDFs);
- central finite differences of energy (gradient) and gradient (Hessian),
  compared with the *unprojected* Hessian (projection disabled by patching
  ``_Assembly.clamp_psd`` with the identity, tests only);
- conservation: every term is a function of pairwise distances only, so the
  forces must satisfy Σ f = 0 and Σ x × f = 0 exactly (up to roundoff);
- dimensional analysis: x → λx, E → μE gives E_c → μ λ³ E_c,
  ∇E_c → μ λ² ∇E_c, ∇²E_c → μ λ ∇²E_c.

Flat-contact uniformity, open boundaries, closed-star exclusion, continuity
and the concave-region error of the improved max approximator are tested in
``test_contact_improved_max.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from _contact_reference import (
    ImprovedMaxReference,
    barrier,
    grid_sheet,
    point_triangle_distance,
    rotation_matrix,
    segment_segment_distance,
    triangle_areas,
)
from scipy.spatial.transform import Rotation

import psierra.contact.model as model_module
from psierra.contact.model import ContactDiagnostics, ObstacleContact, SurfaceContact
from psierra.contact.obstacle import (
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
    PlaneObstacle,
    SphereObstacle,
)
from psierra.contact.surface import ContactSurface

FD_RTOL = 1e-6
E_REF = 2.5e3


# ---------------------------------------------------------------------------
# Independent reference energy
# ---------------------------------------------------------------------------


def _edges_of(F: np.ndarray) -> np.ndarray:
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def _areas(X: np.ndarray, F: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A = triangle_areas(X, F)
    Av = np.zeros(len(X))
    for k in range(3):
        np.add.at(Av, F[:, k], A / 3.0)
    lookup = {tuple(e): i for i, e in enumerate(E)}
    Ae = np.zeros(len(E))
    for f, a in zip(F, A):
        for i, j in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            Ae[lookup[(min(i, j), max(i, j))]] += a / 3.0
    return Av, Ae


class _Combined:
    """Brute-force view of several (X, F, node rows) surfaces: PT/EE distances and §1.3a energy."""

    def __init__(self, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        Xs, Fs, Es, rows, Avs, Aes, sv, sf, se = [], [], [], [], [], [], [], [], []
        off = 0
        for k, (X, F, r) in enumerate(parts):
            E = _edges_of(F)
            Av, Ae = _areas(X, F, E)
            Xs.append(X)
            Fs.append(F + off)
            Es.append(E + off)
            rows.append(np.asarray(r))
            Avs.append(Av)
            Aes.append(Ae)
            sv.append(np.full(len(X), k))
            sf.append(np.full(len(F), k))
            se.append(np.full(len(E), k))
            off += len(X)
        self.X, self.F, self.E = np.vstack(Xs), np.vstack(Fs), np.vstack(Es)
        self.rows = np.concatenate(rows)
        self.Av, self.Ae = np.concatenate(Avs), np.concatenate(Aes)
        self.sv, self.sf, self.se = np.concatenate(sv), np.concatenate(sf), np.concatenate(se)
        self.hbar = float(np.mean(np.linalg.norm(self.X[self.E[:, 1]] - self.X[self.E[:, 0]], axis=1)))
        self.improved = ImprovedMaxReference(parts)

    def pairs(self, self_contact: bool) -> tuple[np.ndarray, np.ndarray]:
        r = self.rows
        v, f = np.meshgrid(np.arange(len(self.X)), np.arange(len(self.F)), indexing="ij")
        v, f = v.ravel(), f.ravel()
        keep = np.all(r[self.F[f]] != r[v][:, None], axis=1)
        if not self_contact:
            keep &= self.sv[v] != self.sf[f]
        i, j = np.triu_indices(len(self.E), k=1)
        ri, rj = r[self.E[i]], r[self.E[j]]
        keep_e = np.all(ri[:, :, None] != rj[:, None, :], axis=(1, 2))
        if not self_contact:
            keep_e &= self.se[i] != self.se[j]
        return np.column_stack([v[keep], f[keep]]), np.column_stack([i[keep_e], j[keep_e]])

    def distances(self, x: np.ndarray, self_contact: bool):
        y = x[self.rows]
        pt, ee = self.pairs(self_contact)
        dpt = point_triangle_distance(
            y[pt[:, 0]], y[self.F[pt[:, 1], 0]], y[self.F[pt[:, 1], 1]], y[self.F[pt[:, 1], 2]]
        )
        ea, eb = self.E[ee[:, 0]], self.E[ee[:, 1]]
        dee = segment_segment_distance(y[ea[:, 0]], y[ea[:, 1]], y[eb[:, 0]], y[eb[:, 1]])
        return pt, dpt, ee, dee

    def energy(self, x: np.ndarray, self_contact: bool, alpha: float, rho: float, kappa_hat: float, E: float) -> float:
        """Contract §1.3a energy (improved max approximator), brute force."""
        return self.improved.energy(x, self_contact, alpha, rho, kappa_hat, E)


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------


def _two_body_patch(kind: str, seed: int = 0):
    """Lower 4x4 sheet (h = 1) and an upper sheet / pyramid above it, in near contact."""
    rng = np.random.default_rng(seed)
    XL, FL = grid_sheet(4, 4, 1.0)
    if kind in ("near_vertex", "near_edge"):
        # Wavy lower sheet (so vertex and edge branches carry lateral forces) and an upper grid
        # whose vertices sit 0.03-0.05 laterally from lower vertices (near_vertex) or from lower
        # edge midpoints (near_edge): point-point and point-edge correction terms are active.
        XL[:, 2] += 0.02 * rng.standard_normal(len(XL))
        XU, FU = grid_sheet(3, 3, 1.0)
        FU = FU[:, [0, 2, 1]]
        XU = XU + ([0.04, 0.03, 0.0] if kind == "near_vertex" else [0.5, 0.03, 0.0])
        XU[:, 2] += 0.1 + 0.02 * rng.uniform(-1, 1, len(XU))
    else:
        if kind != "aligned":
            XL[:, 2] += 0.01 * rng.standard_normal(len(XL))
            XL[:, :2] += 0.05 * rng.standard_normal((len(XL), 2))
        XU, FU = _upper_patch(kind, rng)
    rows_l = np.arange(len(XL))
    rows_u = len(XL) + np.arange(len(XU))
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=rows_l)
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=rows_u, body_index=1)
    x = np.vstack([XL, XU])
    ref = _Combined([(XL, FL, rows_l), (XU, FU, rows_u)])
    return [sl, su], x, ref


def _upper_patch(kind: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if kind == "vertex_dominated":
        # Downward pyramid (open, 4 faces), apex closest to the lower sheet.
        XU = np.array([[1.7, 1.6, 0.06], [1.0, 1.0, 1.0], [2.5, 1.0, 1.0], [2.5, 2.4, 1.0], [1.0, 2.4, 1.0]])
        FU = np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4]])
    else:
        XU, FU = grid_sheet(3, 3, 1.0)
        FU = FU[:, [0, 2, 1]]  # facing down
        theta = {"rotated": 0.4, "aligned": 0.0, "near_parallel": 0.01, "partial_overlap": 0.3, "edge_dominated": 0.2}[
            kind
        ]
        R = rotation_matrix([0, 0, 1], theta)
        XU = XU @ R.T
        shift = {"partial_overlap": [2.8, 0.4, 0.0]}.get(kind, [0.3, 0.2, 0.0])
        XU = XU + shift
        if kind == "edge_dominated":
            # Tilt about the sheet's lower x-edge, away from the lower sheet: only its first
            # row of vertices/edges is near. (A tilt of -0.5 pushed 12 vertices through the
            # lower sheet, an intersecting state the barrier cannot represent.)
            T = rotation_matrix([1, 0, 0], 0.5)
            y0 = XU[:, 1].min()
            XU = (XU - [0, y0, 0]) @ T.T + [0, y0, 0]
        XU[:, 2] += 0.12
        if kind != "aligned":
            XU[:, 2] += 0.04 * rng.uniform(-1, 1, len(XU))
    return XU, FU


def _self_contact_patch(seed: int = 0):
    """One open strip folded into a U: bottom layer at z = 0, top layer at z = 0.3, fold row between."""
    rng = np.random.default_rng(seed)
    nx, ny = 4, 3
    bottom = np.array([[i, j, 0.0] for i in range(nx + 1) for j in range(ny + 1)], dtype=float)
    top = np.array([[i + 0.45, j + 0.3, 0.3] for i in range(nx + 1) for j in range(ny + 1)], dtype=float)
    top[:, 2] += 0.03 * rng.uniform(-1, 1, len(top))
    bottom[:, 2] += 0.01 * rng.uniform(-1, 1, len(bottom))
    X = np.vstack([bottom, top])
    nb = len(bottom)
    idx_b = np.arange(nb).reshape(nx + 1, ny + 1)
    idx_t = nb + np.arange(len(top)).reshape(nx + 1, ny + 1)
    F = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx_b[i, j], idx_b[i + 1, j], idx_b[i + 1, j + 1], idx_b[i, j + 1]
            F += [[a, b, c], [a, c, d]]
            a, b, c, d = idx_t[i, j], idx_t[i + 1, j], idx_t[i + 1, j + 1], idx_t[i, j + 1]
            F += [[a, c, b], [a, d, c]]  # reversed: the strip is folded
    # Fold at x = max: connect bottom column nx with top column nx (consistent with both windings).
    for j in range(ny):
        a, b = idx_b[nx, j], idx_b[nx, j + 1]
        c, d = idx_t[nx, j], idx_t[nx, j + 1]
        F += [[a, d, b], [a, c, d]]
    F = np.array(F)
    s = ContactSurface.from_arrays(X, F)
    ref = _Combined([(X, F, np.arange(len(X)))])
    return [s], X.copy(), ref


def _surface_contact(surfaces, x, *, self_contact: bool, rho: float = 0.3, **kw) -> SurfaceContact:
    sc = SurfaceContact(
        surfaces, self_contact=self_contact, youngs_modulus=E_REF, n_dofs=3 * len(x), dhat_ratio=rho, **kw
    )
    sc.update_candidates(x)
    return sc


TWO_BODY = [
    "rotated",
    "aligned",
    "near_parallel",
    "partial_overlap",
    "edge_dominated",
    "vertex_dominated",
    "near_vertex",
    "near_edge",
]
ALPHAS = [1.0, 0.5]  # point_fraction: default (Ψ_s only) and the blend of Li et al. (2023)


def _patch(name: str):
    if name == "self_contact":
        surfaces, x, ref = _self_contact_patch()
        return surfaces, x, ref, True
    surfaces, x, ref = _two_body_patch(name)
    return surfaces, x, ref, False


# ---------------------------------------------------------------------------
# Finite differences
# ---------------------------------------------------------------------------


def _fd_gradient(f, x: np.ndarray, eps: float) -> np.ndarray:
    g = np.zeros(x.size)
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += eps
        xm.flat[k] -= eps
        g[k] = (f(xp) - f(xm)) / (2.0 * eps)
    return g


def _fd_hessian(grad, x: np.ndarray, eps: float) -> np.ndarray:
    H = np.zeros((x.size, x.size))
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += eps
        xm.flat[k] -= eps
        H[:, k] = (grad(xp) - grad(xm)) / (2.0 * eps)
    return H


def _unprojected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_module._Assembly, "clamp_psd", staticmethod(lambda H: H))


# ---------------------------------------------------------------------------
# SurfaceContact: energy reference, FD, momentum, PSD, purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", TWO_BODY + ["self_contact"])
def test_surface_energy_matches_brute_force_reference(name: str, alpha: float) -> None:
    """Contract §1.3a energy over the broad-phase candidates = brute force over all primitives."""
    surfaces, x, ref, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    E_ref = ref.energy(x, self_contact, alpha, 0.3, 1.0, E_REF)
    assert E_ref > 0.0, "patch must be in contact"
    assert sc.compute_energy(x) == pytest.approx(E_ref, rel=1e-10)
    # The correction terms are present: the improved approximator differs from the PT sum.
    terms = ref.improved.terms(x, self_contact, alpha, sc.activation_distance)
    kinds = {k for k, _ in terms}
    assert "PT" in kinds
    if alpha < 1.0:
        assert "EE" in kinds
    # d̂ = ρ_d h̄ over all surfaces, κ = κ̂ E/d̂.
    assert sc.activation_distance == pytest.approx(0.3 * ref.hbar, rel=1e-14)
    assert sc.stiffness == pytest.approx(E_REF / (0.3 * ref.hbar), rel=1e-14)


_PARALLEL_EDGE_KINK = pytest.mark.xfail(
    strict=True,
    reason=(
        "Formulation property at α < 1 (contract §1.3a decision, no edge-edge mollifier): the 'aligned' patch "
        "has exactly parallel, overlapping edge pairs, where the edge-edge squared distance has a kink. FD "
        "gradient rel. error 3.3e-2; at DOF 92 the one-sided derivatives are -42814 / -47689 for steps 1e-5 "
        "and 1e-7 alike, so it is not FD noise. See test_contact_improved_max::"
        "test_parallel_edge_pair_energy_is_differentiable_for_blend."
    ),
)
_FD_CASES = [
    pytest.param(name, alpha, marks=_PARALLEL_EDGE_KINK) if (name == "aligned" and alpha < 1.0) else (name, alpha)
    for name in TWO_BODY + ["self_contact"]
    for alpha in ALPHAS
]


@pytest.mark.parametrize(("name", "alpha"), _FD_CASES)
def test_surface_gradient_and_hessian_match_finite_differences(
    name: str, alpha: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    surfaces, x, _, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    eps = 1e-7
    g = sc.compute_gradient(x)
    g_fd = _fd_gradient(sc.compute_energy, x, eps)
    assert np.linalg.norm(g) > 0.0
    err_g = np.linalg.norm(g - g_fd) / np.linalg.norm(g)
    assert err_g < FD_RTOL, f"gradient rel. error {err_g:.2e}"

    _unprojected(monkeypatch)
    H = sc.compute_hessian(x).toarray()
    # Columns of 14 random loaded nodes (FD of all 120+ columns is slow); unloaded nodes have
    # identically zero Hessian columns, which is checked exactly.
    loaded = np.flatnonzero(np.linalg.norm(g.reshape(-1, 3), axis=1) > 0)
    unloaded = np.setdiff1d(np.arange(len(x)), loaded)
    assert np.all(H[:, (3 * unloaded[:, None] + np.arange(3)).ravel()] == 0.0)
    nodes = np.random.default_rng(0).choice(loaded, size=min(14, len(loaded)), replace=False)
    cols = (3 * nodes[:, None] + np.arange(3)).ravel()
    H_fd = np.zeros((x.size, len(cols)))
    for k, c in enumerate(cols):
        xp, xm = x.copy(), x.copy()
        xp.flat[c] += eps
        xm.flat[c] -= eps
        H_fd[:, k] = (sc.compute_gradient(xp) - sc.compute_gradient(xm)) / (2.0 * eps)
    err_h = np.linalg.norm(H[:, cols] - H_fd) / np.linalg.norm(H[:, cols])
    assert err_h < FD_RTOL, f"Hessian rel. error {err_h:.2e}"


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", TWO_BODY + ["self_contact"])
def test_projection_only_removes_negative_directions(name: str, alpha: float, monkeypatch: pytest.MonkeyPatch) -> None:
    surfaces, x, _, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    Hp = sc.compute_hessian(x).toarray()
    with monkeypatch.context() as m:
        m.setattr(model_module._Assembly, "clamp_psd", staticmethod(lambda H: H))
        Hr = sc.compute_hessian(x).toarray()
    scale = np.linalg.norm(Hr, 2)
    np.testing.assert_allclose(Hp, Hp.T, atol=1e-13 * scale)
    # PSD gate: no eigenvalue below -1e-10 ||H||.
    assert np.linalg.eigvalsh(Hp).min() >= -1e-10 * np.linalg.norm(Hp, 2)
    # Hp - Hr = Σ_k (negative part of pair k) is PSD: projection only adds.
    assert np.linalg.eigvalsh(Hp - Hr).min() >= -1e-10 * scale
    # Projection is not a no-op on these patches only if Hr is indefinite.
    if np.linalg.eigvalsh(Hr).min() >= 0.0:
        np.testing.assert_allclose(Hp, Hr, atol=1e-10 * scale)


def test_project_psd_kernel() -> None:
    rng = np.random.default_rng(0)
    A = rng.standard_normal((20, 12, 12))
    H = A + np.swapaxes(A, 1, 2)
    P = model_module._Assembly.clamp_psd(H)
    w, V = np.linalg.eigh(H)
    expected = np.einsum("nij,nj,nkj->nik", V, np.maximum(w, 0.0), V)
    np.testing.assert_allclose(P, expected, atol=1e-12)
    np.testing.assert_allclose(model_module._Assembly.clamp_psd(P), P, atol=1e-11)  # idempotent
    S = np.einsum("nij,nkj->nik", A, A)  # already PSD: unchanged
    np.testing.assert_allclose(model_module._Assembly.clamp_psd(S), S, atol=1e-11)


def _momentum(g: np.ndarray, x: np.ndarray, origin: np.ndarray) -> tuple[float, float]:
    f = -g.reshape(-1, 3)
    r = x - origin
    lin = np.linalg.norm(f.sum(axis=0)) / np.abs(f).sum()
    ang = np.linalg.norm(np.cross(r, f).sum(axis=0)) / (np.linalg.norm(r, axis=1) * np.linalg.norm(f, axis=1)).sum()
    return float(lin), float(ang)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", TWO_BODY + ["self_contact"])
@pytest.mark.parametrize("origin", [(0.0, 0.0, 0.0), (37.0, -12.0, 5.0)])
def test_surface_forces_conserve_linear_and_angular_momentum(name: str, origin: tuple, alpha: float) -> None:
    surfaces, x, _, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    g = sc.compute_gradient(x)
    assert np.abs(g).max() > 0.0
    lin, ang = _momentum(g, x, np.asarray(origin))
    assert lin < 1e-10, f"|Σf|/Σ|f| = {lin:.2e}"
    assert ang < 1e-10, f"|Σ x×f| / Σ|x||f| = {ang:.2e}"


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "near_vertex"])
def test_momentum_balance_under_large_rigid_motion(name: str, alpha: float) -> None:
    """Rigidly rotated and translated patch: still balanced, same energy (distance invariance)."""
    surfaces, x, ref, _ = _patch(name)
    R = rotation_matrix([0.3, -0.5, 0.8], 1.9)
    t = np.array([100.0, -40.0, 7.0])
    y = x @ R.T + t
    sc = _surface_contact(surfaces, x, self_contact=False, point_fraction=alpha)
    E0 = sc.compute_energy(x)
    sc.update_candidates(y)
    assert sc.compute_energy(y) == pytest.approx(E0, rel=1e-9)
    lin, ang = _momentum(sc.compute_gradient(y), y, y.mean(axis=0))
    assert lin < 1e-10 and ang < 1e-10
    # Gradient rotates with the body.
    sc0 = _surface_contact(surfaces, x, self_contact=False, point_fraction=alpha)
    np.testing.assert_allclose(
        sc.compute_gradient(y).reshape(-1, 3),
        sc0.compute_gradient(x).reshape(-1, 3) @ R.T,
        atol=1e-8 * np.abs(sc0.compute_gradient(x)).max(),
    )


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "near_vertex", "self_contact"])
def test_compute_methods_are_pure(name: str, alpha: float) -> None:
    surfaces, x, _, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    x0 = x.copy()
    dx = 0.05 * np.random.default_rng(1).standard_normal(x.shape)
    pt0, ee0 = sc._pt.copy(), sc._ee.copy()
    terms0 = [(v.copy(), w.copy()) for v, w, _ in sc._term_vertices()]
    first = (
        sc.compute_energy(x),
        sc.compute_gradient(x),
        sc.compute_hessian(x).toarray(),
        sc.compute_max_step(x, dx),
        sc.compute_min_distance(x),
        sc.compute_diagnostics(x),
    )
    second = (
        sc.compute_energy(x),
        sc.compute_gradient(x),
        sc.compute_hessian(x).toarray(),
        sc.compute_max_step(x, dx),
        sc.compute_min_distance(x),
        sc.compute_diagnostics(x),
    )
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    assert first[3] == second[3] and first[4] == second[4]
    assert first[5] == second[5]
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(sc._pt, pt0)
    np.testing.assert_array_equal(sc._ee, ee0)
    for (v0, w0), (v1, w1, _) in zip(terms0, sc._term_vertices()):
        np.testing.assert_array_equal(v0, v1)
        np.testing.assert_array_equal(w0, w1)
    # Evaluating at another state and coming back changes nothing either.
    sc.compute_hessian(x + 0.01 * dx)
    assert sc.compute_energy(x) == first[0]
    np.testing.assert_array_equal(sc.compute_gradient(x), first[1])
    # update_lagged_state is a no-op without friction.
    sc.update_lagged_state(x)
    assert sc.compute_energy(x) == first[0]


# ---------------------------------------------------------------------------
# SurfaceContact: closed-form single pairs
# ---------------------------------------------------------------------------


def _single_pair_surfaces(kind: str, d: float):
    if kind == "pt":
        # Small upper triangle well inside a big lower triangle, parallel at gap d.
        XL = np.array([[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 0.0]])
        XU = np.array([[0.0, 0.0, d], [0.5, 0.0, d], [0.0, 0.5, d]])
    else:
        # Lower edge AB along x, triangle descending away; upper edge PQ along y at z = d, triangle rising.
        XL = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, -2.0]])
        XU = np.array([[0.0, -1.0, d], [0.0, 1.0, d], [0.0, 0.0, d + 2.0]])
    sl = ContactSurface.from_arrays(XL, [[0, 1, 2]], vertex_nodes=[0, 1, 2])
    su = ContactSurface.from_arrays(XU, [[0, 2, 1]], vertex_nodes=[3, 4, 5])
    return [sl, su], np.vstack([XL, XU]), XL, XU


@pytest.mark.parametrize("ratio", [0.05, 0.5, 0.95])
def test_single_point_triangle_closed_form(ratio: float) -> None:
    surfaces, x, XL, XU = _single_pair_surfaces("pt", 1.0)
    hbar = np.mean(
        [np.linalg.norm(XL[i] - XL[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
        + [np.linalg.norm(XU[i] - XU[j]) for i, j in ((0, 1), (1, 2), (0, 2))]
    )
    rho = 0.01
    dhat = rho * hbar
    d = ratio * dhat
    surfaces, x, XL, XU = _single_pair_surfaces("pt", d)
    sc = _surface_contact(surfaces, x, self_contact=False, rho=rho)
    kappa = E_REF / dhat
    A_up = triangle_areas(XU, np.array([[0, 1, 2]]))[0]
    b, db, _ = barrier(np.array([d * d]), dhat * dhat)
    # Three upper vertices, each A_v/2 = A/6, nothing else within d̂.
    E = kappa / dhat**2 * (A_up / 2.0) * b[0]
    assert sc.compute_energy(x) == pytest.approx(E, rel=1e-12)
    diag = sc.compute_diagnostics(x)
    assert diag.n_active == 3
    assert diag.min_distance == pytest.approx(d, rel=1e-12)
    # Normal force on the upper body = -dE/dd = -κ/d̂² (A/2) b'(d²) 2d, pointing up (+z).
    f = -sc.compute_gradient(x).reshape(-1, 3)
    Fn = -kappa / dhat**2 * (A_up / 2.0) * db[0] * 2.0 * d
    assert Fn > 0.0
    assert f[3:, 2].sum() == pytest.approx(Fn, rel=1e-10)
    np.testing.assert_allclose(f[3:, :2], 0.0, atol=1e-12 * Fn)
    assert diag.total_normal_force == pytest.approx(Fn, rel=1e-10)


def _single_edge_edge_setup(ratio: float):
    _, _, XL, XU = _single_pair_surfaces("ee", 0.0)
    rho = 0.02
    E_all = np.vstack([XL, XU])
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    hbar = np.mean([np.linalg.norm(E_all[i] - E_all[j]) for i, j in edges])
    dhat = rho * hbar
    d = ratio * dhat
    surfaces, x, XL, XU = _single_pair_surfaces("ee", d)
    return surfaces, x, XL, XU, rho, dhat, d


@pytest.mark.parametrize("alpha", [0.5, 0.2])
@pytest.mark.parametrize("ratio", [0.1, 0.6])
def test_single_edge_edge_closed_form(ratio: float, alpha: float) -> None:
    """Crossed edges, every vertex farther than d̂ from the other body: only Ψ_w acts.

    E = κ/d̂² (1 − α) (A_ab + A_pq)/2 b(d²) (no mollifier, contract §1.3a decision);
    the Ψ_w point–edge corrections vanish because every endpoint is farther than d̂
    from the other edge.
    """
    surfaces, x, XL, XU, rho, dhat, d = _single_edge_edge_setup(ratio)
    sc = _surface_contact(surfaces, x, self_contact=False, rho=rho, point_fraction=alpha)
    kappa = E_REF / dhat  # κ = κ̂ E/d̂ with κ̂ = 1
    A_ab = triangle_areas(XL, np.array([[0, 1, 2]]))[0] / 3.0  # boundary edge, one face
    A_pq = triangle_areas(XU, np.array([[0, 1, 2]]))[0] / 3.0
    b, db, _ = barrier(np.array([d * d]), dhat * dhat)
    w = (1.0 - alpha) * 0.5 * (A_ab + A_pq)
    E = kappa / dhat**2 * w * b[0]
    assert sc.compute_energy(x) == pytest.approx(E, rel=1e-12)
    diag = sc.compute_diagnostics(x)
    assert diag.n_active == 1
    Fn = -kappa / dhat**2 * w * db[0] * 2.0 * d
    assert diag.total_normal_force == pytest.approx(Fn, rel=1e-10)
    # Force on the upper edge PQ (nodes 3, 4) is +z and sums to Fn; the apex R carries none.
    f = -sc.compute_gradient(x).reshape(-1, 3)
    assert f[3:5, 2].sum() == pytest.approx(Fn, rel=1e-10)
    np.testing.assert_allclose(f[5], 0.0, atol=1e-12 * Fn)
    np.testing.assert_allclose(f[:3].sum(axis=0) + f[3:].sum(axis=0), 0.0, atol=1e-10 * Fn)


@pytest.mark.parametrize("ratio", [0.1, 0.6])
def test_single_edge_edge_point_fraction_one_has_no_force_but_limits_the_step(ratio: float) -> None:
    """α = 1 (default): crossed edges exert no force, but EE CCD still bounds the step (contract §1.3a)."""
    surfaces, x, XL, XU, rho, dhat, d = _single_edge_edge_setup(ratio)
    sc = _surface_contact(surfaces, x, self_contact=False, rho=rho)
    assert sc.point_fraction == 1.0
    # The crossed pair AB–PQ (nodes 0-1 and 3-4) is a candidate (the broad phase may add more) ...
    ee_rows = {
        frozenset(map(frozenset, (sc.vertex_nodes[sc.edges[a]], sc.vertex_nodes[sc.edges[b]]))) for a, b in sc._ee
    }
    assert frozenset([frozenset([0, 1]), frozenset([3, 4])]) in ee_rows
    assert sc.compute_energy(x) == 0.0  # ... without energy
    assert np.all(sc.compute_gradient(x) == 0.0)
    assert sc.compute_hessian(x).nnz == 0 or np.all(sc.compute_hessian(x).data == 0.0)
    diag = sc.compute_diagnostics(x)
    assert diag.n_active == 0 and diag.total_normal_force == 0.0
    assert diag.min_distance == pytest.approx(d, rel=1e-12)
    # Move the upper edge down by 2d: the step stops at d(α) >= (1 − η) d = 0.1 d, α <= 0.45.
    dx = np.zeros_like(x)
    dx[3:, 2] = -2.0 * d
    alpha = sc.compute_max_step(x, dx)
    assert 0.0 < alpha <= 0.45 + 1e-12
    assert d - 2.0 * d * alpha >= 0.1 * d * (1 - 1e-9)


# ---------------------------------------------------------------------------
# SurfaceContact: exclusion, scaling, diagnostics, swept candidates, CCD
# ---------------------------------------------------------------------------


def _row_key(kind: str, rows: np.ndarray) -> tuple:
    """Term key by global node rows: PT (x, {t}), EE {{a}, {b}}, PE (x, {e}), PP (x, y)."""
    r = [int(v) for v in rows]
    if kind == "PT":
        return ("PT", r[0], frozenset(r[1:]))
    if kind == "EE":
        return ("EE", frozenset([frozenset(r[:2]), frozenset(r[2:])]))
    if kind == "PE":
        return ("PE", r[0], frozenset(r[1:]))
    return ("PP", r[0], r[1])


_KIND = {"PointTriangleDistance": "PT", "EdgeEdgeDistance": "EE", "PointEdgeDistance": "PE", "PointPointDistance": "PP"}


def _model_terms(sc: SurfaceContact, x: np.ndarray) -> dict:
    """Active terms of the model (s < ŝ, nonzero weight): {row key: weight}."""
    xs = x[sc.vertex_nodes]
    out: dict = {}
    for verts, weight, kind in sc._term_vertices():
        if len(verts) == 0:
            continue
        s = kind.compute_squared_distance(*sc._split(kind, xs[verts]))
        for v, w, si in zip(verts, weight, s):
            if si < sc.barrier.activation_squared and w != 0.0:
                key = _row_key(_KIND[kind.__name__], sc.vertex_nodes[v])
                assert key not in out, f"duplicate term {key}"
                out[key] = float(w)
    return out


def _reference_terms(ref: _Combined, x: np.ndarray, self_contact: bool, alpha: float, dhat: float) -> dict:
    out = {}
    for (kind, _), (w, _, verts) in ref.improved.terms(x, self_contact, alpha, dhat).items():
        out[_row_key(kind, ref.rows[list(verts)])] = w
    return out


@pytest.mark.parametrize("alpha", ALPHAS)
def test_topological_self_contact_exclusion(alpha: float) -> None:
    surfaces, x, ref, _ = _patch("self_contact")
    sc = _surface_contact(surfaces, x, self_contact=True, point_fraction=alpha)
    # Structural: no PT pair with the point in the triangle, no EE pair sharing a vertex.
    node = sc.vertex_nodes
    assert len(sc._pt) > 0 and len(sc._ee) > 0
    assert not np.any(node[sc.faces[sc._pt[:, 1]]] == node[sc._pt[:, 0]][:, None])
    ea, eb = node[sc.edges[sc._ee[:, 0]]], node[sc.edges[sc._ee[:, 1]]]
    assert not np.any(ea[:, :, None] == eb[:, None, :])
    # Correction terms: no point on its own edge, no point–point term with itself or a neighbour,
    # point–point only towards interior vertices; at α = 1 every point–edge term is a Ψ_s term,
    # so its edge is interior and outside the closed star of the point.
    pe_p, pe_e = sc._pe[:, 0], sc._pe[:, 1]
    assert len(pe_p) > 0
    assert not np.any(node[sc.edges[pe_e]] == node[pe_p][:, None])
    row_to_ref = {int(r): i for i, r in enumerate(ref.rows)}
    for p, y in sc._pp:
        i = row_to_ref[int(node[p])]
        assert int(node[y]) not in ref.improved.star_vertices[i]
        assert ref.improved.interior_vertex[row_to_ref[int(node[y])]]
    if alpha == 1.0:
        for p, e in sc._pe:
            i = row_to_ref[int(node[p])]
            assert tuple(sorted(node[sc.edges[e]].tolist())) not in ref.improved.star_edges[i]
    # Behavioural: incident pairs have zero distance, so including any would raise.
    assert np.isfinite(sc.compute_energy(x))
    # The active term set equals the brute-force set (same pairs, same weights).
    dhat = sc.activation_distance
    model, reference = _model_terms(sc, x), _reference_terms(ref, x, True, alpha, dhat)
    assert set(model) == set(reference)
    for k in model:
        assert model[k] == pytest.approx(reference[k], rel=1e-12)
    assert sc.compute_diagnostics(x).n_active == len(reference)
    pt, dpt, ee, dee = ref.distances(x, True)
    assert sc.compute_min_distance(x) == pytest.approx(min(dpt.min(), dee.min()), rel=1e-12)


def test_exclusion_is_by_global_node_row() -> None:
    """A sheet split into two surfaces that share the seam rows: seam pairs are excluded."""
    X, F = grid_sheet(4, 2, 1.0)
    left = F[:8]  # cells with i < 2 (8 triangles)
    right = F[8:]
    used_l, inv_l = np.unique(left, return_inverse=True)
    used_r, inv_r = np.unique(right, return_inverse=True)
    sl = ContactSurface.from_arrays(X[used_l], inv_l.reshape(-1, 3), vertex_nodes=used_l)
    sr = ContactSurface.from_arrays(X[used_r], inv_r.reshape(-1, 3), vertex_nodes=used_r)
    assert len(np.intersect1d(used_l, used_r)) == 3  # shared seam
    sc = SurfaceContact([sl, sr], self_contact=False, youngs_modulus=E_REF, n_dofs=3 * len(X), dhat_ratio=0.2)
    sc.update_candidates(X)
    assert sc.compute_energy(X) == 0.0  # coplanar sheet: no non-incident pair within d̂ = 0.2 h̄
    assert sc.compute_min_distance(X) > 0.0


def test_self_contact_false_excludes_same_surface_pairs() -> None:
    (s_fold,), x_fold, _ = _self_contact_patch()
    XF, FF = grid_sheet(2, 2, 1.0)
    XF = XF + [50.0, 50.0, 50.0]
    rows = len(x_fold) + np.arange(len(XF))
    s_far = ContactSurface.from_arrays(XF, FF, vertex_nodes=rows, body_index=1)
    x = np.vstack([x_fold, XF])
    off = SurfaceContact([s_fold, s_far], self_contact=False, youngs_modulus=E_REF, n_dofs=3 * len(x), dhat_ratio=0.3)
    on = SurfaceContact([s_fold, s_far], self_contact=True, youngs_modulus=E_REF, n_dofs=3 * len(x), dhat_ratio=0.3)
    off.update_candidates(x)
    on.update_candidates(x)
    assert off.n_candidates == 0 and off.compute_energy(x) == 0.0
    assert on.compute_energy(x) > 0.0
    assert np.all(off.compute_gradient(x) == 0.0)


@pytest.mark.parametrize(("lam", "mu"), [(1e-3, 1e6), (7.0, 0.01), (250.0, 3.0)])
def test_uniform_rescaling_of_geometry_and_modulus(lam: float, mu: float) -> None:
    surfaces, x, _, _ = _patch("rotated")
    sc = _surface_contact(surfaces, x, self_contact=False)
    scaled = [
        ContactSurface.from_arrays(
            lam * s.reference_positions, s.faces, vertex_nodes=s.vertex_nodes, body_index=s.body_index
        )
        for s in surfaces
    ]
    sc2 = SurfaceContact(scaled, self_contact=False, youngs_modulus=mu * E_REF, n_dofs=3 * len(x), dhat_ratio=0.3)
    y = lam * x
    sc2.update_candidates(y)
    assert sc2.activation_distance == pytest.approx(lam * sc.activation_distance, rel=1e-13)
    assert sc2.compute_energy(y) == pytest.approx(mu * lam**3 * sc.compute_energy(x), rel=1e-9)
    np.testing.assert_allclose(
        sc2.compute_gradient(y),
        mu * lam**2 * sc.compute_gradient(x),
        rtol=1e-8,
        atol=1e-10 * mu * lam**2 * np.abs(sc.compute_gradient(x)).max(),
    )
    H1, H2 = sc.compute_hessian(x).toarray(), sc2.compute_hessian(y).toarray()
    np.testing.assert_allclose(H2, mu * lam * H1, atol=1e-8 * mu * lam * np.abs(H1).max())
    dx = 0.2 * np.random.default_rng(0).standard_normal(x.shape)
    assert sc2.compute_max_step(y, lam * dx) == pytest.approx(sc.compute_max_step(x, dx), rel=1e-9)
    assert sc2.compute_min_distance(y) == pytest.approx(lam * sc.compute_min_distance(x), rel=1e-12)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "partial_overlap", "near_vertex", "near_edge", "self_contact"])
def test_diagnostics_consistency(name: str, alpha: float) -> None:
    surfaces, x, ref, self_contact = _patch(name)
    sc = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    d = sc.compute_diagnostics(x)
    assert isinstance(d, ContactDiagnostics)
    assert d.energy == pytest.approx(sc.compute_energy(x), rel=1e-15)
    # Active terms and signed normal force Σ −∂E_k/∂d_k from the brute-force term set.
    n_ref, f_ref = ref.improved.diagnostics(x, self_contact, alpha, 0.3, 1.0, E_REF)
    assert d.n_active == n_ref
    assert d.total_normal_force == pytest.approx(f_ref, rel=1e-10)
    model = _model_terms(sc, x)
    reference = _reference_terms(ref, x, self_contact, alpha, sc.activation_distance)
    assert set(model) == set(reference)
    # Candidates count PT + EE only; min_distance uses PT and EE only (contract §1.3a).
    assert d.n_candidates == sc.n_candidates == len(sc._pt) + len(sc._ee)
    pt, dpt, ee, dee = ref.distances(x, self_contact)
    assert d.min_distance == pytest.approx(min(dpt.min(), dee.min()), rel=1e-12)
    assert d.max_penetration == 0.0 and d.total_friction_force == 0.0
    assert d.total_normal_force > 0.0


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("name", ["rotated", "edge_dominated", "near_edge", "self_contact"])
def test_swept_candidates_cover_every_trial_state(name: str, alpha: float) -> None:
    """Correction terms derived from swept candidates cover every state on the step."""
    surfaces, x, _, self_contact = _patch(name)
    rng = np.random.default_rng(4)
    dx = 0.4 * rng.standard_normal(x.shape)
    swept = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    swept.update_candidates(x, dx)
    fresh = _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=alpha)
    alpha = swept.compute_max_step(x, dx)
    for t in np.linspace(0.0, alpha, 9):
        y = x + t * dx
        fresh.update_candidates(y)
        assert swept.compute_energy(y) == pytest.approx(fresh.compute_energy(y), rel=1e-12, abs=0.0)


@pytest.mark.parametrize("name", ["rotated", "vertex_dominated", "self_contact"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_model_max_step_keeps_every_pair_safe(name: str, seed: int) -> None:
    """Broad phase + CCD: on [0, α] every non-excluded pair keeps d >= min((1-η) d0, d̂) and d > 0."""
    surfaces, x, ref, self_contact = _patch(name)
    rng = np.random.default_rng(seed)
    dx = 0.6 * rng.standard_normal(x.shape)
    dx[ref.rows[: len(ref.rows) // 2]] *= 0.1
    dx[:, 2] -= 0.4 * np.sign(x[:, 2] - x[:, 2].mean())  # push the layers into each other
    sc = _surface_contact(surfaces, x, self_contact=self_contact)
    sc.update_candidates(x, dx)
    alpha = sc.compute_max_step(x, dx)
    assert 0.0 < alpha <= 1.0
    _, d0pt, _, d0ee = ref.distances(x, self_contact)
    dhat = sc.activation_distance
    gpt = np.minimum(0.1 * d0pt, dhat)
    gee = np.minimum(0.1 * d0ee, dhat)
    for t in np.linspace(0.0, alpha, 201):
        _, dpt, _, dee = ref.distances(x + t * dx, self_contact)
        assert np.all(dpt >= gpt * (1 - 1e-9)) and np.all(dee >= gee * (1 - 1e-9))
    # The trial step is admissible for the energy.
    assert np.isfinite(sc.compute_energy(x + alpha * dx))


def test_intersecting_surfaces_raise() -> None:
    A = ContactSurface.from_arrays(
        np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0.0]]), [[0, 1, 2]], vertex_nodes=[0, 1, 2]
    )
    B = ContactSurface.from_arrays(
        np.array([[0, -0.2, -1], [0, 0.2, -1], [0, 0, 1.0]]), [[0, 1, 2]], vertex_nodes=[3, 4, 5]
    )
    x = np.vstack([A.reference_positions, B.reference_positions])
    sc = SurfaceContact([A, B], self_contact=False, youngs_modulus=1.0, n_dofs=18, dhat_ratio=0.05)
    # Detected when the candidate set is built (the transversal crossing has no PT/EE pair
    # at zero distance, so the pair kernels alone cannot see it).
    with pytest.raises(ValueError, match="intersect"):
        sc.update_candidates(x)


@pytest.mark.parametrize("seed", range(20))
def test_flat_faces_of_a_rotated_box_are_not_an_intersection(seed: int) -> None:
    """Coplanar neighbours are coplanar only up to rounding; that must not count as a crossing."""
    box = pv.Box(level=4).triangulate().clean()
    rotation = Rotation.random(random_state=seed).as_matrix()
    x = np.asarray(box.points, dtype=np.float64) @ rotation.T
    surface = ContactSurface.from_arrays(x, box.regular_faces)
    sc = SurfaceContact([surface], self_contact=True, youngs_modulus=1.0, n_dofs=3 * len(x))
    sc.update_candidates(x)
    assert sc.compute_energy(x) == 0.0

    # A real crossing on the same box is still found: push one side node out through the far side.
    top = int(np.argmin(np.linalg.norm(np.asarray(box.points) - [0.1, 0.1, 1.0], axis=1)))
    crossed = x.copy()
    crossed[top] -= 3.0 * rotation[:, 2]
    with pytest.raises(ValueError, match="intersect"):
        sc.update_candidates(crossed)


def test_zero_distance_pair_raises() -> None:
    surfaces, x0, _, _ = _single_pair_surfaces("pt", 0.01)
    x = x0.copy()
    x[3, 2] = 0.0  # upper vertex touches the lower face
    # Building candidates at the touching state is rejected by the intersection check ...
    with pytest.raises(ValueError):
        _surface_contact(surfaces, x, self_contact=False, rho=0.01)
    # ... and with candidates from the valid state, every compute_* rejects it.
    sc = _surface_contact(surfaces, x0, self_contact=False, rho=0.01)
    for f in (sc.compute_energy, sc.compute_gradient, sc.compute_hessian):
        with pytest.raises(ValueError):
            f(x)
    with pytest.raises(ValueError):
        sc.compute_max_step(x, np.ones_like(x))


def test_surface_contact_validation() -> None:
    surfaces, x, _, _ = _patch("rotated")
    n = 3 * len(x)
    with pytest.raises(ValueError):
        SurfaceContact(surfaces[:1], self_contact=False, youngs_modulus=1.0, n_dofs=n)
    with pytest.raises(ValueError):
        SurfaceContact([], self_contact=True, youngs_modulus=1.0, n_dofs=n)
    for E in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            SurfaceContact(surfaces, self_contact=False, youngs_modulus=E, n_dofs=n)
    with pytest.raises(ValueError):
        SurfaceContact(surfaces, self_contact=False, youngs_modulus=1.0, n_dofs=n - 1)
    for kw in (dict(dhat_ratio=0.0), dict(stiffness_ratio=-1.0)):
        with pytest.raises(ValueError):
            SurfaceContact(surfaces, self_contact=False, youngs_modulus=1.0, n_dofs=n, **kw)
    # Phase 3: friction is supported; invalid μ or ρ_f must be rejected (contract §1.6).
    for kw in (
        dict(friction=-0.1),
        dict(friction=np.nan),
        dict(friction=np.inf),
        dict(friction=0.3, friction_smoothing_ratio=0.0),
        dict(friction=0.3, friction_smoothing_ratio=-1e-3),
        dict(friction=0.3, friction_smoothing_ratio=np.nan),
    ):
        with pytest.raises(ValueError):
            SurfaceContact(surfaces, self_contact=False, youngs_modulus=1.0, n_dofs=n, **kw)
    sc_f = SurfaceContact(surfaces, self_contact=False, youngs_modulus=1.0, n_dofs=n, friction=0.3)
    assert sc_f.friction is not None and sc_f.friction.coefficient == 0.3
    assert sc_f.friction.smoothing.smoothing_distance == pytest.approx(1e-3 * sc_f.mean_edge_length, rel=1e-14)
    sc = _surface_contact(surfaces, x, self_contact=False)
    with pytest.raises(ValueError):
        sc.compute_energy(x[:-1])
    with pytest.raises(ValueError):
        sc.compute_max_step(x, np.zeros((len(x), 2)))


def test_point_fraction_validation() -> None:
    surfaces, x, _, _ = _patch("rotated")
    for a in (0.0, -0.5, 1.0 + 1e-12, 2.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            SurfaceContact(surfaces, self_contact=False, youngs_modulus=1.0, n_dofs=3 * len(x), point_fraction=a)


@pytest.mark.parametrize("name", ["rotated", "near_edge", "self_contact"])
def test_energy_is_affine_in_point_fraction(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """E(α) = α E_s + (1 − α) E_w: E(3/4) = (E(1) + E(1/2))/2, same for the gradient and the exact Hessian.

    Every term weight is affine in α, so E_c, ∇E_c and the *unprojected* ∇²E_c are
    affine in α; these are checked. The PSD-projected Newton matrix is not
    required to be affine and is not checked: since the per-point projection
    (contract §1.3a caveat iv) sums all point terms of x before clamping, the
    α-weighted Ψ_s terms and the (1 − α)-weighted Ψ_w point–edge corrections of
    the same point share one projected block, and P(α A + (1 − α) B) is not
    affine in α when A and B have different negative eigenspaces. (Affinity held
    for the former per-term projection only because each term has a single
    fixed-sign weight and P(λM) = λ P(M) for λ > 0; positive homogeneity is
    still checked in test_contact_point_hessian.)
    """
    surfaces, x, _, self_contact = _patch(name)
    sc = {a: _surface_contact(surfaces, x, self_contact=self_contact, point_fraction=a) for a in (1.0, 0.75, 0.5)}
    E = {a: c.compute_energy(x) for a, c in sc.items()}
    assert E[0.75] == pytest.approx(0.5 * (E[1.0] + E[0.5]), rel=1e-12)
    g = {a: c.compute_gradient(x) for a, c in sc.items()}
    np.testing.assert_allclose(g[0.75], 0.5 * (g[1.0] + g[0.5]), rtol=0, atol=1e-11 * np.abs(g[0.5]).max())
    _unprojected(monkeypatch)
    H = {a: c.compute_hessian(x).toarray() for a, c in sc.items()}
    np.testing.assert_allclose(H[0.75], 0.5 * (H[1.0] + H[0.5]), rtol=0, atol=1e-10 * np.abs(H[0.5]).max())


def test_surface_contact_with_offsets_and_shell_dofs() -> None:
    """Rows/DOFs from explicit maps: 6-DOF shell numbering, extra rows in x not on any surface."""
    surfaces, x, _, _ = _patch("rotated")
    pad = 5
    n_nodes = len(x) + pad
    rows = [s.vertex_nodes + pad for s in surfaces]
    shell = [
        ContactSurface.from_arrays(
            s.reference_positions,
            s.faces,
            vertex_nodes=r,
            vertex_dofs=6 * r[:, None] + np.arange(3),
            body_index=s.body_index,
        )
        for s, r in zip(surfaces, rows)
    ]
    y = np.vstack([np.full((pad, 3), 1e3), x])  # far-away rows of another body
    sc6 = SurfaceContact(shell, self_contact=False, youngs_modulus=E_REF, n_dofs=6 * n_nodes, dhat_ratio=0.3)
    sc6.update_candidates(y)
    sc3 = _surface_contact(surfaces, x, self_contact=False)
    g6 = sc6.compute_gradient(y).reshape(n_nodes, 6)
    g3 = sc3.compute_gradient(x).reshape(-1, 3)
    np.testing.assert_array_equal(g6[:pad], 0.0)
    np.testing.assert_array_equal(g6[:, 3:], 0.0)  # rotations untouched
    np.testing.assert_allclose(g6[pad:, :3], g3, rtol=1e-13, atol=0.0)
    assert sc6.compute_energy(y) == pytest.approx(sc3.compute_energy(x), rel=1e-14)


# ---------------------------------------------------------------------------
# ObstacleContact
# ---------------------------------------------------------------------------


def _patch_sheet(n: int = 4, h: float = 0.25, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, F = grid_sheet(n, n, h)
    X = X - X.mean(axis=0)
    X[:, 2] += 0.02 * h * rng.standard_normal(len(X))
    return X, F


def _place_above(X: np.ndarray, normal: np.ndarray, base: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """Rotate a z = 0 patch so its normal is ``normal`` and lift each vertex by ``heights`` along it."""
    z = np.array([0.0, 0.0, 1.0])
    n = normal / np.linalg.norm(normal)
    axis = np.cross(z, n)
    R = np.eye(3) if np.linalg.norm(axis) < 1e-12 else rotation_matrix(axis, np.arccos(np.clip(z @ n, -1, 1)))
    return (X * [1, 1, 0]) @ R.T + base + heights[:, None] * n


def _obstacle_setups():
    """(obstacle, reference φ, patch positions builder) for each type."""

    def plane():
        ob = PlaneObstacle([0.0, 0.0, -0.1], [0.2, -0.1, 1.0])
        n = np.array([0.2, -0.1, 1.0]) / np.linalg.norm([0.2, -0.1, 1.0])
        return ob, (lambda P: (P - [0.0, 0.0, -0.1]) @ n), n, np.array([0.0, 0.0, -0.1])

    def sphere():
        ob = SphereObstacle([0.1, 0.0, -1.0], 1.0)
        return (
            ob,
            (lambda P: np.linalg.norm(P - [0.1, 0.0, -1.0], axis=1) - 1.0),
            np.array([0, 0, 1.0]),
            np.array([0.1, 0, 0.0]),
        )

    def capsule():
        p0, p1 = np.array([-1.0, 0.0, -0.5]), np.array([1.0, 0.2, -0.5])
        ob = CapsuleObstacle(p0, p1, 0.5)

        def phi(P):
            d = p1 - p0
            t = np.clip((P - p0) @ d / (d @ d), 0, 1)
            return np.linalg.norm(P - p0 - t[:, None] * d, axis=1) - 0.5

        return ob, phi, np.array([0, 0, 1.0]), np.array([0, 0.1, 0.0])

    def cylinder_rim():
        ob = CylinderObstacle([0.0, 0.0, -0.5], [0.0, 0.0, 1.0], 0.3, height=1.0)

        def phi(P):
            Q = P - [0.0, 0.0, -0.5]
            a = np.hypot(Q[:, 0], Q[:, 1]) - 0.3
            b = np.abs(Q[:, 2]) - 0.5
            return np.minimum(np.maximum(a, b), 0.0) + np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))

        # Patch centred over the rim, lifted off the cap plane so no vertex sits on the barrel/rim seam.
        return ob, phi, np.array([0, 0, 1.0]), np.array([0.3, 0.0, 0.013])

    def mesh():
        sph = pv.Sphere(radius=1.0, theta_resolution=24, phi_resolution=16).triangulate().clean()
        V, F = np.asarray(sph.points, float), np.asarray(sph.regular_faces)
        V = V + [0.0, 0.0, -1.0]
        ob = MeshObstacle(V, F)
        return ob, (lambda P: ob.compute_signed_distance(P).value), np.array([0, 0, 1.0]), np.array([0.05, 0.03, 0.0])

    return {"plane": plane, "sphere": sphere, "capsule": capsule, "cylinder_rim": cylinder_rim, "mesh": mesh}


OBSTACLES = ["plane", "sphere", "capsule", "cylinder_rim", "mesh"]


def _obstacle_patch(name: str, potential: str, seed: int = 0):
    """Patch draped over the obstacle: each vertex at a prescribed signed distance along the normal."""
    ob, phi, n, base = _obstacle_setups()[name]()
    X, F = _patch_sheet(seed=seed)
    rng = np.random.default_rng(seed + 10)
    P0 = _place_above(X, n, base, np.zeros(len(X)))
    hbar = ContactSurface.from_arrays(X, F).mean_edge_length
    dhat = 0.1 * hbar
    if potential == "barrier":
        target = rng.uniform(0.1, 1.6, len(X)) * dhat
    else:
        target = rng.choice([-1.0, 1.0], len(X)) * rng.uniform(0.2, 2.0, len(X)) * dhat
    res = ob.compute_signed_distance(P0)
    P = res.closest + target[:, None] * res.gradient
    surface = ContactSurface.from_arrays(P, F)
    return ob, phi, surface, P


@pytest.mark.parametrize("name", OBSTACLES)
@pytest.mark.parametrize("potential", ["barrier", "penalty"])
def test_obstacle_energy_closed_form(name: str, potential: str) -> None:
    ob, phi, s, P = _obstacle_patch(name, potential)
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential=potential, dhat_ratio=0.1)
    oc.update_candidates(P)
    hbar = s.mean_edge_length
    A = s.vertex_areas
    ph = phi(P)
    if potential == "barrier":
        assert ph.min() > 0.0
        dhat = 0.1 * hbar
        assert np.sum(ph < dhat) >= 3, "patch must be in contact"
        E = E_REF / dhat / dhat**2 * np.sum(A * barrier(ph**2, dhat**2)[0])
        n_act = int(np.sum(ph < dhat))
    else:
        assert np.sum(ph < 0) >= 3
        kn = E_REF / hbar
        E = 0.5 * kn * np.sum(A * np.minimum(ph, 0.0) ** 2)
        n_act = int(np.sum(ph < 0))
    assert oc.compute_energy(P) == pytest.approx(E, rel=1e-9)
    d = oc.compute_diagnostics(P)
    assert d.energy == pytest.approx(oc.compute_energy(P), rel=1e-15)
    assert d.n_active == n_act
    if potential == "penalty":
        assert d.max_penetration == pytest.approx(-ph.min(), rel=1e-9)
        assert d.total_normal_force == pytest.approx(np.sum(kn * A * np.maximum(-ph, 0.0)), rel=1e-9)
        assert oc.compute_max_step(P, -np.ones_like(P)) == 1.0
    else:
        assert d.max_penetration == 0.0
        assert d.min_distance == pytest.approx(ph.min(), rel=1e-9)


@pytest.mark.parametrize("name", OBSTACLES)
@pytest.mark.parametrize("potential", ["barrier", "penalty"])
def test_obstacle_gradient_hessian_fd(name: str, potential: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ob, _, s, P = _obstacle_patch(name, potential, seed=1)
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential=potential, dhat_ratio=0.1)
    oc.update_candidates(P)
    eps = 1e-7
    g = oc.compute_gradient(P)
    assert np.linalg.norm(g) > 0
    g_fd = _fd_gradient(oc.compute_energy, P, eps)
    assert np.linalg.norm(g - g_fd) / np.linalg.norm(g) < FD_RTOL
    Hp = oc.compute_hessian(P).toarray()
    assert np.linalg.eigvalsh(Hp).min() >= -1e-10 * np.linalg.norm(Hp, 2)
    _unprojected(monkeypatch)
    H = oc.compute_hessian(P).toarray()
    H_fd = _fd_hessian(oc.compute_gradient, P, eps)
    assert np.linalg.norm(H - H_fd) / np.linalg.norm(H) < FD_RTOL
    assert np.linalg.eigvalsh(Hp - H).min() >= -1e-10 * np.linalg.norm(H, 2)


def test_obstacle_projected_hessian_closed_form_sphere() -> None:
    """Single vertex at φ < d̂ outside a sphere: radial eigenvalue kept, negative tangential ones clamped."""
    R = 1.0
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    s = ContactSurface.from_arrays(X, [[0, 1, 2]])
    oc = ObstacleContact(s, [SphereObstacle([0, 0, -10.0], R)], youngs_modulus=E_REF, n_dofs=9, dhat_ratio=0.1)
    dhat = 0.1 * s.mean_edge_length
    phi = 0.4 * dhat
    x = X.copy()
    x[0] = [0.0, 0.0, -10.0 + R + phi]  # only vertex 0 near the sphere
    oc.update_candidates(x)
    kappa = E_REF / dhat
    w = kappa * s.vertex_areas[0] / dhat**2
    _, db, d2b = barrier(np.array([phi**2]), dhat**2)
    lam_r = w * (4 * phi**2 * d2b[0] + 2 * db[0])  # d²/dφ² b(φ²) (|∇φ| = 1)
    lam_t = w * 2 * phi * db[0] / (R + phi)  # b'(φ²) 2φ ∇²φ, ∇²φ = (I - nn)/ρ
    assert lam_r > 0 and lam_t < 0
    H = oc.compute_hessian(x).toarray()[:3, :3]
    np.testing.assert_allclose(H, np.diag([0.0, 0.0, lam_r]), atol=1e-10 * lam_r)
    np.testing.assert_array_equal(oc.compute_hessian(x).toarray()[3:, :], 0.0)


@pytest.mark.parametrize("name", OBSTACLES)
@pytest.mark.parametrize("potential", ["barrier", "penalty"])
def test_obstacle_swept_candidates_superset(name: str, potential: str) -> None:
    ob, phi, s, P = _obstacle_patch(name, potential, seed=2)
    rng = np.random.default_rng(5)
    dx = 0.1 * rng.standard_normal(P.shape)
    dx[:, 2] -= 0.08
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential=potential, dhat_ratio=0.1)
    fresh = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential=potential, dhat_ratio=0.1)
    oc.update_candidates(P, dx)
    alpha = oc.compute_max_step(P, dx)
    dhat = oc.activation_distance
    thr = dhat if potential == "barrier" else 0.0
    became_active = np.zeros(len(P), dtype=bool)
    for t in np.linspace(0.0, alpha, 41):
        y = P + t * dx
        became_active |= phi(y) < thr
        fresh.update_candidates(y)
        assert oc.compute_energy(y) == pytest.approx(fresh.compute_energy(y), rel=1e-12, abs=0.0)
    assert set(np.flatnonzero(became_active)) <= set(oc._candidates[0].tolist())
    if potential == "barrier":
        assert alpha < 1.0  # the path would penetrate
        assert phi(P + alpha * dx).min() > 0.0


@pytest.mark.parametrize("name", OBSTACLES)
def test_barrier_obstacle_rejects_penetration_penalty_accepts(name: str) -> None:
    ob, phi, s, P = _obstacle_patch(name, "penalty", seed=3)
    assert phi(P).min() < 0
    bar = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential="barrier")
    bar.update_candidates(P)
    for f in (bar.compute_energy, bar.compute_gradient, bar.compute_hessian, bar.compute_diagnostics):
        with pytest.raises(ValueError):
            f(P)
    with pytest.raises(ValueError):
        bar.compute_max_step(P, np.zeros_like(P))
    pen = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential="penalty")
    pen.update_candidates(P)
    assert pen.compute_energy(P) > 0.0


def test_penalty_has_no_positive_gap_force() -> None:
    ob, phi, s, P = _obstacle_patch("sphere", "barrier")
    assert phi(P).min() > 0
    pen = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential="penalty")
    pen.update_candidates(P)
    assert pen.compute_energy(P) == 0.0
    assert np.all(pen.compute_gradient(P) == 0.0)
    assert pen.compute_hessian(P).nnz == 0 or np.all(pen.compute_hessian(P).data == 0.0)
    assert pen.compute_diagnostics(P).max_penetration == 0.0


def test_multiple_obstacles_add_and_offsets_map() -> None:
    _, phi1, s, P = _obstacle_patch("plane", "barrier")
    ob1 = _obstacle_setups()["plane"]()[0]
    ob2 = SphereObstacle(P[0] + [0.0, 0.0, 0.01 + 0.5], 0.5)  # just above vertex 0
    pad = 4
    rows = pad + np.arange(len(P))
    s_off = ContactSurface.from_arrays(P, s.faces, vertex_nodes=rows, vertex_dofs=6 * rows[:, None] + np.arange(3))
    y = np.vstack([np.zeros((pad, 3)), P])
    both = ObstacleContact(s_off, [ob1, ob2], youngs_modulus=E_REF, n_dofs=6 * len(y))
    only1 = ObstacleContact(s, [ob1], youngs_modulus=E_REF, n_dofs=3 * len(P))
    only2 = ObstacleContact(s, [ob2], youngs_modulus=E_REF, n_dofs=3 * len(P))
    for oc, z in ((both, y), (only1, P), (only2, P)):
        oc.update_candidates(z)
    assert only2.compute_energy(P) > 0.0
    assert both.compute_energy(y) == pytest.approx(only1.compute_energy(P) + only2.compute_energy(P), rel=1e-13)
    g = both.compute_gradient(y).reshape(-1, 6)
    np.testing.assert_array_equal(g[:pad], 0.0)
    np.testing.assert_array_equal(g[:, 3:], 0.0)
    np.testing.assert_allclose(
        g[pad:, :3], (only1.compute_gradient(P) + only2.compute_gradient(P)).reshape(-1, 3), rtol=1e-13, atol=0.0
    )


def test_obstacle_contact_purity_and_pose_untouched() -> None:
    ob, _, s, P = _obstacle_patch("capsule", "barrier")
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P))
    oc.update_candidates(P)
    pose = ob.get_pose()
    cand = [c.copy() for c in oc._candidates]
    dx = -0.05 * np.ones_like(P)
    r1 = (
        oc.compute_energy(P),
        oc.compute_gradient(P),
        oc.compute_hessian(P).toarray(),
        oc.compute_max_step(P, dx),
        oc.compute_diagnostics(P),
    )
    r2 = (
        oc.compute_energy(P),
        oc.compute_gradient(P),
        oc.compute_hessian(P).toarray(),
        oc.compute_max_step(P, dx),
        oc.compute_diagnostics(P),
    )
    assert r1[0] == r2[0] and r1[3] == r2[3] and r1[4] == r2[4]
    np.testing.assert_array_equal(r1[1], r2[1])
    np.testing.assert_array_equal(r1[2], r2[2])
    for a, b in zip(cand, oc._candidates):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ob.get_pose()[0], pose[0])
    np.testing.assert_array_equal(ob.get_pose()[1], pose[1])


def test_obstacle_stiffness_scaling() -> None:
    _, _, s, P = _obstacle_patch("plane", "barrier")
    ob = _obstacle_setups()["plane"]()[0]
    bar = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), dhat_ratio=0.2, stiffness_ratio=3.0)
    pen = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P), potential="penalty", stiffness_ratio=3.0)
    assert bar.activation_distance == pytest.approx(0.2 * s.mean_edge_length, rel=1e-14)
    assert bar.stiffness == pytest.approx(3.0 * E_REF / (0.2 * s.mean_edge_length), rel=1e-14)
    assert pen.stiffness == pytest.approx(3.0 * E_REF / s.mean_edge_length, rel=1e-14)


def test_obstacle_contact_validation() -> None:
    ob, _, s, P = _obstacle_patch("plane", "barrier")
    n = 3 * len(P)
    with pytest.raises(ValueError):
        ObstacleContact(s, [], youngs_modulus=E_REF, n_dofs=n)
    with pytest.raises(ValueError):
        ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=n, potential="mortar")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=n - 3)
    with pytest.raises(ValueError):
        ObstacleContact(s, [ob], youngs_modulus=0.0, n_dofs=n)
    # Phase 3: friction is supported; invalid μ or ρ_f must be rejected (contract §1.6).
    for kw in (
        dict(friction=-0.2),
        dict(friction=np.nan),
        dict(friction=0.2, friction_smoothing_ratio=0.0),
        dict(friction=0.2, friction_smoothing_ratio=-1.0),
    ):
        with pytest.raises(ValueError):
            ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=n, **kw)
    oc_f = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=n, friction=0.2, friction_smoothing_ratio=2e-3)
    assert oc_f.friction is not None and oc_f.friction.coefficient == 0.2
    assert oc_f.friction.smoothing.smoothing_distance == pytest.approx(2e-3 * s.mean_edge_length, rel=1e-14)


@pytest.mark.parametrize("name", OBSTACLES)
def test_obstacle_model_max_step_is_safe(name: str) -> None:
    ob, phi, s, P = _obstacle_patch(name, "barrier", seed=4)
    rng = np.random.default_rng(9)
    dx = 0.05 * rng.standard_normal(P.shape)
    dx[:, 2] -= rng.uniform(0.0, 0.2, len(P))
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(P))
    oc.update_candidates(P, dx)
    alpha = oc.compute_max_step(P, dx)
    phi0 = phi(P)
    g = np.minimum(0.1 * phi0, oc.activation_distance)
    for t in np.linspace(0.0, alpha, 401):
        assert np.all(phi(P + t * dx) >= g * (1 - 1e-9))
    assert alpha < 1.0


# ---------------------------------------------------------------------------
# Integration: two Tet4 bodies from SolidDomain with node/DOF offsets
# ---------------------------------------------------------------------------


def test_two_solid_bodies_from_domain() -> None:
    from psierra.domain.solid import SolidDomain
    from psierra.element import Tet4Linear
    from psierra.material.hookean import Hookean
    from psierra.material.parameters import IsotropicElasticParameters
    from psierra.mesh.volumetric import VolumetricMesh

    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E_REF, poissons_ratio=0.3, mass_density=1.0)
    mat = Hookean(p)
    grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(0.5, 0.5, 0.5)).triangulate()
    d1 = SolidDomain(VolumetricMesh(grid), mat, Tet4Linear(mat))
    d2 = SolidDomain(VolumetricMesh(grid.copy()), mat, Tet4Linear(mat))
    n1 = d1.mesh.n_nodes
    s1 = ContactSurface.from_domain(d1, body_index=0)
    s2 = ContactSurface.from_domain(d2, body_index=1, dof_offset=d1.n_dofs, node_offset=n1)
    rho = 0.1
    probe = SurfaceContact(
        [s1, s2], self_contact=False, youngs_modulus=E_REF, n_dofs=d1.n_dofs + d2.n_dofs, dhat_ratio=rho
    )
    gap = 0.3 * probe.activation_distance
    x = np.vstack([d1.mesh.nodes, d2.mesh.nodes + [0.2, 0.15, 1.0 + gap]])
    x[n1:, :2] += 0.01 * np.random.default_rng(0).standard_normal((n1, 2))  # break exact alignment
    results = []
    for self_contact in (False, True):
        sc = SurfaceContact(
            [s1, s2], self_contact=self_contact, youngs_modulus=E_REF, n_dofs=d1.n_dofs + d2.n_dofs, dhat_ratio=rho
        )
        sc.update_candidates(x)
        results.append((sc.compute_energy(x), sc.compute_gradient(x), sc))
    (E0, g0, sc0), (E1, g1, _) = results
    assert E0 > 0.0
    assert E1 == pytest.approx(E0, rel=1e-14)  # the convex boxes have no self pair within d̂
    np.testing.assert_allclose(g1, g0, rtol=1e-12, atol=0.0)
    lin, ang = _momentum(g0, x, x.mean(axis=0))
    assert lin < 1e-10 and ang < 1e-10
    # Forces act near the interface only (edge–edge pairs across the top rim may load the far
    # end of a side-wall edge), pushing the bodies apart with equal and opposite resultants.
    f = -g0.reshape(-1, 3)
    loaded = np.flatnonzero(np.linalg.norm(f, axis=1) > 0)
    top1 = loaded[loaded < n1]
    bot2 = loaded[loaded >= n1]
    assert np.all(d1.mesh.nodes[top1, 2] >= 0.5) and np.all(d2.mesh.nodes[bot2 - n1, 2] <= 0.5)
    assert f[top1, 2].sum() < 0.0 < f[bot2, 2].sum()
    # FD gradient on the loaded DOFs.
    eps = 1e-7
    for node in loaded[:12]:
        for a in range(3):
            xp, xm = x.copy(), x.copy()
            xp[node, a] += eps
            xm[node, a] -= eps
            fd = (sc0.compute_energy(xp) - sc0.compute_energy(xm)) / (2 * eps)
            assert fd == pytest.approx(g0[3 * node + a], rel=1e-6, abs=1e-6 * np.abs(g0).max())
