"""Phase 3: lagged smoothed Coulomb friction (contract §1.6, ``LaggedFriction``).

E_f(x) = μ Σ_k λ_k f0(|u_k|),  u_k = P_k (Σ_i w_ki x_i − r_k^n),  f1 = f0' = 2y/ε_u − y²/ε_u² (y < ε_u), 1 otherwise.

Independent checks:
- central FD of E_f (gradient) and of ∇E_f (Hessian) with the PSD clamp
  disabled (tests only), in the smooth regime (y < ε_u) and in full slip,
  for SurfaceContact (two sheets, α = 1 and 1/2, with negative-λ correction
  terms present) and ObstacleContact (plane, sphere);
- the projected Hessian is PSD and differs from the unprojected one when
  negative-λ terms exist (so the projection is exercised);
- linear momentum Σ f = 0 exactly; angular momentum: every friction term is
  a tangential couple at separation |r_k| < d̂, so |Σ x × f| ≤ d̂ Σ μ|λ_k| f1
  (bound tested; exact balance is not a property of the formulation and is
  recorded as a strict xfail with numbers);
- magnitudes: full slip gives |f_T| = μ λ per obstacle vertex and μ F_N for a
  sheet sliding on a flat sheet; smooth regime gives μ λ f1(y) (closed form);
- the lagging loop: ``solve_lagged`` reports the relative change of the normal
  contact force correctly (recomputed with a frictionless twin contact) and
  flags non-convergence when the iteration budget is exhausted.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from _contact_reference import grid_sheet, rotation_matrix
from _contact_solver_helpers import DirichletManager, neohookean_block, top_bottom

import psierra.contact.friction as friction_module
from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.contact.model import ObstacleContact, SurfaceContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface

E_REF = 1.0e3
MU = 0.4
FD_RTOL = 1e-6


def _no_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable the eigenvalue clamp of LaggedFriction.compute_hessian (np.maximum(w, 0) → w)."""
    proxy = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    proxy.maximum = lambda a, b: a
    monkeypatch.setattr(friction_module, "np", proxy)


def _fd_grad(f, x: np.ndarray, h: float) -> np.ndarray:  # noqa: ANN001
    g = np.zeros(x.size)
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += h
        xm.flat[k] -= h
        g[k] = (f(xp) - f(xm)) / (2.0 * h)
    return g


def _fd_hess(grad, x: np.ndarray, h: float) -> np.ndarray:  # noqa: ANN001
    H = np.zeros((x.size, x.size))
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += h
        xm.flat[k] -= h
        H[:, k] = (grad(xp) - grad(xm)) / (2.0 * h)
    return H


def _sheets(alpha: float = 1.0, flat: bool = False, gap_ratio: float = 0.5, seed: int = 0):
    """Lower 4×4 sheet (h = 0.25) and an upper 3×3 sheet (h = 0.2), rotated 20°, at gap 0.5 d̂."""
    rng = np.random.default_rng(seed)
    XL, FL = grid_sheet(4, 4, 0.25)
    XL = XL - XL.mean(axis=0)
    if not flat:
        XL[:, 2] += 0.01 * rng.standard_normal(len(XL))
    XU, FU = grid_sheet(3, 3, 0.2)
    XU = XU - XU.mean(axis=0)
    XU = XU @ rotation_matrix(np.array([0.0, 0.0, 1.0]), np.deg2rad(20.0)).T + np.array([0.03, -0.02, 0.0])
    FU = FU[:, ::-1]  # faces the lower sheet
    nL = len(XL)
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(nL))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=nL + np.arange(len(XU)))
    n_dofs = 3 * (nL + len(XU))
    probe = SurfaceContact([sl, su], self_contact=False, youngs_modulus=E_REF, n_dofs=n_dofs)
    gap = gap_ratio * probe.activation_distance
    XU = XU + np.array([0.0, 0.0, (XL[:, 2].max() if not flat else 0.0) + gap])
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=nL + np.arange(len(XU)))
    sc = SurfaceContact(
        [sl, su], self_contact=False, youngs_modulus=E_REF, n_dofs=n_dofs, friction=MU, point_fraction=alpha
    )
    twin = SurfaceContact([sl, su], self_contact=False, youngs_modulus=E_REF, n_dofs=n_dofs, point_fraction=alpha)
    x = np.vstack([XL, XU])
    return sc, twin, x, nL


def _lag_with_slip(contact, x: np.ndarray, upper: np.ndarray, slip: np.ndarray) -> None:  # noqa: ANN001
    """Lag at x with anchor x^n = x − slip on the 'upper' rows (so u_k ≈ ±P slip)."""
    x_start = x.copy()
    x_start[upper] -= slip
    contact.update_candidates(x)
    contact.update_lagged_state(x, x_start)


def _surface_case(alpha: float, regime: str, seed: int = 0):
    sc, twin, x, nL = _sheets(alpha=alpha, seed=seed)
    eps = sc.friction.smoothing.smoothing_distance
    y = {"smooth": 0.45, "slip": 6.0}[regime] * eps
    upper = np.arange(nL, len(x))
    _lag_with_slip(sc, x, upper, np.array([y * np.cos(0.7), y * np.sin(0.7), 0.0]))
    rng = np.random.default_rng(seed + 5)
    x_eval = x + 0.05 * eps * rng.standard_normal(x.shape)
    return sc, x_eval, eps


@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_surface_friction_gradient_and_hessian_fd(alpha: float, regime: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sc, x, eps = _surface_case(alpha, regime)
    fr = sc.friction
    lam = np.concatenate([t.normal_force for t in fr.terms])
    assert np.any(lam > 0.0) and np.any(lam < 0.0), "correction terms with negative λ must be present"
    n = sc.n_dofs
    # Every active term is in the requested regime.
    ys = np.concatenate([y for _, _, y, _ in fr._evaluate(x)])
    assert np.all(ys < eps) if regime == "smooth" else np.all(ys > eps)
    h = 1e-3 * eps
    g = fr.compute_gradient(x, n)
    g_fd = _fd_grad(lambda v: fr.compute_energy(v.reshape(-1, 3)), x, h)
    assert np.linalg.norm(g_fd - g) / np.linalg.norm(g) < FD_RTOL
    _no_clamp(monkeypatch)
    H = fr.compute_hessian(x, n).toarray()
    H_fd = _fd_hess(lambda v: fr.compute_gradient(v.reshape(-1, 3), n), x, h)
    assert np.linalg.norm(H_fd - H) / np.linalg.norm(H) < FD_RTOL
    # Through the public contact API too (normal + friction).
    gc = sc.compute_gradient(x)
    gc_fd = _fd_grad(lambda v: sc.compute_energy(v.reshape(-1, 3)), x, h)
    assert np.linalg.norm(gc_fd - gc) / np.linalg.norm(gc) < FD_RTOL


@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_surface_friction_hessian_psd_and_projection_active(
    alpha: float, regime: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, x, _ = _surface_case(alpha, regime)
    H = sc.friction.compute_hessian(x, sc.n_dofs).toarray()
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    assert w.min() >= -1e-10 * np.abs(w).max()
    assert np.allclose(H, H.T, rtol=0.0, atol=1e-12 * np.abs(H).max())
    Hc = sc.compute_hessian(x).toarray()
    wc = np.linalg.eigvalsh(0.5 * (Hc + Hc.T))
    assert wc.min() >= -1e-10 * np.abs(wc).max()
    _no_clamp(monkeypatch)
    H_raw = sc.friction.compute_hessian(x, sc.n_dofs).toarray()
    assert np.linalg.norm(H_raw - H) > 1e-6 * np.linalg.norm(H)


def _obstacle_case(kind: str, regime: str):
    X, F = grid_sheet(3, 3, 0.3)
    X = X - X.mean(axis=0)
    s0 = ContactSurface.from_arrays(X, F)
    ob = PlaneObstacle([0, 0, 0], [0, 0, 1]) if kind == "plane" else SphereObstacle([0.0, 0.0, -1.0], 1.0)
    probe = ObstacleContact(s0, [ob], youngs_modulus=E_REF, n_dofs=3 * len(X))
    dh = probe.activation_distance
    if kind == "plane":
        X[:, 2] = 0.4 * dh + 0.1 * dh * np.random.default_rng(1).uniform(size=len(X))
    else:
        X = X + np.array([0.0, 0.0, 0.0])
        r = np.linalg.norm(X - np.array([0.0, 0.0, -1.0]), axis=1)
        X = np.array([0.0, 0.0, -1.0]) + (X - np.array([0.0, 0.0, -1.0])) * ((1.0 + 0.5 * dh) / r)[:, None]
    s = ContactSurface.from_arrays(X, F)
    oc = ObstacleContact(s, [ob], youngs_modulus=E_REF, n_dofs=3 * len(X), friction=MU)
    eps = oc.friction.smoothing.smoothing_distance
    y = {"smooth": 0.3, "slip": 4.0}[regime] * eps
    _lag_with_slip(oc, X, np.arange(len(X)), np.array([y, 0.3 * y, 0.0]))
    x_eval = X + 0.05 * eps * np.random.default_rng(2).standard_normal(X.shape)
    return oc, X, x_eval, eps, y


@pytest.mark.parametrize("kind", ["plane", "sphere"])
@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_obstacle_friction_gradient_and_hessian_fd(kind: str, regime: str, monkeypatch: pytest.MonkeyPatch) -> None:
    oc, _, x, eps, _ = _obstacle_case(kind, regime)
    fr, n = oc.friction, oc.n_dofs
    assert sum(len(t.normal_force) for t in fr.terms) == len(x)
    h = 1e-3 * eps
    g = fr.compute_gradient(x, n)
    assert (
        np.linalg.norm(_fd_grad(lambda v: fr.compute_energy(v.reshape(-1, 3)), x, h) - g) / np.linalg.norm(g) < FD_RTOL
    )
    _no_clamp(monkeypatch)
    H = fr.compute_hessian(x, n).toarray()
    H_fd = _fd_hess(lambda v: fr.compute_gradient(v.reshape(-1, 3), n), x, h)
    assert np.linalg.norm(H_fd - H) / np.linalg.norm(H) < FD_RTOL


@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_obstacle_friction_magnitude_closed_form(regime: str) -> None:
    """Per vertex on a plane: f_T = −μ λ f1(y) ŝ, λ = −∂E/∂φ = the vertex normal force."""
    oc, X, _, eps, y_nom = _obstacle_case("plane", regime)
    n = oc.n_dofs
    f_t = -oc.friction.compute_gradient(X, n).reshape(-1, 3)
    twin = ObstacleContact(oc.surface, oc.obstacles, youngs_modulus=E_REF, n_dofs=n)
    twin.update_candidates(X)
    f_n = -twin.compute_gradient(X).reshape(-1, 3)
    lam = f_n[:, 2]
    assert np.all(lam > 0.0)
    slip = np.array([y_nom, 0.3 * y_nom, 0.0])
    y = np.linalg.norm(slip)
    f1 = 1.0 if y >= eps else 2.0 * y / eps - y**2 / eps**2
    expected = -MU * lam[:, None] * f1 * (slip / y)[None, :]
    np.testing.assert_allclose(f_t, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max())
    diag = oc.compute_diagnostics(X)
    assert diag.total_friction_force == pytest.approx(MU * f1 * lam.sum(), rel=1e-10)


def test_sheet_full_slip_friction_equals_mu_times_normal_force() -> None:
    """Flat sheets in full slip: net tangential friction on the upper sheet = μ F_N, opposite the slip."""
    sc, twin, x, nL = _sheets(alpha=1.0, flat=True)
    eps = sc.friction.smoothing.smoothing_distance
    s_hat = np.array([np.cos(0.3), np.sin(0.3), 0.0])
    upper = np.arange(nL, len(x))
    _lag_with_slip(sc, x, upper, 5.0 * eps * s_hat)
    twin.update_candidates(x)
    f_n = -twin.compute_gradient(x).reshape(-1, 3)
    F_N = f_n[upper, 2].sum()
    assert F_N > 0.0
    f_t = -sc.friction.compute_gradient(x, sc.n_dofs).reshape(-1, 3)
    F_T = f_t[upper].sum(axis=0)
    assert np.linalg.norm(F_T) == pytest.approx(MU * F_N, rel=1e-10)
    np.testing.assert_allclose(F_T / np.linalg.norm(F_T), -s_hat, atol=1e-10)
    # The signed λ sum equals the diagnostic normal force.
    lam = np.concatenate([t.normal_force for t in sc.friction.terms])
    assert lam.sum() == pytest.approx(sc.compute_diagnostics(x).total_normal_force, rel=1e-12)


def _momentum(sc: SurfaceContact, x: np.ndarray) -> tuple[float, float, float, float]:
    f = -sc.friction.compute_gradient(x, sc.n_dofs).reshape(-1, 3)
    lin = np.linalg.norm(f.sum(axis=0))
    ang = np.linalg.norm(np.cross(x, f).sum(axis=0))
    scale_lin = np.abs(f).sum()
    scale_ang = (np.linalg.norm(x, axis=1)[:, None] * np.abs(f)).sum()
    return lin, ang, scale_lin, scale_ang


@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_surface_friction_linear_momentum_and_couple_bound(alpha: float, regime: str) -> None:
    sc, x, _ = _surface_case(alpha, regime)
    lin, ang, s_lin, _ = _momentum(sc, x)
    assert lin < 1e-12 * s_lin
    # |Σ x × f| = |Σ_k r_k × f_k| ≤ max|r_k| Σ_k |f_k| ≤ d̂ Σ μ|λ_k| f1(y_k).
    total = sc.compute_diagnostics(x).total_friction_force
    assert ang <= sc.activation_distance * total * (1.0 + 1e-10)


# Accepted by the user 2026-11-29 (contract Phase 3 status): the couple is bounded by
# d̂·F_f (tested separately); kept as strict xfail to document the inexact balance.
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Friction term forces are equal and opposite but act at closest points separated by r_k "
        "(|r_k| < d̂): Σ x × f = Σ r_k × f_k ≠ 0. Measured (gap 0.5 d̂, full slip): |Σ x×f| / Σ|x||f| = 2.2e-2 (α = 1), "
        "2.1e-2 (α = 1/2), i.e. |Σ x×f| = 0.52 d̂ Σ μ|λ|f1 (gap × friction force); far above 1e-10."
    ),
)
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_surface_friction_exact_angular_momentum(alpha: float) -> None:
    sc, x, _ = _surface_case(alpha, "slip")
    _, ang, _, s_ang = _momentum(sc, x)
    assert ang < 1e-10 * s_ang


# ---------------------------------------------------------------------------
# Lagging loop
# ---------------------------------------------------------------------------


def _lag_problem(friction: float = 0.5):
    dom = neohookean_block((2, 2, 2), origin=(0.0, 0.0, 0.03))
    X = dom.mesh.nodes
    top, _ = top_bottom(X)
    surf = ContactSurface.from_domain(dom)
    plane = PlaneObstacle([0, 0, 0], [0, 0, 1])
    oc = ObstacleContact(surf, [plane], youngs_modulus=1.0e3, n_dofs=dom.n_dofs, friction=friction)
    twin = ObstacleContact(surf, [plane], youngs_modulus=1.0e3, n_dofs=dom.n_dofs)
    corner = top[np.argsort(X[top, 0] + X[top, 1])[[0, -1]]]
    fixed = np.sort(np.concatenate([3 * corner, 3 * corner + 1]))
    free = np.setdiff1d(np.arange(dom.n_dofs), fixed)
    f = np.zeros(dom.n_dofs)
    f[3 * top + 2] = -300.0 / len(top)
    f[3 * top + 0] = 40.0 / len(top)
    return dom, oc, twin, free, fixed, f


def _normal_force(twin: ObstacleContact, x: np.ndarray) -> np.ndarray:
    twin.update_candidates(x)
    return -twin.compute_gradient(x)


@pytest.mark.parametrize("budget", [1, 10])
def test_lagging_loop_reports_change_and_convergence(budget: int) -> None:
    dom, oc, twin, free, fixed, f = _lag_problem()
    potential = IncrementalPotential(dom, [oc], linear_term=f)
    solver = IncrementalPotentialSolver(settings=NewtonSettings(residual_tolerance=1e-10, displacement_tolerance=1e-10))
    fn_start = _normal_force(twin, dom.current_nodes.copy())
    res = solver.solve_lagged(
        potential,
        np.zeros(dom.n_dofs),
        free,
        fixed,
        np.zeros(len(fixed)),
        lag_tolerance=1e-3,
        max_lag_iterations=budget,
    )
    assert res.converged, res.reason
    assert 1 <= res.friction_lag_iterations <= budget
    assert res.friction_lag_converged == (res.friction_lag_change < 1e-3)
    fn_end = _normal_force(twin, dom.current_nodes.copy())
    if budget == 1:
        # One solve with λ lagged at the start: reported change = |f_n(end) − f_n(start)| / |f_n(end)|.
        expected = np.linalg.norm(fn_end - fn_start) / np.linalg.norm(fn_end)
        assert res.friction_lag_change == pytest.approx(expected, rel=1e-8)
        assert expected > 1e-3
        assert not res.friction_lag_converged
    else:
        assert res.friction_lag_converged
        assert res.friction_lag_iterations >= 2
        # Equilibrium with the final lagged data: friction + normal reaction balance the lateral load
        # together with the two fixed corners; vertical balance holds exactly.
        assert fn_end[2::3].sum() == pytest.approx(300.0, rel=1e-6)


def test_lagging_without_friction_is_a_single_solve() -> None:
    dom, _, twin, free, fixed, f = _lag_problem()
    potential = IncrementalPotential(dom, [twin], linear_term=f)
    res = IncrementalPotentialSolver().solve_lagged(potential, np.zeros(dom.n_dofs), free, fixed, np.zeros(len(fixed)))
    assert res.converged
    assert res.friction_lag_iterations == 0
    assert res.friction_lag_converged


def test_update_lagged_state_is_the_only_mutation() -> None:
    """compute_* stay pure with friction: two calls give identical results and the lagged terms are unchanged."""
    sc, x, _ = _surface_case(1.0, "smooth")
    terms_before = [(t.normal_force.copy(), t.anchor.copy()) for t in sc.friction.terms]
    r1 = (sc.compute_energy(x), sc.compute_gradient(x), sc.compute_hessian(x).toarray(), sc.compute_diagnostics(x))
    r2 = (sc.compute_energy(x), sc.compute_gradient(x), sc.compute_hessian(x).toarray(), sc.compute_diagnostics(x))
    assert r1[0] == r2[0] and r1[3] == r2[3]
    np.testing.assert_array_equal(r1[1], r2[1])
    np.testing.assert_array_equal(r1[2], r2[2])
    for (lam, anc), t in zip(terms_before, sc.friction.terms):
        np.testing.assert_array_equal(lam, t.normal_force)
        np.testing.assert_array_equal(anc, t.anchor)


# ---------------------------------------------------------------------------
# Velocity smoothing for dynamics: ε_u = ε_v Δt (IPC; user decision 2026-11-29)
# ---------------------------------------------------------------------------


def _plane_sheet_contact(**kw):  # noqa: ANN003, ANN202
    X, F = grid_sheet(3, 3, 0.3)
    X = X - X.mean(axis=0)
    s0 = ContactSurface.from_arrays(X, F)
    plane = PlaneObstacle([0, 0, 0], [0, 0, 1])
    probe = ObstacleContact(s0, [plane], youngs_modulus=E_REF, n_dofs=3 * len(X))
    X[:, 2] = 0.5 * probe.activation_distance
    s = ContactSurface.from_arrays(X, F)
    return ObstacleContact(s, [plane], youngs_modulus=E_REF, n_dofs=3 * len(X), **kw), X


def _sheet_pair_contact(**kw):  # noqa: ANN003, ANN202
    sc, _, x, _ = _sheets()
    return SurfaceContact(list(sc.surfaces), self_contact=False, youngs_modulus=E_REF, n_dofs=sc.n_dofs, **kw), x


@pytest.mark.parametrize("builder", [_plane_sheet_contact, _sheet_pair_contact], ids=["obstacle", "surface"])
@pytest.mark.parametrize("bad", [0.0, -1e-3, np.nan, np.inf])
def test_friction_smoothing_velocity_validation(builder, bad: float) -> None:  # noqa: ANN001
    with pytest.raises(ValueError):
        builder(friction=MU, friction_smoothing_velocity=bad)


@pytest.mark.parametrize("builder", [_plane_sheet_contact, _sheet_pair_contact], ids=["obstacle", "surface"])
@pytest.mark.parametrize("dt", [1e-4, 2e-3, 0.5])
def test_set_time_step_sets_eps_u_to_eps_v_dt(builder, dt: float) -> None:  # noqa: ANN001
    c, _ = builder(friction=MU, friction_smoothing_velocity=3e-3)
    assert c.friction.smoothing.smoothing_distance == pytest.approx(1e-3 * c.mean_edge_length, rel=1e-14)
    c.set_time_step(dt)
    assert c.friction.smoothing.smoothing_distance == pytest.approx(3e-3 * dt, rel=1e-14)
    c.set_time_step(2.0 * dt)  # repeated calls follow the current Δt (adaptive stepping)
    assert c.friction.smoothing.smoothing_distance == pytest.approx(6e-3 * dt, rel=1e-14)
    for bad in (0.0, -dt, np.nan):
        with pytest.raises(ValueError):
            c.set_time_step(bad)


@pytest.mark.parametrize("builder", [_plane_sheet_contact, _sheet_pair_contact], ids=["obstacle", "surface"])
def test_set_time_step_without_friction_is_a_no_op(builder) -> None:  # noqa: ANN001
    for kw in ({}, {"friction_smoothing_velocity": 1e-3}):
        c, x = builder(**kw)
        c.update_candidates(x)
        e0, g0 = c.compute_energy(x), c.compute_gradient(x)
        c.set_time_step(1e-3)
        c.set_time_step(-1.0)  # not even validated: nothing to set
        assert c.friction is None
        assert c.compute_energy(x) == e0
        np.testing.assert_array_equal(c.compute_gradient(x), g0)


@pytest.mark.parametrize("builder", [_plane_sheet_contact, _sheet_pair_contact], ids=["obstacle", "surface"])
def test_set_time_step_requires_smoothing_velocity_with_friction(builder) -> None:  # noqa: ANN001
    c, _ = builder(friction=MU)
    with pytest.raises(ValueError):
        c.set_time_step(1e-3)


def test_frictional_dynamics_without_smoothing_velocity_raises_and_keeps_state() -> None:
    from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis

    dom = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0.0, 0.0, 0.03))
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=1.0e3,
        n_dofs=dom.n_dofs,
        friction=0.5,
    )
    v0 = np.tile([0.1, 0.0, -0.2], dom.mesh.n_nodes)
    dom.update_state(v=v0)
    u0 = dom.u.copy()
    eps_before = oc.friction.smoothing.smoothing_distance
    with pytest.raises(ValueError, match="friction_smoothing_velocity"):
        NonlinearDynamicAnalysis(dom).solve(
            DirichletManager(dom.n_dofs), np.zeros(dom.n_dofs), dt=1e-3, n_steps=2, contact=[oc], verbose=False
        )
    np.testing.assert_array_equal(dom.u, u0)
    np.testing.assert_array_equal(dom.v, v0)
    assert oc.friction.smoothing.smoothing_distance == eps_before


def test_dynamics_sets_eps_u_every_step() -> None:
    from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis

    dom = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0.0, 0.0, 0.03))
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=1.0e3,
        n_dofs=dom.n_dofs,
        friction=0.5,
        friction_smoothing_velocity=2e-3,
    )
    res = NonlinearDynamicAnalysis(dom).solve(
        DirichletManager(dom.n_dofs), np.zeros(dom.n_dofs), dt=5e-3, n_steps=2, contact=[oc], verbose=False
    )
    assert res.converged
    assert oc.friction.smoothing.smoothing_distance == pytest.approx(2e-3 * 5e-3, rel=1e-14)


def test_statics_after_dynamics_use_the_static_smoothing() -> None:
    """Contract: statics use ε_u = ρ_f h̄. A contact object reused after a dynamic run keeps ε_v Δt."""
    from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
    from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis

    dom = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0.0, 0.0, 0.03))
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=1.0e3,
        n_dofs=dom.n_dofs,
        friction=0.5,
        friction_smoothing_velocity=2e-3,
    )
    static_eps = 1e-3 * oc.mean_edge_length
    NonlinearDynamicAnalysis(dom).solve(
        DirichletManager(dom.n_dofs), np.zeros(dom.n_dofs), dt=5e-3, n_steps=1, contact=[oc], verbose=False
    )
    X = dom.mesh.nodes
    top, _ = top_bottom(X)
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
    f = np.zeros(dom.n_dofs)
    f[3 * top + 2] = -10.0 / len(top)
    NonlinearStaticAnalysis(dom).solve(mgr, f_ext=f, contact=[oc], n_steps=1, verbose=False, save_history=False)
    assert oc.friction.smoothing.smoothing_distance == pytest.approx(static_eps, rel=1e-14)


@pytest.mark.parametrize("regime", ["smooth", "slip"])
def test_friction_fd_with_velocity_smoothing(regime: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """FD of E_f gradient and Hessian with ε_u = ε_v Δt (much smaller than ρ_f h̄)."""
    c, X = _plane_sheet_contact(friction=MU, friction_smoothing_velocity=1e-3)
    c.set_time_step(2e-3)
    eps = c.friction.smoothing.smoothing_distance
    assert eps == pytest.approx(2e-6, rel=1e-14)
    y = {"smooth": 0.4, "slip": 3.0}[regime] * eps
    _lag_with_slip(c, X, np.arange(len(X)), np.array([y, -0.5 * y, 0.0]))
    x = X + 0.05 * eps * np.random.default_rng(3).standard_normal(X.shape)
    fr, n = c.friction, c.n_dofs
    ys = np.concatenate([yy for _, _, yy, _ in fr._evaluate(x)])
    assert np.all(ys < eps) if regime == "smooth" else np.all(ys > eps)
    h = 1e-3 * eps
    g = fr.compute_gradient(x, n)
    g_fd = _fd_grad(lambda v: fr.compute_energy(v.reshape(-1, 3)), x, h)
    assert np.linalg.norm(g_fd - g) / np.linalg.norm(g) < 1e-5
    _no_clamp(monkeypatch)
    H = fr.compute_hessian(x, n).toarray()
    H_fd = _fd_hess(lambda v: fr.compute_gradient(v.reshape(-1, 3), n), x, h)
    assert np.linalg.norm(H_fd - H) / np.linalg.norm(H) < 1e-5
