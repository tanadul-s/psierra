"""Phase 3: Newton solver for incremental potentials with contact (contract §3.2).

Checked properties (independent of the implementation's own bookkeeping):
- quadratic convergence on a smooth problem (NeoHookean block on a rigid
  plane, barrier contact; the plane's per-vertex barrier Hessian is rank one
  and PSD, so the PSD projection does not alter it and Newton must converge
  quadratically);
- gate "no step accepted with residual growth": every accepted line-search
  step is recorded by wrapping ``IncrementalPotentialSolver._line_search``
  (tests only) and ‖g_f‖ before/after is compared; predictor steps (prescribed
  DOFs still moving) are reported separately because Π is not a merit function
  while constraints move;
- CCD: along every accepted step x(u + t d), t ∈ [0, α], no vertex reaches
  the plane / sphere (φ > 0, and φ ≥ (1 − η) φ(0) for candidates), and for
  surface contact the brute-force minimum PT/EE distance stays positive;
- prescribed displacements reach their targets exactly;
- failed solves restore the last accepted state (static and dynamic);
- the residual-backtracking fallback for a domain without strain energy
  never accepts residual growth;
- force balance at convergence: Σ contact force = applied load.
"""

from __future__ import annotations

import numpy as np
import pytest
from _contact_reference import point_triangle_distance, segment_segment_distance
from _contact_solver_helpers import (
    SCENARIOS,
    DirichletManager,
    LineSearchRecorder,
    neohookean_block,
    scenario,
    top_bottom,
)

from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.contact.model import ObstacleContact, SurfaceContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface


def _plane_block(z0: float = 0.03, load: float = 200.0):
    dom = neohookean_block((2, 2, 2), origin=(0.0, 0.0, z0))
    X = dom.mesh.nodes
    top, _ = top_bottom(X)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])], youngs_modulus=1.0e3, n_dofs=dom.n_dofs
    )
    fixed = np.sort(np.concatenate([3 * top, 3 * top + 1]))
    free = np.setdiff1d(np.arange(dom.n_dofs), fixed)
    f = np.zeros(dom.n_dofs)
    f[3 * top + 2] = -load / len(top)
    return dom, oc, free, fixed, f


def test_quadratic_convergence_block_on_plane() -> None:
    dom, oc, free, fixed, f = _plane_block()
    potential = IncrementalPotential(dom, [oc], linear_term=f)
    solver = IncrementalPotentialSolver(
        settings=NewtonSettings(residual_tolerance=1e-14, displacement_tolerance=1e-14, max_iterations=40)
    )
    result = solver.solve(potential, np.zeros(dom.n_dofs), free, fixed, np.zeros(len(fixed)))
    assert result.converged, result.reason
    r = np.array(result.residual_history)
    scale = r[0]
    # Asymptotic range: residuals well above roundoff (1e-12 relative).
    e = r[r > 1e-12 * scale] / scale
    assert len(e) >= 4
    # Last three residuals above roundoff: order p = log(e3/e2)/log(e2/e1).
    e1, e2, e3 = e[-3:]
    order = np.log(e3 / e2) / np.log(e2 / e1)
    assert order > 1.8, f"convergence order {order:.2f}, residuals {r}"
    assert all(a == 1.0 for a in result.step_history[-3:])
    # Equilibrium: total contact force equals the applied load (200).
    x = dom.current_nodes
    oc.update_candidates(x)
    fc = -oc.compute_gradient(x).reshape(-1, 3)
    assert fc[:, 2].sum() == pytest.approx(200.0, rel=1e-10)
    assert np.all(x[:, 2] > 0.0)


def _run_recorded(name: str, monkeypatch, keep: bool = False):  # noqa: ANN001, ANN202
    recorder = LineSearchRecorder(keep_states=keep).install(monkeypatch)
    dom, contacts, mgr, f, n_steps = scenario(name)
    result = NonlinearStaticAnalysis(dom).solve(
        mgr, f_ext=f, contact=contacts, n_steps=n_steps, nr_iterations=60, verbose=False, save_history=False
    )
    return dom, contacts, mgr, result, recorder


# plane_force starts 0.08 above the plane with d̂ ≈ 0.057: no contact, K_ff singular in z.
# The regularized direction is still long (2.6e3), CCD caps α ≈ 3e-6, and Armijo on Π accepts
# the step although ‖g_f‖ grows 33.3 → 37.7 (×1.13). Measured, not decided (policy question).
# Accepted by the user 2026-11-29 as a documented exception (contract Phase 3 status);
# kept as strict xfail to monitor the behaviour until it is revisited (PLAN.md, P1).
_GROWTH_XFAIL = {
    "plane_force": "energy (Armijo) line search accepted a step with ‖g_f‖ growth ×1.13 "
    "(33.33 → 37.68, α = 2.7e-6 on a direction of size 2.6e3 from the regularized, singular K_ff before contact)",
    # Since the exact-first Newton matrix (contract §3.2 amendment 2026-12-07): load step 1,
    # exact contact Hessian, full step α = 1 decreases Π but ‖g_f‖ grows ×1.92. The run then
    # converges in [8, 4, 4] iterations, quadratically (projected only: [8, 8, 9], no growth).
    # Recorded under the same documented exception by user decision 2026-12-07 (option A).
    "two_blocks": "energy (Armijo) line search accepted an exact-Hessian full step (α = 1) with ‖g_f‖ "
    "growth ×1.92 (5.385 → 10.357) in load step 1",
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_GROWTH_XFAIL[n])) if n in _GROWTH_XFAIL else n
        for n in SCENARIOS
    ],
)
def test_gate_no_accepted_non_predictor_step_grows_residual(name: str, monkeypatch) -> None:  # noqa: ANN001
    _, _, _, result, rec = _run_recorded(name, monkeypatch)
    assert result.converged, result.failure_reason
    assert any(not r.predictor for r in rec.records)
    grow = rec.residual_growth()
    assert not grow, rec.summary()
    # Energy mode: every accepted non-predictor step decreased Π (Armijo).
    for r in rec.records:
        if not r.predictor and r.energy_mode:
            assert r.energy_after <= r.energy_before + 64 * np.finfo(float).eps * max(1.0, abs(r.energy_before))


@pytest.mark.parametrize("name", ["plane_displacement", "sphere_indent", "two_blocks"])
def test_predictor_steps_reach_prescribed_targets(name: str, monkeypatch) -> None:  # noqa: ANN001
    dom, _, mgr, result, rec = _run_recorded(name, monkeypatch)
    assert result.converged, result.failure_reason
    np.testing.assert_array_equal(dom.u[mgr.prescribed_dofs], mgr.prescribed_values)
    n_pred = sum(r.predictor for r in rec.records)
    assert n_pred >= 3  # at least one per load step
    # Measured fact: predictor steps may raise ‖g_f‖ (constraints move); recorded for the report.
    pred_growth = [r.residual_after / max(r.residual_before, 1e-300) for r in rec.records if r.predictor]
    assert all(np.isfinite(pred_growth))


def _plane_path_ok(X: np.ndarray, rows: np.ndarray, rec, eta: float, dhat: float) -> float:  # noqa: ANN001
    worst = np.inf
    for r in rec.records:
        x0 = (X + r.u.reshape(-1, 3))[rows]
        dx = r.d.reshape(-1, 3)[rows]
        phi0 = x0[:, 2]
        for t in np.linspace(0.0, r.alpha, 33):
            phi = x0[:, 2] + t * dx[:, 2]
            bound = np.minimum((1.0 - eta) * phi0, dhat)
            assert np.all(phi > 0.0)
            assert np.all(phi >= bound * (1.0 - 1e-9))
            worst = min(worst, float(phi.min()))
    return worst


@pytest.mark.parametrize("name", ["plane_force_in_contact", "plane_displacement"])
def test_ccd_accepted_steps_never_reach_the_plane(name: str, monkeypatch) -> None:  # noqa: ANN001
    dom, contacts, _, result, rec = _run_recorded(name, monkeypatch, keep=True)
    assert result.converged
    oc = contacts[0]
    worst = _plane_path_ok(dom.mesh.nodes, oc.surface.vertex_nodes, rec, 0.9, oc.activation_distance)
    assert worst > 0.0


def test_ccd_accepted_steps_never_reach_the_sphere(monkeypatch) -> None:  # noqa: ANN001
    dom, contacts, _, result, rec = _run_recorded("sphere_indent", monkeypatch, keep=True)
    assert result.converged
    oc = contacts[0]
    c, R = np.array([0.0, 0.0, 0.62]), 0.6
    rows = oc.surface.vertex_nodes
    X = dom.mesh.nodes
    for r in rec.records:
        x0 = (X + r.u.reshape(-1, 3))[rows]
        dx = r.d.reshape(-1, 3)[rows]
        phi0 = np.linalg.norm(x0 - c, axis=1) - R
        for t in np.linspace(0.0, r.alpha, 33):
            phi = np.linalg.norm(x0 + t * dx - c, axis=1) - R
            assert np.all(phi > 0.0)
            assert np.all(phi >= np.minimum(0.1 * phi0, oc.activation_distance) * (1.0 - 1e-9))


def _brute_min_distance(x: np.ndarray, sc: SurfaceContact) -> float:
    """min over cross-body vertex–triangle and edge–edge pairs (independent reference)."""
    xs = x[sc.vertex_nodes]
    vs, fs, es = sc._vertex_surface, sc._face_surface, sc._edge_surface
    best = np.inf
    for b in (0, 1):
        P = np.flatnonzero(vs == b)
        Fo = sc.faces[fs != b]
        pi, fi = np.meshgrid(P, np.arange(len(Fo)), indexing="ij")
        pi, fi = pi.ravel(), fi.ravel()
        tri = xs[Fo[fi]]
        d = point_triangle_distance(xs[pi], tri[:, 0], tri[:, 1], tri[:, 2])
        best = min(best, float(np.min(d)))
    Ea, Eb = sc.edges[es == 0], sc.edges[es == 1]
    ia, ib = np.meshgrid(np.arange(len(Ea)), np.arange(len(Eb)), indexing="ij")
    ea, eb = Ea[ia.ravel()], Eb[ib.ravel()]
    d = segment_segment_distance(xs[ea[:, 0]], xs[ea[:, 1]], xs[eb[:, 0]], xs[eb[:, 1]])
    return min(best, float(np.min(d)))


def test_ccd_accepted_steps_keep_surfaces_apart(monkeypatch) -> None:  # noqa: ANN001
    system, contacts, _, result, rec = _run_recorded("two_blocks", monkeypatch, keep=True)
    assert result.converged
    sc = contacts[0]
    X0 = np.vstack([b.mesh.nodes for b in system.bodies])
    worst = np.inf
    for r in rec.records:
        x0 = X0 + r.u.reshape(-1, 3)
        dx = r.d.reshape(-1, 3)
        d0 = _brute_min_distance(x0, sc)
        for t in np.linspace(0.0, r.alpha, 9)[1:]:
            d = _brute_min_distance(x0 + t * dx, sc)
            assert d > 0.0
            assert d >= min(0.1 * d0, sc.activation_distance) * (1.0 - 1e-9)
            worst = min(worst, d)
    assert worst > 0.0


def test_failed_static_step_restores_last_accepted_state() -> None:
    # Too few iterations: step 1 fails and must leave the start state (u = 0).
    dom2, contacts2, mgr2, f2, _ = scenario("plane_displacement")
    u0 = dom2.u.copy()
    res = NonlinearStaticAnalysis(dom2).solve(
        mgr2, f_ext=f2, contact=contacts2, n_steps=2, nr_iterations=2, verbose=False, save_history=False
    )
    assert not res.converged
    assert res.steps_completed == 0
    assert res.failure_reason
    np.testing.assert_array_equal(dom2.u, u0)
    np.testing.assert_array_equal(dom2.v, 0.0)


def test_failed_static_second_step_restores_first_step_state() -> None:
    """A converged state, then a further solve that fails: the converged state must be kept."""
    dom1, c1, m1, f1, _ = scenario("plane_displacement")
    r1 = NonlinearStaticAnalysis(dom1).solve(
        m1, f_ext=f1, contact=c1, n_steps=2, nr_iterations=60, verbose=False, save_history=False
    )
    assert r1.converged
    # Continue to a deeper indentation with a single iteration allowed: fails, keeps u_acc.
    u_acc = dom1.u.copy()
    X = dom1.mesh.nodes
    top, _ = top_bottom(X)
    m2 = DirichletManager(dom1.n_dofs)
    m2.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
    m2.prescribe_dofs(3 * top + 2, -0.4)
    r2 = NonlinearStaticAnalysis(dom1).solve(
        m2, f_ext=f1, contact=c1, n_steps=1, nr_iterations=1, verbose=False, save_history=False
    )
    assert not r2.converged
    np.testing.assert_array_equal(dom1.u, u_acc)


def test_failed_dynamic_step_restores_state() -> None:
    dom = neohookean_block((2, 2, 2), origin=(0.0, 0.0, 0.03))
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])], youngs_modulus=1.0e3, n_dofs=dom.n_dofs
    )
    v0 = np.tile([0.0, 0.0, -2.0], dom.mesh.n_nodes)
    dom.update_state(v=v0)
    u0, a0 = dom.u.copy(), dom.a.copy()
    mgr = DirichletManager(dom.n_dofs)
    res = NonlinearDynamicAnalysis(dom).solve(
        mgr, np.zeros(dom.n_dofs), dt=0.05, n_steps=3, contact=[oc], nr_iterations=1, verbose=False
    )
    assert not res.converged
    assert res.steps_completed == 0
    np.testing.assert_array_equal(dom.u, u0)
    np.testing.assert_array_equal(dom.v, v0)
    # The accepted start state carries the initial acceleration of the analysis,
    # M a_0 = f_ext + f_c(x_0) − f_int(u_0) (no supports, u_0 = 0 so f_int = 0).
    import scipy.sparse.linalg as spl

    x0 = dom.current_nodes
    oc.update_candidates(x0)
    a_expected = spl.spsolve(dom.assemble_mass_matrix().tocsc(), -oc.compute_gradient(x0))
    np.testing.assert_allclose(dom.a, a_expected, rtol=1e-9, atol=1e-9 * np.abs(a_expected).max())
    assert not np.array_equal(a0, a_expected)  # the start state really had a = 0 before solve()


def test_residual_backtracking_fallback_without_energy(monkeypatch) -> None:  # noqa: ANN001
    """Domain without strain energy: residual backtracking, never accepting ‖g_f‖ growth."""
    rec = LineSearchRecorder().install(monkeypatch)
    dom, contacts, mgr, f, n_steps = scenario("plane_force_in_contact_no_energy")
    assert not IncrementalPotential(dom, contacts).has_energy
    res = NonlinearStaticAnalysis(dom).solve(
        mgr, f_ext=f, contact=contacts, n_steps=n_steps, nr_iterations=60, verbose=False, save_history=False
    )
    assert res.converged, res.failure_reason
    assert all(not h.energy_line_search for h in res.newton_history)
    assert rec.records and all(not r.energy_mode for r in rec.records)
    c1 = 1e-4
    for r in rec.records:
        assert r.residual_after <= (1.0 - c1 * r.alpha) * r.residual_before * (1.0 + 1e-12)
    x = dom.current_nodes
    oc = contacts[0]
    oc.update_candidates(x)
    assert -oc.compute_gradient(x).reshape(-1, 3)[:, 2].sum() == pytest.approx(300.0, rel=1e-3)


@pytest.mark.parametrize("with_contact", [False, True])
def test_prescribed_rigid_translation_without_load_converges(with_contact: bool) -> None:
    """A prescribed rigid translation of a free block is an exact, stress-free equilibrium.

    Expected: convergence (all forces are zero up to roundoff). Measured: the
    convergence scale max(‖ℓ‖, ‖f_int‖, ‖f_c‖, first residual) is itself
    roundoff (first residual 0, ‖f_int‖ ~ 1e-13), so ‖g_f‖ ≤ tol·scale never
    holds and the line search then fails at roundoff (newton.py, ``scale`` /
    ``residual_ok`` in ``IncrementalPotentialSolver.solve``).
    """
    dom = neohookean_block((2, 2, 2), origin=(-0.5, -0.5, -1.0))
    X = dom.mesh.nodes
    bot = np.flatnonzero(np.isclose(X[:, 2], -1.0))
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1]), 0.0)
    mgr.prescribe_dofs(3 * bot + 2, 0.05)
    contacts = (
        [
            ObstacleContact(
                ContactSurface.from_domain(dom),
                [SphereObstacle([0, 0, 5.0], 1.0)],
                youngs_modulus=1.0e3,
                n_dofs=dom.n_dofs,
            )
        ]
        if with_contact
        else []
    )
    res = NonlinearStaticAnalysis(dom).solve(
        mgr, contact=contacts, n_steps=1, nr_iterations=25, verbose=False, save_history=False
    )
    assert res.converged, f"{res.failure_reason}; residuals {res.newton_history[0].residual_history[:5]}"
    np.testing.assert_allclose(dom.displacement[:, 2], 0.05, atol=1e-12)


def test_roundoff_floor_does_not_declare_false_convergence() -> None:
    """Adversarial case for the D1 roundoff floor 1e3·eps·max_i Σ_j|K_ij|·‖u‖_∞.

    A soft NeoHookean block (E = 1e3, bottom fixed, top load 100) and a
    separate, fully prescribed stiff body (E = 2e11, steel-like tool) that has
    been translated rigidly by 1000 (MultiBodySystem, no contact). The tool is
    irrelevant to the soft body's equilibrium, yet its rows set max_i Σ_j|K_ij|
    and its translation sets ‖u‖_∞, so the floor is ~1e3 × the soft body's
    resolvable roundoff. Expected: the same soft-body solution as with an
    unmoved soft tool (reference converges in 5 iterations to 3e-12).
    Measured: converged after 2 iterations with 9.1 % displacement error
    (shift 100: 3 iterations, 1.6e-3); newton.py ``floor`` uses global
    max row sum (prescribed rows included) and global ‖u‖_∞ (rigid motion included).
    """
    from psierra.multibody.system import MultiBodySystem

    def run(E_tool: float, shift: float) -> tuple[bool, np.ndarray]:
        soft = neohookean_block((2, 2, 2), E=1.0e3)
        tool = neohookean_block((1, 1, 1), size=(0.2, 0.2, 0.2), origin=(0.0, 0.0, 3.0), E=E_tool)
        system = MultiBodySystem([soft, tool])
        X = soft.mesh.nodes
        top, bot = top_bottom(X)
        mgr = DirichletManager(system.n_dofs)
        mgr.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1, 3 * bot + 2]), 0.0)
        td = soft.n_dofs + np.arange(tool.n_dofs)
        mgr.prescribe_dofs(td[0::3], 0.0)
        mgr.prescribe_dofs(td[1::3], 0.0)
        mgr.prescribe_dofs(td[2::3], shift)
        u0 = np.zeros(system.n_dofs)
        u0[td[2::3]] = shift  # the tool already sits at its prescribed position
        system.update_state(u=u0)
        f = np.zeros(system.n_dofs)
        f[3 * top + 2] = -100.0 / len(top)
        res = NonlinearStaticAnalysis(system).solve(
            mgr, f_ext=f, n_steps=1, nr_iterations=30, nr_tol=1e-10, verbose=False, save_history=False
        )
        return res.converged, system.u[: soft.n_dofs].copy()

    ok_ref, u_ref = run(1.0e3, 0.0)
    ok, u = run(2.0e11, 1000.0)
    assert ok_ref and ok
    err = np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)
    assert err < 1e-6, f"declared converged with relative displacement error {err:.2e}"
