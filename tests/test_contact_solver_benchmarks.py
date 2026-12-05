"""Phase 3 gate benchmarks (contact contract §5, Phase 3), with line-search instrumentation.

1. Hertz: rigid sphere (R = 1) pressed into a linear-elastic block (E = 1,
   ν = 0.3), quarter model with symmetry planes, graded mesh (block 10a × 10a ×
   10a, roller bottom pushed up by δ_tot). Analytical (Johnson, *Contact
   Mechanics*, §4.2): E* = E/(1 − ν²), a = √(Rδ), F = (4/3) E* √R δ^{3/2},
   a³ = 3FR/(4E*). Contact radius from the second moment of the nodal contact
   forces, a² = (5/2) Σ f r² / Σ f (exact for the Hertz pressure p₀√(1 − r²/a²)).
   - Finite-block compliance: the bottom is a distance H = 10a below the
     surface, so the surface–bottom approach is c_geo δ with c_geo < 1 (the
     half-space displacement at depth H is subtracted). c_geo = 0.966 from
     linear Tet10 solves of this block under the exact Hertz pressure
     (0.968 at h = a/4, 0.964 at h = a/6), used for the Tet10 gate.
   - Tet4 (h = a/6, ratio 1.35): only the convergence of the barrier to the
     exact-contact (penalty κ̂ = 10³) solution on the same mesh is tested; that
     test prescribes δ_tot = 1.073 δ (an earlier Boussinesq estimate with the
     wrong sign, kept only as a load level). Tet4 at this resolution is far from
     Hertz (penalty reference +25 % in F at δ_tot = 0.966 δ).
   - Tet10 (h = a/4, ratio 1.4, 20.6k DOFs): the analytical gate.
2. Elastic block dropped on a rigid plane (3×3×3 Tet4 NeoHookean, E = 10⁴,
   ρ = 1, v₀ = −3, g = 196.2, bottom at z = 0.2), frictionless, undamped,
   backward Euler (decision D2 revised 2026-11-29). Gate: the total energy
   KE + Π_int − f_extᵀu + E_c never increases.
3. Block on an incline (gravity rotated by θ, plane z = 0), μ = 0.5:
   - tan θ < μ (θ = 20°): stick up to the accepted creep bound
     y ≤ f1⁻¹(r) ε_u per step, r = tan θ / μ, f1⁻¹(r) = 1 − √(1 − r);
   - tan θ > μ (θ = 35°): a = g (sin θ − μ cos θ). Backward Euler integrates a
     constant force exactly, so in full slip (per-step slip > ε_u, f1 = 1) the
     remaining error comes from lagging λ and elastic vibration.
Every run records the accepted line-search steps (gate "no step accepted with
residual growth").
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from _contact_solver_helpers import DirichletManager, LineSearchRecorder, neohookean_block

from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4Linear, Tet10Linear
from psierra.material import Hookean, IsotropicElasticParameters
from psierra.mesh import VolumetricMesh
from psierra.mesher.order import upgrade_tet4_to_tet10

# ---------------------------------------------------------------------------
# Hertz
# ---------------------------------------------------------------------------

HERTZ = dict(a=0.1, R=1.0, H=1.0, E=1.0, nu=0.3)


def _graded(h0: float, ratio: float, L: float) -> np.ndarray:
    c, h = [0.0], h0
    while c[-1] < L - 1e-12:
        c.append(min(L, c[-1] + h))
        h *= ratio
    return np.array(c)


def _hertz_run(rho_d: float | None, monkeypatch, order: int = 1, c_geo: float | None = None) -> dict:  # noqa: ANN001
    """rho_d=None: penalty reference (κ̂ = 1e3). order 1: Tet4 (h = a/6); order 2: Tet10 (h = a/4)."""
    a, R, H, E, nu = (HERTZ[k] for k in ("a", "R", "H", "E", "nu"))
    xs = _graded(a / 6.0, 1.35, H) if order == 1 else _graded(a / 4.0, 1.4, H)
    grid = pv.UnstructuredGrid(pv.RectilinearGrid(xs, xs, -xs[::-1]).cast_to_unstructured_grid().triangulate())
    if order == 2:
        grid = upgrade_tet4_to_tet10(grid)
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1.0)
    mat = Hookean(p)
    dom = SolidDomain(VolumetricMesh(grid), mat, (Tet4Linear if order == 1 else Tet10Linear)(mat))
    X = dom.mesh.nodes
    surf = ContactSurface.from_domain(dom)
    sphere = SphereObstacle([0.0, 0.0, R + 1e-4 * a], R)
    if rho_d is None:
        oc = ObstacleContact(
            surf, [sphere], youngs_modulus=E, n_dofs=dom.n_dofs, potential="penalty", stiffness_ratio=1e3
        )
    else:
        oc = ObstacleContact(surf, [sphere], youngs_modulus=E, n_dofs=dom.n_dofs, dhat_ratio=rho_d)
    delta = a * a / R
    if c_geo is None:
        c_geo = 1.0 + 2.0 * (3.0 - 2.0 * nu) * a / (3.0 * np.pi * (1.0 - nu) * H)  # = 1.073, load level only
    d_tot = c_geo * delta
    mgr = DirichletManager(dom.n_dofs)
    bot = np.flatnonzero(np.isclose(X[:, 2], -H))
    mgr.prescribe_dofs(3 * bot + 2, d_tot)
    mgr.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 0], 0.0)), 0.0)
    mgr.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 1], 0.0)) + 1, 0.0)
    rec = LineSearchRecorder().install(monkeypatch)
    res = NonlinearStaticAnalysis(dom).solve(
        mgr, contact=[oc], n_steps=3, nr_iterations=80, verbose=False, save_history=False
    )
    x = dom.current_nodes
    oc.update_candidates(x)
    fz = -oc.compute_gradient(x).reshape(-1, 3)[:, 2]  # ≤ 0: the sphere pushes the block down
    F = -4.0 * fz.sum()  # quarter model
    r2 = x[:, 0] ** 2 + x[:, 1] ** 2
    a_meas = np.sqrt(2.5 * (fz * r2).sum() / fz.sum())
    Es = E / (1.0 - nu**2)
    return dict(
        converged=res.converged,
        reason=res.failure_reason,
        F=F,
        a=a_meas,
        F_hertz=4.0 / 3.0 * Es * np.sqrt(R) * delta**1.5,
        a_hertz=a,
        a_of_F=(3.0 * F * R / (4.0 * Es)) ** (1.0 / 3.0),
        min_phi=float(oc.compute_min_distance(x)),
        growth=rec.residual_growth(),
        summary=rec.summary(),
    )


def test_hertz_barrier_converges_to_exact_contact_as_dhat_shrinks(monkeypatch) -> None:  # noqa: ANN001
    """Barrier vs penalty (exact-contact limit) on the same mesh, ρ_d = 0.01, 0.003, 0.001.

    Measured: F error +15.1 %, +4.1 %, +1.4 %; a error +5.6 %, +1.0 %, +0.3 %.
    """
    ref = _hertz_run(None, monkeypatch)
    assert ref["converged"], ref["reason"]
    errs_F, errs_a = [], []
    for rho in (0.01, 0.003, 0.001):
        r = _hertz_run(rho, monkeypatch)
        assert r["converged"], r["reason"]
        assert r["min_phi"] > 0.0
        assert not r["growth"], r["summary"]
        errs_F.append(r["F"] / ref["F"] - 1.0)
        errs_a.append(r["a"] / ref["a"] - 1.0)
    # Monotone convergence towards the exact-contact solution, roughly linear in d̂.
    assert errs_F[0] > errs_F[1] > errs_F[2] > 0.0, errs_F
    assert abs(errs_a[2]) < abs(errs_a[1]) < abs(errs_a[0]), errs_a
    assert errs_F[0] / errs_F[1] > 2.0 and errs_F[1] / errs_F[2] > 2.0
    assert abs(errs_F[2]) < 0.05 and abs(errs_a[2]) < 0.05


C_GEO_TET10 = 0.966


@pytest.mark.parametrize(
    "rho_d",
    [
        pytest.param(
            0.01,
            marks=pytest.mark.xfail(
                strict=True,
                reason=("barrier gap at ρ_d = 0.01 (d̂ = 6.6e-4 = 6.6 % of δ): F/F_H − 1 = +14.2 %, a/a_H − 1 = +3.2 %"),
            ),
        ),
        pytest.param(
            0.003,
            marks=pytest.mark.xfail(
                strict=True, reason=("barrier gap at ρ_d = 0.003 (d̂ = 2.0e-4): F/F_H − 1 = +7.0 %, a/a_H − 1 = +1.3 %")
            ),
        ),
        0.001,
    ],
)
def test_hertz_tet10_gate_against_analytical(rho_d: float, monkeypatch) -> None:  # noqa: ANN001
    """Gate: Tet10, F and a within 5 % of Hertz as d̂ → 0.

    Measured (approach 0.966 δ): ρ_d = 0.01 / 0.003 / 0.001 → F +14.2 / +7.0 / +4.9 %,
    a +3.2 / +1.3 / +0.7 %, a vs a_H(F) −1.3 / −1.0 / −0.9 %. Penalty (exact-contact
    limit, same mesh): F +3.8 %, a +0.4 % — the remaining FE error. The 4.9 % at
    ρ_d = 0.001 passes with little margin; it sits on the +3.8 % FE error (and moves by
    ≈1.5 × any error in c_geo). About 150 s per case.
    """
    r = _hertz_run(rho_d, monkeypatch, order=2, c_geo=C_GEO_TET10)
    assert r["converged"], r["reason"]
    assert r["min_phi"] > 0.0
    assert abs(r["a"] / r["a_hertz"] - 1.0) < 0.05
    assert abs(r["a"] / r["a_of_F"] - 1.0) < 0.05
    assert abs(r["F"] / r["F_hertz"] - 1.0) < 0.05


def test_tet10_volume_mesh_surface_maps_onto_nodes() -> None:
    """Prerequisite for Tet10 contact (ContactSurface.from_domain uses VolumetricMesh.surface).

    D3 (fixed 2026-11-29): minimal reproduction: a 2×2×2-cell box with spacing 0.1 upgraded to Tet10.
    ``extract_surface`` returns float32 points for quadratic cells, so the exact
    coordinate match in ``VolumetricMesh.surface`` (mesh/volumetric.py) fails
    with 'Surface points do not map one-to-one onto volume nodes' (distance
    5e-9). Tet4 with the same coordinates works.
    """
    grid = pv.UnstructuredGrid(pv.ImageData(dimensions=(3, 3, 3), spacing=(0.1, 0.1, 0.1)).triangulate())
    grid.points = np.asarray(grid.points, dtype=np.float64)
    VolumetricMesh(grid).surface  # Tet4: fine
    mesh10 = VolumetricMesh(upgrade_tet4_to_tet10(grid))
    surf = mesh10.surface
    np.testing.assert_array_equal(mesh10.nodes[surf.node_indices], surf.nodes)


# ---------------------------------------------------------------------------
# Drop test (backward Euler)
# ---------------------------------------------------------------------------


def _drop(dt: float, T: float, monkeypatch=None):  # noqa: ANN001, ANN202
    rec = LineSearchRecorder().install(monkeypatch) if monkeypatch is not None else None
    dom = neohookean_block((3, 3, 3), origin=(0.0, 0.0, 0.2), E=1.0e4, nu=0.3, rho=1.0)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])], youngs_modulus=1.0e4, n_dofs=dom.n_dofs
    )
    M = dom.assemble_mass_matrix()
    f = M @ np.tile([0.0, 0.0, -196.2], dom.mesh.n_nodes)
    dom.update_state(v=np.tile([0.0, 0.0, -3.0], dom.mesh.n_nodes))

    def energy() -> float:
        x = dom.current_nodes
        oc.update_candidates(x)
        return 0.5 * float(dom.v @ (M @ dom.v)) + dom.compute_strain_energy() - float(f @ dom.u) + oc.compute_energy(x)

    E, vz, zmin = [energy()], [-3.0], []
    analysis = NonlinearDynamicAnalysis(dom)
    mgr = DirichletManager(dom.n_dofs)
    for _ in range(int(round(T / dt))):
        res = analysis.solve(mgr, f, dt=dt, n_steps=1, contact=[oc], nr_iterations=50, verbose=False)
        assert res.converged
        zmin.append(float(dom.current_nodes[:, 2].min()))
        E.append(energy())
        vz.append(float(dom.v[2::3].mean()))
    return np.array(E), np.array(vz), np.array(zmin), rec


@pytest.mark.parametrize("dt", [2e-3, 1e-3])
def test_drop_on_plane_energy_never_increases(dt: float) -> None:
    """Gate (revised 2026-11-29): E = KE + Π_int − f_extᵀu + E_c never increases (computed independently).

    Measured dissipation (T = 0.4 s): the elastic block comes to rest; restitution
    (max rebound / impact centre-of-mass velocity) 0.44 at dt = 2e-3 and 0.65 at
    dt = 5e-4; the largest per-step change of E is negative (−2.8e-7 at dt = 2e-3).
    """
    E, vz, zmin, _ = _drop(dt, 0.15)
    assert np.all(zmin > 0.0)
    dE = np.diff(E)
    assert dE.max() <= 1e-10 * np.abs(E).max(), f"max energy increase {dE.max():.3e}"
    k = int(np.argmin(vz))
    assert vz[k] < -8.0  # impact speed ≈ √(3² + 2·196.2·0.2) ≈ 9.4 before the barrier acts
    restitution = -vz[k:].max() / vz[k]
    assert 0.0 < restitution < 1.0
    # Dissipation grows with dt (backward Euler): kept as a measured trend.
    assert E[-1] < E[0]


# ---------------------------------------------------------------------------
# Incline with friction (backward Euler)
# ---------------------------------------------------------------------------


def _incline(theta_deg: float, mu: float, n_steps: int, dt: float = 2e-3, monkeypatch=None):  # noqa: ANN001, ANN202
    E, g = 1.0e4, 9.81
    th = np.deg2rad(theta_deg)
    probe = ObstacleContact(
        ContactSurface.from_domain(neohookean_block((2, 2, 1), size=(1, 1, 0.5), E=E)),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=E,
        n_dofs=3 * 18,
    )
    z0 = 0.999 * probe.activation_distance  # just inside d̂: no initial impact
    dom = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0.0, 0.0, z0), E=E)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=E,
        n_dofs=dom.n_dofs,
        friction=mu,
        # ε_v [L/T]: the block slides at up to ~0.3 L/T, so 1e-3 is ~1/300 of the
        # sliding speed (IPC recommends ~1e-3 of the speed scale).
        friction_smoothing_velocity=1e-3,
    )
    M = dom.assemble_mass_matrix()
    f = M @ np.tile([g * np.sin(th), 0.0, -g * np.cos(th)], dom.mesh.n_nodes)
    rec = LineSearchRecorder().install(monkeypatch) if monkeypatch is not None else None
    analysis = NonlinearDynamicAnalysis(dom)
    mgr = DirichletManager(dom.n_dofs)
    xs, vs = [0.0], [0.0]
    for _ in range(n_steps):
        res = analysis.solve(mgr, f, dt=dt, n_steps=1, contact=[oc], nr_iterations=40, verbose=False)
        assert res.converged
        xs.append(float(dom.displacement[:, 0].mean()))
        vs.append(float(dom.v[0::3].mean()))
    eps = oc.friction.smoothing.smoothing_distance
    return np.array(xs), np.array(vs), eps, g, th, dom, rec


def test_incline_stick_creep_within_accepted_bound() -> None:
    """θ = 20°, μ = 0.5: r = tan θ/μ = 0.728, bound f1⁻¹(r) ε_u = 0.478 ε_u per step (measured: → 0.478).

    With velocity smoothing ε_u = ε_v dt the creep velocity is f1⁻¹(r) ε_v = 0.478 ε_v
    (4.8e-4 for ε_v = 1e-3), independent of dt.
    """
    # With ε_u = ε_v dt (velocity smoothing, user decision 2026-11-29) ε_u is 2e-6 here, so the
    # elastic shear of the block settling under the tangential load (decaying over ~150 steps, up to
    # ~11 ε_u per step at first) is visible in the mean x displacement; the slip bound is checked after it.
    xs, _, eps, _, th, dom, _ = _incline(20.0, 0.5, 300)
    r = np.tan(th) / 0.5
    bound = (1.0 - np.sqrt(1.0 - r)) * eps
    creep = np.diff(xs)
    steady = creep[200:]
    # 1 %: the bound uses the nominal ratio r = tan θ / μ, the solver the lagged normal force of the
    # deformed contact (measured steady creep 0.4796 ε_u vs nominal bound 0.4784 ε_u, +0.25 %).
    assert np.all(steady <= bound * (1.0 + 1e-2)), (
        f"max creep/step {steady.max() / eps:.4f} ε_u, bound {bound / eps:.4f} ε_u"
    )
    assert np.all(steady >= -1e-3 * eps)  # never moves uphill once settled
    assert steady[-1] > 0.9 * bound  # the bound is attained (measured 0.479 ε_u)
    assert xs[-1] < 1e-3  # total stick displacement (measured 4.0e-4 over 300 steps)
    assert dom.current_nodes[:, 2].min() > 0.0


def test_incline_slide_acceleration_in_full_slip() -> None:
    """θ = 35°, μ = 0.5, dt = 2e-3: a = g (sin θ − μ cos θ) = 1.609 where the per-step slip ≥ 1.05 ε_u.

    Measured: 1.6055 (−0.2 %).
    """
    dt = 2e-3
    xs, vs, eps, g, th, _, _ = _incline(35.0, 0.5, 200, dt=dt)
    a_exact = g * (np.sin(th) - 0.5 * np.cos(th))
    window = np.flatnonzero(np.diff(xs) >= 1.05 * eps) + 1
    assert len(window) > 50
    a_fit = np.polyfit(window * dt, vs[window], 1)[0]
    assert a_fit == pytest.approx(a_exact, rel=1e-2), f"a = {a_fit:.5f} vs {a_exact:.5f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "After the switch to velocity smoothing ε_u = ε_v dt (user decision 2026-11-29) the smoothing no longer "
        "depends on dt, but the block chatters on the barrier at small dt: fitted a over t ∈ [0.10, 0.2] s is "
        "1.608 (dt = 2e-3, −0.03 %), 1.649 (1e-3, +2.5 %), 1.708 (5e-4, +6.2 %) vs 1.609. Normal force at "
        "dt = 5e-4 ranges 0–2.8 m g cos θ (mean 0.957), friction stays exactly μ F_n; at dt = 2e-3 it is "
        "within ±3 %. Backward Euler damps the contact vibration less as dt shrinks (contract Phase 3 status)."
    ),
)
def test_incline_slide_acceleration_is_independent_of_dt() -> None:
    dt = 1e-3
    xs, vs, eps, g, th, _, _ = _incline(35.0, 0.5, 200, dt=dt)
    a_exact = g * (np.sin(th) - 0.5 * np.cos(th))
    t = np.arange(len(vs)) * dt
    w = (t >= 0.10) & (t <= 0.2)
    a_fit = np.polyfit(t[w], vs[w], 1)[0]
    assert a_fit == pytest.approx(a_exact, rel=1e-2)


# ---------------------------------------------------------------------------
# Gate: no accepted step with residual growth (dynamic benchmarks)
# ---------------------------------------------------------------------------


def _growth_case(name: str, monkeypatch) -> LineSearchRecorder:  # noqa: ANN001
    if name == "drop_dt2e-3":
        return _drop(2e-3, 0.15, monkeypatch)[3]
    if name == "incline_stick":
        return _incline(20.0, 0.5, 150, monkeypatch=monkeypatch)[6]
    return _incline(35.0, 0.5, 200, monkeypatch=monkeypatch)[6]


# Accepted by the user 2026-11-29 as a documented exception (contract Phase 3 status);
# kept as strict xfail to monitor the behaviour until it is revisited (PLAN.md §2.6).
_DYN_GROWTH = {
    "incline_stick": "energy (Armijo) line search accepted 9 of 624 non-predictor steps with ‖g_f‖ growth, "
    "worst ×3.84, with velocity smoothing ε_u = ε_v dt = 2e-6 (stiffer friction near stick)",
    "drop_dt2e-3": "energy (Armijo) line search accepted 2 of 146 non-predictor steps with ‖g_f‖ growth, "
    "worst ×1.89 (747 → 1285, α = 1) during impact; dt = 1e-3: 1 of 233, ×1.55",
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_DYN_GROWTH[n])) if n in _DYN_GROWTH else n
        for n in ("drop_dt2e-3", "incline_stick", "incline_slide")
    ],
)
def test_gate_no_residual_growth_dynamic_benchmarks(name: str, monkeypatch) -> None:  # noqa: ANN001
    rec = _growth_case(name, monkeypatch)
    assert rec.records
    assert not rec.residual_growth(), rec.summary()
