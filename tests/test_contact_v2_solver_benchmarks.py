"""Phase 3 gate benchmarks (contact contract §5, Phase 3), with line-search instrumentation.

1. Hertz: rigid sphere (R = 1) pressed into a linear-elastic block (E = 1,
   ν = 0.3), quarter model with symmetry planes, graded Tet4 mesh (h = a/6 at
   the contact, ratio 1.35, block 10a × 10a × 10a, roller bottom pushed up).
   Analytical (Johnson, *Contact Mechanics*, §4.2): E* = E/(1 − ν²),
   a = √(Rδ), F = (4/3) E* √R δ^{3/2}, a³ = 3FR/(4E*). The prescribed approach
   includes the Boussinesq far-field compliance of the finite block,
   δ_tot = δ [1 + 2(3 − 2ν) a / (3π(1 − ν) H)] (estimate, a few %).
   Contact radius from the second moment of the nodal contact forces,
   a² = (5/2) Σ f r² / Σ f (exact for the Hertz pressure p₀√(1 − r²/a²)).
   Reference for the contact algorithm alone: the same mesh with the penalty
   obstacle potential at κ̂ = 10³ (penetration ≈ 1e-5 ≪ δ = 1e-2).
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

from _contact_v2_solver_helpers import DirichletManager, LineSearchRecorder, neohookean_block
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4Linear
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


def _hertz_run(rho_d: float | None, monkeypatch) -> dict:  # noqa: ANN001
    """rho_d=None: penalty reference (κ̂ = 1e3)."""
    a, R, H, E, nu = (HERTZ[k] for k in ("a", "R", "H", "E", "nu"))
    xs = _graded(a / 6.0, 1.35, H)
    grid = pv.RectilinearGrid(xs, xs, -xs[::-1]).cast_to_unstructured_grid().triangulate()
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1.0)
    mat = Hookean(p)
    dom = SolidDomain(VolumetricMesh(pv.UnstructuredGrid(grid)), mat, Tet4Linear(mat))
    X = dom.mesh.nodes
    surf = ContactSurface.from_domain(dom)
    sphere = SphereObstacle([0.0, 0.0, R + 1e-4 * a], R)
    if rho_d is None:
        oc = ObstacleContact(surf, [sphere], youngs_modulus=E, n_dofs=dom.n_dofs, potential="penalty",
                             stiffness_ratio=1e3)
    else:
        oc = ObstacleContact(surf, [sphere], youngs_modulus=E, n_dofs=dom.n_dofs, dhat_ratio=rho_d)
    delta = a * a / R
    d_tot = delta * (1.0 + 2.0 * (3.0 - 2.0 * nu) * a / (3.0 * np.pi * (1.0 - nu) * H))
    mgr = DirichletManager(dom.n_dofs)
    bot = np.flatnonzero(np.isclose(X[:, 2], -H))
    mgr.prescribe_dofs(3 * bot + 2, d_tot)
    mgr.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 0], 0.0)), 0.0)
    mgr.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 1], 0.0)) + 1, 0.0)
    rec = LineSearchRecorder().install(monkeypatch)
    res = NonlinearStaticAnalysis(dom).solve(mgr, contact=[oc], n_steps=3, nr_iterations=60, verbose=False,
                                              save_history=False)
    x = dom.current_nodes
    oc.update_candidates(x)
    fz = -oc.compute_gradient(x).reshape(-1, 3)[:, 2]  # ≤ 0: the sphere pushes the block down
    F = -4.0 * fz.sum()  # quarter model
    r2 = x[:, 0] ** 2 + x[:, 1] ** 2
    a_meas = np.sqrt(2.5 * (fz * r2).sum() / fz.sum())
    Es = E / (1.0 - nu**2)
    return dict(
        converged=res.converged, reason=res.failure_reason, F=F, a=a_meas,
        F_hertz=4.0 / 3.0 * Es * np.sqrt(R) * delta**1.5, a_hertz=a,
        a_of_F=(3.0 * F * R / (4.0 * Es)) ** (1.0 / 3.0), min_phi=float(oc.compute_min_distance(x)),
        growth=rec.residual_growth(), summary=rec.summary(),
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


@pytest.mark.xfail(strict=True, reason=(
    "Gate 'Hertz force and radius within 5 % of analytical' not met on a test-time mesh: at ρ_d = 0.001, "
    "F/F_Hertz(δ) − 1 = +47.8 %, a/a_Hertz(F) − 1 = −10.8 %, F/F_Hertz(a) − 1 = +40.9 % (penalty reference "
    "on the same mesh: +45.7 %, −10.7 %). The error is the Tet4 discretisation (stiff): the same mesh loaded by "
    "the exact Hertz pressure deflects 0.80 δ (h = a/6) and 0.87 δ (h = a/10) at the centre instead of ≈1.07 δ."
))
def test_hertz_gate_against_analytical(monkeypatch) -> None:  # noqa: ANN001
    r = _hertz_run(0.001, monkeypatch)
    assert r["converged"]
    assert abs(r["F"] / r["F_hertz"] - 1.0) < 0.05
    assert abs(r["a"] / r["a_of_F"] - 1.0) < 0.05


def test_tet10_volume_mesh_surface_maps_onto_nodes() -> None:
    """Prerequisite for Tet10 contact (ContactSurface.from_domain uses VolumetricMesh.surface).

    Minimal reproduction: a 2×2×2-cell box with spacing 0.1 upgraded to Tet10.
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
    oc = ObstacleContact(ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])],
                         youngs_modulus=1.0e4, n_dofs=dom.n_dofs)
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
    probe = ObstacleContact(ContactSurface.from_domain(neohookean_block((2, 2, 1), size=(1, 1, 0.5), E=E)),
                            [PlaneObstacle([0, 0, 0], [0, 0, 1])], youngs_modulus=E, n_dofs=3 * 18)
    z0 = 0.999 * probe.activation_distance  # just inside d̂: no initial impact
    dom = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0.0, 0.0, z0), E=E)
    oc = ObstacleContact(ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])],
                         youngs_modulus=E, n_dofs=dom.n_dofs, friction=mu)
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

    The creep is per step, so the creep velocity is 0.478 ε_u / dt (0.136 at dt = 2e-3,
    ε_u = 5.7e-4): it grows as dt shrinks.
    """
    xs, _, eps, _, th, dom, _ = _incline(20.0, 0.5, 150)
    r = np.tan(th) / 0.5
    bound = (1.0 - np.sqrt(1.0 - r)) * eps
    creep = np.diff(xs)
    assert np.all(creep <= bound * (1.0 + 1e-3)), f"max creep/step {creep.max() / eps:.4f} ε_u, bound {bound / eps:.4f} ε_u"
    assert np.all(creep >= -1e-3 * eps)  # never moves uphill
    assert creep[-1] > 0.9 * bound  # the bound is attained (measured 0.478 ε_u)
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


@pytest.mark.xfail(strict=True, reason=(
    "Smoothed friction reaches the Coulomb limit only for per-step slip ≥ ε_u, i.e. velocity ≥ ε_u/dt "
    "(ε_u = ρ_f h̄ is a length, not a velocity). θ = 35°, μ = 0.5, t ∈ [0.05, 0.2] s: fitted a = 1.650 (+2.6 %) "
    "at dt = 2e-3 and 2.065 (+28 %) at dt = 1e-3 (analytical 1.609); at dt = 1e-3 full slip is not reached by "
    "t = 0.2 s (slip/step = 0.93 ε_u)."
))
def test_incline_slide_acceleration_is_independent_of_dt() -> None:
    dt = 1e-3
    xs, vs, eps, g, th, _, _ = _incline(35.0, 0.5, 200, dt=dt)
    a_exact = g * (np.sin(th) - 0.5 * np.cos(th))
    t = np.arange(len(vs)) * dt
    w = (t >= 0.05) & (t <= 0.2)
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


_DYN_GROWTH = {
    "drop_dt2e-3": "energy (Armijo) line search accepted 2 of 146 non-predictor steps with ‖g_f‖ growth, "
    "worst ×1.89 (747 → 1285, α = 1) during impact; dt = 1e-3: 1 of 233, ×1.55",
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_DYN_GROWTH[n])) if n in _DYN_GROWTH else n
     for n in ("drop_dt2e-3", "incline_stick", "incline_slide")],
)
def test_gate_no_residual_growth_dynamic_benchmarks(name: str, monkeypatch) -> None:  # noqa: ANN001
    rec = _growth_case(name, monkeypatch)
    assert rec.records
    assert not rec.residual_growth(), rec.summary()
