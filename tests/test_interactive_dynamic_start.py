"""
Verification of the start state, prescribed displacements and energies of ``InteractiveDynamicSimulation``.

References: a dense generalized-alpha integrator written here from Chung & Hulbert (1993), the offline
analyses ``LinearDynamicAnalysis`` / ``NonlinearDynamicAnalysis``, static solutions, rigid motion, and
conservation of energy. Units: mm-g-s (stress in Pa, force in uN, energy in nJ).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from test_region_materials_phase2 import (
    BRAIN,
    TUMOR,
    add_skin,
    brain,
    displacement_field,
    elastic_pair,
    elastic_parameters,
    make_box,
    neo_hookean_energy,
    reference_kinematics,
    region_domain,
    relative_error,
    viscoelastic_pair,
)

from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.linear_dynamic import LinearDynamicAnalysis
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_linear import Tet10Linear
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.material.hookean import Hookean

GRAVITY = 9810.0  # mm/s^2
PULL = 0.8  # mm, on a body of 30 mm
States = list[tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Case:
    """Ingredients of an initial value problem."""

    pull: float = 0.0
    deformed: bool = False
    velocity: float = 0.0  # mm/s
    gravity: float = 0.0
    alpha: float = 0.0  # 1/s
    beta: float = 0.0  # s


CASES = {
    "prescribed": Case(pull=PULL),
    "deformed": Case(deformed=True),
    "velocity": Case(velocity=80.0),
    "gravity": Case(gravity=GRAVITY),
    "damped": Case(pull=PULL, velocity=80.0, alpha=5.0, beta=2e-3),
    "all": Case(-PULL, True, 80.0, GRAVITY, 5.0, 2e-3),
}

LINEAR_BODIES = ["tet4", "tet10", "regions", "skin"]
NONLINEAR_BODIES = ["linear", "TL", "UL", "fbar", "tet10-TL", "regions", "skin", "corotational skin", "viscoelastic"]


def make_domain(body: str, nonlinear: bool) -> Domain:
    cells = (2, 1, 1) if body.startswith(("tet10", "corotational")) else (3, 1, 1)
    if not nonlinear:
        element: type[Element] = Tet10Linear if body == "tet10" else Tet4Linear
        mesh = make_box(element, cells=cells)
        soft, stiff = (Hookean(elastic_parameters(E, nu)) for E, nu in ((3000.0, 0.45), (15000.0, 0.3)))
        if body == "regions":
            return region_domain(mesh, element, {BRAIN: soft, TUMOR: stiff})
        solid = SolidDomain(mesh, soft, element(soft))
        return add_skin(solid) if body == "skin" else solid
    if body == "linear":
        return make_domain("tet4", nonlinear=False)
    elements = {"UL": Tet4UpdatedLagrangian, "fbar": Tet4Fbar, "tet10-TL": Tet10TotalLagrangian}
    element = elements.get(body, Tet4TotalLagrangian)
    mesh = make_box(element, cells=cells)
    if body == "regions":
        return region_domain(mesh, element, elastic_pair())
    if body == "viscoelastic":
        return region_domain(mesh, element, viscoelastic_pair())
    material = brain()
    solid = SolidDomain(mesh, material, element(material))
    if body == "skin":
        return add_skin(solid)
    return add_skin(solid, Shell3Corotational) if body == "corotational skin" else solid


def solid_nodes(domain: Domain) -> np.ndarray:
    return domain.mesh.nodes


def supports(domain: Domain, pull: float) -> DirichletManager:
    """Clamps the face x = 0 and prescribes u_x = u_z = ``pull`` on the opposite face (0: also held)."""
    x = solid_nodes(domain)[:, 0]
    manager = DirichletManager(domain.n_dofs)
    left, right = np.flatnonzero(x < 3.0), np.flatnonzero(x > x.max() - 3.0)
    manager.prescribe_dofs((3 * left[:, None] + np.arange(3)).ravel(), 0.0)
    manager.prescribe_dofs(np.concatenate([3 * right, 3 * right + 2]), pull)
    return manager


def initial_value_problem(domain: Domain, case: Case) -> tuple[DirichletManager, np.ndarray, RayleighDamping]:
    """Writes u0 and v0 to the domain; returns supports, load and damping."""
    X = solid_nodes(domain)
    u, v = np.zeros(domain.n_dofs), np.zeros(domain.n_dofs)
    if case.deformed:
        u[: X.size] = 0.4 * displacement_field(X) * np.repeat(X[:, 0] / 30.0, 3)
    if case.velocity:
        v[: X.size] = case.velocity * np.sin(np.arange(X.size))
    f = np.zeros(domain.n_dofs)
    if case.gravity:
        g = np.zeros(domain.n_dofs)
        g[2 : X.size : 3] = -case.gravity
        f = domain.assemble_mass_matrix() @ g
    domain.update_state(u=u, v=v)
    return supports(domain, case.pull), f, RayleighDamping(case.alpha, case.beta)


def simulate(simulation: InteractiveDynamicSimulation, n_steps: int) -> States:
    def state() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return simulation.u_full.copy(), simulation.v_full.copy(), simulation.a_full.copy()

    states = [state()]
    for _ in range(n_steps):
        simulation.step()
        states.append(state())
    return states


class Recorder:
    """Output writer that keeps u, v, a."""

    def __init__(self) -> None:
        self.states: States = []

    def add_timestep(self, domain: Domain, **_: object) -> None:
        self.states.append((domain.u.copy(), domain.v.copy(), domain.a.copy()))

    def write(self) -> None: ...


def dense_generalized_alpha(
    domain: Domain, manager: DirichletManager, f: np.ndarray, damping: RayleighDamping, dt: float, rho: float, n: int
) -> States:
    """
    Linear generalized-alpha method, solved for a_{n+1} with all DOFs kept in K u:
    M a_m + C v_f + K u_f = f,  x_f = (1 - af) x_{n+1} + af x_n,  a_m = (1 - am) a_{n+1} + am a_n.
    """
    K, M = domain.assemble_stiffness_matrix().toarray(), domain.assemble_mass_matrix().toarray()
    C = damping.alpha * M + damping.beta * K
    am, af = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
    gamma, beta = 0.5 - am + af, 0.25 * (1.0 - am + af) ** 2
    free, fixed = manager.free_dofs, manager.prescribed_dofs
    ff = np.ix_(free, free)
    u, v, a = domain.u.copy(), domain.v.copy(), np.zeros(domain.n_dofs)
    u[fixed], v[fixed] = manager.prescribed_values, 0.0
    a[free] = np.linalg.solve(M[ff], (f - C @ v - K @ u)[free])
    A = (1.0 - am) * M + (1.0 - af) * (gamma * dt * C + beta * dt**2 * K)
    states = [(u.copy(), v.copy(), a.copy())]
    for _ in range(n):
        u_star = u + dt * v + dt**2 * (0.5 - beta) * a
        v_star = v + dt * (1.0 - gamma) * a
        r = f - am * M @ a - C @ ((1.0 - af) * v_star + af * v) - K @ ((1.0 - af) * u_star + af * u)
        a_new = np.zeros_like(a)
        a_new[free] = np.linalg.solve(A[ff], r[free])
        u, v, a = u_star + beta * dt**2 * a_new, v_star + gamma * dt * a_new, a_new
        states.append((u.copy(), v.copy(), a.copy()))
    return states


def assert_same_motion(actual: States, expected: States, tol: float) -> None:
    """Largest error of u, v and a over the run, relative to the largest value of each in the run."""
    assert len(actual) == len(expected)
    for name, x, y in zip("uva", zip(*actual, strict=True), zip(*expected, strict=True), strict=True):
        error, size = np.abs(np.array(x) - np.array(y)).max(), np.abs(np.array(y)).max()
        assert size > 0.0
        assert error <= tol * size, f"{name}: {error / size:.2e}"


# =============================================================================
# Linear mode
# =============================================================================


class TestLinearMode:
    @staticmethod
    def check(body: str, case: Case, rho: float, dt: float, n: int = 12) -> None:
        domain = make_domain(body, nonlinear=False)
        manager, f, damping = initial_value_problem(domain, case)
        expected = dense_generalized_alpha(domain, manager, f, damping, dt, rho, n)
        offline = make_domain(body, nonlinear=False)
        initial_value_problem(offline, case)
        recorder = Recorder()
        LinearDynamicAnalysis(offline, damping, spectral_radius=rho).solve(
            manager, f, dt, n, writer=recorder, verbose=False
        )
        simulation = InteractiveDynamicSimulation(domain, damping, manager, dt, rho, f)
        actual = simulate(simulation, n)
        assert_same_motion(actual, expected, 1e-8)
        assert_same_motion(actual, recorder.states, 1e-8)

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("body", LINEAR_BODIES)
    def test_same_motion_as_references(self, body: str, case: str) -> None:
        self.check(body, CASES[case], 0.8, 5e-3)

    @pytest.mark.parametrize("dt", [1e-4, 2e-3, 0.1])
    @pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
    def test_time_integration_parameters(self, rho: float, dt: float) -> None:
        self.check("tet4", CASES["all"], rho, dt)

    @pytest.mark.parametrize("body", LINEAR_BODIES)
    @pytest.mark.parametrize("dt", [1e-3, 2e-2])
    def test_energy_is_conserved_with_a_moved_boundary(self, body: str, dt: float) -> None:
        """rho = 1 is the midpoint rule: 1/2 v M v + 1/2 u K u is constant because constant supports do no work."""
        domain = make_domain(body, nonlinear=False)
        manager, _, _ = initial_value_problem(domain, Case(pull=PULL, deformed=True, velocity=40.0))
        K, M = domain.assemble_stiffness_matrix(), domain.assemble_mass_matrix()
        simulation = InteractiveDynamicSimulation(domain, None, manager, dt, 1.0)
        start, kinetic = simulation.total_energy, []
        for _ in range(100):
            u, v = simulation.u_full, simulation.v_full
            assert simulation.strain_energy == pytest.approx(0.5 * u @ K @ u, rel=1e-10)
            assert simulation.kinetic_energy == pytest.approx(0.5 * v @ M @ v, rel=1e-10, abs=1e-10 * start)
            assert simulation.total_energy == pytest.approx(start, rel=1e-8)
            kinetic.append(simulation.kinetic_energy)
            simulation.step()
        assert np.ptp(kinetic) > 0.1 * start  # energy is really exchanged

    @pytest.mark.parametrize("body", LINEAR_BODIES)
    def test_damped_run_ends_at_the_static_solution(self, body: str) -> None:
        domain = make_domain(body, nonlinear=False)
        manager, f, _ = initial_value_problem(domain, Case(pull=PULL, gravity=GRAVITY))
        K, free, fixed = domain.assemble_stiffness_matrix().toarray(), manager.free_dofs, manager.prescribed_dofs
        u = np.zeros(domain.n_dofs)
        u[fixed] = manager.prescribed_values
        u[free] = np.linalg.solve(K[np.ix_(free, free)], (f - K @ u)[free])
        simulation = InteractiveDynamicSimulation(domain, RayleighDamping(40.0, 0.01), manager, 0.02, 0.5, f)
        for _ in range(400):
            simulation.step()
        assert relative_error(simulation.u_full, u) < 1e-8
        assert simulation.strain_energy == pytest.approx(0.5 * u @ K @ u, rel=1e-8)


# =============================================================================
# Nonlinear mode
# =============================================================================


def nonlinear_simulation(domain: Domain, case: Case, dt: float = 5e-3, rho: float = 0.8, **options: object):  # noqa: ANN201
    manager, f, damping = initial_value_problem(domain, case)
    settings = {"nr_max_iter": 60, "nr_tol": 1e-10, "modified_newton": False} | options
    return InteractiveDynamicSimulation(domain, damping, manager, dt, rho, f, nonlinear=True, **settings)


def overloaded_simulation(body: str, factor: float) -> InteractiveDynamicSimulation:
    """Default Newton settings, dt = 0.02 s, ``factor`` times the weight at once."""
    domain = make_domain(body, nonlinear=True)
    manager, f, damping = initial_value_problem(domain, Case(gravity=factor * GRAVITY))
    return InteractiveDynamicSimulation(domain, damping, manager, 0.02, 0.8, f, nonlinear=True)


class TestNonlinearMode:
    @staticmethod
    def check(body: str, case: Case, rho: float, dt: float, modified: bool, n: int = 6) -> None:
        offline = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(offline, case)
        recorder = Recorder()
        result = NonlinearDynamicAnalysis(offline, damping, spectral_radius=rho).solve(
            manager, f, dt, n, nr_iterations=30, nr_tol=1e-10, writer=recorder, verbose=False
        )
        assert result.converged
        domain = make_domain(body, nonlinear=True)
        actual = simulate(nonlinear_simulation(domain, case, dt, rho, modified_newton=modified), n)
        assert_same_motion(actual, recorder.states, 1e-6)

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize("body", NONLINEAR_BODIES)
    def test_same_motion_as_analysis(self, body: str, case: str) -> None:
        self.check(body, CASES[case], 0.8, 5e-3, modified=False)

    @pytest.mark.parametrize("body", ["TL", "UL", "fbar", "viscoelastic"])
    def test_modified_newton(self, body: str) -> None:
        self.check(body, CASES["all"], 0.8, 5e-3, modified=True)

    @pytest.mark.parametrize("dt", [1e-4, 1e-3, 5e-3])
    @pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize("body", ["TL", "viscoelastic"])
    def test_time_integration_parameters(self, body: str, rho: float, dt: float) -> None:
        self.check(body, CASES["all"], rho, dt, modified=False)

    @pytest.mark.parametrize("case", ["prescribed", "deformed", "all"])
    @pytest.mark.parametrize("body", NONLINEAR_BODIES)
    def test_initial_balance(self, body: str, case: str) -> None:
        """M_ff a0 = f - C v0 - f_int(u0) with forces of an independent domain (history: instantaneous response)."""
        domain, other = make_domain(body, nonlinear=True), make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(other, CASES[case])
        free, fixed = manager.free_dofs, manager.prescribed_dofs
        M = other.assemble_mass_matrix()
        if other.has_material_history:
            other.set_time_step(0.0)
        C = damping.alpha * M + damping.beta * other.assemble_stiffness_matrix()
        u, v = other.u.copy(), other.v.copy()
        u[fixed], v[fixed] = manager.prescribed_values, 0.0
        other.update_state(u=u, v=v)
        expected = f - C @ v - other.assemble_internal_force_vector()

        simulation = nonlinear_simulation(domain, CASES[case])
        np.testing.assert_array_equal(domain.u, u)
        np.testing.assert_array_equal(domain.v, v)
        assert np.all(domain.a[fixed] == 0.0)
        assert relative_error((M @ simulation.a_full)[free], expected[free]) < 1e-9

    @pytest.mark.parametrize("body", ["TL", "UL", "fbar", "regions", "viscoelastic"])
    def test_damped_run_ends_at_the_static_solution(self, body: str) -> None:
        """Viscoelastic: ends at the long-term moduli, i.e. at the static solution after a long time."""
        case = Case(pull=PULL, gravity=GRAVITY, alpha=40.0, beta=0.01)
        simulation = nonlinear_simulation(
            make_domain(body, nonlinear=True), case, 0.03, 0.8, nr_tol=1e-6, modified_newton=True
        )
        for _ in range(300 if simulation.domain.has_material_history else 150):
            simulation.step()
        domain = make_domain(body, nonlinear=True)
        manager, f, _ = initial_value_problem(domain, case)
        if domain.has_material_history:
            # Equilibrium of the simulation at rest: no residual after a further, infinitely long relaxation
            domain.update_state(u=simulation.u_full)
            domain.set_time_step(1e6)
            r = (f - domain.assemble_internal_force_vector())[manager.free_dofs]
            assert np.linalg.norm(r) < 1e-5 * np.linalg.norm(f[manager.free_dofs])
            return
        result = NonlinearStaticAnalysis(domain).solve(manager, f, n_steps=2, nr_tol=1e-10, verbose=False)
        assert result.converged
        assert relative_error(simulation.u_full, result.displacement.ravel()) < 1e-6

    @pytest.mark.parametrize(("pull", "dt"), [(PULL, 5e-3), (PULL, 0.03), (3.0, 5e-3), (3.0, 0.03)])
    def test_real_time_settings_end_at_the_static_solution(self, pull: float, dt: float) -> None:
        """
        Default Newton settings (one modified iteration) and rho = 0.5. The method overshoots after a sudden
        support displacement if dt is large; a damped body must still not come to rest out of balance.
        """
        case = Case(pull=pull, alpha=40.0, beta=0.01)
        domain = make_domain("TL", nonlinear=True)
        manager, f, damping = initial_value_problem(domain, case)
        simulation = InteractiveDynamicSimulation(domain, damping, manager, dt, 0.5, f, nonlinear=True)
        simulation.advance_time(2.0)
        assert np.abs(simulation.v_full).max() < 1e-3
        residual = domain.assemble_internal_force_vector()[manager.free_dofs]
        reaction = domain.assemble_internal_force_vector()[manager.prescribed_dofs]
        assert np.linalg.norm(residual) < 1e-4 * np.linalg.norm(reaction)
        static = make_domain("TL", nonlinear=True)
        result = NonlinearStaticAnalysis(static).solve(manager, f, n_steps=4, nr_tol=1e-10, verbose=False)
        assert result.converged
        assert relative_error(simulation.u_full, result.displacement.ravel()) < 1e-4

    def test_rejected_steps_are_reported(self) -> None:
        """
        A load of 1000 times the weight inverts elements in dt / 64 as well: one warning per run, a count, and a
        fresh start after reset, which repeats the run.
        """
        simulation = overloaded_simulation("TL", 1e3)
        runs = []
        for _ in range(2):
            assert simulation.get_performance_stats().rejected_steps == 0
            with pytest.warns(RuntimeWarning, match="rejected") as record:
                runs.append(simulate(simulation, 3))
            assert len([w for w in record if "rejected" in str(w.message)]) == 1
            stats = simulation.get_performance_stats()
            assert stats.rejected_steps > 1
            assert stats.rejected_steps + stats.recovered_steps <= stats.steps_completed == 3
            assert np.all(np.isfinite(simulation.a_full))
            simulation.reset()
        for a, b in zip(*runs, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_no_step_is_rejected_in_a_regular_run(self) -> None:
        simulation = nonlinear_simulation(make_domain("TL", nonlinear=True), Case(pull=PULL))
        simulation.advance_time(20 * simulation.dt)
        assert simulation.get_performance_stats().rejected_steps == 0
        assert simulation.get_performance_stats().recovered_steps == 0

    def test_inverting_supports_raise(self) -> None:
        domain = make_domain("TL", nonlinear=True)
        with pytest.raises(ValueError):
            nonlinear_simulation(domain, Case(pull=-40.0))


# =============================================================================
# Energies, reset, rest
# =============================================================================


class TestEnergy:
    @pytest.mark.parametrize("pull", [PULL, -PULL])
    @pytest.mark.parametrize("body", NONLINEAR_BODIES)
    def test_never_negative(self, body: str, pull: float) -> None:
        simulation = nonlinear_simulation(make_domain(body, nonlinear=True), Case(pull=pull, velocity=80.0))
        for _ in range(15):
            assert simulation.strain_energy > 0.0
            assert simulation.kinetic_energy > 0.0
            assert simulation.total_energy == simulation.strain_energy + simulation.kinetic_energy
            simulation.step()

    def test_neo_hookean_value(self) -> None:
        domain = make_domain("TL", nonlinear=True)
        simulation = nonlinear_simulation(domain, CASES["all"])
        for _ in range(3):
            V, F = reference_kinematics(domain.mesh, simulation.u_full)
            expected = sum(v * neo_hookean_energy(f) for f, v in zip(F, V, strict=True))
            assert simulation.strain_energy == pytest.approx(expected, rel=1e-10)
            simulation.step()

    @pytest.mark.parametrize("body", ["TL", "fbar", "regions"])
    def test_nearly_conserved_at_small_steps(self, body: str) -> None:
        """
        The midpoint rule conserves the energy of a nonlinear body up to O(dt^2): halving dt
        divides the error by about 4. A wrong stored energy gives an error that stays.
        """
        errors = []
        for dt, n in ((2.5e-4, 40), (1.25e-4, 80)):
            domain = make_domain(body, nonlinear=True)
            simulation = nonlinear_simulation(domain, Case(pull=PULL, velocity=80.0), dt, 1.0)
            energies = [simulation.total_energy]
            for _ in range(n):
                simulation.step()
                energies.append(simulation.total_energy)
            errors.append(np.ptp(energies) / energies[0])
        assert errors[1] < 1e-3
        assert errors[1] < 0.35 * errors[0]

    @pytest.mark.parametrize("body", ["TL", "viscoelastic", "corotational skin"])
    def test_reading_does_not_change_the_run(self, body: str) -> None:
        runs = []
        for read in (False, True):
            simulation = nonlinear_simulation(make_domain(body, nonlinear=True), CASES["all"])
            for _ in range(5):
                if read:
                    assert simulation.strain_energy == simulation.strain_energy
                    simulation.get_performance_stats()
                simulation.step()
            runs.append(simulation.u_full.copy())
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_viscoelastic_start_value(self) -> None:
        """1/2 u^T f_int of the current state: at t = 0 the response is the instantaneous (elastic) one."""
        simulation = nonlinear_simulation(make_domain("viscoelastic", nonlinear=True), CASES["prescribed"])
        elastic = make_domain("regions", nonlinear=True)
        elastic.update_state(u=simulation.u_full)
        expected = 0.5 * simulation.u_full @ elastic.assemble_internal_force_vector()
        assert simulation.strain_energy == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("nonlinear", [False, True])
def test_domain_holds_the_state(nonlinear: bool, case: str) -> None:
    domain = make_domain("TL" if nonlinear else "tet4", nonlinear)
    manager, f, damping = initial_value_problem(domain, CASES[case])
    simulation = InteractiveDynamicSimulation(domain, damping, manager, f_ext_base=f, nonlinear=nonlinear)

    def check() -> None:
        for name in "uva":
            np.testing.assert_array_equal(getattr(simulation, f"{name}_full"), getattr(domain, name))
        np.testing.assert_array_equal(domain.u[manager.prescribed_dofs], manager.prescribed_values)
        assert not domain.v[manager.prescribed_dofs].any()
        assert not domain.a[manager.prescribed_dofs].any()

    check()
    simulation.step()
    check()
    simulation.reset()
    check()
    assert not simulation.u_f.any()
    assert not domain.v.any()


class TestReset:
    @pytest.mark.parametrize("pull", [0.0, PULL])
    @pytest.mark.parametrize("body", ["tet4 (linear mode)", "TL", "fbar", "viscoelastic"])
    def test_repeats_the_first_run(self, body: str, pull: float) -> None:
        case = Case(pull=pull, gravity=GRAVITY, alpha=5.0, beta=2e-3)
        if body == "tet4 (linear mode)":
            domain = make_domain("tet4", nonlinear=False)
            manager, f, damping = initial_value_problem(domain, case)
            simulation = InteractiveDynamicSimulation(domain, damping, manager, f_ext_base=f)
        else:
            simulation = nonlinear_simulation(make_domain(body, nonlinear=True), case)
        first = simulate(simulation, 8)
        for _ in range(2):
            simulation.reset()
            assert simulation.current_time == 0.0
            assert simulation.step_count == 0
            for a, b in zip(simulate(simulation, 8), first, strict=True):
                np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("nonlinear", [False, True])
    def test_drops_initial_deformation_and_velocity(self, nonlinear: bool) -> None:
        """Documented: reset goes to rest with u = 0 on the free DOFs, not to the initial state of the domain."""
        body, runs = ("viscoelastic" if nonlinear else "tet4"), []
        for case in (CASES["all"], Case(-PULL, False, 0.0, GRAVITY, 5.0, 2e-3)):
            domain = make_domain(body, nonlinear)
            manager, f, damping = initial_value_problem(domain, case)
            options = {"nonlinear": nonlinear, "nr_max_iter": 20, "nr_tol": 1e-10}
            simulation = InteractiveDynamicSimulation(domain, damping, manager, f_ext_base=f, **options)
            simulation.advance_time(0.03)
            simulation.reset()
            runs.append(simulate(simulation, 6))
        assert_same_motion(runs[0], runs[1], 1e-12)

    @pytest.mark.parametrize("nonlinear", [False, True])
    def test_harmonic_excitation_starts_again(self, nonlinear: bool) -> None:
        """F(t) = A sin(2 pi f t) is zero at t = 0, so the acceleration after reset is that of the first run."""
        domain = make_domain("TL" if nonlinear else "tet4", nonlinear)
        manager, f, damping = initial_value_problem(domain, CASES["prescribed"])
        simulation = InteractiveDynamicSimulation(domain, damping, manager, f_ext_base=f, nonlinear=nonlinear)
        simulation.add_harmonic_excitation(node_index=5, component=1, amplitude=2000.0, frequency_hz=7.0)
        assert 3 * 5 + 1 in manager.free_dofs
        first = simulate(simulation, 5)
        simulation.reset()
        assert_same_motion(simulate(simulation, 5), first, 1e-10)


class TestSimpleMotions:
    @pytest.mark.parametrize("nonlinear", [False, True])
    @pytest.mark.parametrize("moved", [False, True])
    def test_body_at_rest_stays_at_rest(self, nonlinear: bool, moved: bool) -> None:
        """Without load; ``moved``: all supports and the free nodes start with the same translation."""
        domain = make_domain("TL" if nonlinear else "tet4", nonlinear)
        manager = DirichletManager(domain.n_dofs)
        shift = 2.0 if moved else 0.0
        manager.prescribe_dofs(np.arange(12), shift)
        domain.update_state(u=np.full(domain.n_dofs, shift))
        simulation = InteractiveDynamicSimulation(domain, None, manager, nonlinear=nonlinear, nr_max_iter=5)
        simulation.advance_time(0.1)
        np.testing.assert_allclose(simulation.u_full, shift, atol=1e-10)
        np.testing.assert_allclose(simulation.v_full, 0.0, atol=1e-7)
        # Rounding of F and of K u: eps E V ~ 2e-16 * 3e3 * 3e3 (nJ)
        assert abs(simulation.total_energy) < 1e-8

    @pytest.mark.parametrize("nonlinear", [False, True])
    def test_free_fall_without_supports(self, nonlinear: bool) -> None:
        """u = v0 t + g t^2 / 2 is integrated without error; a0 = g; no strain energy."""
        domain = make_domain("TL" if nonlinear else "tet4", nonlinear)
        g, v0 = np.tile([0.0, 0.0, -GRAVITY], domain.mesh.n_nodes), np.tile([30.0, 0.0, 50.0], domain.mesh.n_nodes)
        f = domain.assemble_mass_matrix() @ g
        domain.update_state(v=v0)
        simulation = InteractiveDynamicSimulation(domain, f_ext_base=f, nonlinear=nonlinear, nr_max_iter=10)
        np.testing.assert_allclose(simulation.a_full, g, atol=1e-8 * GRAVITY)
        simulation.advance_time(0.1)
        np.testing.assert_allclose(simulation.u_full, 0.1 * v0 + 0.005 * g, atol=1e-7)
        assert abs(simulation.strain_energy) < 1e-8 * simulation.kinetic_energy


# =============================================================================
# Recovery of a step that inverts an element
# =============================================================================


@dataclass
class InternalStep:
    """End of an internal step: its length and the state."""

    dt: float
    state: tuple[np.ndarray, np.ndarray, np.ndarray]


def record_internal_steps(simulation: InteractiveDynamicSimulation) -> list[InternalStep]:
    """Records every state written with its elapsed time (``_set_state`` is the only writer during a step)."""
    steps: list[InternalStep] = []
    write = simulation._set_state

    def wrapper(dt: float) -> None:
        write(dt)
        domain = simulation.domain
        steps.append(InternalStep(dt, (domain.u.copy(), domain.v.copy(), domain.a.copy())))

    simulation._set_state = wrapper
    return steps


def material_time_steps(domain: Domain) -> list[float]:
    solid = domain.solid_domain if isinstance(domain, CoupledSolidShellDomain) else domain
    return [material.dt for material in solid.history_materials]


class PathDependentFailure(SolidDomain):
    """Reports an inversion for every displacement that is not in ``allowed``, after ``budget`` new ones."""

    allowed: np.ndarray | None = None
    budget = 0

    def assemble_internal_force_vector(self) -> np.ndarray:
        f = super().assemble_internal_force_vector()
        if self.allowed is not None and not np.array_equal(self.u, self.allowed):
            self.budget -= 1
            if self.budget < 0:
                raise ValueError("Element inversion detected (injected).")
        return f


SUDDEN = Case(pull=3.0, alpha=40.0, beta=0.01)


class TestRecovery:
    @pytest.mark.parametrize(
        ("body", "rho"),
        [
            *(("TL", rho) for rho in (0.0, 0.5, 0.8)),
            *(("viscoelastic", rho) for rho in (0.0, 0.5, 0.8)),
            ("UL", 0.5),
            ("fbar", 0.0),
            ("fbar", 0.8),
            ("regions", 0.8),
            ("skin", 0.5),
        ],
    )
    def test_internal_steps_solve_the_balance(self, body: str, rho: float) -> None:
        """
        A recovered step is a sequence of generalized-alpha steps: ``NonlinearDynamicAnalysis``, restarted with
        the recorded step lengths, gives the same u, v, a at the end of each one.
        """
        domain = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(domain, Case(3.0, False, 3000.0, 0.0, 5.0, 2e-3))
        settings = {"nonlinear": True, "nr_max_iter": 20, "nr_tol": 1e-10, "modified_newton": False}
        simulation = InteractiveDynamicSimulation(domain, damping, manager, 0.02, rho, f, **settings)
        start = simulate(simulation, 0)[0]
        steps = record_internal_steps(simulation)
        for n in range(1, 4):
            simulation.step()
            assert sum(step.dt for step in steps) == pytest.approx(n * 0.02, rel=1e-14)
        assert simulation.recovered_steps > 0
        assert simulation.rejected_steps == 0
        assert simulation.step_count == 3
        assert simulation.current_time == pytest.approx(0.06, rel=1e-14)
        assert set(material_time_steps(domain)) <= {0.02}

        offline = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(offline, Case(3.0, False, 3000.0, 0.0, 5.0, 2e-3))
        offline.update_state(*start)
        analysis = NonlinearDynamicAnalysis(offline, damping, spectral_radius=rho)
        ends: States = []
        for n, step in enumerate(steps, start=1):  # initial_step > 0: a restart keeps the acceleration
            result = analysis.solve(
                manager, f, step.dt, 1, nr_iterations=30, nr_tol=1e-10, verbose=False, initial_step=n
            )
            assert result.converged
            ends.append((offline.u.copy(), offline.v.copy(), offline.a.copy()))
        assert_same_motion([step.state for step in steps], ends, 1e-5)

    @pytest.mark.parametrize("body", ["TL", "viscoelastic"])
    def test_smaller_internal_steps_are_closer_to_the_exact_motion(self, body: str) -> None:
        """
        A smooth motion (sudden weight), where every step is sent to the recovery and only internal steps up to
        dt / 8 may succeed: the method is second order, so the error to a fine run falls far below that of dt.
        """
        case, dt, n = Case(gravity=GRAVITY), 5e-3, 5
        fine = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(fine, case)
        result = NonlinearDynamicAnalysis(fine, damping).solve(manager, f, dt / 32, 32 * n, nr_tol=1e-8, verbose=False)
        assert result.converged
        errors = []
        for forced in (False, True):
            simulation = nonlinear_simulation(make_domain(body, nonlinear=True), case, dt)
            if forced:
                solve = simulation._solve_recovery_step
                simulation._solve_nonlinear_step = lambda _: None
                simulation._solve_recovery_step = lambda f_free, h, solve=solve: (
                    solve(f_free, h) if h < dt / 7 else None
                )
            for _ in range(n):
                simulation.step()
            assert (simulation.recovered_steps, simulation.rejected_steps) == (n if forced else 0, 0)
            assert set(material_time_steps(simulation.domain)) <= {dt}  # not that of the last internal step
            errors.append(relative_error(simulation.u_full, fine.u))
        assert errors[1] < 0.1 * errors[0]

    @pytest.mark.parametrize(
        ("body", "rho", "dt"),
        [
            *((body, rho, dt) for body in ("TL", "fbar", "regions") for rho in (0.0, 0.5, 0.8) for dt in (0.03, 0.1)),
            *(("skin", rho, dt) for rho, dt in ((0.0, 0.1), (0.5, 0.03), (0.8, 0.1))),
            *(("tet10-TL", rho, dt) for rho, dt in ((0.5, 0.03), (0.8, 0.03))),
            *(("viscoelastic", rho, dt) for rho, dt in ((0.5, 0.1), (0.8, 0.03))),
            *(
                pytest.param(
                    *("viscoelastic", rho, dt),
                    marks=pytest.mark.xfail(strict=True, reason="limitation: runs away at large dt, with a warning"),
                )
                for rho, dt in ((0.5, 0.03), (0.0, 0.1))
            ),
        ],
    )
    def test_damped_run_comes_to_rest_in_balance(self, body: str, rho: float, dt: float) -> None:
        """
        Real-time settings, supports moved by 3 mm at once. The body must not blow up or be given up (stops at the
        first rejected step). The midpoint rule (rho = 1) has no damping at large dt and is left out.
        """
        domain = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(domain, SUDDEN)
        simulation = InteractiveDynamicSimulation(domain, damping, manager, dt, rho, f, nonlinear=True)
        for _ in range(60 if rho < 0.8 else 120):
            simulation.step()
            assert simulation.rejected_steps == 0, f"step {simulation.step_count}, |u| = {np.abs(domain.u).max():.3g}"
        force = domain.assemble_internal_force_vector()
        # Slow decay remains: relaxation of the material, and rho = 0.8 with its weak damping at large dt
        tolerance = 0.02 if rho == 0.8 or domain.has_material_history else 1e-6
        assert np.linalg.norm(force[manager.free_dofs]) < tolerance * np.linalg.norm(force[manager.prescribed_dofs])

    def test_full_newton_does_not_blow_up(self) -> None:
        """Converged steps of a damped viscoelastic body: it must stay near its supports, or the run must say so."""
        domain = make_domain("viscoelastic", nonlinear=True)
        manager, f, damping = initial_value_problem(domain, SUDDEN)
        settings = {"nonlinear": True, "nr_max_iter": 20, "modified_newton": False}
        simulation = InteractiveDynamicSimulation(domain, damping, manager, 0.03, 0.0, f, **settings)
        for _ in range(8):
            simulation.step()
        assert simulation.rejected_steps > 0 or np.abs(domain.u).max() < 300.0  # ten times the body

    @pytest.mark.parametrize("dt", [0.005, 0.02])
    @pytest.mark.parametrize("body", ["TL", "fbar"])
    def test_energy_does_not_grow(self, body: str, dt: float) -> None:
        """No load, no damping, converged steps, rho = 0.5: the energy never exceeds that of the start."""
        case = Case(velocity=3000.0)
        simulation = nonlinear_simulation(make_domain(body, nonlinear=True), case, dt, 0.5, nr_max_iter=20)
        energies = [simulation.total_energy]
        for _ in range(12):
            simulation.step()
            energies.append(simulation.total_energy)
        assert simulation.recovered_steps > 0
        assert simulation.rejected_steps == 0
        assert max(energies) <= energies[0] * (1.0 + 1e-9)

    @pytest.mark.parametrize("body", ["TL", "viscoelastic"])
    def test_reset_after_recovery_repeats_the_run(self, body: str) -> None:
        domain = make_domain(body, nonlinear=True)
        manager, f, damping = initial_value_problem(domain, SUDDEN)
        simulation = InteractiveDynamicSimulation(domain, damping, manager, 0.1, 0.5, f, nonlinear=True)
        first, counts = simulate(simulation, 6), (simulation.recovered_steps, simulation.rejected_steps)
        assert counts[0] > 0
        simulation.reset()
        assert (simulation.recovered_steps, simulation.rejected_steps) == (0, 0)
        for a, b in zip(simulate(simulation, 6), first, strict=True):
            np.testing.assert_array_equal(a, b)
        assert (simulation.recovered_steps, simulation.rejected_steps) == counts


class TestRejection:
    @staticmethod
    def prepare(body: str) -> tuple[InteractiveDynamicSimulation, PathDependentFailure, dict[str, np.ndarray]]:
        """Three regular steps; afterwards every new displacement can be refused."""
        source = make_domain(body, nonlinear=True)
        domain = PathDependentFailure(
            source.mesh, source.materials, {t: Tet4TotalLagrangian(m) for t, m in source.materials.items()}
        )
        manager, f, damping = initial_value_problem(domain, Case(PULL, False, 80.0, GRAVITY, 5.0, 2e-3))
        simulation = InteractiveDynamicSimulation(domain, damping, manager, 5e-3, 0.8, f, nonlinear=True)
        for _ in range(3):
            simulation.step()
        assert simulation.recovered_steps == 0
        history = {name: np.copy(value) for name, value in domain.get_history_variables().items()}
        return simulation, domain, history

    @staticmethod
    def balance_error(simulation: InteractiveDynamicSimulation) -> float:
        """M a = f - C v - f_int with the stress of now (dt = 0)."""
        domain, free = simulation.domain, simulation.free_dofs
        domain.set_time_step(0.0)
        r = simulation.f_ext_base - simulation.C @ domain.v - domain.assemble_internal_force_vector()
        domain.revert_state()
        domain.set_time_step(simulation.dt)
        return relative_error((simulation.M @ domain.a)[free], r[free])

    @pytest.mark.parametrize("body", ["regions", "viscoelastic"])
    def test_no_progress(self, body: str) -> None:
        simulation, domain, _ = self.prepare(body)
        u, v = domain.u.copy(), domain.v.copy()
        domain.allowed = u
        steps = record_internal_steps(simulation)
        with pytest.warns(RuntimeWarning, match="rejected"):
            simulation.step()
        assert [step.dt for step in steps] == [5e-3]
        np.testing.assert_array_equal(domain.u, u)
        np.testing.assert_array_equal(domain.v, 0.5 * v)
        assert self.balance_error(simulation) < 1e-10
        assert (simulation.recovered_steps, simulation.rejected_steps, simulation.step_count) == (0, 1, 4)
        assert simulation.current_time == pytest.approx(0.02, rel=1e-14)

    @pytest.mark.parametrize("solved", [1, 7, 15])
    @pytest.mark.parametrize("body", ["regions", "viscoelastic"])
    def test_partial_progress(self, body: str, solved: int) -> None:
        """
        ``solved`` internal steps of dt / 16 work, everything else reports an inversion: the solved part is kept, its
        last displacement is held for the rest, and the clocks of body, material and run agree.
        """
        simulation, domain, history = self.prepare(body)
        domain.allowed = domain.u.copy()
        steps, attempts, solve = record_internal_steps(simulation), [], simulation._solve_recovery_step

        def attempt(f: np.ndarray, dt: float) -> np.ndarray | None:
            attempts.append(dt)
            works = dt < 5e-3 / 10 and len(steps) < solved
            domain.allowed, domain.budget = domain.u.copy() if not steps else steps[-1].state[0], 1
            if works:
                domain.allowed = None
            return solve(f, dt)

        simulation._solve_recovery_step = attempt
        with pytest.warns(RuntimeWarning, match="rejected"):
            simulation.step()
        domain.allowed = None
        progress, held = steps[:-1], steps[-1]
        assert [step.dt for step in progress] == [5e-3 / 16] * solved
        assert held.dt == pytest.approx(5e-3 * (1.0 - solved / 16), rel=1e-14)
        assert min(attempts) == 5e-3 / 64
        np.testing.assert_array_equal(held.state[0], progress[-1].state[0])
        np.testing.assert_array_equal(domain.u, held.state[0])
        np.testing.assert_array_equal(domain.v, 0.5 * progress[-1].state[1])
        assert (simulation.recovered_steps, simulation.rejected_steps, simulation.step_count) == (0, 1, 4)
        assert simulation.current_time == pytest.approx(0.02, rel=1e-14)
        assert set(material_time_steps(domain)) <= {5e-3}
        assert self.balance_error(simulation) < 1e-10
        if domain.has_material_history:  # the history is that of the played path, held part included
            twin = make_domain(body, nonlinear=True)
            assert history
            twin.set_history_variables(history)
            for step in steps:
                twin.set_time_step(step.dt)
                twin.update_state(u=step.state[0])
                twin.assemble_internal_force_vector()
                twin.commit_state()
            for name, value in domain.get_history_variables().items():
                np.testing.assert_allclose(value, twin.get_history_variables()[name], rtol=1e-12, atol=1e-9)

    @pytest.mark.parametrize("factor", [1e3, 1e4])
    def test_real_overload_keeps_the_time(self, factor: float) -> None:
        """Real inversions with partial progress in the viscoelastic body; no element is inverted afterwards."""
        simulation = overloaded_simulation("viscoelastic", factor)
        steps = record_internal_steps(simulation)
        with pytest.warns(RuntimeWarning, match="rejected"):
            for n in range(1, 4):
                simulation.step()
                assert sum(step.dt for step in steps) == pytest.approx(n * 0.02, rel=1e-13)
        assert simulation.current_time == pytest.approx(0.06, rel=1e-14)
        assert set(material_time_steps(simulation.domain)) == {0.02}
        for step in steps:
            assert np.linalg.det(reference_kinematics(simulation.domain.mesh, step.state[0])[1]).min() > 0.0


# =============================================================================
# Load set before the first step
# =============================================================================

LOAD_BODIES = [("tet4", False), ("TL", True), ("viscoelastic", True)]


@pytest.mark.parametrize(("body", "nonlinear"), LOAD_BODIES)
class TestLoadBeforeTheFirstStep:
    NODES = (5, 6)
    FORCES = np.array([[0.0, 900.0, -400.0], [300.0, 0.0, 700.0]])

    @staticmethod
    def build(body: str, nonlinear: bool, load: np.ndarray | None) -> InteractiveDynamicSimulation:
        domain = make_domain(body, nonlinear)
        manager, _, damping = initial_value_problem(domain, CASES["damped"])
        settings = {"nr_max_iter": 20, "nr_tol": 1e-10, "modified_newton": False} if nonlinear else {}
        return InteractiveDynamicSimulation(domain, damping, manager, 5e-3, 0.8, load, nonlinear=nonlinear, **settings)

    def load(self, simulation: InteractiveDynamicSimulation) -> np.ndarray:
        f = np.zeros(simulation.domain.n_dofs)
        for node, force in zip(self.NODES, self.FORCES, strict=True):
            f[3 * node : 3 * node + 3] = force
        assert np.abs(f[simulation.free_dofs]).sum() > 1000.0
        return f

    @pytest.mark.parametrize("way", ["base", "solve", "force", "forces", "harmonic", "replaced", "after reset"])
    def test_same_run_as_from_the_constructor(self, body: str, nonlinear: bool, way: str) -> None:
        simulation = self.build(body, nonlinear, None)
        f = self.load(simulation)
        reference = self.build(body, nonlinear, f)
        if way == "after reset":
            simulation.step()
            simulation.reset()
            reference.reset()
        if way == "replaced":  # two changes before the start: only the last load counts
            simulation.set_base_external_force(-7.0 * f)
            simulation.apply_perturbation_force(4, [1e4, 1e4, 1e4])
            simulation.clear_perturbation_forces()
        if way in ("base", "replaced", "after reset"):
            simulation.set_base_external_force(f)
        elif way == "force":
            for node, force in zip(self.NODES, self.FORCES, strict=True):
                simulation.apply_perturbation_force(node, force)
        elif way == "forces":
            simulation.apply_perturbation_forces(self.NODES, self.FORCES)
        elif way == "harmonic":  # A sin(pi / 6) = A / 2 at frequency 0
            for dof in np.flatnonzero(f):
                simulation.add_harmonic_excitation(dof // 3, dof % 3, 2.0 * f[dof], 0.0, np.pi / 6.0)
        if way == "solve":
            simulation.solve(6 * simulation.dt, f_ext=f)
            reference.solve(6 * reference.dt)
        else:
            for _ in range(6):
                simulation.step()
                reference.step()
        for name in "uva":
            assert relative_error(getattr(simulation.domain, name), getattr(reference.domain, name)) < 1e-11

    def test_harmonic_force_with_a_phase(self, body: str, nonlinear: bool) -> None:
        """F(0) = A sin(phi) enters a_0; the first step is that of a constant load A sin(phi)."""
        simulation = self.build(body, nonlinear, None)
        simulation.add_harmonic_excitation(5, 1, 2000.0, 7.0, 0.9)
        f = np.zeros(simulation.domain.n_dofs)
        f[16] = 2000.0 * np.sin(0.9)
        reference = self.build(body, nonlinear, f)
        simulation.step()
        reference.step()
        assert relative_error(simulation.a_full, reference.a_full) < 1e-11
        assert relative_error(simulation.u_full, reference.u_full) < 1e-11

    @pytest.mark.parametrize("way", ["base", "force", "harmonic", "solve"])
    def test_later_load_does_not_touch_the_acceleration(self, body: str, nonlinear: bool, way: str) -> None:
        """
        Newmark relation of the step that sees the new load: a_new belongs to the unchanged a_old. The motion is
        continuous; only the load of the balance jumps.
        """
        simulation = self.build(body, nonlinear, None)
        f = 10.0 * self.load(simulation)
        for _ in range(2):
            simulation.step()
        u, v, a = (x.copy() for x in (simulation.u_full, simulation.v_full, simulation.a_full))
        if way == "base":
            simulation.set_base_external_force(f)
        elif way == "force":
            simulation.apply_perturbation_forces(self.NODES, 10.0 * self.FORCES)
        elif way == "harmonic":
            simulation.add_harmonic_excitation(5, 1, 9000.0, 0.0, np.pi / 2.0)
        for name, before in zip("uva", (u, v, a), strict=True):
            np.testing.assert_array_equal(getattr(simulation, f"{name}_full"), before)
        if way == "solve":
            simulation.solve(simulation.dt, f_ext=f)
        else:
            simulation.step()
        dt, beta, gamma = simulation.dt, simulation.beta, simulation.gamma
        a_new = simulation.a_full
        u_new = u + dt * v + dt**2 * ((0.5 - beta) * a + beta * a_new)
        v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
        assert relative_error(simulation.u_full - u, u_new - u) < 1e-9
        assert relative_error(simulation.v_full, v_new) < 1e-9
