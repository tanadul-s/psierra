"""
Tests for the time integration of materials with history in the implicit dynamics.

``NonlinearDynamicAnalysis`` and ``InteractiveDynamicSimulation`` balance forces at the
generalized-alpha midpoint t_n + (1 - alpha_f) dt, but the history must be committed at
t_{n+1}. References used here, neither taken from the code under test:

- the hereditary integral along the recorded u(t), in closed form for S0 piecewise
  linear in time;
- the semi-discrete problem M u'' = f_ext - f_int(u, q), q_m' = -(q_m + g_m S0(u)) / tau_m
  (q_m = Q_m - g_m S0), integrated by an eighth-order Runge-Kutta method with a mass
  matrix and internal force written out here.

Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from test_material_history_and_fbar_stress import (
    BULK,
    G_INF,
    Recorder,
    assert_same_arrays,
    curved_tet10_mesh,
    deviatoric,
    material_arrays,
    pk2,
    tet10_kinematics,
    tet_rule,
    tip_load,
)
from test_region_materials_phase1 import (
    PRONY,
    cauchy_from_pk2,
    clamp_left,
    elastic_parameters,
    force_from_cauchy,
    hereditary_pk2,
    make_box,
    neo_hookean,
    neo_hookean_pk2,
    reference_kinematics,
    relative_error,
    reported_cauchy,
    solid_domain,
    viscoelastic,
)

from psierra.analysis.adaptive_time_step import AdaptiveTimeStepController
from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle
from psierra.contact.surface import ContactSurface
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.material.neohookean import NeoHookean
from psierra.material.parameters import IsotropicElasticParameters
from psierra.material.viscoelastic import Viscoelastic
from psierra.solver.sparse_linear_solver import DirectSolver

DT = 0.01  # s: comparable to the shortest relaxation time (0.05 s) of PRONY
SPECTRAL_RADII = [0.0, 0.5, 0.8, 1.0]


def cube_domain(element: type[Element] = Tet4TotalLagrangian, material: Any = None) -> SolidDomain:
    mesh = curved_tet10_mesh() if element is Tet10TotalLagrangian else make_box((1, 1, 1))
    return solid_domain(element, viscoelastic() if material is None else material, mesh)


def pull(domain: SolidDomain) -> np.ndarray:
    """300 Pa (0.1 E) on 100 mm^2 of the free end."""
    return tip_load(domain.mesh, 300.0)


def run(domain: SolidDomain, n_steps: int = 5, rho: float = 0.8, **options: Any) -> tuple[Recorder, Any]:
    recorder = Recorder()
    settings: dict[str, Any] = {"dt": DT, "nr_tol": 1e-9, "verbose": False, "writer": recorder, **options}
    damping, solver = settings.pop("damping", None), settings.pop("linear_solver", None)
    analysis = NonlinearDynamicAnalysis(domain, damping=damping, linear_solver=solver, spectral_radius=rho)
    load = settings.pop("f_ext", None)
    result = analysis.solve(
        clamp_left(domain.mesh), pull(domain) if load is None else load, n_steps=n_steps, **settings
    )
    return recorder, result


def hereditary_cauchy(domain: SolidDomain, displacements: list[np.ndarray], dts: list[float]) -> np.ndarray:
    """Cauchy stress after the last displacement, from the elastic stresses along the whole path (from u = 0)."""
    F = [reference_kinematics(domain.mesh, u)[2] for u in displacements]
    if not domain.material.deviatoric_only:
        return cauchy_from_pk2(F[-1], hereditary_pk2([neo_hookean_pk2(F_n) for F_n in F], tuple(dts)))
    volumetric = [
        BULK * np.log(np.linalg.det(F_n))[:, None, None] * np.linalg.inv(np.transpose(F_n, (0, 2, 1)) @ F_n)
        for F_n in F
    ]
    isochoric = [neo_hookean_pk2(F_n) - S_vol for F_n, S_vol in zip(F, volumetric, strict=True)]
    return cauchy_from_pk2(F[-1], volumetric[-1] + hereditary_pk2(isochoric, tuple(dts)))


def centroid_cauchy_tet10(domain: SolidDomain, displacements: list[np.ndarray], dts: list[float]) -> np.ndarray:
    """Documented Tet10 output: F at the centroid, history averaged over the four points."""
    means = [pk2(tet10_kinematics(domain.mesh, u, tet_rule(4)[0])[2]).mean(axis=1) for u in displacements]
    F = tet10_kinematics(domain.mesh, displacements[-1], tet_rule(1)[0])[2][:, 0]
    eta = G_INF + sum(g * tau / dts[-1] * (1.0 - np.exp(-dts[-1] / tau)) for g, tau in PRONY)
    return cauchy_from_pk2(F, hereditary_pk2(means, tuple(dts)) + eta * (neo_hookean_pk2(F) - means[-1]))


def replayed_cauchy(domain: SolidDomain, displacements: list[np.ndarray], dts: list[float]) -> np.ndarray:
    """Strain-driven replay without dynamics (used for Tet4Fbar, whose stress couples neighbours)."""
    twin = cube_domain(type(domain.element))
    for u, dt in zip(displacements, dts, strict=True):
        twin.set_time_step(dt)
        twin.update_state(u=u)
        twin.assemble_internal_force_vector()
        twin.commit_state()
    return reported_cauchy(twin)


def assert_stresses_follow_trajectory(
    domain: SolidDomain, recorder: Recorder, dts: list[float], reference: Callable = hereditary_cauchy
) -> None:
    assert len(recorder.u) == len(dts) + 1
    for n in range(1, len(dts) + 1):
        expected = reference(domain, recorder.u[1 : n + 1], dts[:n])
        assert relative_error(recorder.stress[n], expected) < 1e-9, f"output {n}"


# =============================================================================
# Stress at the output times
# =============================================================================


class TestReportedStress:
    @pytest.mark.parametrize("rho", SPECTRAL_RADII)
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian])
    def test_tet4(self, element: type[Element], rho: float) -> None:
        domain = cube_domain(element)
        recorder, result = run(domain, rho=rho)
        assert result.converged
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 5)

    @pytest.mark.parametrize("rho", SPECTRAL_RADII)
    def test_deviatoric_relaxation(self, rho: float) -> None:
        domain = cube_domain(material=deviatoric())
        recorder, result = run(domain, rho=rho)
        assert result.converged
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 5)

    @pytest.mark.parametrize("rho", [0.0, 0.8])
    @pytest.mark.parametrize(
        ("element", "reference"),
        [(Tet10TotalLagrangian, centroid_cauchy_tet10), (Tet4Fbar, replayed_cauchy)],
        ids=["Tet10", "Tet4Fbar"],
    )
    def test_other_elements(self, element: type[Element], reference: Callable, rho: float) -> None:
        domain = cube_domain(element)
        recorder, result = run(domain, n_steps=3, rho=rho)
        assert result.converged
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 3, reference)

    def test_sparse_output_and_state_after_the_run(self) -> None:
        """save_interval > 1 changes what is written, not the history; the domain keeps dt and the last stress."""
        every, sparse = cube_domain(), cube_domain()
        all_steps, _ = run(every, n_steps=6)
        some_steps, _ = run(sparse, n_steps=6, save_interval=3)
        assert np.array_equal(some_steps.stress[-1], all_steps.stress[6])
        assert np.array_equal(some_steps.stress[1], all_steps.stress[3])
        assert sparse.material.dt == DT
        assert np.array_equal(reported_cauchy(sparse), some_steps.stress[-1])

    def test_with_rayleigh_damping(self) -> None:
        domain = cube_domain()
        recorder, _ = run(domain, damping=RayleighDamping(alpha=5.0, beta=2e-3))
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 5)

    def test_backward_euler_with_contact(self) -> None:
        """With contact the balance is at t_{n+1}: the cube is pulled onto a plane 0.05 mm below it."""
        domain = cube_domain()
        X = domain.mesh.nodes
        plane = PlaneObstacle([0.0, 0.0, X[:, 2].min() - 0.05], [0.0, 0.0, 1.0])
        contact = ObstacleContact(
            ContactSurface.from_domain(domain), [plane], youngs_modulus=3000.0, n_dofs=domain.n_dofs
        )
        right = np.flatnonzero(X[:, 0] > 5.0)
        f_ext = np.zeros(domain.n_dofs)
        f_ext[3 * right + 2] = -2e4 / len(right)
        recorder, result = run(domain, n_steps=5, f_ext=f_ext, contact=contact, nr_tol=1e-7)
        assert result.converged
        free_run, _ = run(cube_domain(), n_steps=5, f_ext=f_ext, nr_tol=1e-7)
        assert relative_error(recorder.u[-1], free_run.u[-1]) > 0.05  # the plane did act
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 5)


# =============================================================================
# Temporal convergence against the semi-discrete problem
# =============================================================================


class Problem:
    """One jittered cube (6 Tet4, 4 free nodes), clamped at the left, set in motion by v0, a load, or u0."""

    def __init__(
        self, prony: tuple, duration: float, density: float, v0: float = 0.0, load: float = 0.0, stretch: float = 0.0
    ) -> None:
        self.prony, self.duration, self.density = prony, duration, density
        self.mesh = make_box((1, 1, 1))
        X = self.mesh.nodes
        free_end = (X[:, 0] > 5.0)[:, None]
        direction = np.array([[1.0, -0.5, 0.3]])
        self.v0 = (v0 * free_end * (X[:, :1] / 10.0) ** 2 * direction).ravel()
        self.u0 = (stretch * free_end * X[:, :1] * np.array([[1.0, 0.0, 0.0]])).ravel()
        self.f_ext = tip_load(self.mesh, load)

    def domain(self) -> SolidDomain:
        params = IsotropicElasticParameters()
        base = elastic_parameters()
        params.set_from_youngs_poisson(base.youngs_modulus, base.poissons_ratio, self.density)
        domain = solid_domain(Tet4TotalLagrangian, Viscoelastic(NeoHookean(params), self.prony), make_box((1, 1, 1)))
        domain.update_state(u=self.u0, v=self.v0)
        return domain

    def solve_reference(self) -> tuple[np.ndarray, np.ndarray]:
        """u(T) and Cauchy stress at T; a strain present at t = 0 was applied instantaneously (q_m = 0)."""
        mesh, n = self.mesh, self.mesh.n_nodes
        V, H, _ = reference_kinematics(mesh, np.zeros(3 * n))
        M = np.zeros((n, n))
        for volume, tet in zip(V, mesh.elements, strict=True):
            M[np.ix_(tet, tet)] += self.density * volume / 20.0 * (1.0 + np.eye(4))
        free = clamp_left(mesh).free_dofs
        M_inv = np.linalg.inv(np.kron(M, np.eye(3))[np.ix_(free, free)])
        g, tau = (np.array(column)[:, None, None, None] for column in zip(*self.prony, strict=True))
        nf, shape = len(free), (len(self.prony), mesh.n_elements, 3, 3)

        def unpack(y: np.ndarray) -> tuple[np.ndarray, ...]:
            u = np.zeros(3 * n)
            u[free] = y[:nf]
            F = reference_kinematics(mesh, u)[2]
            return u, F, neo_hookean_pk2(F), y[2 * nf :].reshape(shape)

        def rate(_: float, y: np.ndarray) -> np.ndarray:
            _, F, S0, q = unpack(y)
            local = V[:, None, None] * H @ np.transpose(F @ (S0 + q.sum(axis=0)), (0, 2, 1))
            f = np.zeros((n, 3))
            np.add.at(f, mesh.elements, local)
            return np.concatenate(
                [y[nf : 2 * nf], M_inv @ (self.f_ext - f.ravel())[free], (-(q + g * S0) / tau).ravel()]
            )

        y0 = np.concatenate([self.u0[free], self.v0[free], np.zeros(np.prod(shape))])
        y = solve_ivp(rate, (0.0, self.duration), y0, method="DOP853", rtol=1e-9, atol=1e-8).y[:, -1]
        u, F, S0, q = unpack(y)
        return u, cauchy_from_pk2(F, S0 + q.sum(axis=0))


PROBLEMS = {
    # relaxation fast compared with the motion: the error of the history dominates the stress error
    "swing": Problem(((0.3, 0.005), (0.3, 0.02)), duration=0.02, density=0.2, v0=150.0),
    "load step": Problem(((0.3, 0.005), (0.3, 0.02)), duration=0.02, density=0.2, load=400.0),
    # a full oscillation of a light body: relaxation changes the motion itself by about 30 %
    "strong relaxation": Problem(((0.5, 0.01), (0.3, 0.05)), duration=0.05, density=0.05, v0=60.0, load=100.0),
    # released from a stretched state
    "initial strain": Problem(((0.3, 0.005), (0.3, 0.02)), duration=0.02, density=0.2, stretch=0.05),
}


@lru_cache
def reference_solution(name: str) -> tuple[np.ndarray, np.ndarray]:
    return PROBLEMS[name].solve_reference()


def observed_orders(errors: list[tuple[float, float]]) -> tuple[float, float]:
    """log2 of the error ratio for u and stress when dt is halved."""
    coarse, fine = np.array(errors)
    return tuple(np.log2(coarse / fine))


class TestTemporalOrder:
    def errors(self, name: str, n_steps: int, rho: float) -> tuple[float, float]:
        problem = PROBLEMS[name]
        domain = problem.domain()
        run(domain, n_steps, rho, dt=problem.duration / n_steps, f_ext=problem.f_ext, nr_tol=1e-6, writer=None)
        u, stress = reference_solution(name)
        return relative_error(domain.u, u), relative_error(reported_cauchy(domain), stress)

    @pytest.mark.parametrize(
        ("name", "rho", "steps"),
        [
            ("swing", 0.8, 15),
            ("swing", 1.0, 15),
            ("swing", 0.5, 15),
            ("load step", 0.8, 15),
            ("strong relaxation", 0.8, 20),
        ],
    )
    def test_displacement_and_stress_are_second_order(self, name: str, rho: float, steps: int) -> None:
        errors = [self.errors(name, n, rho) for n in (steps, 2 * steps)]
        order_u, order_stress = observed_orders(errors)
        assert 1.8 < order_u < 2.3
        assert 1.8 < order_stress < 2.3

    def test_second_order_from_an_initial_strain(self) -> None:
        """
        A strain present at t = 0 has the full elastic stress S0(u0) at t = 0+ and relaxes from there.
        """
        errors = [self.errors("initial strain", n, 0.8) for n in (15, 30)]
        order_u, order_stress = observed_orders(errors)
        assert order_u > 1.8
        assert order_stress > 1.8

    @pytest.mark.parametrize("name", ["swing", "strong relaxation"])
    def test_interactive_simulation_is_second_order(self, name: str) -> None:
        problem, errors = PROBLEMS[name], []
        u, stress = reference_solution(name)
        for n_steps in (15, 30) if name == "swing" else (20, 40):
            domain = problem.domain()
            simulation = interactive(domain, dt=problem.duration / n_steps, f_ext_base=problem.f_ext, nr_tol=1e-6)
            for _ in range(n_steps):
                simulation.step()
            errors.append((relative_error(domain.u, u), relative_error(reported_cauchy(domain), stress)))
        order_u, order_stress = observed_orders(errors)
        assert 1.8 < order_u < 2.3
        assert 1.8 < order_stress < 2.3


# =============================================================================
# Changing time steps, restart, failure, steady state
# =============================================================================


class TestAdaptiveSteps:
    def test_cutbacks_and_growth(self) -> None:
        """Too few Newton iterations for the full step: real cutbacks, then growth, with the history in step."""
        domain = cube_domain()
        controller = AdaptiveTimeStepController(
            dt_min=1e-5, dt_max=0.02, consecutive_success_for_grow=2, target_iterations=4, max_cutbacks=10
        )
        recorder, result = run(
            domain,
            f_ext=3.0 * pull(domain),
            dt=0.02,
            nr_iterations=5,
            time_step_controller=controller,
            total_time=0.08,
        )
        dts = result.time_step_history
        assert result.converged and result.time[-1] == pytest.approx(0.08)
        assert controller.total_cutbacks > 0
        assert np.any(np.diff(dts) > 0.0) and np.any(np.diff(dts) < 0.0)
        assert_stresses_follow_trajectory(domain, recorder, dts)

    def test_a_rejected_trial_leaves_no_trace(self) -> None:
        """The first trial fails in the linear solver; the run equals one that starts with the smaller dt."""
        rejected, direct = cube_domain(), cube_domain()
        solver = FailingSolver(fail_at={2})  # solve 1 is the initial acceleration
        recorder, result = run(
            rejected,
            dt=2 * DT,
            linear_solver=solver,
            time_step_controller=AdaptiveTimeStepController(dt_max=2 * DT, consecutive_success_for_grow=100),
            total_time=3 * DT,
        )
        expected, _ = run(direct, n_steps=3)
        assert result.cutbacks_history[0] == 1
        assert np.allclose(result.time_step_history, DT)
        for actual, reference in zip(recorder.stress, expected.stress, strict=True):
            assert np.allclose(actual, reference, rtol=1e-10, atol=1e-9)


class FailingSolver(DirectSolver):
    """Returns NaN at the given calls (counted from 1), or at every call from ``fail_from`` on."""

    def __init__(self, fail_at: set[int] | None = None) -> None:
        super().__init__()
        self.fail_at = fail_at or set()
        self.calls = 0
        self.broken = False

    def solve(self, A: Any, b: np.ndarray) -> np.ndarray:
        self.calls += 1
        x = super().solve(A, b)
        return np.full_like(x, np.nan) if self.broken or self.calls in self.fail_at else x


class FailingDomain(SolidDomain):
    """SolidDomain that reports an inverted element at chosen force evaluations."""

    evaluations = 0
    broken = False
    fail_at: frozenset[int] = frozenset()
    fail_at_dt: float | None = None
    only_u: np.ndarray | None = None  # every other displacement fails

    def assemble_internal_force_vector(self) -> np.ndarray:
        self.evaluations += 1
        f = super().assemble_internal_force_vector()  # writes the trial history first, as a partial assembly would
        at_dt = self.fail_at_dt is not None and self.material.dt == self.fail_at_dt
        elsewhere = self.only_u is not None and not np.array_equal(self.u, self.only_u)
        if self.broken or at_dt or elsewhere or self.evaluations in self.fail_at:
            raise ValueError("Element inversion detected (injected).")
        return f


class BreakAfter(Recorder):
    """Breaks ``target`` once the given number of steps has been written."""

    def __init__(self, target: Any, steps: int) -> None:
        super().__init__()
        self.target, self.steps = target, steps

    def add_timestep(self, *, domain: SolidDomain, **options: Any) -> None:
        super().add_timestep(domain=domain, **options)
        self.history = material_arrays(domain.material)
        self.target.broken = len(self.u) > self.steps


class TestFailedStep:
    def check(self, domain: SolidDomain, recorder: BreakAfter) -> None:
        """Displacement, stress and history are those of step 3, and the run can go on from there."""
        assert len(recorder.u) == 4
        assert np.array_equal(domain.u, recorder.u[-1])
        for name in ("_Q", "_S0_prev"):
            assert np.array_equal(material_arrays(domain.material)[name], recorder.history[name])
        assert relative_error(reported_cauchy(domain), recorder.stress[-1]) < 1e-12

    def test_unconverged_step_returns_the_last_accepted_state(self) -> None:
        domain, solver = cube_domain(), FailingSolver()
        recorder = BreakAfter(solver, 3)
        _, result = run(domain, writer=recorder, linear_solver=solver)
        assert not result.converged and result.steps_completed == 3
        self.check(domain, recorder)
        assert domain.material.dt == DT

    @pytest.mark.parametrize("with_contact", [False, True], ids=["generalized-alpha", "contact"])
    def test_force_failure_leaves_the_last_accepted_state(self, with_contact: bool) -> None:
        """An inverted element raises ValueError; the caller may catch it and look at the domain."""
        material = viscoelastic()
        domain = FailingDomain(make_box((1, 1, 1)), material, Tet4TotalLagrangian(material))
        contact = None
        if with_contact:  # far away, only selects backward Euler
            plane = PlaneObstacle([0.0, 0.0, -100.0], [0.0, 0.0, 1.0])
            contact = ObstacleContact(
                ContactSurface.from_domain(domain), [plane], youngs_modulus=3000.0, n_dofs=domain.n_dofs
            )
        recorder = BreakAfter(domain, 3)
        with pytest.raises(ValueError, match="inversion"):
            run(domain, writer=recorder, contact=contact)
        self.check(domain, recorder)


class TestRestart:
    @staticmethod
    def resume(domain: SolidDomain, **options: Any) -> Recorder:
        recorder, result = run(domain, n_steps=3, initial_step=3, initial_time=3 * DT, **options)
        assert result.converged
        return recorder

    @pytest.mark.parametrize("damping", [None, RayleighDamping(2.0, 5e-3)], ids=["undamped", "damped"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    def test_from_a_checkpoint(self, element: type[Element], damping: RayleighDamping | None) -> None:
        """u, v, a and the history restored in a new domain continue the uninterrupted trajectory."""
        whole, first, second = (cube_domain(element) for _ in range(3))
        expected, _ = run(whole, n_steps=6, damping=damping)
        run(first, n_steps=3, damping=damping)
        second.update_state(u=first.u, v=first.v, a=first.a)
        second.set_history_variables(first.get_history_variables())
        resumed = self.resume(second, damping=damping)
        for k in range(3):
            assert relative_error(resumed.u[k], expected.u[4 + k]) < 1e-8, f"step {4 + k}"
            assert relative_error(resumed.stress[k], expected.stress[4 + k]) < 1e-7, f"step {4 + k}"

    @pytest.mark.parametrize("damping", [None, RayleighDamping(2.0, 5e-3)], ids=["undamped", "damped"])
    def test_second_solve_on_the_same_domain(self, damping: RayleighDamping | None) -> None:
        whole, split = cube_domain(), cube_domain()
        expected, _ = run(whole, n_steps=6, damping=damping)
        run(split, n_steps=3, damping=damping)
        resumed = self.resume(split, damping=damping)
        for k in range(3):
            assert relative_error(resumed.u[k], expected.u[4 + k]) < 1e-8, f"step {4 + k}"
            assert relative_error(resumed.stress[k], expected.stress[4 + k]) < 1e-7, f"step {4 + k}"


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
def test_linear_stiffness_ignores_and_keeps_the_history(element: type[Element]) -> None:
    """K(u = 0) is a property of the unstrained body: same before and after a run, and no side effect."""
    domain = cube_domain(element)
    domain.set_time_step(DT)
    before = domain.assemble_stiffness_matrix().toarray()
    run(domain, n_steps=3)
    domain.set_time_step(DT)
    stress = reported_cauchy(domain)
    assert relative_error(domain.assemble_stiffness_matrix().toarray(), before) < 1e-12
    assert np.array_equal(reported_cauchy(domain), stress)


def test_interactive_reset_forgets_the_history() -> None:
    domain = cube_domain()
    simulation = interactive(domain, dt=DT, f_ext_base=pull(domain))
    trajectories = []
    for _ in range(2):
        states = []
        for _ in range(3):
            simulation.step()
            states.append((domain.u.copy(), reported_cauchy(domain)))
        trajectories.append(states)
        simulation.reset()
    for (u1, stress1), (u2, stress2) in zip(*trajectories, strict=True):
        assert np.array_equal(u1, u2) and np.array_equal(stress1, stress2)


def test_interactive_linear_mode_rejects_materials_with_history() -> None:
    domain = cube_domain()
    with pytest.raises(ValueError, match="nonlinear=True"):
        InteractiveDynamicSimulation(domain, dirichlet=clamp_left(domain.mesh), dt=DT)


def test_steady_state_uses_the_end_of_step_force() -> None:
    """
    The run stops at the first step that completes three consecutive steps with
    ||f_ext - f_int(t_{n+1})|| <= tol ||f_ext||; f_int is rebuilt from the hereditary integral.
    """
    domain, tol, dt = cube_domain(), 0.01, 0.05
    recorder, result = run(domain, 200, 0.0, dt=dt, damping=RayleighDamping(alpha=200.0), steady_state_tol=tol)
    assert result.steady_state_converged
    last = result.steady_state_step
    assert 4 < last < 200 and len(recorder.u) == last + 1
    free, f_ext = clamp_left(domain.mesh).free_dofs, pull(domain)

    def residual(n: int) -> float:
        stress = hereditary_cauchy(domain, recorder.u[1 : n + 1], [dt] * n)
        f = force_from_cauchy(domain.mesh, recorder.u[n], stress)
        return float(np.linalg.norm((f_ext - f)[free]) / np.linalg.norm(f_ext[free]))

    assert all(residual(n) <= tol for n in (last - 2, last - 1, last))
    assert residual(last - 3) > tol
    assert np.array_equal(reported_cauchy(domain), recorder.stress[-1])


# =============================================================================
# Cost for materials without history
# =============================================================================


@pytest.mark.parametrize("make_material", [neo_hookean, viscoelastic], ids=["hyperelastic", "viscoelastic"])
def test_number_of_force_evaluations(make_material: Callable) -> None:
    """
    One initial evaluation; per step one per Newton iteration (3 with its accepted full line-search step:
    residual, endpoint, midpoint) and one at convergence. Only a material with history adds one at t_{n+1}.
    """
    material, n_steps = make_material(), 4
    domain = FailingDomain(make_box((1, 1, 1)), material, Tet4TotalLagrangian(material))
    _, result = run(domain, n_steps=n_steps, writer=None)
    assert result.converged
    expected = 1 + sum(3 * iterations + 1 for iterations in result.iteration_history)
    assert domain.evaluations == expected + (n_steps if isinstance(material, Viscoelastic) else 0)


# =============================================================================
# Interactive simulation
# =============================================================================


def interactive(domain: SolidDomain, rho: float = 0.8, **options: Any) -> InteractiveDynamicSimulation:
    settings: dict[str, Any] = {
        "dt": DT,
        "nonlinear": True,
        "nr_max_iter": 25,
        "nr_tol": 1e-8,
        "modified_newton": False,
        **options,
    }
    return InteractiveDynamicSimulation(domain, dirichlet=clamp_left(domain.mesh), spectral_radius=rho, **settings)


class TestInteractive:
    @staticmethod
    def play(simulation: InteractiveDynamicSimulation, n_steps: int) -> Recorder:
        recorder = Recorder()
        recorder.add_timestep(domain=simulation.domain)
        for _ in range(n_steps):
            simulation.step()
            recorder.add_timestep(domain=simulation.domain)
        return recorder

    @staticmethod
    def record_states(simulation: InteractiveDynamicSimulation) -> tuple[Recorder, list[float]]:
        """Every state committed from now on, internal steps of a recovery included, and its elapsed time."""
        recorder, dts, write = Recorder(), [], simulation._set_state
        recorder.add_timestep(domain=simulation.domain)

        def wrapper(dt: float) -> None:
            write(dt)
            simulation.domain.set_time_step(dt)  # the reported stress belongs to the committed step
            recorder.add_timestep(domain=simulation.domain)
            simulation.domain.set_time_step(simulation.dt)
            dts.append(dt)

        simulation._set_state = wrapper
        return recorder, dts

    @pytest.mark.parametrize("rho", SPECTRAL_RADII)
    def test_stress_follows_the_trajectory(self, rho: float) -> None:
        domain = cube_domain()
        recorder = self.play(interactive(domain, rho, f_ext_base=pull(domain)), 5)
        assert np.abs(recorder.u[-1]).max() > 0.1
        assert_stresses_follow_trajectory(domain, recorder, [DT] * 5)
        assert domain.material.dt == DT

    def test_real_time_settings(self) -> None:
        """One modified-Newton iteration per step leaves a residual, but u and stress still belong together."""
        domain = cube_domain()
        simulation = interactive(domain, f_ext_base=pull(domain), nr_max_iter=1, modified_newton=True)
        assert_stresses_follow_trajectory(domain, self.play(simulation, 5), [DT] * 5)

    def test_same_trajectory_as_the_analysis(self) -> None:
        domain, other = cube_domain(), cube_domain()
        recorder, _ = run(domain, nr_tol=1e-10)
        played = self.play(interactive(other, f_ext_base=pull(other), nr_tol=1e-10), 5)
        for n in range(1, 6):
            assert relative_error(played.u[n], recorder.u[n]) < 1e-7
            assert relative_error(played.stress[n], recorder.stress[n]) < 1e-7

    def test_real_inversion_keeps_the_history_consistent(self) -> None:
        """
        A violent push: whatever path the recovery chooses, the stress is that of the played path. The path has a
        point for every internal step, with its own length.
        """
        domain = cube_domain()
        simulation = interactive(domain, f_ext_base=pull(domain))
        path, dts = self.record_states(simulation)
        for factor, n_steps in ((1.0, 3), (-3000.0, 3), (1.0, 2)):
            simulation.set_base_external_force(factor * pull(domain))
            for _ in range(n_steps):
                simulation.step()
        assert simulation.recovered_steps + simulation.rejected_steps > 0
        assert np.all(np.isfinite(path.u[-1]))
        assert sum(dts) == pytest.approx(8 * DT, rel=1e-13)
        assert len(dts) > 8
        assert domain.material.dt == DT
        assert_stresses_follow_trajectory(domain, path, dts)

    def test_failure_in_the_newton_loop_holds_the_displacement(self) -> None:
        """Every new displacement of step 4 fails: u stays, time advances, the stress relaxes at fixed strain."""
        material = viscoelastic()
        domain = FailingDomain(make_box((1, 1, 1)), material, Tet4TotalLagrangian(material))
        simulation = interactive(domain, f_ext_base=pull(domain))
        before = self.play(simulation, 3)
        domain.only_u = domain.u.copy()
        with pytest.warns(RuntimeWarning, match="rejected"):
            simulation.step()
        after = Recorder()
        after.u, after.stress = [before.u[-1]], [before.stress[-1]]
        after.add_timestep(domain=domain)
        domain.only_u = None
        assert (simulation.recovered_steps, simulation.rejected_steps) == (0, 1)
        rest = self.play(simulation, 2)
        after.u, after.stress = after.u + rest.u[1:], after.stress + rest.stress[1:]
        assert np.array_equal(after.u[1], before.u[-1])
        path = Recorder()
        path.u, path.stress = before.u + after.u[1:], before.stress + after.stress[1:]
        assert_stresses_follow_trajectory(domain, path, [DT] * 6)

    def test_single_failure_in_the_newton_loop_is_recovered(self) -> None:
        """One failed evaluation in step 4: it is solved again in internal steps dt/4, like a restarted analysis."""
        domains = []
        for recover in (True, False):
            material = viscoelastic()
            domain = FailingDomain(make_box((1, 1, 1)), material, Tet4TotalLagrangian(material))
            simulation = interactive(domain, f_ext_base=pull(domain), nr_tol=1e-10)
            self.play(simulation, 3)
            if recover:
                domain.fail_at = frozenset({domain.evaluations + 1})
                simulation.step()
                assert (simulation.recovered_steps, simulation.rejected_steps) == (1, 0)
                assert simulation.current_time == pytest.approx(4 * DT)
            else:
                result = NonlinearDynamicAnalysis(domain, spectral_radius=0.8).solve(
                    clamp_left(domain.mesh),
                    pull(domain),
                    DT / 4,
                    4,
                    nr_tol=1e-10,
                    initial_step=3,
                    initial_time=3 * DT,
                    verbose=False,
                )
                assert result.converged
            domains.append(domain)
        recovered, reference = domains
        for name in ("u", "v", "a"):
            assert relative_error(getattr(recovered, name), getattr(reference, name)) < 1e-7
        for name, value in reference.get_history_variables().items():
            assert relative_error(recovered.get_history_variables()[name], value) < 1e-7

    def test_failure_of_the_end_of_step_force_keeps_the_last_history(self) -> None:
        material = viscoelastic()
        domain = FailingDomain(make_box((1, 1, 1)), material, Tet4TotalLagrangian(material))
        simulation = interactive(domain, f_ext_base=pull(domain))
        self.play(simulation, 3)
        history = domain.get_history_variables()
        domain.fail_at_dt = DT  # only the end-of-step evaluation uses the full dt when alpha_f > 0
        simulation.step()
        assert_same_arrays(domain.get_history_variables(), history)
        assert domain.material.dt == DT
        domain.fail_at_dt = None
        simulation.step()  # and it goes on
        assert np.all(np.isfinite(reported_cauchy(domain)))
