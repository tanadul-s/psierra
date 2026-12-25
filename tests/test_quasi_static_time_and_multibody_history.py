"""
Time control of ``QuasiStaticAnalysis``, material history in ``MultiBodySystem``, strict checkpoints,
and the cell data of the coupled solid-shell output.

Expected values: closed-form creep of a bar in series (``CreepBar``), uninterrupted runs, domains that are
advanced on their own, force balance, and the arrays of the solid domain. Units: mm-g-s.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import pyvista as pv
from test_region_materials_phase2 import (
    BRAIN,
    NU_BRAIN,
    PRONY_BRAIN,
    PRONY_TUMOR,
    TUMOR,
    CreepBar,
    add_skin,
    bar_traction,
    brain,
    creep_compliance,
    displacement_field,
    elastic_pair,
    elastic_parameters,
    face_load,
    kuhn_grid,
    make_box,
    make_mesh,
    mixed_pair,
    region_domain,
    relative_error,
    tumor,
    viscoelastic_pair,
)

from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.newton import IncrementalPotentialSolver
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis, QuasiStaticResult
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.contact.model import SurfaceContact
from psierra.contact.surface import ContactSurface
from psierra.domain.base import Domain
from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.shell3_linear import Shell3Linear
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.exchange.checkpoint import SimulationCheckpoint
from psierra.material.hookean import Hookean
from psierra.material.neohookean import NeoHookean
from psierra.material.viscoelastic import Viscoelastic
from psierra.mesh.volumetric import VolumetricMesh
from psierra.multibody.system import MultiBodySystem

TL = Tet4TotalLagrangian


def file_round_trip(domain: Domain, path: Path, time: float = 0.1, dt: float = 0.05) -> SimulationCheckpoint:
    with h5py.File(path, "w") as h5:
        SimulationCheckpoint.from_domain(domain, step=1, time=time, dt=dt).to_archive(h5)
    return SimulationCheckpoint.from_file(path)


def snapshot(domain: Domain) -> list[np.ndarray]:
    return [domain.u.copy(), domain.v.copy(), domain.a.copy(), *domain.get_history_variables().values()]


def assert_unchanged(domain: Domain, before: list[np.ndarray]) -> None:
    for now, then in zip(snapshot(domain), before, strict=True):
        np.testing.assert_array_equal(now, then)


# =============================================================================
# 1. Time control of the quasi-static analysis
# =============================================================================


def solve(bar: CreepBar, f_ext: object = None, **kwargs) -> QuasiStaticResult:
    return QuasiStaticAnalysis(bar.domain).solve(
        bar.supports, bar.f_ext if f_ext is None else f_ext, nr_tol=1e-9, verbose=False, **kwargs
    )


def loaded_bar() -> CreepBar:
    """The load acts since t = 0 and its instantaneous strain is in the history."""
    bar = CreepBar(TL)
    bar.start_loaded()
    bar.domain.set_time_step(0.0)
    bar.domain.assemble_internal_force_vector()
    bar.domain.commit_state()
    return bar


def fail_newton(monkeypatch: pytest.MonkeyPatch, fails: Callable[[int], bool]) -> None:
    """Newton reports no convergence for the calls (counted from 0) selected by ``fails``."""
    original, count = IncrementalPotentialSolver.solve_lagged, iter(range(10**6))

    def patched(self: IncrementalPotentialSolver, *args, **kwargs) -> object:
        result = original(self, *args, **kwargs)
        return replace(result, converged=False, reason="forced") if fails(next(count)) else result

    monkeypatch.setattr(IncrementalPotentialSolver, "solve_lagged", patched)


class TestQuasiStaticTime:
    @pytest.mark.parametrize("t0", [0.0, 0.02, 1.0e4])
    @pytest.mark.parametrize(
        "control", [{"total_time": 0.03, "dt": 0.005}, {"time_steps": [0.002, 0.01, 0.005]}], ids=str
    )
    def test_runs_exactly_the_planned_steps(self, t0: float, control: dict) -> None:
        planned = control.get("time_steps", [0.005] * 6)
        seen: list[float] = []

        def load(t: float) -> np.ndarray:
            seen.append(t)
            return bar.f_ext

        bar = CreepBar(TL)
        result = solve(bar, load, initial_time=t0, **control)
        expected = t0 + np.concatenate([[0.0], np.cumsum(planned)])
        assert result.converged and result.steps_completed == len(planned)
        np.testing.assert_allclose(result.time_history, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(seen, expected[1:], rtol=0, atol=1e-10)  # loads get absolute times

    @pytest.mark.parametrize(("total", "dt", "n"), [(0.3, 0.1, 3), (0.1, 0.03, 3), (0.01, 0.05, 1), (0.7, 0.1, 7)])
    def test_number_of_steps_is_rounded(self, total: float, dt: float, n: int) -> None:
        assert solve(CreepBar(TL), total_time=total, dt=dt, initial_time=0.4).steps_completed == n

    @pytest.mark.parametrize("through_file", [False, True], ids=["same_domain", "file"])
    @pytest.mark.parametrize("t0", [0.0, 1.0e4])
    def test_continued_run_equals_uninterrupted_run(self, t0: float, through_file: bool, tmp_path: Path) -> None:
        """Two viscoelastic regions under a load that depends on the absolute time; uneven steps."""
        steps = [0.01, 0.02, 0.01, 0.03, 0.02, 0.01]

        def load(bar: CreepBar) -> Callable[[float], np.ndarray]:
            return lambda t: bar.f_ext * (1.0 + 0.5 * np.sin(40.0 * (t - t0)))

        straight, first = CreepBar(TL), CreepBar(TL)
        reference = solve(straight, load(straight), time_steps=steps, initial_time=t0)
        part = solve(first, load(first), time_steps=steps[:2], initial_time=t0)
        second = first
        if through_file:
            second = CreepBar(TL)
            file_round_trip(first.domain, tmp_path / "a.h5").apply_to_domain(second.domain)
        rest = solve(second, load(second), time_steps=steps[2:], initial_time=part.time_history[-1])
        assert rest.converged and rest.steps_completed == 4
        for a, b in zip(
            part.displacement_history[1:] + rest.displacement_history[1:],
            reference.displacement_history[1:],
            strict=True,
        ):
            assert relative_error(a, b) < 1e-7
        assert relative_error(rest.reactions, reference.reactions) < 1e-7

    @pytest.mark.parametrize("t0", [0.0, 1.0e4])
    @pytest.mark.parametrize("control", [{"total_time": 0.1, "dt": 0.01}, {"time_steps": [0.02, 0.03, 0.05]}], ids=str)
    def test_adaptive_run_ends_at_the_end_after_a_cutback(
        self, t0: float, control: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The second solve fails. The result is the closed-form creep at the requested time."""
        fail_newton(monkeypatch, lambda n: n == 1)
        bar = loaded_bar()
        result = solve(bar, initial_time=t0, adaptive_stepping=True, dt_max=0.02, **control)
        times = np.array(result.time_history)
        assert result.converged
        assert times[-1] == pytest.approx(t0 + 0.1, rel=0, abs=1e-10)
        assert np.all(np.diff(times) > 0.0)
        assert len(times) == result.steps_completed + 1 == len(result.displacement_history)
        growth = bar.displacement(0.1) - bar.displacement(0.0)
        assert np.linalg.norm(bar.domain.u - bar.displacement(0.1)) < 1e-2 * np.linalg.norm(growth)

    def test_adaptive_growth_does_not_overshoot(self) -> None:
        bar = loaded_bar()
        result = solve(bar, total_time=0.1, dt=0.01, adaptive_stepping=True)
        assert result.time_history[-1] == pytest.approx(0.1, rel=1e-12)
        assert result.steps_completed < 10  # it did grow
        assert np.diff(result.time_history).max() <= 0.02 * (1 + 1e-9)  # default dt_max = 2 dt

    @pytest.mark.parametrize("t0", [0.0, 1.0e4])
    def test_adaptive_run_adds_no_step_from_round_off(self, t0: float) -> None:
        """
        Without cutback or growth (dt_max = dt), 0.2 s / 0.005 s = 40 steps. The spacing of doubles at 1e4 is
        1.8e-12, so 40 additions may miss the end by about 1e-10; that is not a step of physical time.
        """
        result = solve(CreepBar(TL), total_time=0.2, dt=0.005, dt_max=0.005, adaptive_stepping=True, initial_time=t0)
        assert np.diff(result.time_history).min() > 1e-5  # dt_min
        assert result.steps_completed == 40

    @pytest.mark.parametrize(
        "control",
        [
            {"total_time": 0.0},
            {"total_time": -1.0},
            {"dt": 0.0},
            {"dt": -0.1},
            {"time_steps": []},
            {"time_steps": [0.1, 0.0]},
            {"time_steps": [0.1, -0.1, 0.2]},
        ],
        ids=str,
    )
    def test_invalid_times_raise_and_change_nothing(self, control: dict) -> None:
        bar = loaded_bar()
        before = snapshot(bar.domain)
        with pytest.raises(ValueError):
            solve(bar, **control)
        assert_unchanged(bar.domain, before)

    @pytest.mark.parametrize("adaptive", [False, True])
    def test_failure_after_accepted_steps(self, adaptive: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        """The state, time and reactions are those of the last accepted step; supports balance the load."""
        fail_newton(monkeypatch, lambda n: n >= 2)
        bar = loaded_bar()
        result = solve(bar, time_steps=[0.01] * 5, initial_time=3.0, adaptive_stepping=adaptive, dt_min=1e-3)
        assert not result.converged and result.failure_reason
        assert result.steps_completed == 2 and len(result.time_history) == 3
        np.testing.assert_array_equal(bar.domain.u, result.displacement_history[-1])
        np.testing.assert_allclose(
            result.reactions.reshape(-1, 3).sum(axis=0), -bar.f_ext.reshape(-1, 3).sum(axis=0), atol=1e-6
        )

    def test_failure_of_the_first_step_of_a_continued_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        No step is accepted, so the reactions are those of the start state, which is in equilibrium: the
        support force is minus the load (30 uN), as reported by the run before.
        """
        bar = loaded_bar()
        first = solve(bar, time_steps=[0.05])
        fail_newton(monkeypatch, lambda n: True)
        result = solve(bar, time_steps=[0.05], initial_time=0.05)
        assert not result.converged and result.steps_completed == 0
        support = bar.supports.prescribed_dofs
        assert relative_error(result.reactions[support], first.reactions[support]) < 1e-6

    def test_failure_of_the_first_step_uses_the_load_of_the_start_time(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unloaded start state, load ramp f(t) = t F: no support force, whatever the load of the failed step."""
        bar = CreepBar(TL)
        fail_newton(monkeypatch, lambda n: True)
        result = solve(bar, time_steps=[0.05], load_schedule=lambda t: t)
        assert not result.converged
        assert np.abs(result.reactions).max() < 1e-9 * np.abs(bar.f_ext).max()  # round-off of f_int(0)

    @pytest.mark.parametrize("bad", [np.inf, np.nan])
    @pytest.mark.parametrize("name", ["initial_time", "total_time", "dt", "time_steps"])
    def test_times_must_be_finite(self, name: str, bad: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            solve(loaded_bar(), **{name: [0.1, bad] if name == "time_steps" else bad})


# =============================================================================
# 2. Material history in a multi-body system
# =============================================================================


def viscoelastic_brain() -> Viscoelastic:
    return Viscoelastic(brain(), PRONY_BRAIN)


def single(material: object, mesh: VolumetricMesh | None = None, element: type = TL) -> SolidDomain:
    return SolidDomain(make_box(element) if mesh is None else mesh, material, element(material))


def shell_body() -> ShellDomain:
    skin = Hookean(elastic_parameters(5000.0, 0.3))
    return ShellDomain(make_box().surface, skin, Shell3Linear(skin, thickness=1.0))


def mixed_bodies() -> list[Domain]:
    """Every kind of body; indices 1, 2, 3, 5 and 6 have a history."""
    return [
        single(brain()),
        single(viscoelastic_brain()),
        region_domain(make_box(), Tet4Fbar, viscoelastic_pair()),
        add_skin(region_domain(make_box(), TL, mixed_pair())),
        shell_body(),
        MultiBodySystem([single(tumor()), single(Viscoelastic(tumor(), PRONY_TUMOR))]),
        single(viscoelastic_brain(), element=Tet10TotalLagrangian),
    ]


def random_state(n: int, seed: int) -> np.ndarray:
    return 0.3 * np.random.default_rng(seed).uniform(-1.0, 1.0, n)


def advance(domain: Domain, u: np.ndarray, dt: float, commit: bool = True) -> np.ndarray:
    if domain.has_material_history:
        domain.set_time_step(dt)
    domain.update_state(u=u)
    f = domain.assemble_internal_force_vector()
    if commit and domain.has_material_history:
        domain.commit_state()
    return f


class TestSystemHistory:
    def test_every_body_behaves_as_on_its_own(self) -> None:
        """Without contact f_int is the concatenation of the bodies, each with its own history."""
        system, alone = MultiBodySystem(mixed_bodies()), mixed_bodies()
        assert system.has_material_history
        for n, dt in enumerate((0.02, 0.1, 0.3)):
            u = random_state(system.n_dofs, n)
            f = advance(system, u, dt)
            for i, body in enumerate(alone):
                part = system.get_body_dof_slice(i)
                assert relative_error(f[part], advance(body, u[part], dt)) < 1e-13, i

    def test_names(self) -> None:
        names = set(MultiBodySystem(mixed_bodies()).get_history_variables())
        expected = ["body1_", "body2_region0_", "body2_region1_", "body3_region1_", "body5_body1_", "body6_"]
        assert names == {prefix + name for prefix in expected for name in ("Q", "S0_prev")}

    def test_history_materials_are_listed_once(self) -> None:
        bodies = mixed_bodies()
        materials = MultiBodySystem(bodies).history_materials
        assert len(materials) == len({id(m) for m in materials}) == 6
        assert not MultiBodySystem([single(brain()), shell_body()]).has_material_history
        assert MultiBodySystem([single(brain()), shell_body()]).get_history_variables() == {}

    def test_file_round_trip(self, tmp_path: Path) -> None:
        system, restarted = MultiBodySystem(mixed_bodies()), MultiBodySystem(mixed_bodies())
        for n, dt in enumerate((0.02, 0.1)):
            advance(system, random_state(system.n_dofs, n), dt)
        file_round_trip(system, tmp_path / "s.h5").apply_to_domain(restarted)
        assert_unchanged(restarted, snapshot(system))
        u = random_state(system.n_dofs, 7)
        np.testing.assert_array_equal(advance(restarted, u, 0.2), advance(system, u, 0.2))

    def test_more_than_ten_bodies(self) -> None:
        """Every body has its own history amplitude, so body1_ taken for body10_ or body11_ would show."""

        def build() -> MultiBodySystem:
            grid, tets, _ = kuhn_grid((1, 1, 1))
            return MultiBodySystem([single(viscoelastic_brain(), make_mesh(10.0 * grid, tets)) for _ in range(12)])

        system, restarted = build(), build()
        advance(system, np.repeat(np.arange(1.0, 13.0), 24) * np.tile(random_state(24, 0), 12) / 6.0, 0.05)
        history = system.get_history_variables()
        assert len(history) == 24
        for i in range(1, 12):
            assert relative_error(history[f"body{i}_Q"], history["body0_Q"]) > 0.1
        restarted.set_history_variables(dict(reversed(history.items())))
        for i, (a, b) in enumerate(zip(system.bodies, restarted.bodies, strict=True)):
            np.testing.assert_array_equal(
                a.get_history_variables()["Q"], b.get_history_variables()["Q"], err_msg=str(i)
            )

    def test_refused_history_changes_nothing(self) -> None:
        """The wrong shape is in the last body with a history, after all others were accepted."""
        system = MultiBodySystem(mixed_bodies())
        advance(system, random_state(system.n_dofs, 0), 0.1)
        good = system.get_history_variables()
        before = snapshot(system)
        changed = {k: v + 1.0 for k, v in good.items()}
        refused = [
            changed | {"body6_Q": changed["body6_Q"][:, :-1]},
            changed | {"body2_region1_S0_prev": np.zeros((2, 3, 3))},
            {k: v for k, v in changed.items() if k != "body5_body1_Q"},
            changed | {"body0_Q": changed["body1_Q"]},
            changed | {"Q": changed["body1_Q"]},
            {},
        ]
        for history in refused:
            with pytest.raises(ValueError):
                system.set_history_variables(history)
            assert_unchanged(system, before)

    def test_revert_and_reset(self) -> None:
        used, clean = MultiBodySystem(mixed_bodies()), MultiBodySystem(mixed_bodies())
        u = [random_state(used.n_dofs, n) for n in range(3)]
        for system in (used, clean):
            advance(system, u[0], 0.05)
        advance(used, u[1], 1.0, commit=False)
        used.revert_state()
        used.commit_state()
        np.testing.assert_array_equal(advance(used, u[2], 0.1), advance(clean, u[2], 0.1))

        used.update_state(v=u[0], a=u[1])
        used.reset_state()
        assert not any(np.any(x) for x in snapshot(used))
        for body in used.bodies:
            assert not np.any(body.u) and not np.any(body.v) and not np.any(body.a)
        fresh = MultiBodySystem(mixed_bodies())
        np.testing.assert_array_equal(advance(used, u[1], 0.1), advance(fresh, u[1], 0.1))

    def test_shared_material_objects(self) -> None:
        shared, elastic = viscoelastic_brain(), brain()
        MultiBodySystem([single(elastic), single(elastic), add_skin(single(elastic))])  # no history: allowed
        MultiBodySystem([region_domain(make_box(), TL, {BRAIN: shared, TUMOR: shared})])  # one body: allowed
        MultiBodySystem([single(Viscoelastic(elastic, PRONY_BRAIN)) for _ in range(2)])  # shared base: allowed
        for others in (
            single(shared),
            region_domain(make_box(), TL, {BRAIN: brain(), TUMOR: shared}),
            add_skin(single(shared)),
            MultiBodySystem([single(brain()), single(shared)]),
        ):
            with pytest.raises(ValueError, match="share"):
                MultiBodySystem([single(shared), single(brain()), others])


class CreepSystem:
    """A two-region, an elastic and a coupled bar, two of them nested, each with its closed-form solution."""

    DT, N_STEPS = 0.02, 10

    def __init__(self) -> None:
        self.bars = [
            CreepBar(TL),
            CreepBar(TL, elastic=(BRAIN, TUMOR)),
            CreepBar(TL, coupled=True, elastic=(BRAIN,)),
        ]
        d = [bar.domain for bar in self.bars]
        self.system = MultiBodySystem([d[0], MultiBodySystem([d[1], d[2]])])
        self.f_ext = np.concatenate([bar.f_ext for bar in self.bars])
        self.supports = DirichletManager(self.system.n_dofs)
        offset = 0
        for bar in self.bars:
            self.supports.prescribe_dofs(offset + bar.supports.prescribed_dofs)
            offset += bar.domain.n_dofs

    def start_loaded(self) -> None:
        for bar in self.bars:
            bar.start_loaded()
        self.system.update_state(u=np.concatenate([bar.domain.u for bar in self.bars]))

    def check(self) -> None:
        t = self.DT * self.N_STEPS
        ratios = [bar.domain.u[bar.end] / bar.displacement(0.0)[bar.end] for bar in self.bars]
        expected = [bar.displacement(t)[bar.end] / bar.displacement(0.0)[bar.end] for bar in self.bars]
        assert expected[0] == pytest.approx(1.464, abs=1e-3) and expected[1] == 1.0
        np.testing.assert_allclose(ratios, expected, rtol=1e-2)  # O(dt^2) of the recurrence; an elastic bar is 46 % off


class TestSystemAnalyses:
    def test_quasi_static(self) -> None:
        s = CreepSystem()
        steps = [1e-7, *[CreepSystem.DT] * CreepSystem.N_STEPS]
        result = QuasiStaticAnalysis(s.system).solve(s.supports, s.f_ext, time_steps=steps, nr_tol=1e-8, verbose=False)
        assert result.converged
        s.check()

    def test_nonlinear_dynamic(self) -> None:
        s = CreepSystem()
        s.start_loaded()
        result = NonlinearDynamicAnalysis(s.system, spectral_radius=0.0).solve(
            s.supports, s.f_ext, dt=CreepSystem.DT, n_steps=CreepSystem.N_STEPS, nr_tol=1e-8, verbose=False
        )
        assert result.converged
        s.check()

    def test_interactive(self) -> None:
        s = CreepSystem()
        s.start_loaded()
        with pytest.raises(ValueError, match="nonlinear=True"):
            InteractiveDynamicSimulation(s.system, dirichlet=s.supports)
        simulation = InteractiveDynamicSimulation(
            s.system,
            dirichlet=s.supports,
            dt=CreepSystem.DT,
            spectral_radius=0.0,
            f_ext_base=s.f_ext,
            nonlinear=True,
            nr_max_iter=10,
            nr_tol=1e-8,
        )
        simulation.solve(duration=CreepSystem.DT * CreepSystem.N_STEPS)
        s.check()

    def test_dynamic_restart_from_a_file(self, tmp_path: Path) -> None:
        """Finite strain with inertia: 3 + 3 steps equal 6 steps."""

        def build() -> MultiBodySystem:
            return MultiBodySystem([single(brain()), region_domain(make_box(), TL, viscoelastic_pair())])

        straight, first, second = build(), build(), build()
        X = np.vstack([body.mesh.nodes for body in straight.bodies])
        supports = DirichletManager(straight.n_dofs)
        supports.add_constraint(DirichletConstraint(np.flatnonzero(X[:, 0] < 3.0)))
        f = np.zeros(straight.n_dofs)
        f[3 * np.flatnonzero(X[:, 0] > 17.0) + 2] = -1.0e4

        def run(system: MultiBodySystem, n: int, **kwargs) -> None:
            NonlinearDynamicAnalysis(system).solve(
                supports, f, dt=0.002, n_steps=n, nr_tol=1e-11, verbose=False, **kwargs
            )

        run(straight, 6)
        run(first, 3)
        file_round_trip(first, tmp_path / "r.h5", time=0.006, dt=0.002).apply_to_domain(second)
        run(second, 3, initial_step=3, initial_time=0.006)
        for a, b in zip(snapshot(second), snapshot(straight), strict=True):
            assert relative_error(a, b) < 1e-8

    def test_creep_of_two_bodies_pressed_together(self) -> None:
        """
        A viscoelastic and an elastic block (nu = 0) in contact under a pressure p. The contact transmits
        the whole load, so by force balance the mean shortening of each block is p L J(t), with J = 1/E for the
        elastic one. Allowed error 2 %: p/E = 0.3 % and 1 % strain, and the pressure is not exactly uniform.
        """
        grid, tets, _ = kuhn_grid((1, 1, 1))
        E, g, tau, L, p, gap = 9000.0, 0.6, 0.05, 10.0, 30.0, 0.05
        soft = Viscoelastic(NeoHookean(elastic_parameters(E, 0.0)), ((g, tau),))
        lower = single(soft, make_mesh(L * grid, tets))
        upper = single(
            NeoHookean(elastic_parameters(3000.0, 0.0)), make_mesh(L * grid + np.array([L + gap, 0.0, 0.0]), tets)
        )
        system, n = MultiBodySystem([lower, upper]), lower.n_dofs
        surfaces = [
            ContactSurface.from_domain(lower),
            ContactSurface.from_domain(upper, body_index=1, dof_offset=n, node_offset=lower.mesh.n_nodes),
        ]
        contact = SurfaceContact(surfaces, self_contact=False, youngs_modulus=3000.0, n_dofs=system.n_dofs)
        supports = DirichletManager(system.n_dofs)
        low, high = (np.flatnonzero(grid[:, 0] == i) for i in (0, 1))
        supports.prescribe_dofs(3 * low)
        nodes = np.arange(system.n_nodes)
        supports.prescribe_dofs(np.concatenate([3 * nodes + 1, 3 * nodes + 2]))  # nu = 0: no lateral motion
        f = np.zeros(system.n_dofs)
        f[n:] = face_load(upper.mesh, grid[:, 0] == 1, lambda normal: -p * normal)
        result = QuasiStaticAnalysis(system).solve(
            supports, f, time_steps=[1e-6, *[0.01] * 10], contact=contact, nr_iterations=60, nr_tol=1e-7, verbose=False
        )
        assert result.converged

        def shortening(u: np.ndarray, first_dof: int) -> float:
            ux = u[first_dof : first_dof + n : 3]
            return float(ux[low].mean() - ux[high].mean())

        for u, t in ((result.displacement_history[1], 0.0), (result.displacement, 0.1)):
            assert shortening(u, 0) == pytest.approx(p * L * float(creep_compliance(E, g, tau, t)), rel=0.02)
            assert shortening(u, n) == pytest.approx(p * L / 3000.0, rel=0.02)


# =============================================================================
# 3. Checkpoints
# =============================================================================


class TestStrictCheckpoints:
    def test_history_must_fit_the_materials(self) -> None:
        """Every combination of a domain and a checkpoint of another kind raises, and changes nothing."""
        kinds: dict[str, Callable[[], Domain]] = {
            "elastic": lambda: single(brain()),
            "viscoelastic": lambda: single(viscoelastic_brain()),
            "regions": lambda: region_domain(make_box(), TL, viscoelastic_pair()),
            "mixed regions": lambda: region_domain(make_box(), TL, mixed_pair()),
            "system": lambda: MultiBodySystem([single(viscoelastic_brain())]),
        }
        for source_name, source in kinds.items():
            origin = source()
            advance(origin, random_state(origin.n_dofs, 1), 0.1)
            checkpoint = SimulationCheckpoint.from_domain(origin, step=1, time=0.1, dt=0.1)
            for target_name, build in kinds.items():
                target = build()
                advance(target, random_state(target.n_dofs, 2), 0.1)
                before = snapshot(target)
                if source_name == target_name:
                    checkpoint.apply_to_domain(target)
                    assert_unchanged(target, snapshot(origin))
                    continue
                with pytest.raises(ValueError, match="history"):
                    checkpoint.apply_to_domain(target)
                assert_unchanged(target, before)

    def test_coupled_domain(self) -> None:
        elastic, relaxing = add_skin(single(brain())), add_skin(single(viscoelastic_brain()))
        for source, target in ((elastic, relaxing), (relaxing, elastic)):
            advance(source, random_state(source.n_dofs, 1), 0.1)
            before = snapshot(target)
            with pytest.raises(ValueError, match="history"):
                SimulationCheckpoint.from_domain(source, 1, 0.1, 0.1).apply_to_domain(target)
            assert_unchanged(target, before)

    def test_shell_domain_refuses_a_history(self) -> None:
        """A shell has no history, so a checkpoint with one is from another model."""
        shell = shell_body()
        zeros = np.zeros(shell.n_dofs)
        checkpoint = SimulationCheckpoint(1, 0.1, 0.1, zeros, zeros, zeros, {"Q": np.ones((1, 24, 3, 3))})
        with pytest.raises(ValueError, match="history"):
            checkpoint.apply_to_domain(shell)

    def test_wrong_number_of_dofs_changes_nothing(self) -> None:
        """The checkpoint of a coupled run has the history of its solid but more DOFs than the solid alone."""
        source, target = add_skin(single(viscoelastic_brain())), single(viscoelastic_brain())
        advance(source, random_state(source.n_dofs, 1), 0.1)
        before = snapshot(target)
        with pytest.raises(ValueError):
            SimulationCheckpoint.from_domain(source, 1, 0.1, 0.1).apply_to_domain(target)
        assert_unchanged(target, before)

    def test_plain_names_still_load(self, tmp_path: Path) -> None:
        """
        A file written by hand. S0_prev = 0 and Q_m = Q at u = 0: the next stress is sum_m exp(-dt/tau_m) Q, and
        its force is that of an initial stress, sum_e V_e Q_e grad N_a.
        """
        domain = single(viscoelastic_brain())
        mesh, dt = domain.mesh, 0.07
        rng = np.random.default_rng(3)
        Q = rng.normal(size=(mesh.n_elements, 3, 3))
        Q += np.transpose(Q, (0, 2, 1))
        with h5py.File(tmp_path / "old.h5", "w") as h5:
            group = h5.create_group("checkpoints/latest")
            group.attrs.update({"step": 1, "time": 0.1, "dt": dt, "metadata_json": "{}"})
            for name in ("u", "v", "a"):
                group.create_dataset(name, data=np.zeros(mesh.n_dofs))
            history = group.create_group("history_variables")
            history.create_dataset("Q", data=np.stack([Q, 2.0 * Q]))
            history.create_dataset("S0_prev", data=np.zeros_like(Q))
        SimulationCheckpoint.from_file(tmp_path / "old.h5").apply_to_domain(domain)

        S = Q * (np.exp(-dt / PRONY_BRAIN[0][1]) + 2.0 * np.exp(-dt / PRONY_BRAIN[1][1]))
        expected = np.zeros((mesh.n_nodes, 3))
        for e, conn in enumerate(mesh.elements):
            A = np.column_stack([np.ones(4), mesh.nodes[conn]])
            expected[conn] += np.linalg.det(A) / 6.0 * np.linalg.inv(A)[1:].T @ S[e]
        assert relative_error(domain.assemble_internal_force_vector(), expected.ravel()) < 1e-10


def test_shell_domain_refuses_a_material_with_history() -> None:
    skin = Viscoelastic(Hookean(elastic_parameters(3000.0, NU_BRAIN)), PRONY_BRAIN)
    with pytest.raises(ValueError, match="history"):
        ShellDomain(make_box().surface, skin, Shell3Linear(skin, thickness=1.0))


# =============================================================================
# 4. Output of the coupled domain
# =============================================================================

STRESSES = (
    "Cauchy Stress",
    "Von Mises Stress",
    "Hydrostatic Pressure",
    "Max Principal Stress",
    "Green-Lagrange Strain",
)


def deformed_coupled(shift: float = 0.0, element: type = TL) -> CoupledSolidShellDomain:
    mesh = make_box(element)
    mesh.nodes = mesh.nodes + np.array([shift, 0.0, 0.0])
    domain = add_skin(region_domain(mesh, element, elastic_pair()))
    u = np.zeros(domain.n_dofs)
    u[: mesh.n_dofs] = displacement_field(mesh.nodes - np.array([shift, 0.0, 0.0]))
    domain.update_state(u=u)
    return domain


class TestCoupledOutput:
    @pytest.mark.parametrize("through_file", [False, True], ids=["memory", "file"])
    def test_cell_data(self, through_file: bool, tmp_path: Path) -> None:
        domain = deformed_coupled()
        n, n_shell = domain.mesh.n_elements, domain.shell_domain.mesh.n_elements
        extra = {
            "Density": np.linspace(1.0, 2.0, n),
            "Fibre": np.random.default_rng(0).normal(size=(n, 3)),
            "Id": np.arange(n, dtype=np.int32),
            "Mask": np.arange(n) % 2 == 0,
        }
        options = {"include_stresses": True, "include_cell_data": extra}
        if through_file:
            domain.save_state(tmp_path / "c.vtu", **options)
            grid = pv.read(tmp_path / "c.vtu")
        else:
            grid = domain.to_pyvista(**options)
        assert grid.n_cells == n + n_shell
        solid = np.asarray(grid.cell_data["Domain ID"]) == 0
        np.testing.assert_array_equal(solid, np.arange(n + n_shell) < n)
        np.testing.assert_array_equal(np.asarray(grid.celltypes) == pv.CellType.TETRA, solid)

        stresses = domain.solid_domain.compute_element_stresses()
        for name in (*STRESSES, "Density", "Fibre"):
            values = np.asarray(grid.cell_data[name])
            np.testing.assert_allclose(values[solid], (stresses | extra)[name], rtol=1e-12, err_msg=name)
            assert np.all(np.isnan(values[~solid])), name
        for name, expected in (("Region", domain.mesh.regions), ("Id", extra["Id"]), ("Mask", extra["Mask"])):
            values = np.asarray(grid.cell_data[name])
            assert values.dtype.kind == "i"
            np.testing.assert_array_equal(values[solid], expected, err_msg=name)
            assert np.all(values[~solid] == -1), name

    def test_without_options_only_the_mesh_arrays_are_added(self) -> None:
        assert set(deformed_coupled().to_pyvista().cell_data) == {"Region", "Domain ID", "Domain Name"}

    @pytest.mark.parametrize("element", [TL, Tet10TotalLagrangian])
    def test_mesh_read_from_the_file_keeps_its_regions(self, element: type, tmp_path: Path) -> None:
        """The triangles with tag -1 are removed with their tags, so the materials fit again."""
        domain = deformed_coupled(element=element)
        domain.save_state(tmp_path / "c.vtu", include_stresses=True)
        mesh = VolumetricMesh(tmp_path / "c.vtu")
        np.testing.assert_array_equal(mesh.regions, domain.mesh.regions)
        np.testing.assert_array_equal(mesh.elements, domain.mesh.elements)
        restarted = region_domain(mesh, element, elastic_pair())
        restarted.update_state(u=domain.solid_domain.u)
        assert (
            relative_error(
                restarted.assemble_internal_force_vector(), domain.solid_domain.assemble_internal_force_vector()
            )
            < 1e-6
        )  # file coordinates may be stored in single precision

    def test_smooth_to_nodes(self) -> None:
        """Nodal stresses are the mean over the solid elements of a node; the NaN of the shell does not enter."""
        domain = deformed_coupled()
        mesh = domain.mesh
        grid = domain.to_pyvista(include_stresses=True, smooth_to_nodes=True)
        stress = domain.solid_domain.compute_element_stresses()["Cauchy Stress"]
        expected = np.array([stress[(mesh.elements == a).any(axis=1)].mean(axis=0) for a in range(mesh.n_nodes)])
        np.testing.assert_allclose(grid.point_data["Cauchy Stress"], expected, rtol=1e-6)

    def test_smoothing_keeps_the_region_tags(self, tmp_path: Path) -> None:
        domain = deformed_coupled()
        for body, name in ((domain, "coupled.vtu"), (domain.solid_domain, "solid.vtu")):
            body.save_state(tmp_path / name, include_stresses=True, smooth_to_nodes=True)
            np.testing.assert_array_equal(VolumetricMesh(tmp_path / name).regions, domain.mesh.regions)
            assert "Region" not in pv.read(tmp_path / name).point_data

    def test_coupled_bodies_in_a_system(self, tmp_path: Path) -> None:
        """A coupled body next to a solid one: each tetrahedron keeps the stress and tag of its own body."""
        coupled = deformed_coupled()
        other = make_box()
        other.nodes = other.nodes + np.array([100.0, 0.0, 0.0])
        solid = region_domain(other, TL, elastic_pair())
        solid.update_state(u=0.5 * displacement_field(make_box().nodes))
        MultiBodySystem([coupled, solid]).save_state(tmp_path / "s.vtu", include_stresses=True)
        grid = pv.read(tmp_path / "s.vtu")
        body, tets = np.asarray(grid.cell_data["Body ID"]), np.asarray(grid.celltypes) == pv.CellType.TETRA
        for i, domain in enumerate((coupled.solid_domain, solid)):
            cells = np.flatnonzero(tets & (body == i))
            centres = np.array([grid.get_cell(c).points.mean(axis=0) for c in cells])
            expected = domain.mesh.nodes[domain.mesh.elements].mean(axis=1)
            match = np.argmin(np.linalg.norm(centres[:, None] - expected[None], axis=2), axis=1)
            assert sorted(match) == list(range(domain.mesh.n_elements))
            stress = domain.compute_element_stresses()["Cauchy Stress"]
            np.testing.assert_allclose(np.asarray(grid.cell_data["Cauchy Stress"])[cells], stress[match], rtol=1e-6)
            np.testing.assert_array_equal(np.asarray(grid.cell_data["Region"])[cells], domain.mesh.regions[match])
        assert np.all(np.isnan(np.asarray(grid.cell_data["Von Mises Stress"])[~tets]))


def test_traction_helper_matches_the_load() -> None:
    """The support force asserted above comes from this load: traction times section."""
    bar = CreepBar(TL)
    assert bar_traction(bar.mesh, 2.0).reshape(-1, 3).sum(axis=0) == pytest.approx([200.0, 0.0, 0.0])
