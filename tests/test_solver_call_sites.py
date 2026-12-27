"""
Verification of the places that use ``DirectSolver`` outside the Newton analyses (docs/06, section 1.4).

Linear and interactive dynamics, full-order shape sensing and the contact-enriched basis are compared with
dense solutions written here. Factorizations are counted at ``DirectSolver``; SciPy's ``spsolve`` and
``factorized`` are blocked, so that no solve escapes the count. The last part injects corrections that cannot
be solved into interactive steps. Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import scipy.sparse as spsp
import scipy.sparse.linalg as spspla
from test_interactive_dynamic_start import (
    CASES,
    Recorder,
    States,
    assert_same_motion,
    dense_generalized_alpha,
    initial_value_problem,
    make_domain,
    overloaded_simulation,
    simulate,
)
from test_region_materials_phase1 import (
    clamp_left,
    elastic_parameters,
    make_box,
    neo_hookean,
    relative_error,
    viscoelastic,
)
from test_viscoelastic_dynamics import Recorder as StressRecorder
from test_viscoelastic_dynamics import assert_stresses_follow_trajectory, pull

from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.linear_dynamic import LinearDynamicAnalysis
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.domain.solid import SolidDomain
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.inverse import FullOrderShapeSensingSolver, SensorObservationOperator
from psierra.material.hookean import Hookean
from psierra.mesh import VolumetricMesh
from psierra.reduction.basis import EnrichedPODBasis
from psierra.solver.sparse_linear_solver import DirectSolver

TOL = 1e-9  # required agreement; conditioning (< 1e6) times roundoff is below it
DT = 0.01  # s


class Count:
    """Number of factorizations: kept ones (``factorize``) and those of single solves (``solve``)."""

    def __init__(self) -> None:
        self.kept, self.single = 0, 0

    def __call__(self) -> tuple[int, int]:
        return self.kept, self.single


@pytest.fixture
def count(monkeypatch: pytest.MonkeyPatch) -> Iterator[Count]:
    counter, factorize, solve = Count(), DirectSolver.factorize, DirectSolver.solve

    def counted_factorize(self: DirectSolver, A: spsp.spmatrix) -> Any:
        counter.kept += 1
        return factorize(self, A)

    def counted_solve(self: DirectSolver, A: spsp.spmatrix, b: np.ndarray) -> np.ndarray:
        counter.single += 1
        return solve(self, A, b)

    def blocked(*_: object, **__: object) -> None:
        raise AssertionError("solve outside DirectSolver")

    monkeypatch.setattr(DirectSolver, "factorize", counted_factorize)
    monkeypatch.setattr(DirectSolver, "solve", counted_solve)
    monkeypatch.setattr(spspla, "spsolve", blocked)
    monkeypatch.setattr(spspla, "factorized", blocked)
    yield counter


# =============================================================================
# Linear dynamics
# =============================================================================


@pytest.mark.parametrize("body", ["tet4", "skin"])
def test_linear_trajectories_and_factorizations(body: str, count: Count) -> None:
    """Both linear integrators: dense trajectory, one factorization of K_eff and one of M for any number of steps."""
    n, dt, rho = 12, 5e-3, 0.8
    reference = make_domain(body, nonlinear=False)
    manager, f, damping = initial_value_problem(reference, CASES["all"])
    expected = dense_generalized_alpha(reference, manager, f, damping, dt, rho, n)
    assert count() == (0, 0)

    domain, recorder = make_domain(body, nonlinear=False), Recorder()
    initial_value_problem(domain, CASES["all"])
    LinearDynamicAnalysis(domain, damping, rho).solve(manager, f, dt, n, writer=recorder, verbose=False)
    assert_same_motion(recorder.states, expected, TOL)
    assert count() == (1, 1)

    domain = make_domain(body, nonlinear=False)
    initial_value_problem(domain, CASES["all"])
    simulation = InteractiveDynamicSimulation(domain, damping, manager, dt, rho, f)
    assert_same_motion(simulate(simulation, n), expected, TOL)
    assert count() == (3, 1)


def test_a_linear_step_that_cannot_be_solved_changes_nothing() -> None:
    """A NaN load raises; without the bad call the run is the same."""
    runs = []
    for disturbed in (False, True):
        domain = make_domain("tet4", nonlinear=False)
        manager, f, damping = initial_value_problem(domain, CASES["all"])
        simulation = InteractiveDynamicSimulation(domain, damping, manager, 5e-3, 0.8, f)
        states = simulate(simulation, 3)
        if disturbed:
            bad = f.copy()
            bad[manager.free_dofs[4]] = np.nan
            simulation.set_base_external_force(bad)
            with pytest.raises(np.linalg.LinAlgError):
                simulation.step()
            simulation.set_base_external_force(f)
            assert simulation.step_count == 3
        runs.append(states + simulate(simulation, 3))
    assert_same_motion(runs[1], runs[0], 1e-12)


# =============================================================================
# Interactive dynamics, nonlinear mode
# =============================================================================


def dense_newton(
    domain: Domain,
    manager: DirichletManager,
    f: np.ndarray,
    damping: RayleighDamping,
    dt: float,
    rho: float,
    n_steps: int,
    corrections: int,
    modified: bool,
    a: np.ndarray | None = None,
) -> States:
    """
    Generalized-alpha method with a fixed number of Newton corrections per step from u_{n+1} = u_n:

        [(1-af) K + (1-am)/(beta dt^2) M + (1-af) gamma/(beta dt) C] du = f - M a_m - C v_f - f_int(u_f).

    K is the stiffness at the start (``modified``) or the tangent at u_f. Few corrections leave a residual, so
    the trajectory shows any error of the matrix. ``a``: acceleration at the start, by default from the balance.
    """
    am, af = (2.0 * rho - 1.0) / (rho + 1.0), rho / (rho + 1.0)
    gamma, beta = 0.5 - am + af, 0.25 * (1.0 - am + af) ** 2
    free, fixed = manager.free_dofs, manager.prescribed_dofs
    ff = np.ix_(free, free)
    history = domain.has_material_history

    def internal_force(u: np.ndarray, step: float) -> np.ndarray:
        if history:
            domain.set_time_step(step)
        domain.update_state(u=u)
        return domain.assemble_internal_force_vector()

    u, v = domain.u.copy(), domain.v.copy()
    u[fixed], v[fixed] = manager.prescribed_values, 0.0
    M = domain.assemble_mass_matrix().toarray()
    if history:
        domain.set_time_step(0.0)
    C = damping.alpha * M + damping.beta * domain.assemble_stiffness_matrix().toarray()
    if history:
        domain.set_time_step(dt)
    K_start = domain.assemble_stiffness_matrix().toarray()
    f_int = internal_force(u, 0.0)
    domain.commit_state()
    if a is None:
        a = np.zeros(domain.n_dofs)
        a[free] = np.linalg.solve(M[ff], (f - C @ v - f_int)[free])

    states = [(u.copy(), v.copy(), a.copy())]
    for _ in range(n_steps):
        du = np.zeros(domain.n_dofs)  # u_{n+1} - u_n
        for iteration in range(corrections + 1):
            a_new = du / (beta * dt**2) - v / (beta * dt) - (0.5 / beta - 1.0) * a
            v_new = v + dt * ((1.0 - gamma) * a + gamma * a_new)
            if iteration == corrections:
                break
            residual = f - M @ ((1.0 - am) * a_new + am * a) - C @ ((1.0 - af) * v_new + af * v)
            residual -= internal_force(u + (1.0 - af) * du, (1.0 - af) * dt)
            K = K_start if modified else domain.assemble_tangent_stiffness_matrix().toarray()
            K_eff = (1.0 - af) * K + (1.0 - am) / (beta * dt**2) * M + (1.0 - af) * gamma / (beta * dt) * C
            du[free] += np.linalg.solve(K_eff[ff], residual[free])
        u, v, a = u + du, v_new, a_new
        internal_force(u, dt)
        domain.commit_state()
        states.append((u.copy(), v.copy(), a.copy()))
    return states


@pytest.mark.parametrize("corrections", [1, 3])
@pytest.mark.parametrize("modified", [True, False], ids=["modified", "full"])
@pytest.mark.parametrize("body", ["TL", "skin", "viscoelastic"])
def test_nonlinear_trajectories_and_factorizations(body: str, modified: bool, corrections: int, count: Count) -> None:
    """
    Modified Newton factorizes K_eff once for the whole run, full Newton once per correction; M is factorized for
    the start only.
    """
    n, dt, rho = 5, 5e-3, 0.8
    reference = make_domain(body, nonlinear=True)
    manager, f, damping = initial_value_problem(reference, CASES["damped"])
    expected = dense_newton(reference, manager, f, damping, dt, rho, n, corrections, modified)

    domain = make_domain(body, nonlinear=True)
    initial_value_problem(domain, CASES["damped"])
    # A tolerance that is never reached: every step makes all its corrections
    options = {"nonlinear": True, "nr_max_iter": corrections, "nr_tol": 1e-15, "modified_newton": modified}
    simulation = InteractiveDynamicSimulation(domain, damping, manager, dt, rho, f, **options)
    assert count() == (2, 0)
    actual = simulate(simulation, n)
    assert (simulation.recovered_steps, simulation.rejected_steps) == (0, 0)
    assert_same_motion(actual, expected, TOL)
    assert count() == (2, 0 if modified else n * corrections)


# =============================================================================
# Shape sensing
# =============================================================================


def test_shape_sensing_solutions_and_factorizations(count: Count) -> None:
    """(H^T W H + alpha K) u = H^T W d against dense solves; one factorization for each system matrix."""
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    operator = SensorObservationOperator.from_node_indices(mesh, [0, 5, 11, 16, 23])  # no rigid motion left
    H, rng = operator.matrix.toarray(), np.random.default_rng(2)
    solver = FullOrderShapeSensingSolver(operator, K, alpha=1e-3)

    def check(alpha: float, weights: np.ndarray) -> None:
        A = H.T @ np.diag(weights) @ H + alpha * K.toarray()
        assert np.linalg.cond(A) < 1e6
        for d in rng.normal(size=(3, 15)):
            u = np.linalg.solve(A, H.T @ (weights * d))
            result = solver.solve(d)
            assert relative_error(result.displacement, u) < TOL
            assert relative_error(result.measurement_residual, d - H @ u) < 1e-8
            assert result.strain_energy == pytest.approx(0.5 * u @ K @ u, rel=1e-8)

    check(1e-3, np.ones(15))
    assert count() == (1, 0)
    solver.set_alpha(2e-2)
    check(2e-2, np.ones(15))
    assert count() == (2, 0)
    per_sensor = np.array([1.0, 4.0, 0.2, 2.0, 9.0])
    solver.set_weights(per_sensor)
    check(2e-2, np.repeat(per_sensor, 3))
    assert count() == (3, 0)
    # A refused change keeps the valid system
    with pytest.raises(ValueError, match="positive"):
        solver.set_alpha(-1.0)
    check(2e-2, np.repeat(per_sensor, 3))
    assert count() == (3, 0)


def test_shape_sensing_on_free_dofs(count: Count) -> None:
    """Clamped body: (H^T W H + alpha K)_ff u_f = (H^T W d)_f and u = 0 elsewhere, against dense solves.

    Two sensors do not fix the rigid motions, so the matrix of all DOFs is singular: only the clamp
    makes the problem solvable. A third sensor sits on the clamp and must not move.
    """
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    clamped = np.flatnonzero(np.isclose(mesh.nodes[:, 0], mesh.nodes[:, 0].min()))
    others = np.setdiff1d(np.arange(mesh.n_nodes), clamped)
    fixed = (3 * clamped[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3 * mesh.n_nodes), fixed)
    operator = SensorObservationOperator.from_node_indices(mesh, [others[2], others[-1], clamped[0]])
    H, rng = operator.matrix.toarray(), np.random.default_rng(5)
    order = rng.permutation(free)  # the order of free_dofs must not matter
    solver = FullOrderShapeSensingSolver(operator, K, alpha=1e-3, free_dofs=order)

    def check(alpha: float, weights: np.ndarray) -> None:
        A = H.T @ np.diag(weights) @ H + alpha * K.toarray()
        assert np.linalg.cond(A[np.ix_(free, free)]) < 1e6
        for d in rng.normal(size=(3, 9)):
            u = np.zeros(len(A))
            u[free] = np.linalg.solve(A[np.ix_(free, free)], (H.T @ (weights * d))[free])
            result = solver.solve(d)
            assert relative_error(result.displacement, u) < TOL
            np.testing.assert_array_equal(result.displacement[fixed], 0.0)
            np.testing.assert_allclose(result.measurement_residual[6:], d[6:], rtol=1e-14)
            assert result.strain_energy == pytest.approx(0.5 * u @ K @ u, rel=1e-8)

    check(1e-3, np.ones(9))
    assert count() == (1, 0)
    solver.set_alpha(5e-2)
    check(5e-2, np.ones(9))
    assert count() == (2, 0)
    solver.set_weights(np.arange(1.0, 10.0))
    check(5e-2, np.arange(1.0, 10.0))
    assert count() == (3, 0)


def dofs(nodes: np.ndarray, components: tuple[int, ...] = (0, 1, 2)) -> np.ndarray:
    return (3 * np.atleast_1d(nodes)[:, None] + np.array(components)).ravel()


def springs(K: spsp.spmatrix, held: np.ndarray, stiffness: float) -> spsp.csr_matrix:
    """K with springs [uN/mm] from the DOFs ``held`` to the ground: supports contained in K."""
    diagonal = np.zeros(K.shape[0])
    diagonal[held] = stiffness
    return (K + spsp.diags(diagonal)).tocsr()


def is_determined(H: np.ndarray, K: spsp.spmatrix, free: np.ndarray) -> bool:
    """No null space of H^T H + alpha K on the free DOFs, scaled to unit diagonal, alpha ~ 1 / max|K|."""
    A = H.T @ H + K.toarray() / abs(K).max()
    A = A[np.ix_(free, free)]
    d = 1.0 / np.sqrt(np.diag(A))
    eigenvalues = np.linalg.eigvalsh(A * d[:, None] * d)
    ratio = eigenvalues[0] / eigenvalues[-1]
    assert ratio < 1e-14 or ratio > 1e-11, "neither clearly singular nor clearly regular"
    return bool(ratio > 1e-11)


@pytest.mark.parametrize("backend", ["pardiso", "superlu"])
def test_shape_sensing_without_enough_sensors_raises(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """One sensor leaves three rotations free (docs/10, section 1.3). H^T W d never works on them, so the
    solver alone does not find this error reliably: the constructor must, whatever the backend."""
    if backend == "pardiso" and DirectSolver().backend != "pardiso":
        pytest.skip("PARDISO is not available")
    monkeypatch.setattr("psierra.inverse.shape_sensing.DirectSolver", lambda: DirectSolver(backend))
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    with pytest.raises(np.linalg.LinAlgError, match="rigid"):
        FullOrderShapeSensingSolver(SensorObservationOperator.from_node_indices(mesh, [0]), K, alpha=1e-3)


PLACES = {  # scale, offset [mm], single precision
    "at_origin": (1.0, 0.0, False),
    "far_single": (1.0, 1e3, True),
    "tiny": (1e-4, 0.0, False),
    "huge_far": (1e4, 1e11, False),  # 3e5 times its size away
}
# name: (sensors, constrained DOFs, springs in K, determined). "01m" is the sensor position x = 0, y = 1,
# z = 0.5 in units of the box; "axis" is its edge x = y = 0.
SETUPS = {
    "three_sensors": (["000", "100", "010"], None, None, True),
    "two_sensors": (["000", "111"], None, None, False),
    "three_on_a_line": (["000", "00m", "001"], None, None, False),
    "same_sensor_three_times": (["100", "100", "100"], None, None, False),
    "roller_one_sensor": (["111"], ("bottom", (2,)), None, False),  # turns about the vertical through it
    "roller_sensors_above_each_other": (["110", "111"], ("bottom", (2,)), None, False),
    "roller_two_sensors": (["011", "111"], ("bottom", (2,)), None, True),
    "hinge_sensor_on_axis": (["001"], ("axis", (0, 1, 2)), None, False),
    "hinge_sensor_off_axis": (["101"], ("axis", (0, 1, 2)), None, True),
    "clamp": (["111"], ("bottom", (0, 1, 2)), None, True),
    "clamp_in_K": (["111"], None, ("bottom", (0, 1, 2)), True),
    "roller_in_K_one_sensor": (["111"], None, ("bottom", (2,)), False),
    "roller_in_K_two_sensors": (["011", "111"], None, ("bottom", (2,)), True),
    "roller_and_hinge_in_K": (["001"], ("bottom", (2,)), ("axis", (0, 1, 2)), False),
}


@pytest.mark.parametrize("place", PLACES)
def test_rigid_motion_check_agrees_with_the_null_space(place: str) -> None:
    """Verdict of the constructor against the eigenvalues of the dense system matrix (docs/10, section 1.3)."""
    scale, offset, single = PLACES[place]
    grid = make_box((3, 2, 2), jitter=0.0)
    unit = grid.nodes / grid.nodes.max(axis=0)
    ugrid = grid._ugrid.copy()  # noqa: SLF001
    ugrid.points = (scale * grid.nodes + offset * np.array([1.0, -0.5, 0.7])).astype(np.float32 if single else float)
    mesh = VolumetricMesh(ugrid)
    material = Hookean(elastic_parameters(3000.0, 0.45))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    bottom = np.flatnonzero(unit[:, 2] < 1e-9)
    groups = {"bottom": bottom, "axis": np.flatnonzero((unit[:, 0] < 1e-9) & (unit[:, 1] < 1e-9))}
    values = {"0": 0.0, "m": 0.5, "1": 1.0}

    for name, (corners, constrained, supports, determined) in SETUPS.items():
        targets = np.array([[values[c] for c in corner] for corner in corners])
        sensors = [int(np.argmin(np.linalg.norm(unit - t, axis=1))) for t in targets]
        operator = SensorObservationOperator.from_node_indices(mesh, sensors)
        free = np.arange(K.shape[0])
        if constrained is not None:
            free = np.setdiff1d(free, dofs(groups[constrained[0]], constrained[1]))
        K_used = K if supports is None else springs(K, dofs(groups[supports[0]], supports[1]), 0.1 * abs(K).max())
        assert is_determined(operator.matrix.toarray(), K_used, free) == determined, name
        try:
            solver = FullOrderShapeSensingSolver(operator, K_used, alpha=1.0 / abs(K).max(), free_dofs=free)
        except np.linalg.LinAlgError:
            assert not determined, f"{name}: a determined setup was refused"
        else:
            assert determined, f"{name}: an undetermined setup was accepted"
            assert np.all(np.isfinite(solver.solve(np.ones(3 * len(sensors))).displacement))


@pytest.mark.parametrize(
    ("youngs_modulus", "size"),
    [(3000.0, (10.0, 10.0, 10.0)), (200e9, (1.0, 1.0, 100.0))],
    ids=["tissue", "steel_needle"],
)
def test_body_held_by_soft_springs_in_K_is_accepted(youngs_modulus: float, size: tuple) -> None:
    """Every node on a tissue foundation, E A / thickness with E = 2500 Pa and 1 mm thickness, one sensor.

    The springs prevent every rigid motion. The system is regular: a prescribed u is recovered.
    """
    cells = (2, 2, 40) if size[2] > 50.0 else (3, 3, 3)
    grid = make_box(cells, h=1.0, jitter=0.0)
    ugrid = grid._ugrid.copy()  # noqa: SLF001
    ugrid.points = grid.nodes / np.array(cells) * np.array(size)
    mesh = VolumetricMesh(ugrid)
    material = Hookean(elastic_parameters(youngs_modulus, 0.3))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    surface_area = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2])
    K = springs(K, np.arange(K.shape[0]), 2500.0 * surface_area / mesh.n_nodes)
    operator = SensorObservationOperator.from_node_indices(mesh, [mesh.n_nodes - 1])

    A = operator.matrix.T @ operator.matrix + 1e-3 * K
    u = np.random.default_rng(0).normal(size=K.shape[0]) + 3.0
    assert relative_error(DirectSolver().solve(A, A @ u), u) < 1e-6
    FullOrderShapeSensingSolver(operator, K, alpha=1e-3)


CONSTRUCTORS = {
    "volume_surface": lambda mesh, points: SensorObservationOperator.from_surface_coordinates(mesh, points),
    "volume": lambda mesh, points: SensorObservationOperator.from_volumetric_coordinates(mesh, points),
    "direct": lambda mesh, points: SensorObservationOperator(mesh, points),
    "surface_mesh": lambda mesh, points: SensorObservationOperator.from_surface_coordinates(mesh.surface, points),
}


@pytest.mark.parametrize("constructor", CONSTRUCTORS)
def test_rigid_motion_check_for_every_operator_constructor(constructor: str) -> None:
    """Three sensors on the top face, on a line or not; then one sensor and a clamp, which needs node positions."""
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1), h=1.0, jitter=0.0)  # 3 x 2 x 1 mm
    domain = SolidDomain(mesh, material, Tet4Linear(material))
    K, build = domain.assemble_stiffness_matrix(), CONSTRUCTORS[constructor]
    triangle = build(mesh, [[0.3, 0.2, 1.0], [2.6, 0.4, 1.0], [1.1, 1.7, 1.0]])
    line = build(mesh, [[0.3, 0.2, 1.0], [1.3, 0.7, 1.0], [2.3, 1.2, 1.0]])
    for stiffness in (K, domain):
        FullOrderShapeSensingSolver(triangle, stiffness, alpha=1e-3)
        with pytest.raises(np.linalg.LinAlgError, match="rigid"):
            FullOrderShapeSensingSolver(line, stiffness, alpha=1e-3)
    single = build(mesh, [[2.6, 0.4, 1.0]])
    free = np.setdiff1d(np.arange(K.shape[0]), dofs(np.flatnonzero(mesh.nodes[:, 2] < 1e-9)))
    FullOrderShapeSensingSolver(single, domain, alpha=1e-3, free_dofs=free)
    assert (single.node_coordinates is None) == (constructor == "surface_mesh")
    if constructor == "surface_mesh":
        with pytest.raises(np.linalg.LinAlgError, match="node positions are unknown"):
            FullOrderShapeSensingSolver(single, K, alpha=1e-3, free_dofs=free)
    else:
        np.testing.assert_allclose(single.node_coordinates, mesh.nodes)
        FullOrderShapeSensingSolver(single, K, alpha=1e-3, free_dofs=free)


def test_closely_spaced_sensors_determine_the_body() -> None:
    """Three sensors 0.003 mm apart on a body of 3 mm: badly conditioned, but no motion is undetermined."""
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1), h=1.0, jitter=0.0)
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    points = np.array([1.31, 0.42, 0.53]) + 3e-3 * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    operator = SensorObservationOperator.from_volumetric_coordinates(mesh, points)
    assert is_determined(operator.matrix.toarray(), K, np.arange(K.shape[0]))
    FullOrderShapeSensingSolver(operator, K, alpha=1e-3)


@pytest.mark.parametrize("positions", ["known", "unknown"])
def test_sensors_in_one_spot_do_not_determine_the_body(positions: str) -> None:
    """Five sensors within 1e-7 of the body size: rotations have no measurable effect on them.

    Noise of 1e-3 mm would turn the body by 1e4 rad, whether or not the node positions are known.
    """
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 2, 1), h=1.0, jitter=0.0)
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix()
    points = np.array([1.31, 0.42, 0.53]) + 1e-7 * np.random.default_rng(0).uniform(-1.0, 1.0, (5, 3))
    operator = SensorObservationOperator.from_volumetric_coordinates(mesh, points)
    if positions == "unknown":
        operator = SensorObservationOperator.from_sensors(operator.sensors, operator.n_dofs)
    with pytest.raises(np.linalg.LinAlgError, match="rigid"):
        FullOrderShapeSensingSolver(operator, K, alpha=1e-3)


# =============================================================================
# Contact-enriched basis
# =============================================================================


@pytest.fixture(scope="module")
def stiffness() -> tuple[spsp.csr_matrix, spsp.csr_matrix, DirichletManager]:
    """Stiffness of a free body, and the same with clamped rows and columns replaced by identity."""
    material = Hookean(elastic_parameters(3000.0, 0.45))
    mesh = make_box((3, 1, 1))
    K = SolidDomain(mesh, material, Tet4Linear(material)).assemble_stiffness_matrix().tocsr()
    manager = clamp_left(mesh)
    free = np.zeros(mesh.n_dofs)
    free[manager.free_dofs] = 1.0
    return K, (spsp.diags(free) @ K @ spsp.diags(free) + spsp.diags(1.0 - free)).tocsr(), manager


def contact_data(manager: DirichletManager) -> tuple[np.ndarray, np.ndarray]:
    """Two bulk snapshots, and forces of very different size with an open contact (zero column) in between."""
    rng = np.random.default_rng(4)
    n = len(manager.free_dofs) + len(manager.prescribed_dofs)
    F = np.zeros((n, 5))
    S = rng.normal(size=(n, 2))
    S[manager.prescribed_dofs] = 0.0
    for column, size in ((0, 1e4), (2, 1.0), (3, 1e-6), (4, 300.0)):
        F[manager.free_dofs, column] = size * rng.normal(size=len(manager.free_dofs))
    return S, F


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
@pytest.mark.parametrize("n_modes", [4, 2])
def test_contact_modes_and_factorizations(stiffness: tuple, n_modes: int, dense: bool, count: Count) -> None:
    """
    Contact space = leading left singular vectors of (I - Phi_b Phi_b^T) [K^-1 f / |K^-1 f|], one column for each
    loaded force whatever its size; a single factorization for all of them.
    """
    _, K, manager = stiffness
    S, F = contact_data(manager)
    basis = EnrichedPODBasis.from_snapshots_and_contact(
        S,
        contact_forces=F,
        K_0=K.toarray() if dense else K,
        energy_threshold_bulk=1.0,
        energy_threshold_contact=1.0,
        max_contact_modes=n_modes,
    )
    bulk = np.linalg.svd(S, full_matrices=False)[0]
    Psi = np.linalg.solve(K.toarray(), F[:, [0, 2, 3, 4]])
    Psi /= np.linalg.norm(Psi, axis=0)
    left, sigma, _ = np.linalg.svd(Psi - bulk @ (bulk.T @ Psi), full_matrices=False)
    assert sigma[-1] > 1e-3 and sigma[1] - sigma[2] > 1e-3  # the subspaces are well defined
    expected = left[:, :n_modes] @ left[:, :n_modes].T
    assert basis.n_contact_modes == n_modes
    assert relative_error(basis.contact_basis @ basis.contact_basis.T, expected) < TOL
    assert np.abs(basis.basis_matrix.T @ basis.basis_matrix - np.eye(basis.n_modes)).max() < 1e-12
    assert sum(count()) == 1


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
def test_failures_of_the_contact_modes_are_raised(stiffness: tuple, dense: bool) -> None:
    """Decision D5: before, each of these silently gave a basis without the contact mode."""
    K_free, K, manager = stiffness
    S, F = contact_data(manager)
    nan_force, unsymmetric = F.copy(), K.tolil()
    nan_force[manager.free_dofs[3], 2] = np.nan
    i, j = manager.free_dofs[:2]
    unsymmetric[i, j] = unsymmetric[i, j] + 0.1 * unsymmetric[i, i]
    for matrix, forces, error in (
        (K_free, F, np.linalg.LinAlgError),  # rigid motions, forces not in equilibrium
        (K, nan_force, np.linalg.LinAlgError),
        (unsymmetric.tocsr(), F, np.linalg.LinAlgError),
        (K[:-3, :-3], F, ValueError),
    ):
        with pytest.raises(error):
            EnrichedPODBasis.from_snapshots_and_contact(
                S, contact_forces=forces, K_0=matrix.toarray() if dense else matrix
            )


def test_open_contact_needs_no_solve(stiffness: tuple, count: Count) -> None:
    S, F = contact_data(stiffness[2])
    basis = EnrichedPODBasis.from_snapshots_and_contact(S, contact_forces=0.0 * F, K_0=stiffness[0])
    assert basis.n_contact_modes == 0
    assert count() == (0, 0)


# =============================================================================
# Interactive steps with a correction that cannot be solved
# =============================================================================


class FaultyDomain(SolidDomain):
    """
    SolidDomain with injected faults that no exception of the assembly announces.

    ``singular_tangents``: number of coming tangents that get 1e30 (e_i + e_j)(e_i + e_j)^T, a matrix whose
    second pivot is lost in double precision. ``bad_forces``: number of coming internal forces with a
    component ``bad_value``. ``held_u``: this displacement alone is evaluated without force fault.
    """

    singular_tangents = 0
    bad_forces = 0
    bad_value = np.nan
    held_u: np.ndarray | None = None

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        K = super().assemble_tangent_stiffness_matrix()
        if self.singular_tangents <= 0:
            return K
        self.singular_tangents -= 1
        i, j = self.n_dofs - 2, self.n_dofs - 1
        return (K + spsp.csr_matrix((np.full(4, 1e30), ([i, i, j, j], [i, j, i, j])), shape=K.shape)).tocsr()

    def assemble_internal_force_vector(self) -> np.ndarray:
        f = super().assemble_internal_force_vector()
        if self.bad_forces > 0 and not (self.held_u is not None and np.array_equal(self.u, self.held_u)):
            self.bad_forces -= 1
            f = f.copy()
            f[-2] = self.bad_value
        return f

    def heal(self) -> None:
        self.singular_tangents = self.bad_forces = 0


ALWAYS = 10**9
MATERIALS = {"elastic": neo_hookean, "viscoelastic": viscoelastic}


def faulty_simulation(material: str, modified: bool, n_steps: int = 3) -> tuple[Any, FaultyDomain, StressRecorder]:
    """A pulled cube after ``n_steps`` regular steps, and its recorded path."""
    law = MATERIALS[material]()
    domain = FaultyDomain(make_box((1, 1, 1)), law, Tet4TotalLagrangian(law))
    simulation = InteractiveDynamicSimulation(
        domain,
        dirichlet=clamp_left(domain.mesh),
        dt=DT,
        f_ext_base=pull(domain),
        nonlinear=True,
        nr_max_iter=25,
        nr_tol=1e-10,
        modified_newton=modified,
    )
    path = StressRecorder()
    path.add_timestep(domain=domain)
    play(simulation, path, n_steps)
    assert (simulation.recovered_steps, simulation.rejected_steps) == (0, 0)
    return simulation, domain, path


def play(simulation: InteractiveDynamicSimulation, path: StressRecorder, n_steps: int) -> None:
    for _ in range(n_steps):
        simulation.step()
        path.add_timestep(domain=simulation.domain)


def inject(domain: FaultyDomain, fault: str, times: int) -> None:
    if fault == "singular tangent":
        domain.singular_tangents = times
    else:
        domain.bad_forces, domain.bad_value = times, float(fault.split()[0])


FAULTS = [("singular tangent", False), ("nan force", False), ("nan force", True)]


@pytest.mark.parametrize(("fault", "modified"), FAULTS)
@pytest.mark.parametrize("material", MATERIALS)
def test_one_unsolvable_correction_is_recovered(material: str, fault: str, modified: bool) -> None:
    """The step is solved again in four internal steps: same state and history as an analysis restarted with dt/4."""
    simulation, domain, _ = faulty_simulation(material, modified)
    inject(domain, fault, 1)
    simulation.step()
    assert (domain.singular_tangents, domain.bad_forces) == (0, 0)  # the fault was met
    assert (simulation.recovered_steps, simulation.rejected_steps) == (1, 0)
    assert simulation.current_time == pytest.approx(4 * DT)

    _, reference, _ = faulty_simulation(material, modified)
    result = NonlinearDynamicAnalysis(reference, spectral_radius=0.8).solve(
        clamp_left(reference.mesh),
        pull(reference),
        DT / 4,
        4,
        nr_tol=1e-10,
        initial_step=3,
        initial_time=3 * DT,
        verbose=False,
    )
    assert result.converged
    for name in "uva":
        assert relative_error(getattr(domain, name), getattr(reference, name)) < 1e-7  # Newton tolerance 1e-10
    if material == "viscoelastic":
        for name, value in reference.get_history_variables().items():
            assert relative_error(domain.get_history_variables()[name], value) < 1e-7


def test_the_kept_factorization_survives_a_recovery() -> None:
    """After a recovery (tangents of other time steps) modified Newton still uses K_eff of the start and of dt."""
    simulation, domain, _ = faulty_simulation("elastic", modified=True)
    inject(domain, "nan force", 1)
    simulation.step()
    assert simulation.recovered_steps == 1
    twin, manager = SolidDomain(domain.mesh, domain.material, domain.element), clamp_left(domain.mesh)
    twin.update_state(u=domain.u, v=domain.v)
    expected = dense_newton(twin, manager, pull(twin), RayleighDamping(0.0, 0.0), DT, 0.8, 3, 1, True, domain.a.copy())
    simulation.nr_max_iter, simulation.nr_tol = 1, 1e-15
    assert_same_motion(simulate(simulation, 3), expected, TOL)
    assert (simulation.recovered_steps, simulation.rejected_steps) == (1, 0)


@pytest.mark.parametrize(("fault", "modified"), [*FAULTS, ("inf force", True)])
@pytest.mark.parametrize("material", MATERIALS)
def test_unsolvable_step_is_rejected_and_the_run_goes_on(material: str, fault: str, modified: bool) -> None:
    """
    Documented rejection: u is kept, v halved, the clock advances and the history relaxes at fixed strain. Then
    an elastic body moves like a new simulation started from (u, v/2).
    """
    simulation, domain, path = faulty_simulation(material, modified)
    u, v = domain.u.copy(), domain.v.copy()
    domain.held_u = u
    inject(domain, fault, ALWAYS)
    with pytest.warns(RuntimeWarning, match="rejected"):
        play(simulation, path, 1)
    domain.heal()
    assert (simulation.recovered_steps, simulation.rejected_steps) == (0, 1)
    assert simulation.step_count == 4 and simulation.current_time == pytest.approx(4 * DT)
    np.testing.assert_array_equal(domain.u, u)
    np.testing.assert_allclose(domain.v, 0.5 * v, rtol=1e-14)
    # M a = f - f_int of the state that is kept (no damping)
    free, M = simulation.free_dofs, domain.assemble_mass_matrix()
    if material == "elastic":
        f_int = domain.assemble_internal_force_vector()
        assert relative_error((M @ domain.a)[free], (pull(domain) - f_int)[free]) < TOL
        fresh_domain = SolidDomain(domain.mesh, domain.material, domain.element)
        fresh_domain.update_state(u=u, v=0.5 * v)
        fresh = InteractiveDynamicSimulation(
            fresh_domain,
            dirichlet=clamp_left(domain.mesh),
            dt=DT,
            f_ext_base=pull(domain),
            nonlinear=True,
            nr_max_iter=25,
            nr_tol=1e-10,
            modified_newton=modified,
        )
        assert_same_motion(simulate(simulation, 3), simulate(fresh, 3), TOL)
    else:
        assert np.all(np.isfinite(domain.a))
        play(simulation, path, 3)
        assert_stresses_follow_trajectory(domain, path, [DT] * 7)
    assert simulation.rejected_steps == 1


@pytest.mark.filterwarnings("ignore:Step 4 rejected:RuntimeWarning")
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("material", MATERIALS)
def test_non_finite_load_leaves_a_consistent_state(material: str, value: float) -> None:
    """
    A non-finite external load (for example from a haptic device) gives a non-finite residual. Either the step is
    rejected as documented, or it raises and is not taken at all. In both cases clock, velocity, counters and
    material history describe the same instant, and the run goes on with a valid load.
    """
    simulation, domain, path = faulty_simulation(material, modified=True)
    u, v = domain.u.copy(), domain.v.copy()
    bad = pull(domain)
    bad[-2] = value
    simulation.set_base_external_force(bad)
    try:
        simulation.step()
        raised = False
    except np.linalg.LinAlgError:
        raised = True
    np.testing.assert_array_equal(domain.u, u)
    if not raised:
        path.add_timestep(domain=domain)
    assert simulation.step_count == (3 if raised else 4)
    assert simulation.rejected_steps == (0 if raised else 1)
    np.testing.assert_allclose(domain.v, v if raised else 0.5 * v, rtol=1e-14)

    simulation.set_base_external_force(pull(domain))
    play(simulation, path, 2)
    assert all(np.all(np.isfinite(x)) for x in (domain.u, domain.v, domain.a))
    if material == "viscoelastic":
        assert_stresses_follow_trajectory(domain, path, [DT] * simulation.step_count)


@pytest.mark.parametrize("body", ["TL", "fbar", "viscoelastic"])
def test_recovered_steps_equal_those_of_a_dense_solver(body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    30 times gravity at once: large but plausible strain (0.7 < J < 3.5), every step needs the recovery with its
    indefinite and strongly changing tangents. LAPACK instead of the sparse solver gives the same motion.
    """

    def dense(_: DirectSolver, A: spsp.spmatrix, b: np.ndarray) -> np.ndarray:
        return np.linalg.solve(A.toarray(), b)

    runs = []
    for replace in (False, True):
        if replace:
            monkeypatch.setattr(DirectSolver, "solve", dense)
        simulation = overloaded_simulation(body, 30.0)
        runs.append(simulate(simulation, 6))
        assert (simulation.recovered_steps, simulation.rejected_steps) == (6, 0)
    assert_same_motion(runs[0], runs[1], 1e-7)  # roundoff grows during this motion, up to 1e-10 measured
