"""
Verification of three solver fixes:

A. surface output of ``ReducedLinearModel`` with prescribed displacements;
B. line search and residual floor of ``IncrementalPotentialSolver`` close to roundoff;
C. force scale of the dynamic analyses without an external load.

Expected values: the linear solution at tiny load, a solution with a much tighter tolerance, closed
forms (rigid motion, weight = contact force) and unit independence. "Converged" is never accepted
alone: the displacement is compared as well. Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import scipy.sparse as spsp
from test_region_materials_phase2 import (
    BRAIN,
    TUMOR,
    brain,
    displacement_field,
    elastic_pair,
    elastic_parameters,
    make_box,
    region_domain,
    relative_error,
    viscoelastic_pair,
)

from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.linear_dynamic import LinearDynamicAnalysis, LinearDynamicResult
from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis, NonlinearDynamicResult
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle
from psierra.contact.surface import ContactSurface
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.material.hookean import Hookean
from psierra.material.neohookean import NeoHookean
from psierra.reduction.basis import PODBasis
from psierra.reduction.model import ReducedLinearModel
from psierra.reduction.snapshots import SnapshotManager

BRAIN_E, ALUMINIUM_E = 3000.0, 70e9  # Pa
BRAIN_RHO, ALUMINIUM_RHO = 1040e-6, 2.7e-3  # g/mm^3


def make_domain(
    element: type[Element] = Tet4TotalLagrangian,
    material: str = "brain",
    shift: float = 0.0,
    cells: tuple[int, int, int] = (2, 1, 1),
    factor: float = 1.0,
) -> SolidDomain:
    """Box of cubes with h = 10 mm, moved by ``shift`` in x, y and z; ``factor`` scales E and the density."""
    mesh = make_box(element, cells=cells)
    mesh.nodes = mesh.nodes + shift
    if material == "pair":
        return region_domain(mesh, element, elastic_pair())
    if material == "viscoelastic":
        return region_domain(mesh, element, viscoelastic_pair())
    E, nu, rho = (ALUMINIUM_E, 0.33, ALUMINIUM_RHO) if material == "aluminium" else (BRAIN_E, 0.45, BRAIN_RHO)
    params = elastic_parameters(factor * E, nu, factor * rho)
    mat = Hookean(params) if element is Tet4Linear else NeoHookean(params)
    return SolidDomain(mesh, mat, element(mat))


def supports(domain: SolidDomain, pull: float | None = None) -> DirichletManager:
    """Clamps the face x = 0; ``pull`` prescribes u_x and u_z of the opposite face."""
    X = domain.mesh.nodes
    x = X[:, 0] - np.round(X[:, 0].min(), -1)
    manager = DirichletManager(domain.n_dofs)
    manager.prescribe_dofs((3 * np.flatnonzero(x < 3.0)[:, None] + np.arange(3)).ravel(), 0.0)
    if pull is not None:
        right = np.flatnonzero(x > x.max() - 3.0)
        manager.prescribe_dofs(np.concatenate([3 * right, 3 * right + 2]), pull)
    return manager


def body_force(domain: SolidDomain, acceleration: float = 1.0) -> np.ndarray:
    return domain.assemble_mass_matrix() @ np.tile([0.0, 0.0, -acceleration], domain.mesh.n_nodes)


def linear_solution(domain: SolidDomain, manager: DirichletManager, f: np.ndarray) -> np.ndarray:
    K = domain.assemble_stiffness_matrix().toarray()
    free, fixed = manager.free_dofs, manager.prescribed_dofs
    u = np.zeros(domain.n_dofs)
    u[fixed] = manager.prescribed_values
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free] - K[np.ix_(free, fixed)] @ u[fixed])
    return u


# =============================================================================
# A. Surface output of the reduced linear model
# =============================================================================


@pytest.mark.parametrize("surface_nodes", [None, [11, 0, 5, 9, 2]], ids=["mesh.surface", "explicit"])
@pytest.mark.parametrize("pull", [0.0, 0.8, -3.0])
@pytest.mark.parametrize("basis_kind", ["moving supports", "free only", "random"])
def test_surface_output_equals_the_full_field(basis_kind: str, pull: float, surface_nodes: list[int] | None) -> None:
    domain = make_domain(Tet4Linear)
    manager = supports(domain, pull)
    n, free, fixed = domain.n_dofs, manager.free_dofs, manager.prescribed_dofs
    rng = np.random.default_rng(0)
    if basis_kind == "random":
        basis = PODBasis(np.linalg.qr(rng.normal(size=(n, 4)))[0], np.ones(4), 1.0, 4.0)
    else:
        snapshots = np.column_stack(
            [
                linear_solution(domain, supports(domain, p), body_force(domain, g))
                for p, g in ((0.5, 0), (1, 9), (0.2, 99))
            ]
        )
        if basis_kind == "free only":
            snapshots[fixed] = 0.0
        manager_ = SnapshotManager(n_dofs=n)
        manager_.add_snapshots(snapshots)
        basis = manager_.compute_basis(energy_threshold=1.0)
    has_rows = np.abs(basis.basis_matrix[fixed]).max() > 1e-3
    assert has_rows == (basis_kind != "free only")
    before = basis.basis_matrix.copy()

    model = ReducedLinearModel.from_domain(domain, basis, manager, surface_nodes=surface_nodes)
    nodes = domain.mesh.surface.node_indices if surface_nodes is None else np.array(surface_nodes)
    for u_r in (np.zeros(basis.n_modes), rng.normal(size=basis.n_modes)):
        # The field written out: modes on the free DOFs, prescribed values elsewhere
        u = np.zeros(n)
        u[free] = basis.basis_matrix[free] @ u_r
        u[fixed] = manager.prescribed_values
        np.testing.assert_allclose(model.reconstruct_displacement(u_r), u, atol=1e-14)
        for _ in range(2):
            np.testing.assert_allclose(
                model.reconstruct_surface_displacement(u_r), u.reshape(-1, 3)[nodes], rtol=0.0, atol=1e-14
            )
    np.testing.assert_array_equal(basis.basis_matrix, before)


def test_surface_output_without_supports() -> None:
    domain = make_domain(Tet4Linear)
    basis = PODBasis(np.linalg.qr(np.random.default_rng(0).normal(size=(36, 4)))[0], np.ones(4), 1.0, 4.0)
    model, u_r = ReducedLinearModel.from_domain(domain, basis), np.array([1.0, -2.0, 0.5, 3.0])
    expected = (basis.basis_matrix @ u_r).reshape(-1, 3)[domain.mesh.surface.node_indices]
    np.testing.assert_array_equal(model.reconstruct_surface_displacement(u_r), expected)


# =============================================================================
# B. Newton solver near roundoff
# =============================================================================


def solve_static(
    domain: SolidDomain, manager: DirichletManager, f: np.ndarray | None, tol: float, n: int = 1
) -> np.ndarray:
    domain.reset_state()
    result = NonlinearStaticAnalysis(domain).solve(manager, f, n_steps=n, nr_iterations=30, nr_tol=tol, verbose=False)
    assert result.converged, f"tol {tol:g}, {n} steps: {result.failure_reason}"
    return result.displacement


TOLERANCES = (1e-6, 1e-8, 1e-10, 1e-12)
BODIES = [
    (Tet4TotalLagrangian, "brain", 0.0),
    (Tet4TotalLagrangian, "aluminium", 0.0),
    (Tet4TotalLagrangian, "pair", 0.0),
    (Tet4TotalLagrangian, "brain", 1e5),
    (Tet4Fbar, "brain", 0.0),
    (Tet4Fbar, "aluminium", 0.0),
    (Tet4Fbar, "pair", 0.0),
    (Tet4Fbar, "brain", 1e5),
]


@pytest.mark.parametrize(("element", "material", "shift"), BODIES)
class TestStaticDecades:
    @pytest.mark.parametrize("size", [1e-9, 1e-7, 1e-5, 1e-2, 1.0])
    def test_load(self, element: type[Element], material: str, shift: float, size: float) -> None:
        """
        ``size``: largest linear displacement [mm]. The nonlinear part is of relative order size / h. Positions
        x carry a rounding error eps |x|, which reaches the strains and is amplified by the condition of K.
        """
        domain = make_domain(element, material, shift)
        manager = supports(domain)
        f = body_force(domain)
        f *= size / np.abs(linear_solution(domain, manager, f)).max()
        linear = linear_solution(domain, manager, f)
        rounding = 1e4 * np.finfo(float).eps * np.abs(domain.mesh.nodes).max() / size
        if rounding > 0.1:
            pytest.skip("the displacement is comparable to the rounding of the coordinates")
        for tol in TOLERANCES:
            assert relative_error(solve_static(domain, manager, f, tol), linear) < 0.5 * size + rounding + 1e-5

    @pytest.mark.parametrize("size", [1e-9, 1e-6, 1e-3, 0.1, 0.8, 2.0])
    def test_prescribed_displacement(self, element: type[Element], material: str, shift: float, size: float) -> None:
        domain = make_domain(element, material, shift)
        manager = supports(domain, size)
        linear = linear_solution(domain, manager, np.zeros(domain.n_dofs))
        best = solve_static(domain, manager, None, 1e-12)
        rounding = 1e4 * np.finfo(float).eps * np.abs(domain.mesh.nodes).max() / size
        assert relative_error(best, linear) < 0.1 * size + rounding
        for tol in TOLERANCES[:-1]:
            for n in (1, 5):
                assert relative_error(solve_static(domain, manager, None, tol, n), best) < 100.0 * tol + rounding


def test_stiff_moved_body_does_not_hide_a_soft_one() -> None:
    """A rigidly moved aluminium block next to brain: the floor must not come from the aluminium."""
    domain, manager = stiff_and_soft(strain=0.0, translation=1.0)
    f = body_force(domain, 9810.0)
    best = solve_static(domain, manager, f, 1e-12)
    assert relative_error(solve_static(domain, manager, f, 1e-6), best) < 1e-5


@pytest.mark.parametrize("acceleration", [1e-6, 1e-3, 1.0, 1e4])
@pytest.mark.parametrize("shift", [0.0, 1e3])
def test_barrier_contact_carries_the_weight(shift: float, acceleration: float) -> None:
    """A block on a plane: the contact force is the weight, from 1e-6 to 1e4 mm/s^2, and the gap stays open."""
    domain = make_domain(shift=shift, cells=(1, 1, 1))
    manager = DirichletManager(domain.n_dofs)
    manager.prescribe_dofs(np.concatenate([3 * np.arange(8), 3 * np.arange(8) + 1]), 0.0)
    ground = domain.mesh.nodes[:, 2].min() - 1e-3
    contact = ObstacleContact(
        ContactSurface.from_domain(domain),
        [PlaneObstacle([0.0, 0.0, ground], [0.0, 0.0, 1.0])],
        youngs_modulus=BRAIN_E,
        n_dofs=domain.n_dofs,
        potential="barrier",
    )
    f = body_force(domain, acceleration)
    # The tolerance is relative to the largest force, also that of the start state, where the gap is much too
    # small. So solve again from the first solution.
    for _ in range(2):
        result = NonlinearStaticAnalysis(domain).solve(
            manager, f, n_steps=1, nr_iterations=60, nr_tol=1e-6, contact=[contact], verbose=False
        )
        assert result.converged, result.failure_reason
    x = domain.mesh.nodes + result.displacement.reshape(-1, 3)
    assert x[:, 2].min() > ground
    contact.update_candidates(x)
    # Residual floor 1e3 eps |K| |u| of the solver: |K| ~ a few E h, |u| ~ 1.2 mm
    floor = 1e3 * np.finfo(float).eps * 5.0 * BRAIN_E * 10.0 * 1.2
    assert -contact.compute_gradient(x)[2::3].sum() == pytest.approx(-f.sum(), rel=1e-4, abs=floor)


class ScalarBody:
    """One DOF with a given energy, so that the line search can be tested alone. ``offset`` adds roundoff."""

    n_dofs = 1

    def __init__(self, energy: Callable, force: Callable, stiffness: Callable, offset: float = 0.0) -> None:
        self.functions, self.offset, self.u = (energy, force, stiffness), offset, np.zeros(1)

    def update_state(self, u: np.ndarray) -> None:
        self.u = np.array(u, dtype=float)

    @property
    def current_nodes(self) -> np.ndarray:
        return np.array([[self.u[0], 0.0, 0.0]])

    def compute_strain_energy(self) -> float:
        return float((self.functions[0](self.u[0]) + self.offset) - self.offset)

    def assemble_internal_force_vector(self) -> np.ndarray:
        return np.array([self.functions[1](self.u[0])])

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        return spsp.csr_matrix([[self.functions[2](self.u[0])]])


class TestLineSearch:
    @staticmethod
    def wells(scale: float, offset: float) -> ScalarBody:
        """E = scale (sin u + 0.3 u): the minima get higher by 0.6 pi scale from one to the next."""
        return ScalarBody(
            lambda u: scale * (np.sin(u) + 0.3 * u),
            lambda u: scale * (np.cos(u) + 0.3),
            lambda u: -scale * np.sin(u),
            offset,
        )

    @pytest.mark.parametrize(("scale", "offset"), [(1.0, 0.0), (1e-9, 0.0), (1e9, 0.0), (1e-6, 1e6), (1.0, 1e9)])
    def test_energy_increase_is_rejected_although_the_residual_vanishes(self, scale: float, offset: float) -> None:
        """
        The full step leads to the next, higher minimum: the residual there is 0, but the energy is higher by
        1.9 scale, which is at least 1e3 times the roundoff of the energy (eps offset).
        """
        body = self.wells(scale, offset)
        minimum = 2.0 * np.pi - np.arccos(-0.3)
        u0 = np.array([minimum - 0.4])
        step = np.array([0.4 + 2.0 * np.pi])
        g = np.array([body.functions[1](u0[0])])
        assert g @ step < 0.0  # a descent direction
        solver = IncrementalPotentialSolver()
        potential = IncrementalPotential(body)
        arguments = (potential, u0, step, np.array([0]), g, abs(g[0]), False, True)
        assert solver._line_search(*arguments, full_step_only=True) is None
        alpha = solver._line_search(*arguments)
        assert alpha is not None and alpha < 1.0
        assert body.functions[0]((u0 + alpha * step)[0]) < body.functions[0](u0[0])

    @pytest.mark.parametrize("offset", [0.0, 1e4, 1e8])
    def test_noisy_energy_does_not_stop_newton(self, offset: float) -> None:
        """
        E = u^2/2 + u^4/4 - u plus a term that is 0 in exact arithmetic and has the roundoff eps offset, as
        mu/2 (F^2 - 1 - ...) with F = 1 + u in an element. The root of u + u^3 = 1 is 0.6823278038280193.
        """

        def energy(u: float) -> float:
            F = 1.0 + u
            return u**2 / 2 + u**4 / 4 + offset * (F * F - 1.0 - 2.0 * u - u * u)

        body = ScalarBody(energy, lambda u: u + u**3, lambda u: 1 + 3 * u**2)
        settings = NewtonSettings(max_iterations=12, residual_tolerance=1e-13)
        result = IncrementalPotentialSolver(settings=settings).solve(
            IncrementalPotential(body, linear_term=np.ones(1)), np.zeros(1), np.array([0]), np.array([]), np.array([])
        )
        assert result.converged, result.reason
        assert result.u[0] == pytest.approx(0.6823278038280193, abs=1e-12)


@pytest.mark.parametrize(("shift", "size"), [(0.0, 1e-8), (1e5, 1e-5)])
def test_slender_body_at_tiny_load_is_not_reported_converged_at_zero(shift: float, size: float) -> None:
    """
    Beam of 200 x 10 x 10 mm with a tip deflection ``size``, 1e5 times the rounding of the coordinates or
    more. The residual at u = 0 is below the roundoff level, but the correction still to be made is not negligible.
    """
    domain = make_domain(shift=shift, cells=(20, 1, 1))
    manager = supports(domain)
    f = body_force(domain)
    f *= size / np.abs(linear_solution(domain, manager, f)).max()
    assert relative_error(solve_static(domain, manager, f, 1e-6), linear_solution(domain, manager, f)) < 0.1


# =============================================================================
# C. Dynamics without an external load
# =============================================================================


def run(
    domain: SolidDomain,
    manager: DirichletManager | None,
    dt: float,
    n: int,
    tol: float = 1e-6,
    rho: float = 0.8,
    damping: RayleighDamping | None = None,
    **kwargs,
) -> NonlinearDynamicResult:
    manager = DirichletManager(domain.n_dofs) if manager is None else manager
    result = NonlinearDynamicAnalysis(domain, damping=damping, spectral_radius=rho).solve(
        manager, np.zeros(domain.n_dofs), dt, n, nr_iterations=30, nr_tol=tol, verbose=False, **kwargs
    )
    assert result.converged
    return result


def run_linear(
    domain: SolidDomain,
    manager: DirichletManager | None,
    dt: float,
    n: int,
    damping: RayleighDamping | None = None,
    **kwargs,
) -> LinearDynamicResult:
    manager = DirichletManager(domain.n_dofs) if manager is None else manager
    return LinearDynamicAnalysis(domain, damping=damping).solve(
        manager, np.zeros(domain.n_dofs), dt, n, verbose=False, **kwargs
    )


def interactive(
    domain: SolidDomain, manager: DirichletManager | None, dt: float, tol: float
) -> InteractiveDynamicSimulation:
    return InteractiveDynamicSimulation(
        domain, dirichlet=manager, dt=dt, nonlinear=True, nr_max_iter=30, nr_tol=tol, modified_newton=False
    )


def bent(domain: SolidDomain, size: float = 0.4) -> np.ndarray:
    """Transverse deflection that grows quadratically from the clamped face."""
    x = domain.mesh.nodes[:, 0]
    u = np.zeros((domain.mesh.n_nodes, 3))
    u[:, 2] = np.where(x > 3.0, size * (x / x.max()) ** 2, 0.0)
    return u.ravel()


def stiff_and_soft(strain: float, translation: float = 0.0) -> tuple[SolidDomain, DirichletManager]:
    """Aluminium cube with all DOFs prescribed (translation + axial strain), bonded to two cubes of brain."""
    mesh = make_box(Tet4TotalLagrangian, cells=(3, 1, 1))
    aluminium = NeoHookean(elastic_parameters(ALUMINIUM_E, 0.33, ALUMINIUM_RHO))
    domain = region_domain(mesh, Tet4TotalLagrangian, {BRAIN: brain(), TUMOR: aluminium})
    nodes = np.unique(mesh.elements[mesh.regions == TUMOR])
    values = np.zeros((len(nodes), 3))
    values[:, 0] = translation + strain * mesh.nodes[nodes, 0]
    manager = DirichletManager(domain.n_dofs)
    manager.prescribe_dofs((3 * nodes[:, None] + np.arange(3)).ravel(), values.ravel())
    return domain, manager


class TestNoLoad:
    @pytest.mark.parametrize("material", ["brain", "aluminium", "pair", "viscoelastic"])
    @pytest.mark.parametrize("dt", [1e-6, 1e-2, 10.0])
    @pytest.mark.parametrize("size", [1e-6, 1e-3, 0.8])
    def test_prescribed_displacement(self, material: str, dt: float, size: float) -> None:
        fields = []
        for tol in (1e-4, 1e-10):
            domain = make_domain(material=material)
            run(domain, supports(domain, size), dt, 4, tol)
            fields.append(domain.u.copy())
        assert relative_error(fields[0], fields[1]) < 1e-3
        assert np.abs(fields[1]).max() >= size

    @pytest.mark.parametrize("material", ["brain", "viscoelastic"])
    @pytest.mark.parametrize("dt", [1e-4, 1e-2])
    def test_initial_velocity(self, material: str, dt: float) -> None:
        """Clamped body with an initial velocity field: loose and tight tolerance agree, and it moves."""
        fields = []
        for tol in (1e-4, 1e-10):
            domain = make_domain(material=material)
            domain.v[:] = 50.0 * bent(domain)
            run(domain, supports(domain), dt, 6, tol)
            fields.append(np.concatenate([domain.u, dt * domain.v]))
        assert np.linalg.norm(fields[1]) > 0.0
        assert relative_error(fields[0], fields[1]) < 1e-3

    @pytest.mark.parametrize("material", ["brain", "aluminium", "viscoelastic"])
    @pytest.mark.parametrize("speed", [1.0, 1e3])
    @pytest.mark.parametrize("dt", [1e-6, 1e-2])
    @pytest.mark.parametrize("shift", [0.0, 200.0])
    def test_free_flight(self, material: str, speed: float, dt: float, shift: float) -> None:
        """Rigid translation: u = v t, constant velocity, and the moving body is not at a steady state."""
        domain = make_domain(material=material, shift=shift)
        velocity = np.tile([speed, 0.0, 0.0], domain.mesh.n_nodes)
        domain.v[:] = velocity
        result = run(domain, None, dt, 10, steady_state_tol=1e-3, kinetic_energy_tol=1e-3)
        assert result.steady_state_step is None
        # The rounding of F gives forces of about E eps |x|, which move the light, stiff body slightly
        assert relative_error(domain.u, 10 * dt * velocity) < 1e-4
        assert relative_error(domain.v, velocity) < 1e-4

    @pytest.mark.parametrize(
        ("shift", "speed", "dt"), [(0.0, 1e-4, 1e-2), (0.0, 1e-2, 1.0), (200.0, 1.0, 1.0), (1e4, 1e-2, 1e-2)]
    )
    def test_slow_stiff_body_is_not_frozen(self, shift: float, speed: float, dt: float) -> None:
        """
        Aluminium moving at constant velocity. The motion per step is at least 1e7 times the rounding error of
        the coordinates (1e-4 mm against 2e-12 mm in the last case), so u = v t must be resolved, or the
        step must be reported as not converged.
        """
        domain = make_domain(material="aluminium", shift=shift)
        velocity = np.tile([speed, 0.0, 0.0], domain.mesh.n_nodes)
        domain.v[:] = velocity
        result = NonlinearDynamicAnalysis(domain, spectral_radius=0.8).solve(
            DirichletManager(domain.n_dofs),
            np.zeros(domain.n_dofs),
            dt,
            5,
            nr_iterations=30,
            nr_tol=1e-6,
            verbose=False,
        )
        assert not result.converged or relative_error(domain.u, 5 * dt * velocity) < 1e-2

    @pytest.mark.parametrize("material", ["brain", "aluminium"])
    def test_steady_flight_without_the_energy_test(self, material: str) -> None:
        domain = make_domain(material=material)
        domain.v[::3] = 1.0
        assert run(domain, None, 1e-2, 15, steady_state_tol=1e-3).steady_state_step is None
        linear = make_domain(Tet4Linear, material)
        linear.v[::3] = 1.0
        assert run_linear(linear, None, 1e-2, 15, steady_state_tol=1e-3).steady_state_step is None

    @pytest.mark.parametrize("strain", [0.0, 1e-4, 1e-3, 1e-2])
    @pytest.mark.parametrize("method", ["analysis", "interactive"])
    def test_stiff_strained_support_does_not_hide_a_soft_body(self, method: str, strain: float) -> None:
        """
        The reactions in the prescribed aluminium (up to 1e10 uN) are no measure of the forces in the brain.
        Its free nodes start at 100 mm/s and must move, whatever the strain of the support.
        """
        fields = []
        for tol in (1e-4, 1e-12):
            domain, manager = stiff_and_soft(strain)
            domain.v[2::3] = 100.0
            if method == "analysis":
                run(domain, manager, 5e-3, 6, tol)
            else:
                simulation = interactive(domain, manager, 5e-3, tol)
                for _ in range(6):
                    simulation.step()
            fields.append(domain.u[manager.free_dofs].copy())
        assert np.abs(fields[1]).max() > 0.1
        assert relative_error(fields[0], fields[1]) < 1e-2

    def test_soft_body_on_a_strained_support_is_not_steady(self) -> None:
        domain, manager = stiff_and_soft(1e-3)
        domain.v[2::3] = 100.0
        result = run(domain, manager, 5e-3, 10, 1e-12, steady_state_tol=1e-3)
        assert np.abs(domain.v).max() > 10.0
        assert result.steady_state_step is None

    @pytest.mark.parametrize("factor", [1e-6, 1e6])
    def test_units_do_not_matter(self, factor: float) -> None:
        """E and density times a factor (another unit of mass): same motion, iterations and steady step."""
        damping = RayleighDamping(20.0, 1e-3)
        reference: list = []
        for k in (1.0, factor):
            values: list = []
            pulled = make_domain(factor=k)
            values += [run(pulled, supports(pulled, 0.8), 5e-3, 6).iteration_history, pulled.u]
            spinning = make_domain(factor=k)
            spinning.v[:] = 5.0 * displacement_field(spinning.mesh.nodes)
            values += [run(spinning, None, 5e-3, 6).iteration_history, spinning.u]
            released = make_domain(factor=k)
            released.u[:] = bent(released)
            result = run(released, supports(released), 1e-2, 150, damping=damping, steady_state_tol=1e-3)
            values += [result.iteration_history, result.steady_state_step, released.u]
            linear = make_domain(Tet4Linear, factor=k)
            linear.u[:] = bent(linear)
            result = run_linear(linear, supports(linear), 1e-2, 150, damping, steady_state_tol=1e-3)
            values += [result.steady_state_step, linear.u]
            live = make_domain(factor=k)
            simulation = interactive(live, supports(live, 0.8), 5e-3, 1e-6)
            for _ in range(6):
                simulation.step()
            values.append(live.u)
            if not reference:
                reference = values
        for actual, expected in zip(values, reference, strict=True):
            if isinstance(expected, np.ndarray):
                np.testing.assert_allclose(actual, expected, atol=1e-9)
            else:
                assert expected is not None and actual == expected


class TestSteadyState:
    @pytest.mark.parametrize("kinetic_energy_tol", [None, 1e-4])
    @pytest.mark.parametrize("material", ["linear", "brain", "viscoelastic"])
    def test_released_body_comes_to_rest(self, material: str, kinetic_energy_tol: float | None) -> None:
        domain = make_domain(Tet4Linear) if material == "linear" else make_domain(material=material)
        domain.u[:] = bent(domain)
        solve = run_linear if material == "linear" else run
        result = solve(
            domain,
            supports(domain),
            1e-2,
            300,
            damping=RayleighDamping(20.0, 1e-3),
            steady_state_tol=1e-4,
            kinetic_energy_tol=kinetic_energy_tol,
        )
        assert result.steady_state_converged and result.steady_state_step < 300
        assert np.abs(domain.u).max() < 0.01 * 0.4

    @pytest.mark.parametrize("dt", [1e-3, 1e-2])
    @pytest.mark.parametrize("material", ["linear", "brain"])
    def test_undamped_vibration_is_not_steady(self, material: str, dt: float) -> None:
        domain = make_domain(Tet4Linear) if material == "linear" else make_domain()
        domain.u[:] = bent(domain)
        solve, extra = (run_linear, {}) if material == "linear" else (run, {"rho": 1.0})
        result = solve(domain, supports(domain), dt, 100, steady_state_tol=1e-3, **extra)
        assert result.steady_state_step is None

    @pytest.mark.parametrize("clamped", [False, True], ids=["free", "clamped"])
    @pytest.mark.parametrize("material", ["linear", "brain", "viscoelastic"])
    def test_body_at_rest(self, material: str, clamped: bool) -> None:
        """Nothing moves and no force acts: the state is steady from the start (3 consecutive steps)."""
        domain = make_domain(Tet4Linear) if material == "linear" else make_domain(material=material)
        solve = run_linear if material == "linear" else run
        result = solve(domain, supports(domain) if clamped else None, 1e-2, 10, steady_state_tol=1e-3)
        assert np.abs(domain.u).max() < 1e-12
        assert result.steady_state_step == 3
