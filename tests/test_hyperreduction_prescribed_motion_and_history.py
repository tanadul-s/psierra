"""
Reduced models (ECSW, DEIM) and their solvers with moved boundaries and materials with history.

Expected values come from outside the reduced models:

- the full-order analyses, which a reduced model with a complete basis (unit vectors on the free
  DOFs) and full sampling must reproduce, including the material history;
- the strain energy of the full-order domain, whose derivative along the modes is the reduced force;
- the full-order contact force, projected on the free DOFs.

The prescribed displacements are lambda u_p, with lambda = ``model.prescribed_factor``.
Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from test_region_materials_phase2 import (
    PRONY_BRAIN,
    add_skin,
    brain,
    elastic_pair,
    elastic_parameters,
    make_box,
    mixed_pair,
    region_domain,
    relative_error,
    viscoelastic_pair,
)
from test_region_materials_phase3 import ReducedModel, complete_basis, full_model, random_basis

from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.hyperreduction.contact import ReducedObstacleContact
from psierra.hyperreduction.contact_ecsw import ContactAwareECSWTrainingMatrix
from psierra.hyperreduction.dynamic import HyperReducedDynamicSolver
from psierra.hyperreduction.dynamic_relaxation import HyperReducedDynamicRelaxationSolver
from psierra.hyperreduction.ecsw import ECSWTrainingMatrix
from psierra.hyperreduction.quasi_static import HyperReducedQuasiStaticSolver
from psierra.hyperreduction.static import HyperReducedStaticSolver
from psierra.material.base import Material
from psierra.material.hookean import Hookean
from psierra.material.viscoelastic import Viscoelastic
from psierra.reduction.basis import PODBasis

Pair = Callable[[], dict[int, Material]]
KINDS = ["ecsw", "deim"]
NEWTON_TOL = 1e-10  # relative residual, reduced solvers and full-order runs without a strain energy
# Elastic full-order runs: at 1e-10 their energy line search reaches round-off and stalls
ENERGY_TOL = 1e-9
MATCH_TOL = 1e-7  # reduced against full-order: u and the history are up to ~100 times more sensitive

# (element, materials, skin): batched Tet4 TL; looped UL and Tet10; solid and coupled
CASES = {
    "TL-elastic": (Tet4TotalLagrangian, elastic_pair, False),
    "TL-mixed": (Tet4TotalLagrangian, mixed_pair, False),
    "UL-viscoelastic": (Tet4UpdatedLagrangian, viscoelastic_pair, False),
    "Tet10-viscoelastic": (Tet10TotalLagrangian, viscoelastic_pair, False),
    "coupled-elastic": (Tet4TotalLagrangian, elastic_pair, True),
    "coupled-viscoelastic": (Tet4TotalLagrangian, viscoelastic_pair, True),
}


def one_viscoelastic() -> dict[int, Material]:
    mat = Viscoelastic(brain(), PRONY_BRAIN)
    return {0: mat, 1: mat}


class Moved:
    """
    Box of 2 x 1 x 1 cubes (h = 10 mm, two regions). The face x = 0 is shifted slightly, the other end is
    stretched and sheared; its y displacement stays free. ``scale`` multiplies all prescribed values.
    """

    def __init__(self, name: str, load: str = "body", scale: float = 1.0) -> None:
        element, pair, coupled = CASES[name]
        self.build(element, pair, coupled, load, scale)

    def build(self, element: type[Element], pair: Pair, coupled: bool, load: str, scale: float) -> None:
        self.mesh = make_box(element, cells=(2, 1, 1))
        self.domain: Domain = region_domain(self.mesh, element, pair())
        if coupled:
            self.domain = add_skin(self.domain)
        n = self.domain.n_dofs
        x = self.mesh.nodes[:, 0]
        left, right = np.flatnonzero(x < 3.0), np.flatnonzero(x > 17.0)
        self.dirichlet = DirichletManager(n)
        for dofs, value in (
            (3 * left, 0.0),
            (3 * left + 1, 0.1),
            (3 * left + 2, -0.1),
            (3 * right, 0.8),
            (3 * right + 2, -0.6),
        ):
            self.dirichlet.prescribe_dofs(dofs, scale * value)
        self.free, self.fixed = self.dirichlet.free_dofs, self.dirichlet.prescribed_dofs
        self.u_p = np.zeros(n)
        self.u_p[self.fixed] = self.dirichlet.prescribed_values
        assert np.abs(self.u_p).max() == pytest.approx(0.8 * abs(scale))
        self.f_ext = None if load == "none" else np.zeros(n)
        if load == "body":
            acceleration = np.zeros(n)
            acceleration[: self.mesh.n_dofs] = np.tile([0.0, 3000.0, -5000.0], self.mesh.n_nodes)
            self.f_ext = self.domain.assemble_mass_matrix() @ acceleration

    @property
    def full_load(self) -> np.ndarray:
        return np.zeros(self.domain.n_dofs) if self.f_ext is None else self.f_ext

    def model(self, kind: str = "ecsw", basis: PODBasis | None = None, **kwargs) -> ReducedModel:
        basis = complete_basis(self.free, self.domain.n_dofs) if basis is None else basis
        return full_model(kind, self.domain, basis, self.dirichlet, f_ext_base=self.f_ext, **kwargs)

    def history(self) -> dict[str, np.ndarray]:
        return {name: np.array(value) for name, value in self.domain.get_history_variables().items()}


def full_tolerance(case: Moved) -> float:
    return NEWTON_TOL if case.domain.has_material_history else ENERGY_TOL


def assert_same_state(reduced: Moved, model: ReducedModel, u_r: np.ndarray, full: Moved, tol: float) -> None:
    """The whole displacement field (free and prescribed) and the material history."""
    assert relative_error(model.reconstruct_displacement(u_r), full.domain.u) < tol
    actual, expected = reduced.history(), full.history()
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert np.linalg.norm(value) > 0.0
        assert relative_error(actual[name], value) < tol, name


def solve_static(case: Moved, n_steps: int, contact: object = None) -> None:
    result = NonlinearStaticAnalysis(case.domain).solve(
        case.dirichlet, case.f_ext, n_steps=n_steps, nr_tol=full_tolerance(case), contact=contact, verbose=False
    )
    assert result.converged, result.failure_reason


# =============================================================================
# 1. Force, tangent and output at a moved boundary
# =============================================================================


@pytest.mark.parametrize("kind", KINDS)
class TestKernel:
    @pytest.mark.parametrize("factor", [0.0, 0.6, 1.0, -0.5])
    @pytest.mark.parametrize("name", CASES)
    def test_force_and_tangent_are_the_projection(self, kind: str, name: str, factor: float) -> None:
        case = Moved(name)
        basis = random_basis(case.free, case.domain.n_dofs)
        model, Phi = case.model(kind, basis), basis.basis_matrix
        u_r = np.array([1.0, -0.5, 0.7, 0.3, -0.8])
        model.prescribed_factor = factor
        f, K = model.compute_forces_and_stiffness(u_r)
        u = Phi @ u_r + factor * case.u_p
        case.domain.update_state(u=u)
        assert relative_error(f, Phi.T @ case.domain.assemble_internal_force_vector()) < 1e-12
        K_full = Phi.T @ case.domain.assemble_tangent_stiffness_matrix() @ Phi
        assert relative_error(K, 0.5 * (K_full + K_full.T)) < 1e-12
        np.testing.assert_allclose(model.reconstruct_displacement(u_r), u, atol=1e-14)

    @pytest.mark.parametrize("name", ["TL-elastic", "UL-viscoelastic", "coupled-viscoelastic"])
    def test_tangent_is_the_derivative_of_the_force(self, kind: str, name: str) -> None:
        case = Moved(name)
        model = case.model(kind)
        model.prescribed_factor = 0.7
        model.set_time_step(0.1)
        rng = np.random.default_rng(3)
        u_r = 0.3 * rng.uniform(-1.0, 1.0, model.r)
        _, K = model.compute_forces_and_stiffness(u_r)
        for _ in range(4):
            d, h = rng.uniform(-1.0, 1.0, model.r), 1e-5
            plus, minus = (model.compute_forces_and_stiffness(u_r + s * h * d)[0] for s in (1.0, -1.0))
            assert relative_error((plus - minus) / (2.0 * h), K @ d) < 1e-6

    def test_force_is_the_derivative_of_the_strain_energy(self, kind: str) -> None:
        """With u_p held: dE/du_r = f_r_int. The energy comes from the full-order domain."""
        case = Moved("TL-elastic")
        basis = random_basis(case.free, case.domain.n_dofs)
        model, u_r, h = case.model(kind, basis), np.array([1.0, -0.5, 0.7, 0.3, -0.8]), 1e-4
        model.prescribed_factor = 0.7

        def energy(q: np.ndarray) -> float:
            case.domain.update_state(u=basis.basis_matrix @ q + 0.7 * case.u_p)
            return case.domain.compute_strain_energy()

        gradient = [(energy(u_r + h * e) - energy(u_r - h * e)) / (2.0 * h) for e in np.eye(5)]
        assert relative_error(model.compute_forces_and_stiffness(u_r)[0], np.array(gradient)) < 1e-6

    @pytest.mark.parametrize("name", ["TL-elastic", "Tet10-viscoelastic", "coupled-elastic"])
    def test_basis_rows_at_prescribed_dofs_do_not_matter(self, kind: str, name: str) -> None:
        case = Moved(name)
        clean = random_basis(case.free, case.domain.n_dofs)
        Phi = clean.basis_matrix.copy()
        Phi[case.fixed] = np.random.default_rng(9).normal(size=(len(case.fixed), 5))
        dirty = PODBasis(Phi, np.ones(5), 1.0, 5.0)
        obstacle = penalty(case, [PlaneObstacle([0.0, 0.0, 0.3], [0.0, 0.0, 1.0])])
        u_r = np.array([1.0, -0.5, 0.7, 0.3, -0.8])
        results = []
        for basis in (clean, dirty):
            model = case.model(kind, basis, damping=RayleighDamping(1.0, 0.01), surface_nodes=np.arange(4, 12))
            model.prescribed_factor = 0.6
            contact = ReducedObstacleContact(model, obstacle)
            f_c, K_c = contact.compute_reduced_forces_and_stiffness(u_r)
            assert np.linalg.norm(f_c) > 0.0
            results.append(
                [
                    *model.compute_forces_and_stiffness(u_r),
                    *(model.M_r, model.C_r, model.K_r_0, model.f_r_base, model.f_r_prescribed),
                    model.reconstruct_displacement(u_r),
                    model.reconstruct_surface_displacement(u_r),
                    *(f_c, K_c, contact.compute_stiffness_bound(), contact.reconstruct_surface_positions(u_r)),
                ]
            )
        for a, b in zip(*results, strict=True):
            np.testing.assert_allclose(b, a, rtol=1e-13, atol=1e-13 * np.abs(a).max())
        np.testing.assert_array_equal(dirty.basis_matrix, Phi)  # the caller's basis is not modified

    @pytest.mark.parametrize("name", ["TL-elastic", "coupled-elastic"])
    @pytest.mark.parametrize("nodes", [None, [11, 0, 5, 9]], ids=["default", "chosen"])
    def test_surface_output(self, kind: str, name: str, nodes: list[int] | None) -> None:
        case = Moved(name)
        if nodes is None and name == "coupled-elastic":
            pytest.skip("covered by the chosen nodes: a coupled domain has no mesh.surface")
        basis = random_basis(case.free, case.domain.n_dofs)
        model = case.model(kind, basis, surface_nodes=None if nodes is None else np.array(nodes))
        nodes = case.mesh.surface.node_indices if nodes is None else nodes
        u_r = np.array([1.0, -0.5, 0.7, 0.3, -0.8])
        for factor in (1.0, 0.4, 0.0):
            model.prescribed_factor = factor
            u = (basis.basis_matrix @ u_r + factor * case.u_p)[: case.mesh.n_dofs].reshape(-1, 3)
            for _ in range(2):  # the second call must not add u_p again
                np.testing.assert_allclose(model.reconstruct_surface_displacement(u_r), u[nodes], atol=1e-13)

    def test_external_load_and_force_scale(self, kind: str) -> None:
        for load in ("none", "zero", "body"):
            case = Moved("TL-mixed", load)
            basis = random_basis(case.free, case.domain.n_dofs)
            model, Phi_f = case.model(kind, basis), basis.basis_matrix[case.free]
            K = case.domain.assemble_stiffness_matrix().toarray()
            np.testing.assert_allclose(model.f_r_base, Phi_f.T @ case.full_load[case.free], atol=1e-9)
            assert relative_error(model.f_r_prescribed, -Phi_f.T @ (K @ case.u_p)[case.free]) < 1e-12

    def test_fixed_boundary_ignores_the_factor(self, kind: str) -> None:
        case = Moved("TL-elastic", scale=0.0)
        model, u_r = case.model(kind), 0.3 * np.random.default_rng(1).normal(size=len(case.free))
        reference = model.compute_forces_and_stiffness(u_r)
        assert not model.f_r_prescribed.any()
        model.prescribed_factor = 0.3
        for a, b in zip(model.compute_forces_and_stiffness(u_r), reference, strict=True):
            np.testing.assert_array_equal(a, b)


# =============================================================================
# 2. Contact on a moved boundary
# =============================================================================


def penalty(case: Moved, obstacles: list[object]) -> ObstacleContact:
    solid = getattr(case.domain, "solid_domain", case.domain)
    return ObstacleContact(
        ContactSurface.from_domain(solid),
        obstacles,
        youngs_modulus=3000.0,
        n_dofs=case.domain.n_dofs,
        potential="penalty",
    )


class TestContact:
    @pytest.mark.parametrize("factor", [0.0, 0.4, 1.0])
    def test_force_equals_the_projected_full_order_force(self, factor: float) -> None:
        case = Moved("TL-elastic")
        basis = random_basis(case.free, case.domain.n_dofs)
        model = case.model("ecsw", basis)
        obstacle = penalty(case, [SphereObstacle([21.0, 5.0, 5.0], 5.0), PlaneObstacle([0, 0, 0.3], [0, 0, 1.0])])
        reduced = ReducedObstacleContact(model, obstacle)
        u_r = np.array([1.0, -0.5, 0.7, 0.3, -0.8])
        model.prescribed_factor = factor
        x = case.mesh.nodes + (basis.basis_matrix @ u_r + factor * case.u_p).reshape(-1, 3)
        obstacle.update_candidates(x)
        g, H = obstacle.compute_gradient(x), obstacle.compute_hessian(x)
        f, K = reduced.compute_reduced_forces_and_stiffness(u_r)
        Phi = basis.basis_matrix
        assert np.linalg.norm(f) > 0.0
        assert relative_error(f, -Phi.T @ g) < 1e-10
        assert relative_error(K, Phi.T @ (H @ Phi)) < 1e-10
        np.testing.assert_allclose(reduced.compute_surface_forces(u_r).sum(axis=0), -g.reshape(-1, 3).sum(axis=0))

    @pytest.mark.parametrize("n", [1, 3])
    def test_static_solution(self, n: int) -> None:
        """The boundary pushes the body into a plane; every increment sees lambda u_p."""
        full, reduced = Moved("TL-elastic", "none"), Moved("TL-elastic", "none")
        plane = PlaneObstacle([0.0, 0.0, -0.4], [0.0, 0.0, 1.0])
        solve_static(full, n, contact=[penalty(full, [plane])])
        model = reduced.model()
        contact = ReducedObstacleContact(model, penalty(reduced, [plane]))
        solver = HyperReducedStaticSolver(model, max_iter=40, tol=NEWTON_TOL, contact=contact)
        u_r = solver.solve(n_increments=n)
        assert solver.last_converged
        assert np.linalg.norm(contact.compute_reduced_forces_and_stiffness(u_r)[0]) > 1.0
        assert_same_state(reduced, model, u_r, full, MATCH_TOL)


# =============================================================================
# 3. Solvers against the full-order analyses
# =============================================================================


@pytest.mark.parametrize("kind", KINDS)
class TestStatic:
    @pytest.mark.parametrize("n", [1, 3])
    @pytest.mark.parametrize("name", CASES)
    def test_equals_full_order(self, kind: str, name: str, n: int) -> None:
        full, reduced = Moved(name), Moved(name)
        model = reduced.model(kind)
        if model.has_material_history:
            full.domain.set_time_step(0.1)
            model.set_time_step(0.1)
        solve_static(full, n)
        solver = HyperReducedStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        u_r = solver.solve(n_increments=n)
        assert solver.last_converged and model.prescribed_factor == 1.0
        assert_same_state(reduced, model, u_r, full, MATCH_TOL)

    @pytest.mark.parametrize("load", ["none", "zero"])
    def test_without_external_load(self, kind: str, load: str) -> None:
        full, reduced = Moved("TL-elastic", load), Moved("TL-elastic", load)
        solve_static(full, 2)
        model = reduced.model(kind)
        u_r = HyperReducedStaticSolver(model, max_iter=30, tol=NEWTON_TOL).solve(n_increments=2)
        assert np.abs(u_r).max() > 0.1
        assert_same_state(reduced, model, u_r, full, MATCH_TOL)

    def test_two_solves_continue_the_history(self, kind: str) -> None:
        full, reduced = Moved("TL-mixed"), Moved("TL-mixed")
        model = reduced.model(kind)
        solver = HyperReducedStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        for dt, n in ((0.05, 2), (0.3, 1)):
            full.domain.set_time_step(dt)
            model.set_time_step(dt)
            solve_static(full, n)
            solver.solve(n_increments=n)
        assert_same_state(reduced, model, solver.u_r, full, MATCH_TOL)

    def test_unconverged_without_history_is_reported(self, kind: str) -> None:
        solver = HyperReducedStaticSolver(Moved("TL-elastic").model(kind), max_iter=1, tol=NEWTON_TOL)
        solver.solve(n_increments=2)
        assert not solver.last_converged
        solver.max_iter = 30
        solver.solve()
        assert solver.last_converged


def schedule(t: float) -> float:
    """Ramp to 1 in 0.1 s, hold to 0.5 s, unload to 0.2 at 0.6 s, hold."""
    return float(np.interp(t, [0.0, 0.1, 0.5, 0.6], [0.0, 1.0, 1.0, 0.2]))


SCHEDULE_STEPS = (0.05, 0.05, 0.2, 0.2, 0.05, 0.05, 0.4)


@pytest.mark.parametrize("kind", KINDS)
class TestQuasiStatic:
    @pytest.mark.parametrize("load", ["none", "body"])
    @pytest.mark.parametrize("name", ["TL-elastic", "TL-mixed", "UL-viscoelastic", "coupled-viscoelastic"])
    def test_ramp_hold_unload(self, kind: str, name: str, load: str) -> None:
        full, reduced = Moved(name, load), Moved(name, load)
        result = QuasiStaticAnalysis(full.domain).solve(
            full.dirichlet,
            full.f_ext,
            time_steps=SCHEDULE_STEPS,
            load_schedule=schedule,
            nr_tol=full_tolerance(full),
            verbose=False,
        )
        assert result.converged
        model = reduced.model(kind)
        path: list[np.ndarray] = []
        solver = HyperReducedQuasiStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        solver.solve(
            time_steps=SCHEDULE_STEPS,
            load_schedule=schedule,
            callback=lambda step, t, u_r: path.append(model.reconstruct_displacement(u_r)),
        )
        assert model.prescribed_factor == pytest.approx(0.2)
        for u, expected in zip(path, result.displacement_history[1:], strict=True):
            assert relative_error(u, expected) < MATCH_TOL
        assert_same_state(reduced, model, solver.u_r, full, MATCH_TOL)

    @pytest.mark.parametrize("name", ["TL-mixed", "Tet10-viscoelastic"])
    def test_relaxation_at_a_held_displacement(self, kind: str, name: str) -> None:
        full, reduced = Moved(name, "none"), Moved(name, "none")
        dts = (0.01, 0.1, 0.4, 2.0)
        result = QuasiStaticAnalysis(full.domain).solve(
            full.dirichlet, None, time_steps=dts, nr_tol=full_tolerance(full), verbose=False
        )
        assert result.converged
        model = reduced.model(kind)
        solver = HyperReducedQuasiStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        solver.solve(time_steps=dts)
        assert_same_state(reduced, model, solver.u_r, full, MATCH_TOL)

    def test_one_relaxing_material_keeps_its_shape(self, kind: str) -> None:
        """
        If the whole stress relaxed by one factor, the shape would not change at all. Only the isochoric part
        does, so the free displacement drifts, but it stays bounded: no creep under a constant force.
        """
        case = Moved("TL-elastic", "none")
        case.build(Tet4TotalLagrangian, one_viscoelastic, False, "none", 1.0)
        solver = HyperReducedQuasiStaticSolver(case.model(kind), max_iter=30, tol=NEWTON_TOL)
        start = solver.step(1e-6).copy()
        for _ in range(5):
            solver.step(1.0)
        assert relative_error(solver.u_r, start) < 0.2

    def test_factor_argument_and_reset(self, kind: str) -> None:
        case = Moved("TL-mixed")
        model = case.model(kind)
        solver = HyperReducedQuasiStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        runs = []
        for _ in range(2):
            solver.step(0.1, prescribed_factor=0.5)
            assert model.prescribed_factor == 0.5
            solver.step(0.1)
            assert model.prescribed_factor == 1.0  # in full, unless given
            solver.step(0.1, prescribed_factor=0.9)
            runs.append((solver.u_r.copy(), case.history()))
            solver.reset_state()
            assert model.prescribed_factor == 1.0 and not solver.u_r.any()
            assert not any(value.any() for value in case.history().values())
        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        for name, value in runs[0][1].items():
            np.testing.assert_array_equal(runs[1][1][name], value)


@pytest.mark.parametrize("kind", KINDS)
class TestDynamic:
    @pytest.mark.parametrize(
        ("name", "load", "rho"),
        [
            ("TL-elastic", "none", 1.0),
            ("TL-mixed", "body", 0.8),
            ("UL-viscoelastic", "zero", 0.0),
            ("Tet10-viscoelastic", "body", 0.8),
            ("coupled-viscoelastic", "body", 0.8),
        ],
    )
    def test_equals_full_order(self, kind: str, name: str, load: str, rho: float) -> None:
        damping, dt, n = RayleighDamping(2.0, 0.005), 0.01, 5
        # Applied at once; the mid-edge nodes of Tet10 halve the distance over which 0.8 mm acts
        scale = 0.3 if name.startswith("Tet10") else 1.0
        full, reduced = Moved(name, load, scale), Moved(name, load, scale)
        model = reduced.model(kind, damping=damping)
        # Without a load the full-order tolerance is absolute (reference force 1 uN), so give it the same scale
        reference = 1.0 if full.full_load.any() else np.linalg.norm(model.f_r_prescribed)
        result = NonlinearDynamicAnalysis(full.domain, damping=damping, spectral_radius=rho).solve(
            full.dirichlet, full.full_load, dt, n, nr_tol=1e-10 * reference, verbose=False
        )
        assert result.converged
        solver = HyperReducedDynamicSolver(model, dt, rho, nr_max_iter=30, nr_tol=1e-10)
        for _ in range(n):
            solver.step()
        assert solver.unconverged_steps == 0
        assert np.linalg.norm(solver.v_r) > 0.0
        assert_same_state(reduced, model, solver.u_r, full, 1e-6)
        assert relative_error(solver.v_r, full.domain.v[full.free]) < 1e-6

    @pytest.mark.parametrize("beta", [0.0, 0.005])
    def test_linear_step_needs_one_correction(self, kind: str, beta: float) -> None:
        """Newton is exact for a linear body, whatever the damping: one correction, one residual check."""
        case = linear_case()
        model = case.model(kind, damping=RayleighDamping(2.0, beta))
        solver = HyperReducedDynamicSolver(model, 0.01, 0.8, nr_max_iter=30, nr_tol=1e-9)
        for step in range(1, 4):
            solver.step()
            assert solver.get_stats().total_nr_iterations == 2 * step


def linear_case() -> Moved:
    """Linear elastic body, moved boundary, no external load."""
    case = Moved("TL-elastic", "none")
    mat = Hookean(elastic_parameters(3000.0, 0.3))
    case.domain = SolidDomain(case.mesh, mat, Tet4Linear(mat))
    return case


@pytest.mark.parametrize("solver_class", ["quasi-static", "dynamic", "relaxation"])
def test_strain_energy_of_a_linear_body(solver_class: str) -> None:
    """Documented limit: E - reaction work, u_f . (K u)_f / 2; the reduced models know no reactions."""
    case = linear_case()
    model = case.model()
    if solver_class == "quasi-static":
        solver = HyperReducedQuasiStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        solver.step(0.1)
    elif solver_class == "dynamic":
        solver = HyperReducedDynamicSolver(model, 0.01, 0.8, nr_max_iter=30, nr_tol=1e-9)
        solver.step()
    else:
        solver = relaxation(model)
        solver.relax()
    u = model.reconstruct_displacement(solver.u_r)
    f_int = case.domain.assemble_stiffness_matrix() @ u
    free = case.free
    energy = 0.5 * u[free] @ f_int[free]
    assert 0.5 * u @ f_int > 1.0
    assert solver.get_stats().strain_energy == pytest.approx(energy, rel=1e-6, abs=1e-3)


class TestFactorLeftByAnotherRun:
    """lambda is stored on the model; a run without its own lambda applies u_p in full, like the load."""

    def test_quasi_static_solve_without_a_schedule(self) -> None:
        full, reduced = Moved("TL-elastic"), Moved("TL-elastic")
        analysis, model = QuasiStaticAnalysis(full.domain), reduced.model()
        solver = HyperReducedQuasiStaticSolver(model, max_iter=30, tol=NEWTON_TOL)
        for load_schedule in (lambda t: 0.2, None):
            analysis.solve(
                full.dirichlet,
                full.f_ext,
                time_steps=[0.1],
                load_schedule=load_schedule,
                nr_tol=ENERGY_TOL,
                verbose=False,
            )
            solver.solve(time_steps=[0.1], load_schedule=load_schedule)
        assert_same_state(reduced, model, solver.u_r, full, MATCH_TOL)

    @pytest.mark.parametrize("solver_class", ["dynamic", "relaxation"])
    def test_new_solver_on_the_same_model(self, solver_class: str) -> None:
        """Docstrings: the prescribed displacements act in full from the start."""
        displacements = []
        for used in (False, True):
            case = Moved("TL-elastic")
            model = case.model()
            if used:
                HyperReducedQuasiStaticSolver(model).solve(time_steps=[0.1], load_schedule=lambda t: 0.2)
            solver = HyperReducedDynamicSolver(model, 0.01) if solver_class == "dynamic" else relaxation(model)
            solver.step()
            displacements.append(solver.reconstruct_displacement())
        np.testing.assert_allclose(displacements[1], displacements[0], atol=1e-12)


# =============================================================================
# 4. Dynamic relaxation
# =============================================================================


def relaxation(model: ReducedModel, **kwargs) -> HyperReducedDynamicRelaxationSolver:
    return HyperReducedDynamicRelaxationSolver(model, tol=1e-9, max_steps=20000, **kwargs)


@pytest.mark.parametrize("kind", KINDS)
class TestDynamicRelaxation:
    @pytest.mark.parametrize("load", ["none", "body"])
    @pytest.mark.parametrize("name", ["TL-elastic", "TL-mixed"])
    def test_two_calls_equal_two_static_solves(self, kind: str, name: str, load: str) -> None:
        """Basis of 5 modes, so that the explicit iteration is cheap; both solvers see the same model."""
        states = []
        for method in ("static", "relaxation"):
            case = Moved(name, load)
            model = case.model(kind, random_basis(case.free, case.domain.n_dofs))
            if method == "static":
                solver = HyperReducedStaticSolver(model, max_iter=30, tol=1e-11)
            else:
                solver = relaxation(model)
            for dt, factor in ((0.05, 1.0), (0.3, 0.5)):
                if model.has_material_history:
                    model.set_time_step(dt)
                load_r = factor * model.f_r_base
                if method == "static":
                    solver.solve(load_r)
                else:
                    solver.relax(load_r)
                    assert solver.converged
                    solver.get_stats()
                states.append([model.reconstruct_displacement(solver.u_r), *case.history().values()])
        for static, relaxed in zip(states[:2], states[2:], strict=True):
            for expected, actual in zip(static, relaxed, strict=True):
                assert relative_error(actual, expected) < 1e-6

    def test_no_commit_before_convergence(self, kind: str) -> None:
        case = Moved("TL-mixed")
        model = case.model(kind, random_basis(case.free, case.domain.n_dofs))
        model.set_time_step(0.1)
        solver = relaxation(model)
        solver.relax()
        first = case.history()
        assert any(value.any() for value in first.values())

        load = 0.5 * model.f_r_base
        for _ in range(3):
            solver.step(load)
        solver.relax(load, max_steps=6)
        assert not solver.converged
        solver.get_stats()
        for name, value in case.history().items():
            np.testing.assert_array_equal(value, first[name])

        solver.relax(load)  # the interrupted iterations must not count as time
        assert solver.converged
        twin = Moved("TL-mixed")
        twin_model = twin.model(kind, random_basis(twin.free, twin.domain.n_dofs))
        twin_model.set_time_step(0.1)
        static = HyperReducedStaticSolver(twin_model, max_iter=30, tol=1e-11)
        static.solve()
        static.solve(load)
        assert relative_error(solver.u_r, static.u_r) < 1e-6
        for name, value in twin.history().items():
            assert relative_error(case.history()[name], value) < 1e-6

    def test_reset_repeats_the_run(self, kind: str) -> None:
        case = Moved("TL-mixed")
        model = case.model(kind, random_basis(case.free, case.domain.n_dofs))
        model.set_time_step(0.1)
        solver = relaxation(model)
        first = solver.relax().copy()
        solver.reset_state()
        assert not any(value.any() for value in case.history().values())
        np.testing.assert_array_equal(solver.relax(), first)

    def test_creation_changes_nothing(self, kind: str) -> None:
        """The fictitious mass is that of the state at rest, also when u_p alone would invert elements."""
        case, rest = Moved("TL-mixed", scale=-20.0), Moved("TL-mixed", scale=0.0)
        model = case.model(kind)
        model.prescribed_factor = 0.3
        solver = relaxation(model)
        assert model.prescribed_factor == 1.0  # a new run starts with u_p in full
        assert not any(value.any() for value in case.history().values())
        np.testing.assert_allclose(solver.m_diag, relaxation(rest.model(kind)).m_diag, rtol=1e-12)


# =============================================================================
# 5. Failure in a later increment
# =============================================================================


class Failure:
    """
    A 'contact' that makes the solver fail once it is armed: by a force that inverts elements, or by one
    that changes at each iteration, so that Newton cannot converge.
    """

    def __init__(self, mode: str, r: int) -> None:
        self.mode, self.r, self.armed, self.calls = mode, r, False, 0

    def compute_reduced_forces_and_stiffness(
        self, u_r: np.ndarray, *args: object, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray]:
        f = np.zeros(self.r)
        if self.armed:
            self.calls += 1
            f[:] = 1e9 if self.mode == "inversion" else 100.0 * (-1.0) ** self.calls
        return f, np.zeros((self.r, self.r))


ERRORS = {"inversion": (ValueError, "nversion"), "iterations": (RuntimeError, "did not converge")}


@pytest.mark.parametrize("mode", ERRORS)
@pytest.mark.parametrize("kind", KINDS)
class TestFailure:
    @pytest.mark.parametrize("name", ["TL-mixed", "UL-viscoelastic"])
    def test_static_goes_back_to_the_last_increment(self, kind: str, name: str, mode: str) -> None:
        """Fails in increment 2 of 4: the state is the full-order one after one increment at lambda = 1/4."""
        case = Moved(name)
        model = case.model(kind)
        model.set_time_step(0.1)
        failure = Failure(mode, model.r)
        commit = model.commit_state

        def commit_and_arm() -> None:
            commit()
            failure.armed = True

        model.commit_state = commit_and_arm
        solver = HyperReducedStaticSolver(model, max_iter=12, tol=NEWTON_TOL, contact=failure)
        error, text = ERRORS[mode]
        with pytest.raises(error, match=text):
            solver.solve(n_increments=4)
        assert not solver.last_converged and failure.calls > 0
        assert model.prescribed_factor == 0.25

        quarter = Moved(name, scale=0.25)
        quarter.domain.set_time_step(0.1)
        quarter.f_ext = 0.25 * quarter.f_ext
        solve_static(quarter, 1)
        assert_same_state(case, model, solver.u_r, quarter, MATCH_TOL)
        # The stress output reads the state of the last evaluation, which must be the accepted one
        case.domain.update_state(u=quarter.domain.u)
        expected = quarter.domain.compute_element_stresses()
        for key, value in case.domain.compute_element_stresses().items():
            assert relative_error(value, expected[key]) < 1e-6, key

    def test_static_retry(self, kind: str, mode: str) -> None:
        results = []
        for fails in (False, True):
            case = Moved("TL-mixed")
            model = case.model(kind)
            model.set_time_step(0.1)
            failure = Failure(mode, model.r)
            solver = HyperReducedStaticSolver(model, max_iter=12, tol=NEWTON_TOL, contact=failure)
            solver.solve(n_increments=2)
            if fails:
                failure.armed = True
                with pytest.raises(ERRORS[mode][0]):
                    solver.solve(0.5 * model.f_r_base, n_increments=2)
                assert model.prescribed_factor == 1.0
                failure.armed = False
            solver.solve(0.5 * model.f_r_base, n_increments=2)
            assert solver.last_converged
            results.append([solver.u_r.copy(), *case.history().values()])
        for clean, retried in zip(*results, strict=True):
            np.testing.assert_array_equal(retried, clean)

    @pytest.mark.parametrize("name", ["TL-mixed", "coupled-viscoelastic"])
    def test_quasi_static_retry(self, kind: str, name: str, mode: str) -> None:
        results = []
        for fails in (False, True):
            case = Moved(name)
            model = case.model(kind)
            failure = Failure(mode, model.r)
            solver = HyperReducedQuasiStaticSolver(model, max_iter=12, tol=NEWTON_TOL, contact=failure)
            solver.step(0.05, prescribed_factor=0.4)
            if fails:
                before, history = solver.u_r.copy(), case.history()
                solid = getattr(case.domain, "solid_domain", case.domain)
                solid.update_state(u=model.reconstruct_displacement(before)[: case.mesh.n_dofs])
                stress = solid.compute_element_stresses()
                failure.armed = True
                error, text = ERRORS[mode]
                with pytest.raises(error, match=text):
                    solver.step(0.3, prescribed_factor=0.8)
                failure.armed = False
                np.testing.assert_array_equal(solver.u_r, before)
                assert model.prescribed_factor == 0.4
                assert solver.steps_completed == 1 and solver.sim_time == pytest.approx(0.05)
                for key, value in case.history().items():
                    np.testing.assert_array_equal(value, history[key])
                for key, value in solid.compute_element_stresses().items():
                    np.testing.assert_array_equal(value, stress[key])
            solver.step(0.1, prescribed_factor=0.8)
            results.append([solver.u_r.copy(), *case.history().values()])
        for clean, retried in zip(*results, strict=True):
            np.testing.assert_array_equal(retried, clean)


# =============================================================================
# 6. Training with a moved boundary
# =============================================================================


class TestTraining:
    @pytest.mark.parametrize("as_mask", [False, True], ids=["indices", "mask"])
    @pytest.mark.parametrize("name", ["TL-elastic", "coupled-elastic", "joint"])
    def test_column_sums_hold_no_reactions(self, name: str, as_mask: bool) -> None:
        joint = name == "joint"
        case = Moved("TL-elastic" if joint else name)
        n = case.domain.n_dofs
        clean = random_basis(case.free, n)
        Phi = clean.basis_matrix.copy()
        Phi[case.fixed] = np.random.default_rng(9).normal(size=(len(case.fixed), 5))
        dirty = PODBasis(Phi, np.ones(5), 1.0, 5.0)
        Q = np.random.default_rng(6).normal(size=(5, 2))
        U = clean.basis_matrix @ Q + np.outer(case.u_p, [1.0, 0.5])
        free = np.isin(np.arange(n), case.free) if as_mask else case.free
        F_c = np.zeros((n, 2))
        F_c[: case.mesh.n_dofs] = 10.0

        def build(basis: PODBasis, free_dofs: np.ndarray | None) -> np.ndarray:
            kwargs = {"include_stiffness": True, "free_dofs": free_dofs}
            if joint:
                return ContactAwareECSWTrainingMatrix.build_joint(
                    case.domain, basis, U, contact_forces=F_c, alpha_c=1.0, **kwargs
                )[0]
            return ECSWTrainingMatrix.build(case.domain, basis, U, **kwargs)[0]

        A = build(dirty, free)
        np.testing.assert_allclose(A, build(clean, None), rtol=1e-12, atol=1e-12 * np.abs(A).max())
        Phi_f = Phi[case.free]
        expected = []
        for u in U.T:
            case.domain.update_state(u=u)
            expected.append(Phi_f.T @ case.domain.assemble_internal_force_vector()[case.free])
        assert relative_error(A[:10].sum(axis=1), np.concatenate(expected)) < 1e-12
        if joint:
            assert relative_error(A[10:20].sum(axis=1), (Phi_f.T @ F_c[case.free]).T.ravel()) < 1e-12
        case.domain.update_state(u=np.zeros(n))
        K = case.domain.assemble_tangent_stiffness_matrix().toarray()[np.ix_(case.free, case.free)]
        K_r = (Phi_f.T @ K @ Phi_f)[np.triu_indices(5)]
        rows = A[-15:].sum(axis=1)
        assert relative_error(rows * np.linalg.norm(K_r) / np.linalg.norm(rows), K_r) < 1e-10
        assert relative_error(build(dirty, None)[:10].sum(axis=1), np.concatenate(expected)) > 1e-2
