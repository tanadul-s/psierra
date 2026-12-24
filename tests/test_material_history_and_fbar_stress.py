"""
Tests for material history per quadrature point, F-bar stress output, deviatoric
relaxation, and the isolation of ``StressFreeConfigurationSolver``.

Reference values do not come from the code under test:

1. ``Tet10`` with ``Viscoelastic``: shape functions, quadrature rules and the
   Neo-Hookean law are written out here; S at every quadrature point is the
   hereditary integral of its own elastic stress history.
2. ``Tet4Fbar`` stresses: nodal forces rebuilt from them must equal f_int.
3. ``deviatoric_only``: S_vol from finite differences of U(J) = Psi(J^(1/3) I).
4. ``StressFreeConfigurationSolver``: the caller's state is compared bit by bit.

Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from test_region_materials_phase1 import (
    AMPLITUDES,
    E_TISSUE,
    NU_TISSUE,
    PRONY,
    RHO_TISSUE,
    TIME_STEPS,
    assert_stress_equal,
    cauchy_from_pk2,
    clamp_left,
    displacement_field,
    elastic_parameters,
    force_at,
    force_from_cauchy,
    hereditary_pk2,
    make_box,
    make_mesh,
    neo_hookean,
    neo_hookean_pk2,
    reference_kinematics,
    relative_error,
    reported_cauchy,
    solid_domain,
    viscoelastic,
)

from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.boundary.load import GravityLoad
from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.shell6_linear import Shell6Linear
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.element.tet10_updated_lagrangian import Tet10UpdatedLagrangian
from psierra.inverse.stress_free import StressFreeConfigurationSolver
from psierra.material.base import Material
from psierra.material.hgo import HGO
from psierra.material.hookean import Hookean
from psierra.material.mooney_rivlin import MooneyRivlin
from psierra.material.ogden import Ogden
from psierra.material.parameters import (
    HGOParameters,
    MooneyRivlinParameters,
    OgdenParameters,
    YeohParameters,
)
from psierra.material.viscoelastic import Viscoelastic
from psierra.material.yeoh import Yeoh
from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh

TET10 = [Tet10TotalLagrangian, Tet10UpdatedLagrangian]
MU = E_TISSUE / (2.0 * (1.0 + NU_TISSUE))
BULK = E_TISSUE / (3.0 * (1.0 - 2.0 * NU_TISSUE))
G_INF = 1.0 - sum(g for g, _ in PRONY)


# =============================================================================
# Independent Tet10 kinematics
# =============================================================================

_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))  # VTK_QUADRATIC_TETRA mid-edge nodes
_ROOT5 = np.sqrt(5.0)


def tet_rule(points: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric points (q, 4) and volume fractions (q,) (Zienkiewicz & Taylor, table of tetrahedral rules)."""
    centroid = np.full((1, 4), 0.25)
    if points == 1:
        return centroid, np.ones(1)
    if points == 4:
        a, b = (5.0 - _ROOT5) / 20.0, (5.0 + 3.0 * _ROOT5) / 20.0
        return a + (b - a) * np.roll(np.eye(4), 0, axis=0), np.full(4, 0.25)
    vertices = 1.0 / 6.0 + (1.0 / 2.0 - 1.0 / 6.0) * np.eye(4)
    return np.vstack([centroid, vertices]), np.array([-0.8, 0.45, 0.45, 0.45, 0.45])


def tet10_gradients(L: np.ndarray) -> np.ndarray:
    """dN_a/dxi (10, 3) at barycentric L: N_i = L_i (2 L_i - 1), N_ij = 4 L_i L_j."""
    dL = np.vstack([-np.ones(3), np.eye(3)])
    corners = (4.0 * L - 1.0)[:, None] * dL
    edges = np.array([4.0 * (L[i] * dL[j] + L[j] * dL[i]) for i, j in _EDGES])
    return np.vstack([corners, edges])


def tet10_kinematics(mesh: VolumetricMesh, u: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """det(dX/dxi) (e, q), dN_a/dX (e, q, 10, 3) and F (e, q, 3, 3) at the points L (q, 4)."""
    dN = np.array([tet10_gradients(point) for point in L])
    X = mesh.nodes[mesh.elements]
    jacobian = np.einsum("eai,qaj->eqij", X, dN)
    H = np.einsum("qaj,eqjk->eqak", dN, np.linalg.inv(jacobian))
    F = np.eye(3) + np.einsum("eai,eqaj->eqij", u.reshape(-1, 3)[mesh.elements], H)
    return np.linalg.det(jacobian), H, F


def tet10_force(mesh: VolumetricMesh, u: np.ndarray, points: int, S: np.ndarray) -> np.ndarray:
    """f_a = sum_e sum_q w_q det(J_q) F S dN_a/dX for S (e, q, 3, 3)."""
    L, w = tet_rule(points)
    det, H, F = tet10_kinematics(mesh, u, L)
    local = np.einsum("q,eq,eqij,eqjk,eqak->eai", w / 6.0, det, F, S, H)
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, mesh.elements, local)
    return f.ravel()


def pk2(F: np.ndarray) -> np.ndarray:
    return neo_hookean_pk2(F.reshape(-1, 3, 3)).reshape(F.shape)


def curved_tet10_mesh(cells: tuple[int, int, int] = (1, 1, 1)) -> VolumetricMesh:
    """Tet10 box whose mid-edge nodes are off the chord, so det(J) and dN/dX vary inside each element."""
    mesh = make_box(cells).to_quadratic()
    X = mesh.nodes
    middle = np.unique(mesh.elements[:, 4:])
    X[middle] += 0.3 * np.random.default_rng(11).uniform(-1.0, 1.0, (len(middle), 3))  # mm, element size 10
    mesh.nodes = X
    return mesh


def quadratic_skin(mesh: VolumetricMesh) -> SurfaceMesh:
    """
    Boundary of a Tet10 mesh as six-node triangles (corners, then mid-edges 01, 12, 20).

    Built here because ``mesh.surface`` splits quadratic faces into three-node triangles.
    """
    edge_node = {frozenset(edge): 4 + k for k, edge in enumerate(_EDGES)}
    faces: dict[frozenset[int], list[int] | None] = {}
    for tet in mesh.elements:
        for a, b, c in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)):
            local = [a, b, c, *(edge_node[frozenset(edge)] for edge in ((a, b), (b, c), (c, a)))]
            key = frozenset(tet[[a, b, c]].tolist())
            faces[key] = None if key in faces else tet[local].tolist()  # shared faces are interior
    boundary = np.array([face for face in faces.values() if face is not None])
    parents, connectivity = np.unique(boundary, return_inverse=True)
    connectivity = connectivity.reshape(-1, 6)
    cells = np.column_stack([np.full(len(connectivity), 6), connectivity]).ravel()
    types = np.full(len(connectivity), pv.CellType.QUADRATIC_TRIANGLE, np.uint8)
    return SurfaceMesh(pv.UnstructuredGrid(cells, types, mesh.nodes[parents]), node_indices=parents)


def tet10_domain(
    element: type[Element] = Tet10TotalLagrangian,
    points: int = 4,
    material: Material | None = None,
    mesh: VolumetricMesh | None = None,
) -> SolidDomain:
    material = viscoelastic() if material is None else material
    mesh = curved_tet10_mesh() if mesh is None else mesh
    return SolidDomain(mesh, material, element(material, default_quadrature_order=points))


class Tet10Path:
    """Drives a Tet10 domain through AMPLITUDES; the reference keeps S0 at every quadrature point."""

    def __init__(self, element: type[Element] = Tet10TotalLagrangian, points: int = 4) -> None:
        self.points = points
        self.domain = tet10_domain(element, points)
        self.S0_history: list[np.ndarray] = []

    def move(self, n: int) -> None:
        self.domain.set_time_step(TIME_STEPS[n])
        self.domain.update_state(u=displacement_field(self.domain.mesh.nodes, AMPLITUDES[n]))
        _, _, F = tet10_kinematics(self.domain.mesh, self.domain.u, tet_rule(self.points)[0])
        self.S0_history.append(pk2(F))

    def expected_force(self) -> np.ndarray:
        S = hereditary_pk2(self.S0_history, TIME_STEPS)
        return tet10_force(self.domain.mesh, self.domain.u, self.points, S)

    def expected_centroid_stress(self) -> np.ndarray:
        """
        Documented output: F at the centroid, history averaged over the points. The hereditary
        integral is linear in S0, so this is the integral of mean_q S0 up to the last step plus
        eta(dt) times the difference between the centroid S0 and that mean in the current step.
        """
        _, _, F = tet10_kinematics(self.domain.mesh, self.domain.u, tet_rule(1)[0])
        means = [S0.mean(axis=1) for S0 in self.S0_history]
        dt = TIME_STEPS[len(means) - 1]
        eta = G_INF + sum(g * tau / dt * (1.0 - np.exp(-dt / tau)) for g, tau in PRONY)
        F = F[:, 0]
        return cauchy_from_pk2(F, hereditary_pk2(means, TIME_STEPS) + eta * (neo_hookean_pk2(F) - means[-1]))


def directional_tangent_error(domain: Any, u: np.ndarray, n_directions: int = 6, step: float = 1e-4) -> float:
    """||K D - dF(D)|| / ||dF(D)|| for random directions D, by central differences."""
    rng = np.random.default_rng(23)
    force = force_at(domain)
    D = rng.uniform(-1.0, 1.0, (n_directions, len(u)))
    differences = np.array([(force(u + step * d) - force(u - step * d)) / (2.0 * step) for d in D])
    domain.update_state(u=u)
    return relative_error((domain.assemble_tangent_stiffness_matrix() @ D.T).T, differences)


# =============================================================================
# 1. Tet10 with material history
# =============================================================================


class TestTet10Viscoelastic:
    @pytest.mark.parametrize("points", [1, 4, 5])
    @pytest.mark.parametrize("element", TET10)
    def test_force_follows_the_hereditary_integral_at_every_point(self, element: type[Element], points: int) -> None:
        path = Tet10Path(element, points)
        for n in range(len(TIME_STEPS)):
            path.move(n)
            f = path.domain.assemble_internal_force_vector()
            path.domain.assemble_tangent_stiffness_matrix()  # as Newton does; must not disturb the trial state
            path.domain.commit_state()
            assert relative_error(f, path.expected_force()) < 1e-11, f"step {n + 1}"

    @pytest.mark.parametrize("points", [4, 5])
    @pytest.mark.parametrize("element", TET10)
    def test_tangent_is_the_force_derivative_after_history(self, element: type[Element], points: int) -> None:
        path = Tet10Path(element, points)
        for n in range(2):
            path.move(n)
            path.domain.assemble_internal_force_vector()
            path.domain.commit_state()
        path.domain.set_time_step(TIME_STEPS[2])
        u = displacement_field(path.domain.mesh.nodes, 0.07)
        assert directional_tangent_error(path.domain, u) < 1e-7
        K = path.domain.assemble_tangent_stiffness_matrix()
        assert relative_error(K.T, K) < 1e-12

    @pytest.mark.parametrize("points", [1, 4, 5])
    def test_total_and_updated_lagrangian_agree(self, points: int) -> None:
        paths = [Tet10Path(element, points) for element in TET10]
        for n in range(3):
            results = []
            for path in paths:
                path.move(n)
                K = path.domain.assemble_tangent_stiffness_matrix()
                results.append((path.domain.assemble_internal_force_vector(), K, reported_cauchy(path.domain)))
                path.domain.commit_state()
            for total, updated in zip(*results, strict=True):
                assert relative_error(updated, total) < 1e-11, f"step {n + 1}"

    @pytest.mark.parametrize("points", [1, 4, 5])
    @pytest.mark.parametrize("element", TET10)
    def test_homogeneous_strain_equals_tet4(self, element: type[Element], points: int) -> None:
        """An affine motion has the same F at every point, so both meshes carry the same stress and work."""
        G = np.array([[0.8, 0.3, -0.2], [0.1, -0.5, 0.4], [0.2, 0.1, 0.6]])
        mesh4 = make_box()
        four = solid_domain(Tet4TotalLagrangian, viscoelastic(), mesh4)
        ten = tet10_domain(element, points, mesh=mesh4.to_quadratic())
        W = np.random.default_rng(2).uniform(-1.0, 1.0, (3, 3))  # virtual displacement gradient
        for n, dt in enumerate(TIME_STEPS):
            work = []
            for domain in (four, ten):
                domain.set_time_step(dt)
                domain.update_state(u=AMPLITUDES[n] * (domain.mesh.nodes @ G.T).ravel())
                work.append(domain.assemble_internal_force_vector() @ (domain.mesh.nodes @ W.T).ravel())
                domain.commit_state()
            assert work[1] == pytest.approx(work[0], rel=1e-11)
            assert_stress_equal(reported_cauchy(ten), reported_cauchy(four), f"step {n + 1}")

    @pytest.mark.parametrize("points", [1, 4, 5])
    def test_stress_output_is_the_documented_centroid_value_before_and_after_commit(self, points: int) -> None:
        path = Tet10Path(points=points)
        for n in range(len(TIME_STEPS)):
            path.move(n)
            path.domain.assemble_internal_force_vector()
            expected = path.expected_centroid_stress()
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1} before commit")
            path.domain.commit_state()
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1} after commit")

    def test_stress_output_does_not_alter_the_trajectory(self) -> None:
        quiet, observed = Tet10Path(), Tet10Path()
        for n in range(3):
            for path in (quiet, observed):
                path.move(n)
                path.domain.assemble_internal_force_vector()
            before = material_arrays(observed.domain.material)
            observed.domain.to_pyvista(include_stresses=True, smooth_to_nodes=True)
            assert_same_arrays(material_arrays(observed.domain.material), before)
            for path in (quiet, observed):
                path.domain.commit_state()
        assert_same_arrays(material_arrays(observed.domain.material), material_arrays(quiet.domain.material))

    def test_checkpoint_restart_continues_the_same_trajectory(self) -> None:
        path = Tet10Path()
        for n in range(2):
            path.move(n)
            path.domain.assemble_internal_force_vector()
            path.domain.commit_state()
        restarted = tet10_domain()
        restarted.set_history_variables(path.domain.get_history_variables())
        for n in range(2, len(TIME_STEPS)):
            path.move(n)
            restarted.set_time_step(TIME_STEPS[n])
            restarted.update_state(u=path.domain.u)
            assert relative_error(restarted.assemble_internal_force_vector(), path.expected_force()) < 1e-11
            restarted.commit_state()

    @pytest.mark.parametrize("element", TET10)
    def test_other_quadrature_than_the_history_raises(self, element: type[Element]) -> None:
        domain = tet10_domain(element, points=4)
        domain.set_time_step(0.1)
        X = domain.mesh.nodes[domain.mesh.elements[0]]
        for order in (1, 5):
            with pytest.raises(ValueError, match="quadrature"):
                domain.element.compute_nonlinear_force_and_tangent_stiffness(
                    X, np.zeros_like(X), quadrature_order=order, elem_index=0
                )

    def test_coupled_with_shell6(self) -> None:
        """Tet10 viscoelastic core and linear Shell6 skin: force from the hereditary integral, tangent by differences."""
        path = Tet10Path()
        solid = path.domain
        skin = Hookean(elastic_parameters(E=2.0 * E_TISSUE, nu=0.3))
        shell = ShellDomain(quadratic_skin(solid.mesh), skin, Shell6Linear(skin, thickness=1.0))
        coupled = CoupledSolidShellDomain(solid, shell)
        n_solid = solid.n_dofs

        def shell_force(u: np.ndarray) -> np.ndarray:
            """The linear skin does not depend on the core: coupled K at rest minus the solid block."""
            f = K_rest @ u
            f[:n_solid] -= K_solid_rest @ u[:n_solid]
            return f

        K_rest, K_solid_rest = coupled.assemble_stiffness_matrix(), solid.assemble_stiffness_matrix()
        for n in range(3):
            path.move(n)
            u = np.concatenate([solid.u, np.full(coupled.n_dofs - n_solid, 0.01 * (n + 1))])
            coupled.update_state(u=u)
            f_expected = shell_force(u)
            f_expected[:n_solid] += path.expected_force()
            assert relative_error(coupled.assemble_internal_force_vector(), f_expected) < 1e-10, f"step {n + 1}"
            if n == 2:
                assert directional_tangent_error(coupled, u, n_directions=3) < 1e-7
            solid.commit_state()


class TestHistoryIndex:
    """A wrong or missing index must raise instead of using the history of another point."""

    @pytest.mark.parametrize(
        ("shape", "indices"),
        [((3, 1), {}), ((3, 4), {"quad_index": 1}), ((1, 4), {}), ((3, 4), {"elem_index": 1})],
        ids=["no element", "point but no element", "single element, no point", "element but no point"],
    )
    def test_missing_index_raises(self, shape: tuple[int, int], indices: dict[str, int]) -> None:
        material = viscoelastic()
        material.initialize_history(*shape)
        material.set_time_step(0.1)
        with pytest.raises(ValueError, match="give the index"):
            material.compute_stress_and_tangent(1.1 * np.eye(3), **indices)

    @pytest.mark.parametrize("quad_index", [4, -1])
    def test_point_outside_the_element_raises(self, quad_index: int) -> None:
        material = viscoelastic()
        material.initialize_history(3, 4)
        material.set_time_step(0.1)
        with pytest.raises(ValueError, match="has no history"):
            material.compute_stress_and_tangent(1.1 * np.eye(3), elem_index=0, quad_index=quad_index)

    def test_index_may_be_omitted_when_there_is_one_choice(self) -> None:
        material = viscoelastic()
        material.set_time_step(TIME_STEPS[0])
        F = np.eye(3) + 0.1 * np.arange(9).reshape(3, 3) / 9.0
        _, S = material.compute_stress_and_tangent(F)
        assert relative_error(S, hereditary_pk2([pk2(F)], TIME_STEPS)) < 1e-12

    def test_points_keep_their_history_when_the_storage_grows(self) -> None:
        """A higher element index enlarges the arrays; the points of element 0 must not move."""
        material = viscoelastic()
        material.initialize_history(1, 4)
        F = [np.eye(3) * (1.0 + 0.02 * (q + 1)) + 0.05 * np.eye(3, k=1) for q in range(4)]
        material.set_time_step(TIME_STEPS[0])
        for q in range(4):
            material.compute_stress_and_tangent(F[q], elem_index=0, quad_index=q)
        material.compute_stress_and_tangent(F[0], elem_index=2, quad_index=3)
        material.commit_state()
        material.set_time_step(TIME_STEPS[1])
        for q in range(4):
            _, S = material.compute_stress_and_tangent(F[q], elem_index=0, quad_index=q)
            assert relative_error(S, hereditary_pk2([pk2(F[q])] * 2, TIME_STEPS)) < 1e-12

    @pytest.mark.parametrize("points", [1, 5])
    def test_checkpoint_of_another_shape_raises_and_changes_nothing(self, points: int) -> None:
        source, target = Tet10Path(points=points), Tet10Path(points=4)
        for path in (source, target):
            path.move(0)
            path.domain.assemble_internal_force_vector()
            path.domain.commit_state()
        before = material_arrays(target.domain.material)
        with pytest.raises(ValueError, match="shape"):
            target.domain.set_history_variables(source.domain.get_history_variables())
        assert_same_arrays(material_arrays(target.domain.material), before)


def material_arrays(material: Material) -> dict[str, np.ndarray]:
    return {name: value.copy() for name, value in vars(material).items() if isinstance(value, np.ndarray)}


def assert_same_arrays(actual: dict[str, np.ndarray], expected: dict[str, np.ndarray]) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert np.array_equal(actual[name], value), name


# =============================================================================
# 2. Stress output of Tet4Fbar
# =============================================================================


def mooney_rivlin() -> MooneyRivlin:
    params = MooneyRivlinParameters()
    params.set_from_constants(c10=400.0, c01=100.0, bulk_modulus=1e4, mass_density=RHO_TISSUE)
    return MooneyRivlin(params)


def yeoh() -> Yeoh:
    params = YeohParameters()
    params.set_from_constants(c10=500.0, c20=50.0, c30=10.0, bulk_modulus=1e4, mass_density=RHO_TISSUE)
    return Yeoh(params)


def ogden(volumetric_model: str = "log") -> Ogden:
    params = OgdenParameters()
    params.set_from_constants(mu=(300.0, -80.0), alpha=(4.0, -3.0), bulk_modulus=1e4, mass_density=RHO_TISSUE)
    return Ogden(params, volumetric_model=volumetric_model)


def hgo(volumetric_model: str = "log") -> HGO:
    params = HGOParameters()
    params.set_from_constants(
        c=800.0,
        k1=600.0,
        k2=2.0,
        kappa=0.1,
        fiber_directions=[(1.0, 0.4, 0.0), (1.0, -0.4, 0.2)],
        bulk_modulus=1e4,
        mass_density=RHO_TISSUE,
    )
    return HGO(params, volumetric_model=volumetric_model)


def hookean() -> Hookean:
    return Hookean(elastic_parameters(nu=0.3))


def deviatoric(base: Material | None = None) -> Viscoelastic:
    return Viscoelastic(neo_hookean() if base is None else base, PRONY, deviatoric_only=True)


FBAR_MATERIALS: dict[str, Callable[[], Material]] = {
    "NeoHookean": neo_hookean,
    "Yeoh": yeoh,
    "HGO": hgo,
    "Hookean": hookean,
    "Viscoelastic": viscoelastic,
    "Viscoelastic deviatoric": deviatoric,
}


class TestFbarStressOutput:
    @pytest.mark.parametrize("material", FBAR_MATERIALS.values(), ids=FBAR_MATERIALS.keys())
    def test_reported_stresses_carry_the_internal_force(self, material: Callable[[], Material]) -> None:
        """f_int = sum_e V_e J_e sigma_e F_e^-T dN/dX, before and after the commit, at every step."""
        domain = solid_domain(Tet4Fbar, material(), make_box((2, 2, 1)))
        for n, dt in enumerate(TIME_STEPS):
            domain.set_time_step(dt)
            domain.update_state(u=displacement_field(domain.mesh.nodes, AMPLITUDES[n]))
            f_int = domain.assemble_internal_force_vector()
            before = material_arrays(domain.material)
            stress = reported_cauchy(domain)
            assert_same_arrays(material_arrays(domain.material), before)
            assert relative_error(force_from_cauchy(domain.mesh, domain.u, stress), f_int) < 1e-11, f"step {n + 1}"
            domain.commit_state()
            assert relative_error(reported_cauchy(domain), stress) < 1e-12, f"step {n + 1} after commit"

    @pytest.mark.parametrize("material", FBAR_MATERIALS.values(), ids=FBAR_MATERIALS.keys())
    def test_equals_total_lagrangian_under_homogeneous_deformation(self, material: Callable[[], Material]) -> None:
        """J is uniform, so J_bar = J and F-bar has no effect."""
        G = np.array([[0.8, 0.3, -0.2], [0.1, -0.5, 0.4], [0.2, 0.1, 0.6]])
        domains = [solid_domain(element, material()) for element in (Tet4Fbar, Tet4TotalLagrangian)]
        for n, dt in enumerate(TIME_STEPS[:3]):
            for domain in domains:
                domain.set_time_step(dt)
                domain.update_state(u=AMPLITUDES[n] * (domain.mesh.nodes @ G.T).ravel())
                domain.assemble_internal_force_vector()
                domain.commit_state()
            assert_stress_equal(reported_cauchy(domains[0]), reported_cauchy(domains[1]), f"step {n + 1}")

    def test_pressure_and_invariants_follow_the_reported_tensor(self) -> None:
        domain = solid_domain(Tet4Fbar)
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        output = domain.compute_element_stresses()
        sigma = output["Cauchy Stress"][:, [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
        mean = np.trace(sigma, axis1=1, axis2=2) / 3.0
        s = sigma - mean[:, None, None] * np.eye(3)
        assert np.allclose(output["Hydrostatic Pressure"], -mean, rtol=1e-12)
        assert np.allclose(output["Von Mises Stress"], np.sqrt(1.5 * np.sum(s * s, axis=(1, 2))), rtol=1e-12)
        assert np.allclose(output["Max Principal Stress"], np.linalg.eigvalsh(sigma)[:, 2], rtol=1e-12)

    def test_output_uses_replaced_nodes(self) -> None:
        """The stress path must also see a geometry change on the same mesh object."""
        domain = solid_domain(Tet4Fbar)
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        reported_cauchy(domain)
        X = domain.mesh.nodes
        domain.mesh.nodes = X * np.array([1.2, 0.9, 1.1]) + 0.01 * X[:, [1, 2, 0]] ** 2
        fresh = solid_domain(Tet4Fbar, mesh=make_mesh(domain.mesh.nodes, domain.mesh.elements))
        fresh.update_state(u=domain.u)
        assert_stress_equal(reported_cauchy(domain), reported_cauchy(fresh))


# =============================================================================
# 3. Deviatoric relaxation
# =============================================================================

DECOUPLED: dict[str, Callable[[], Material]] = {
    "NeoHookean": neo_hookean,
    "MooneyRivlin": mooney_rivlin,
    "Yeoh": yeoh,
    "Ogden": ogden,
    "Ogden quadratic": lambda: ogden("quadratic"),
    "HGO": hgo,
    "HGO quadratic": lambda: hgo("quadratic"),
}
ALL_BASES = {**DECOUPLED, "Hookean": hookean}

_D1 = np.array([[0.6, 0.5, -0.2], [0.1, -0.3, 0.4], [-0.3, 0.2, 0.2]])
_D2 = np.array([[-0.2, 0.1, 0.6], [0.4, 0.5, -0.1], [0.2, -0.4, 0.3]])


def strain_path(scale: float = 0.2) -> list[np.ndarray]:
    """Non-proportional F(t_n): shear and stretch directions change from step to step."""
    weights = ((1.0, 0.0), (1.0, 0.7), (0.2, 1.0), (0.2, 1.0), (-0.6, 0.4))
    return [np.eye(3) + scale * (a * _D1 + b * _D2) for a, b in weights]


def mean_cauchy_from_energy(base: Material, F: np.ndarray, h: float = 1e-4) -> float:
    """U'(J), U(J) = Psi(J^(1/3) I), by a fourth-order central difference."""
    J = float(np.linalg.det(F))

    def U(volume_ratio: float) -> float:
        return base.compute_strain_energy(np.cbrt(volume_ratio) * np.eye(3))

    return (8.0 * (U(J + h) - U(J - h)) - (U(J + 2 * h) - U(J - 2 * h))) / (12.0 * h)


def pk2_from_energy(base: Material, F: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """S0 = F^-1 dPsi/dF by fourth-order central differences."""
    P = np.zeros((3, 3))
    for index in np.ndindex(3, 3):
        d = np.zeros((3, 3))
        d[index] = h
        psi = [base.compute_strain_energy(F + k * d) for k in (-2, -1, 1, 2)]
        P[index] = (8.0 * (psi[2] - psi[1]) - (psi[3] - psi[0])) / (12.0 * h)
    return np.linalg.inv(F) @ P


def split_from_energy(base: Material, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(S_vol, S_iso) with S_vol = J U'(J) C^-1."""
    S_vol = float(np.linalg.det(F)) * mean_cauchy_from_energy(base, F) * np.linalg.inv(F.T @ F)
    return S_vol, pk2_from_energy(base, F) - S_vol


def cauchy(F: np.ndarray, S: np.ndarray) -> np.ndarray:
    return F @ S @ F.T / np.linalg.det(F)


def deviator(sigma: np.ndarray) -> np.ndarray:
    return sigma - np.trace(sigma) / 3.0 * np.eye(3)


class TestDeviatoricRelaxation:
    @pytest.mark.parametrize("base", ALL_BASES.values(), ids=ALL_BASES.keys())
    def test_pure_dilatation_never_relaxes(self, base: Callable[[], Material]) -> None:
        material = deviatoric(base())
        for stretch, dt in zip((1.1, 0.92, 0.92, 1.05), TIME_STEPS, strict=False):
            F = stretch * np.eye(3)
            material.set_time_step(dt)
            _, S = material.compute_stress_and_tangent(F)
            material.commit_state()
            expected = mean_cauchy_from_energy(base(), F) * np.eye(3)
            assert relative_error(cauchy(F, S), expected) < 1e-7

    @pytest.mark.parametrize("base", DECOUPLED.values(), ids=DECOUPLED.keys())
    def test_held_strain_relaxes_only_the_deviator(self, base: Callable[[], Material]) -> None:
        """Step strain held for 5 steps: mean stress U'(J) constant, deviator = g(t) times its elastic value."""
        material, F = deviatoric(base()), strain_path()[1]
        elastic = deviator(cauchy(F, pk2_from_energy(base(), F)))
        pressure = mean_cauchy_from_energy(base(), F)
        hold = 0.1
        for k in range(5):
            material.set_time_step(1e-10 if k == 0 else hold)
            _, S = material.compute_stress_and_tangent(F)
            material.commit_state()
            g = 1.0 - sum(gm * (1.0 - np.exp(-k * hold / tau)) for gm, tau in PRONY)
            sigma = cauchy(F, S)
            assert np.trace(sigma) / 3.0 == pytest.approx(pressure, rel=1e-7)
            assert relative_error(deviator(sigma), g * elastic) < 1e-7

    @pytest.mark.parametrize("base", DECOUPLED.values(), ids=DECOUPLED.keys())
    def test_mean_cauchy_stress_on_a_changing_path_differs_by_the_trace_of_old_stresses(
        self, base: Callable[[], Material]
    ) -> None:
        """
        Documented limitation: the mean Cauchy stress is elastic in the first step only. Later it differs by
        tr(C H) / (3 J), H = hereditary integral of S_iso, whose earlier stresses are not trace-free for the new C.
        """
        material = deviatoric(base())
        S_iso_history: list[np.ndarray] = []
        for n, F in enumerate(strain_path()):
            material.set_time_step(TIME_STEPS[n])
            _, S = material.compute_stress_and_tangent(F)
            material.commit_state()
            sigma = cauchy(F, S)
            difference = np.trace(sigma) / 3.0 - mean_cauchy_from_energy(base(), F)
            S_iso_history.append(split_from_energy(base(), F)[1])
            H = hereditary_pk2(S_iso_history, TIME_STEPS)
            expected = np.trace(F.T @ F @ H) / (3.0 * np.linalg.det(F))
            assert abs(difference - expected) < 1e-6 * np.linalg.norm(sigma), f"step {n + 1}"
            if n == 0:
                assert abs(difference) < 1e-6 * np.linalg.norm(sigma)

    @pytest.mark.parametrize("base", ALL_BASES.values(), ids=ALL_BASES.keys())
    def test_isochoric_stress_follows_the_hereditary_integral(self, base: Callable[[], Material]) -> None:
        """S(t) = S_vol(t) + hereditary integral of S_iso; S_vol and S_iso from energy differences."""
        material = deviatoric(base())
        S_iso_history: list[np.ndarray] = []
        for n, F in enumerate(strain_path()):
            material.set_time_step(TIME_STEPS[n])
            _, S = material.compute_stress_and_tangent(F)
            material.commit_state()
            S_vol, S_iso = split_from_energy(base(), F)
            S_iso_history.append(S_iso)
            assert relative_error(S, S_vol + hereditary_pk2(S_iso_history, TIME_STEPS)) < 1e-7, f"step {n + 1}"

    def test_hookean_mean_stress_does_relax_outside_dilatation(self) -> None:
        """Documented limitation: St. Venant-Kirchhoff has no U(J) + Psi_iso split under general strain."""
        material, F = deviatoric(hookean()), strain_path()[1]
        elastic = np.trace(cauchy(F, pk2_from_energy(hookean(), F))) / 3.0
        material.set_time_step(1e3)
        _, S = material.compute_stress_and_tangent(F)
        assert abs(np.trace(cauchy(F, S)) / 3.0 - elastic) > 1e-3 * abs(elastic)

    @pytest.mark.parametrize("base", ALL_BASES.values(), ids=ALL_BASES.keys())
    def test_tangent_is_symmetric_and_the_stress_derivative(self, base: Callable[[], Material]) -> None:
        """dS = C : dE by central differences, after two committed steps."""
        material, path = deviatoric(base()), strain_path()
        for n in range(2):
            material.set_time_step(TIME_STEPS[n])
            material.compute_stress_and_tangent(path[n])
            material.commit_state()
        material.set_time_step(TIME_STEPS[2])
        F, h = path[2], 1e-5
        C, _ = material.compute_stress_and_tangent(F)
        assert relative_error(C.T, C) < 1e-12
        rows, cols = [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]
        for d in np.random.default_rng(4).uniform(-1.0, 1.0, (6, 3, 3)):
            plus, minus = (material.compute_stress_and_tangent(F + s * h * d)[1] for s in (1.0, -1.0))
            dE = 0.5 * (F.T @ d + d.T @ F)
            strain = dE[rows, cols] * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
            assert relative_error(C @ strain, ((plus - minus) / (2.0 * h))[rows, cols]) < 1e-6

    @pytest.mark.parametrize("base", ALL_BASES.values(), ids=ALL_BASES.keys())
    def test_small_strain_matrix(self, base: Callable[[], Material]) -> None:
        """C = kappa 1x1 + 2 eta mu I_dev, and it equals the tangent at F = I."""
        material = deviatoric(base())
        dt = 0.1
        material.set_time_step(dt)
        eta = G_INF + sum(g * tau / dt * (1.0 - np.exp(-dt / tau)) for g, tau in PRONY)
        kappa, mu = base().parameters.bulk_modulus, base().parameters.shear_modulus
        expected = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0]) * eta * mu
        expected[:3, :3] += kappa - 2.0 / 3.0 * eta * mu
        assert relative_error(material.compute_constitutive_matrix(), expected) < 1e-12
        tangent, _ = material.compute_stress_and_tangent(np.eye(3))
        assert relative_error(tangent, expected) < 1e-12

    def test_domain_force_tangent_and_output(self) -> None:
        """In a mesh: tangent by differences, output in equilibrium with the force, elastic without a time step."""
        domain = solid_domain(Tet4TotalLagrangian, deviatoric())
        u = displacement_field(domain.mesh.nodes)
        domain.update_state(u=u)
        _, _, F = reference_kinematics(domain.mesh, u)
        assert_stress_equal(reported_cauchy(domain), cauchy_from_pk2(F, neo_hookean_pk2(F)), "no time step")
        for dt in TIME_STEPS[:2]:
            domain.set_time_step(dt)
            f_int = domain.assemble_internal_force_vector()
            assert relative_error(force_from_cauchy(domain.mesh, u, reported_cauchy(domain)), f_int) < 1e-11
            domain.commit_state()
            assert relative_error(force_from_cauchy(domain.mesh, u, reported_cauchy(domain)), f_int) < 1e-11
        assert directional_tangent_error(domain, u) < 1e-7

    @pytest.mark.parametrize("base", ALL_BASES.values(), ids=ALL_BASES.keys())
    def test_full_relaxation_is_unchanged(self, base: Callable[[], Material]) -> None:
        """deviatoric_only=False: the whole S0 relaxes, bulk part included."""
        material = Viscoelastic(base(), PRONY)
        history: list[np.ndarray] = []
        for n, F in enumerate(strain_path()):
            material.set_time_step(TIME_STEPS[n])
            _, S = material.compute_stress_and_tangent(F)
            material.commit_state()
            history.append(pk2_from_energy(base(), F))
            assert relative_error(S, hereditary_pk2(history, TIME_STEPS)) < 1e-7, f"step {n + 1}"


# =============================================================================
# 4. StressFreeConfigurationSolver leaves its caller alone
# =============================================================================

GRAVITY = GravityLoad(acceleration=(0.0, -9810.0, 0.0))


def stress_free_solver(
    domain: SolidDomain, analysis_type: str, load: GravityLoad = GRAVITY, **overrides: Any
) -> StressFreeConfigurationSolver:
    settings: dict[str, Any] = {
        "relaxation_factor": 1.0,
        "tolerance": 1e-6,
        "max_iterations": 40,
        "nonlinear_kwargs": {"n_steps": 1, "nr_tol": 1e-9},
    }
    return StressFreeConfigurationSolver(
        domain, load, clamp_left(domain.mesh), analysis_type=analysis_type, **{**settings, **overrides}
    )


def loaded_history(element: type[Element], time_step: float | None, material: Material | None = None) -> SolidDomain:
    """A domain in use: displaced, one committed step, and a trial state that differs from the commit."""
    domain = solid_domain(element, viscoelastic() if material is None else material, make_box((2, 1, 1)))
    if time_step is not None:
        domain.set_time_step(0.02)
    domain.update_state(u=displacement_field(domain.mesh.nodes, 0.05))
    domain.assemble_internal_force_vector()
    domain.commit_state()
    if time_step is not None:
        domain.set_time_step(time_step)
    rng = np.random.default_rng(9)
    domain.update_state(u=displacement_field(domain.mesh.nodes, 0.03), v=rng.random(domain.n_dofs))
    domain.assemble_internal_force_vector()
    return domain


class TestStressFreeIsolation:
    @pytest.mark.parametrize("time_step", [None, 0.1], ids=["elastic", "dt = 0.1"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    @pytest.mark.parametrize("analysis_type", ["linear", "nonlinear"])
    def test_caller_state_is_unchanged(
        self, analysis_type: str, element: type[Element], time_step: float | None
    ) -> None:
        domain = loaded_history(element, time_step)
        material, shape_functions = domain.material, domain.element
        arrays, X = material_arrays(material), domain.mesh.nodes
        kinematics = [vector.copy() for vector in (domain.u, domain.v, domain.a)]
        stress, dt = reported_cauchy(domain), material.dt

        result = stress_free_solver(domain, analysis_type, max_iterations=3).solve(X)
        assert np.abs(result.displacement).max() > 0.1  # mm: the solver did deform its own copy

        assert domain.material is material and domain.element is shape_functions
        assert domain.element.material is material
        assert material.dt == dt
        assert_same_arrays(material_arrays(material), arrays)
        assert np.array_equal(domain.mesh.nodes, X)
        for vector, before in zip((domain.u, domain.v, domain.a), kinematics, strict=True):
            assert np.array_equal(vector, before)
        assert np.array_equal(reported_cauchy(domain), stress)
        # and the interrupted step continues: committing it gives the history of a domain never given to the solver
        domain.commit_state()
        twin = loaded_history(element, time_step)
        twin.commit_state()
        assert_same_arrays(material_arrays(material), material_arrays(twin.material))

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    def test_result_is_independent_of_history_and_repeatable(self, element: type[Element]) -> None:
        used = loaded_history(element, 0.1)
        fresh = solid_domain(element, viscoelastic(), make_box((2, 1, 1)))
        fresh.set_time_step(0.1)
        X = fresh.mesh.nodes
        solver = stress_free_solver(used, "nonlinear", max_iterations=3)
        first, second = solver.solve(X), solver.solve(X)
        reference = stress_free_solver(fresh, "nonlinear", max_iterations=3).solve(X)
        assert np.array_equal(first.reference_nodes, second.reference_nodes)
        assert np.array_equal(first.reference_nodes, reference.reference_nodes)

    @pytest.mark.parametrize("make_material", [viscoelastic, deviatoric], ids=["full", "deviatoric"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    def test_round_trip_with_relaxation(self, element: type[Element], make_material: Callable[[], Material]) -> None:
        """Sag a known reference in one step of dt = 0.5 s from zero history (0.3 g), then recover it."""
        mesh, dt = make_box(), 0.5
        gravity = GravityLoad(acceleration=(0.0, -0.3 * 9810.0, 0.0))
        X_true = mesh.nodes
        dirichlet = clamp_left(mesh)

        def sag(X: np.ndarray, time_step: float | None) -> np.ndarray:
            domain = solid_domain(element, make_material(), make_mesh(X, mesh.elements))
            if time_step is not None:
                domain.set_time_step(time_step)
            f_ext = gravity.compute_force_vector(domain.assemble_mass_matrix())
            result = NonlinearStaticAnalysis(domain).solve(
                dirichlet=dirichlet, f_ext=f_ext, n_steps=1, nr_tol=1e-10, verbose=False
            )
            assert result.converged
            return X + result.displacement.reshape(-1, 3)

        X_scan = sag(X_true, dt)
        assert np.abs(X_scan - sag(X_true, None)).max() > 0.05  # mm: relaxation matters here
        domain = solid_domain(element, make_material(), make_mesh(X_scan, mesh.elements))
        domain.set_time_step(dt)
        solver = stress_free_solver(domain, "nonlinear", gravity, nonlinear_kwargs={"n_steps": 1, "nr_tol": 1e-10})
        result = solver.solve(X_scan)
        assert result.converged
        assert np.abs(result.reference_nodes - X_true).max() < 1e-5

    def test_failed_forward_solve_is_not_reported_as_convergence(self) -> None:
        """
        One Newton iteration cannot reach 1e-9, so no forward solve converges. The scan shape sags under
        gravity, hence it is not its own reference: the result must not claim convergence.
        """
        domain = solid_domain(Tet4TotalLagrangian)
        solver = stress_free_solver(
            domain, "nonlinear", nonlinear_kwargs={"n_steps": 1, "nr_iterations": 1, "nr_tol": 1e-9}
        )
        try:
            result = solver.solve(domain.mesh.nodes)
        except (RuntimeError, ValueError):
            return  # raising is an honest answer too
        assert not result.converged


# =============================================================================
# 5. Stress output in the life cycle of an analysis
# =============================================================================


class Recorder:
    """Stands in for SimulationWriter: keeps displacement and stresses at the moment of output."""

    def __init__(self) -> None:
        self.u: list[np.ndarray] = []
        self.stress: list[np.ndarray] = []

    def add_timestep(self, *, domain: SolidDomain, **_: Any) -> None:
        self.u.append(domain.u.copy())
        self.stress.append(reported_cauchy(domain))

    def write(self) -> None: ...

    def close(self) -> None: ...


def tip_load(mesh: VolumetricMesh, pressure: float) -> np.ndarray:
    """Total force pressure * 100 mm^2, spread over the nodes of the right end."""
    tip = np.flatnonzero(mesh.nodes[:, 0] > 0.75 * mesh.nodes[:, 0].max())
    f = np.zeros((mesh.n_nodes, 3))
    f[tip] = np.array([1.0, -0.5, 0.3]) * pressure * 100.0 / len(tip)
    return f.ravel()


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar, Tet10TotalLagrangian])
def test_stress_after_revert_belongs_to_the_last_commit(element: type[Element]) -> None:
    """A rejected step (evaluated, then reverted with its displacement) leaves the accepted stress."""
    mesh = curved_tet10_mesh() if element is Tet10TotalLagrangian else make_box()
    domain = solid_domain(element, viscoelastic(), mesh)
    dt = 0.05
    for amplitude in (0.05, 0.08):
        domain.set_time_step(dt)
        domain.update_state(u=displacement_field(mesh.nodes, amplitude))
        domain.assemble_internal_force_vector()
        domain.commit_state()
    accepted_u, accepted = domain.u.copy(), reported_cauchy(domain)
    domain.update_state(u=displacement_field(mesh.nodes, -0.04))
    domain.assemble_tangent_stiffness_matrix()
    assert relative_error(reported_cauchy(domain), accepted) > 0.1
    domain.update_state(u=accepted_u)
    domain.revert_state()
    assert_stress_equal(reported_cauchy(domain), accepted)


def test_quasi_static_tet10_creep_is_in_equilibrium() -> None:
    """The hereditary integral along the computed u(t) balances the load at every step."""
    domain = tet10_domain()
    dirichlet, f_ext = clamp_left(domain.mesh), tip_load(domain.mesh, 0.03 * E_TISSUE)
    free, L = dirichlet.free_dofs, tet_rule(4)[0]
    history: list[np.ndarray] = []
    tip_motion: list[float] = []

    def check(step: int, t: float, u: np.ndarray) -> None:
        history.append(pk2(tet10_kinematics(domain.mesh, u, L)[2]))
        f = tet10_force(domain.mesh, u, 4, hereditary_pk2(history, TIME_STEPS))
        assert np.linalg.norm((f - f_ext)[free]) < 1e-7 * np.linalg.norm(f_ext), f"step {step}"
        tip_motion.append(float(f_ext @ u))

    QuasiStaticAnalysis(domain).solve(
        dirichlet, f_ext, time_steps=TIME_STEPS, nr_tol=1e-9, verbose=False, save_history=False, callback=check
    )
    assert len(history) == len(TIME_STEPS)
    assert np.all(np.diff(tip_motion) > 0.0)


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet10TotalLagrangian])
def test_dynamic_run_reports_the_stress_of_its_own_trajectory(element: type[Element]) -> None:
    """
    Stresses at output time equal the hereditary integral along the recorded u(t).

    spectral_radius = 0 gives alpha_f = 0: the internal force is evaluated at t_{n+1}. For alpha_f > 0
    the history is committed at the generalized midpoint, so the two differ by O(alpha_f dt).
    """
    path = Tet10Path() if element is Tet10TotalLagrangian else None
    domain = path.domain if path is not None else solid_domain(element, viscoelastic())
    dt, n_steps, recorder = 2e-3, 4, Recorder()
    domain.set_time_step(dt)
    result = NonlinearDynamicAnalysis(domain, spectral_radius=0.0).solve(
        clamp_left(domain.mesh),
        tip_load(domain.mesh, 0.1 * E_TISSUE),
        dt=dt,
        n_steps=n_steps,
        nr_tol=1e-9,
        verbose=False,
        writer=recorder,
    )
    assert result.converged and len(recorder.u) == n_steps + 1
    dts = (dt,) * n_steps
    S0: list[np.ndarray] = []
    for n in range(1, n_steps + 1):
        u = recorder.u[n]
        if path is None:
            _, _, F = reference_kinematics(domain.mesh, u)
            S0.append(neo_hookean_pk2(F))
            expected = cauchy_from_pk2(F, hereditary_pk2(S0, dts))
        else:
            points = pk2(tet10_kinematics(domain.mesh, u, tet_rule(4)[0])[2])
            S0.append(points.mean(axis=1))
            F = tet10_kinematics(domain.mesh, u, tet_rule(1)[0])[2][:, 0]
            eta = G_INF + sum(g * tau / dt * (1.0 - np.exp(-dt / tau)) for g, tau in PRONY)
            expected = cauchy_from_pk2(F, hereditary_pk2(S0, dts) + eta * (neo_hookean_pk2(F) - S0[-1]))
        assert relative_error(recorder.stress[n], expected) < 1e-7, f"step {n}"


def test_stress_after_nonlinear_static_solve_balances_the_load() -> None:
    """The state left by a converged static solve: reported stresses and reactions satisfy equilibrium."""
    domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
    domain.set_time_step(0.1)
    dirichlet, f_ext = clamp_left(domain.mesh), tip_load(domain.mesh, 0.05 * E_TISSUE)
    result = NonlinearStaticAnalysis(domain).solve(
        dirichlet=dirichlet, f_ext=f_ext, n_steps=3, nr_tol=1e-10, verbose=False
    )
    assert result.converged
    free, scale = dirichlet.free_dofs, np.linalg.norm(f_ext)
    f = force_from_cauchy(domain.mesh, domain.u, reported_cauchy(domain))
    assert np.linalg.norm((f - f_ext)[free]) < 1e-7 * scale
    assert np.linalg.norm(result.reactions[free]) < 1e-7 * scale


def test_state_after_quasi_static_run_balances_the_load() -> None:
    """Final reactions and stresses belong to the last accepted time, not to a further step."""
    domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
    dirichlet, f_ext = clamp_left(domain.mesh), tip_load(domain.mesh, 0.05 * E_TISSUE)
    result = QuasiStaticAnalysis(domain).solve(
        dirichlet=dirichlet, f_ext=f_ext, total_time=0.3, dt=0.1, nr_tol=1e-10, verbose=False
    )
    assert result.converged
    free, scale = dirichlet.free_dofs, np.linalg.norm(f_ext)
    f = force_from_cauchy(domain.mesh, domain.u, reported_cauchy(domain))
    assert np.linalg.norm((f - f_ext)[free]) < 1e-7 * scale
    assert np.linalg.norm(result.reactions[free]) < 1e-7 * scale


def test_state_after_a_failed_load_step_is_the_last_accepted_one() -> None:
    """
    Step 3 of 4 collapses the clamped face to a point, which flattens its elements (det F = 0), so it
    cannot converge: state and reactions must be those of step 2.
    """
    domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
    domain.set_time_step(0.1)
    X = domain.mesh.nodes
    f_ext = tip_load(domain.mesh, 0.05 * E_TISSUE)
    left = np.flatnonzero(X[:, 0] < 5.0)
    collapse = X[left].mean(axis=0) - X[left]

    def clamp(step: int, n_steps: int) -> DirichletManager:
        manager = DirichletManager(domain.n_dofs)
        for axis in range(3):
            for node, value in zip(left, collapse[:, axis], strict=True):
                manager.add_constraint(DirichletConstraint([node], (axis,), 0.0 if step < 3 else float(value)))
        return manager

    try:
        result = NonlinearStaticAnalysis(domain).solve(
            dirichlet=clamp, f_ext=f_ext, n_steps=4, nr_tol=1e-10, verbose=False
        )
    except ValueError:
        result = None  # raised after the state was restored
    free = clamp(1, 4).free_dofs
    f = force_from_cauchy(domain.mesh, domain.u, reported_cauchy(domain))
    scale = np.linalg.norm(f_ext)
    assert np.linalg.norm((f - 0.5 * f_ext)[free]) < 1e-7 * scale
    if result is not None:
        assert not result.converged and result.steps_completed == 2
        assert np.linalg.norm(result.reactions[free]) < 1e-7 * scale


@pytest.mark.parametrize("elem_index", [-1, 3])
def test_stress_of_an_element_without_history_raises(elem_index: int) -> None:
    material = viscoelastic()
    material.initialize_history(3)
    material.set_time_step(0.1)
    with pytest.raises(ValueError, match="has no history"):
        material.compute_stress(1.1 * np.eye(3), elem_index=elem_index)


def test_negative_element_index_raises_in_the_update() -> None:
    material = viscoelastic()
    material.initialize_history(3)
    material.set_time_step(0.1)
    with pytest.raises(ValueError, match="negative"):
        material.compute_stress_and_tangent(1.1 * np.eye(3), elem_index=-1)
