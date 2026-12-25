"""
Verification of phase 3 of the region-materials contract
(``.claude/memory/contracts/region_materials.md`` §4, §5 targets 9 and 11): reduced and inverse models.

Expected values come from outside the reduced models:

- one independent body per region, or per retained element, with its own material object;
- the full-order analyses, which a reduced model with a complete basis (unit vectors on the free
  DOFs) must reproduce;
- balances: the internal force that follows from the loads and the inertia;
- a known stress-free shape, from which the scan is generated.

Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import pytest
from test_region_materials_phase2 import (
    BRAIN,
    PRONY_BRAIN,
    PRONY_TUMOR,
    TET10,
    TIME_STEPS,
    TUMOR,
    IndependentBodies,
    add_skin,
    assert_same,
    brain,
    displacement_field,
    elastic_pair,
    evaluate_all,
    make_box,
    make_mesh,
    mixed_pair,
    region_domain,
    relative_error,
    tumor,
    viscoelastic_pair,
)

from psierra.analysis.linear_static import LinearStaticAnalysis
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.boundary.load import GravityLoad
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.shell3_linear import Shell3Linear
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.hyperreduction.contact_ecsw import ContactAwareECSWTrainingMatrix
from psierra.hyperreduction.deim import DEIMForceBasis
from psierra.hyperreduction.deim_model import HyperReducedDEIMModel
from psierra.hyperreduction.dynamic import HyperReducedDynamicSolver
from psierra.hyperreduction.ecsw import ECSWTrainingMatrix, ReducedIntegrationDomain
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.hyperreduction.quasi_static import HyperReducedQuasiStaticSolver
from psierra.inverse.stress_free import StressFreeConfigurationSolver
from psierra.material.base import Material
from psierra.material.viscoelastic import Viscoelastic
from psierra.mesh.volumetric import VolumetricMesh
from psierra.reduction.basis import PODBasis

LOCAL_ELEMENTS = [Tet4Linear, Tet4Corotational, Tet4TotalLagrangian, Tet4UpdatedLagrangian, *TET10]
SHELLS = [Shell3Linear, Shell3Corotational]
ReducedModel = HyperReducedECSWModel | HyperReducedDEIMModel


# =============================================================================
# Set-up
# =============================================================================


def shuffled_box(element: type[Element]) -> VolumetricMesh:
    """Three regions with tags 2, 7 and 40 (one per layer of cubes), elements in random order."""
    base = make_box(cells=(3, 1, 1))
    order = np.random.default_rng(5).permutation(base.n_elements)
    tags = np.array([7, 2, 40])[np.arange(base.n_elements) // 6]
    mesh = make_mesh(base.nodes, base.elements[order], tags[order])
    return mesh.to_quadratic() if element in TET10 else mesh


def three_materials() -> dict[int, Material]:
    """Regions 2 and 40 share one material object."""
    shared = brain()
    return {40: shared, 7: tumor(), 2: shared}


def random_basis(free: np.ndarray, n_dofs: int, r: int = 5) -> PODBasis:
    Phi = np.zeros((n_dofs, r))
    Phi[free] = np.linalg.qr(np.random.default_rng(0).normal(size=(len(free), r)))[0]
    return PODBasis(Phi, np.ones(r), 1.0, float(r))


def complete_basis(free: np.ndarray, n_dofs: int) -> PODBasis:
    """Unit vectors on the free DOFs: the reduced coordinates are the free displacements."""
    r = len(free)
    Phi = np.zeros((n_dofs, r))
    Phi[free, np.arange(r)] = 1.0
    return PODBasis(Phi, np.ones(r), 1.0, float(r))


def n_elements(domain: Domain) -> int:
    if hasattr(domain, "solid_domain"):
        return domain.solid_domain.mesh.n_elements + domain.shell_domain.mesh.n_elements
    return domain.mesh.n_elements


def clamp(mesh: VolumetricMesh, n_dofs: int | None = None, values: float = 0.0) -> DirichletManager:
    """Fixes the face x = 0 (the nodes of ``make_box`` are moved by at most 1.2 mm)."""
    manager = DirichletManager(mesh.n_dofs if n_dofs is None else n_dofs)
    manager.add_constraint(DirichletConstraint(np.flatnonzero(mesh.nodes[:, 0] < 3.0), value=values))
    return manager


def full_model(kind: str, domain: Domain, basis: PODBasis, dirichlet: DirichletManager | None, **kw) -> ReducedModel:
    """A reduced model that samples everything: all elements at weight 1, or all free DOFs."""
    if kind == "ecsw":
        n = n_elements(domain)
        return HyperReducedECSWModel(
            domain, basis, ReducedIntegrationDomain(np.arange(n), np.ones(n), n, 0.0), dirichlet, **kw
        )
    n_free = domain.n_dofs if dirichlet is None else len(dirichlet.free_dofs)
    force_basis = DEIMForceBasis(np.eye(n_free), np.arange(n_free), np.ones(n_free), 1.0, float(n_free))
    return HyperReducedDEIMModel(domain, basis, force_basis, dirichlet, **kw)


def symmetric(K: np.ndarray) -> np.ndarray:
    return 0.5 * (K + K.T)


def snapshot(domain: Domain) -> dict[str, np.ndarray]:
    history = {name: np.array(value) for name, value in domain.get_history_variables().items()}
    return {"u": domain.u.copy(), "v": domain.v.copy(), "a": domain.a.copy()} | history


def assert_identical(now: dict[str, np.ndarray], before: dict[str, np.ndarray]) -> None:
    assert now.keys() == before.keys()
    for name, value in before.items():
        np.testing.assert_array_equal(now[name], value, err_msg=name)


class SingleElements:
    """Oracle of a reduced integration domain: one single-element body per retained element, own material each."""

    def __init__(self, mesh: VolumetricMesh, element: type[Element], materials: dict[int, Material]) -> None:
        self.mesh, self.parts = mesh, []
        for e, conn in enumerate(mesh.elements):
            mat = copy.deepcopy(materials[int(mesh.regions[e])])
            body = SolidDomain(make_mesh(mesh.nodes[conn], np.arange(len(conn))[None]), mat, element(mat))
            self.parts.append((body, (3 * conn[:, None] + np.arange(3)).ravel()))

    def evaluate(self, u: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self.mesh.n_dofs
        f, K = np.zeros(n), np.zeros((n, n))
        for e, w in zip(ids, weights, strict=True):
            body, dofs = self.parts[e]
            body.update_state(u=u[dofs])
            f[dofs] += w * body.assemble_internal_force_vector()
            K[np.ix_(dofs, dofs)] += w * body.assemble_tangent_stiffness_matrix().toarray()
        return f, K

    def advance(self, dt: float) -> None:
        for body, _ in self.parts:
            body.set_time_step(dt)

    def commit(self) -> None:
        for body, _ in self.parts:
            body.commit_state()


# =============================================================================
# Target 9: everything sampled gives the Galerkin projection
# =============================================================================


@pytest.mark.parametrize("kind", ["ecsw", "deim"])
class TestFullSampling:
    @pytest.mark.parametrize("element", LOCAL_ELEMENTS)
    def test_solid(self, kind: str, element: type[Element]) -> None:
        mesh, materials = shuffled_box(element), three_materials()
        domain = region_domain(mesh, element, materials)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        model = full_model(kind, domain, basis, None)
        Phi = basis.basis_matrix
        for u_r in (np.zeros(5), 3.0 * np.array([1.0, -0.5, 0.7, 0.3, -1.0])):
            bodies = IndependentBodies(mesh, element, materials)
            bodies.update_state(Phi @ u_r)
            expected = bodies.evaluate_all(energy=False)
            f, K = model.compute_forces_and_stiffness(u_r)
            assert relative_error(K, symmetric(Phi.T @ expected["K_tan"] @ Phi)) < 1e-12
            if u_r.any():
                assert relative_error(f, Phi.T @ expected["f_int"]) < 1e-12
            else:
                assert np.linalg.norm(f) < 1e-9

    @pytest.mark.parametrize("shell", SHELLS)
    @pytest.mark.parametrize("element", [Tet4Linear, Tet4TotalLagrangian, Tet4UpdatedLagrangian])
    def test_coupled(self, kind: str, element: type[Element], shell: type[Element]) -> None:
        """Solid part from independent bodies; the skin is what the coupled domain adds to its own solid."""
        mesh, materials = shuffled_box(element), three_materials()
        domain = add_skin(region_domain(mesh, element, materials), shell)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        Phi, u_r = basis.basis_matrix, 2.0 * np.array([1.0, -0.5, 0.7, 0.3, -1.0])
        u, n = Phi @ u_r, mesh.n_dofs
        domain.update_state(u=u)
        bodies = IndependentBodies(mesh, element, materials)
        bodies.update_state(u[:n])
        solid = bodies.evaluate_all(energy=False)
        f, K = domain.assemble_internal_force_vector(), domain.assemble_tangent_stiffness_matrix().toarray()
        domain.solid_domain.update_state(u=u[:n])
        f[:n] += solid["f_int"] - domain.solid_domain.assemble_internal_force_vector()
        K[:n, :n] += solid["K_tan"] - domain.solid_domain.assemble_tangent_stiffness_matrix().toarray()

        f_r, K_r = full_model(kind, domain, basis, None).compute_forces_and_stiffness(u_r)
        assert relative_error(f_r, Phi.T @ f) < 1e-12
        assert relative_error(K_r, symmetric(Phi.T @ K @ Phi)) < 1e-12

    def test_supports(self, kind: str) -> None:
        mesh = make_box()
        domain, dirichlet = region_domain(mesh, Tet4TotalLagrangian, elastic_pair()), clamp(mesh)
        basis = random_basis(dirichlet.free_dofs, domain.n_dofs)
        u_r = np.array([2.0, -1.0, 1.5, 0.5, -2.0])
        f, K = full_model(kind, domain, basis, dirichlet).compute_forces_and_stiffness(u_r)
        bodies = IndependentBodies(mesh, Tet4TotalLagrangian, elastic_pair())
        bodies.update_state(basis.basis_matrix @ u_r)
        expected, Phi = bodies.evaluate_all(energy=False), basis.basis_matrix
        assert relative_error(f, Phi.T @ expected["f_int"]) < 1e-12
        assert relative_error(K, symmetric(Phi.T @ expected["K_tan"] @ Phi)) < 1e-12


class TestPartialSampling:
    @pytest.mark.parametrize("pair", ["elastic", "viscoelastic"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet10TotalLagrangian])
    def test_ecsw_weights_each_element_with_its_own_material(self, element: type[Element], pair: str) -> None:
        mesh, materials = shuffled_box(element), three_materials()
        if pair == "viscoelastic":
            shared = Viscoelastic(materials[2], PRONY_BRAIN)
            materials = {2: shared, 7: Viscoelastic(materials[7], PRONY_TUMOR), 40: shared}
        domain = region_domain(mesh, element, materials)
        rng = np.random.default_rng(8)
        ids = np.concatenate([rng.permutation(np.flatnonzero(mesh.regions == tag))[:3] for tag in (7, 40, 2)])
        ids, weights = rng.permutation(ids), rng.uniform(0.5, 4.0, 9)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        oracle, Phi = SingleElements(mesh, element, materials), basis.basis_matrix
        model = HyperReducedECSWModel(domain, basis, ReducedIntegrationDomain(ids, weights, mesh.n_elements, 0.0))
        for n, dt in enumerate(TIME_STEPS[:3], start=1):
            u_r = n * np.array([1.0, -0.5, 0.7, 0.3, -1.0])
            model.set_time_step(dt)
            oracle.advance(dt)
            f, K = model.compute_forces_and_stiffness(u_r)
            f_full, K_full = oracle.evaluate(Phi @ u_r, ids, weights)
            assert relative_error(f, Phi.T @ f_full) < 1e-12
            assert relative_error(K, symmetric(Phi.T @ K_full @ Phi)) < 1e-12
            model.commit_state()
            oracle.commit()

    def test_one_batch_per_region(self) -> None:
        mesh = shuffled_box(Tet4TotalLagrangian)
        domain = region_domain(mesh, Tet4TotalLagrangian, three_materials())
        ids = np.arange(0, mesh.n_elements, 2)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        rid = ReducedIntegrationDomain(ids, np.ones(len(ids)), mesh.n_elements, 0.0)
        model = HyperReducedECSWModel(domain, basis, rid)
        assert model._loop_elements == []
        assert len(model._batches) == len(np.unique(mesh.regions[ids])) == 3
        for batch in model._batches:
            (tag,) = np.unique(mesh.regions[batch.elem_indices])
            assert batch.form.material is domain.materials[tag]
        np.testing.assert_array_equal(np.sort(np.concatenate([b.elem_indices for b in model._batches])), ids)

    def test_deim_samples_the_force_of_both_regions(self) -> None:
        """Interpolation is exact for a force in the span of the force basis, whatever few DOFs are sampled."""
        mesh = shuffled_box(Tet4TotalLagrangian)
        domain = region_domain(mesh, Tet4TotalLagrangian, three_materials())
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        Phi, U_r = basis.basis_matrix, 2.0 * np.random.default_rng(4).normal(size=(5, 5))
        bodies, F = IndependentBodies(mesh, Tet4TotalLagrangian, three_materials()), []
        for u_r in U_r:
            bodies.update_state(Phi @ u_r)
            F.append(bodies.internal_force())
        Psi = np.linalg.qr(np.column_stack(F))[0]
        rows = np.linalg.svd(Psi)[0][:, :5]
        points: list[int] = []
        for j in range(5):  # greedy selection, written out so that it does not use the library
            r = rows[:, j] - (rows[:, :j] @ np.linalg.solve(rows[points, :j], rows[points, j]) if j else 0.0)
            points.append(int(np.argmax(np.abs(r))))
        model = HyperReducedDEIMModel(domain, basis, DEIMForceBasis(Psi, np.array(points), np.ones(5), 1.0, 5.0))
        assert model.n_sampled_elements < mesh.n_elements
        for u_r, f in zip(U_r, F, strict=True):
            assert relative_error(model.compute_forces_and_stiffness(u_r)[0], Phi.T @ f) < 1e-10


# =============================================================================
# Training matrices
# =============================================================================


class TestTraining:
    @staticmethod
    def region_sums(
        mesh: VolumetricMesh, element: type[Element], materials: dict[int, Material], Phi: np.ndarray, U: np.ndarray
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Per region: Phi^T f_int for each snapshot, and the upper triangle of Phi^T K_0 Phi."""
        result = {}
        for tag, (body, _, dofs) in zip(materials, IndependentBodies(mesh, element, materials).parts, strict=True):
            K = Phi[dofs].T @ body.assemble_tangent_stiffness_matrix().toarray() @ Phi[dofs]
            forces = []
            for u in U.T:
                body.update_state(u=u[dofs])
                forces.append(Phi[dofs].T @ body.assemble_internal_force_vector())
            result[tag] = np.concatenate(forces), K[np.triu_indices(len(K))]
        return result

    @pytest.mark.parametrize("joint", [False, True], ids=["ecsw", "joint"])
    @pytest.mark.parametrize("element", [Tet4Linear, Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet10TotalLagrangian])
    def test_columns_of_each_region(self, element: type[Element], joint: bool) -> None:
        mesh, materials = shuffled_box(element), three_materials()
        domain = region_domain(mesh, element, materials)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        Phi = basis.basis_matrix
        U = Phi @ (2.0 * np.random.default_rng(6).normal(size=(5, 3)))
        weight = 0.4
        if joint:
            A, b, info = ContactAwareECSWTrainingMatrix.build_joint(
                domain, basis, U, include_stiffness=True, stiffness_weight=weight
            )
            assert info["n_vol_rows"] == 15 and info["n_contact_rows"] == 0
        else:
            A, b = ECSWTrainingMatrix.build(domain, basis, U, include_stiffness=True, stiffness_weight=weight)
        assert A.shape == (3 * 5 + 15, mesh.n_elements)
        np.testing.assert_array_equal(b, A.sum(axis=1))
        expected = self.region_sums(mesh, element, materials, Phi, U)
        # The stiffness block has its own scale: `weight` times the RMS entry of the force block
        rms_ratio = np.sqrt(np.mean(A[15:] ** 2) / np.mean(A[:15] ** 2))
        assert rms_ratio == pytest.approx(weight, rel=1e-10)
        scale = np.linalg.norm(b[15:]) / np.linalg.norm(sum(K for _, K in expected.values()))
        for tag, (forces, K0) in expected.items():
            columns = A[:, mesh.regions == tag].sum(axis=1)
            assert relative_error(columns[:15], forces) < 1e-12
            assert relative_error(columns[15:], scale * K0) < 1e-10

    @pytest.mark.parametrize("shell", SHELLS)
    def test_coupled(self, shell: type[Element]) -> None:
        mesh, materials = shuffled_box(Tet4TotalLagrangian), three_materials()
        domain = add_skin(region_domain(mesh, Tet4TotalLagrangian, materials), shell)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        Phi = basis.basis_matrix
        U = Phi @ np.random.default_rng(6).normal(size=(5, 2))
        A, b = ECSWTrainingMatrix.build(domain, basis, U)
        expected = self.region_sums(mesh, Tet4TotalLagrangian, materials, Phi[: mesh.n_dofs], U[: mesh.n_dofs])
        solid = A[:, : mesh.n_elements]
        for tag, (forces, _) in expected.items():
            assert relative_error(solid[:, mesh.regions == tag].sum(axis=1), forces) < 1e-12
        for k, u in enumerate(U.T):
            domain.update_state(u=u)
            assert relative_error(b[5 * k : 5 * k + 5], Phi.T @ domain.assemble_internal_force_vector()) < 1e-12

    def test_joint_contact_rows(self) -> None:
        """The contact rows do not depend on the material: their sum is alpha_c Phi^T f_c."""
        mesh = shuffled_box(Tet4TotalLagrangian)
        domain = region_domain(mesh, Tet4TotalLagrangian, three_materials())
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        U = basis.basis_matrix @ np.random.default_rng(6).normal(size=(5, 2))
        f_c = np.zeros((domain.n_dofs, 2))
        f_c[3 * np.flatnonzero(mesh.nodes[:, 2] > 7.0) + 2] = -50.0
        A, _, info = ContactAwareECSWTrainingMatrix.build_joint(domain, basis, U, contact_forces=f_c, alpha_c=3.0)
        A_plain, _ = ECSWTrainingMatrix.build(domain, basis, U)
        np.testing.assert_allclose(A[:10], A_plain, rtol=1e-12)
        expected = 3.0 * (basis.basis_matrix.T @ f_c).T.ravel()
        assert info["n_contact_rows"] == 10
        assert relative_error(A[10:].sum(axis=1), expected) < 1e-12

    @pytest.mark.parametrize("joint", [False, True], ids=["ecsw", "joint"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet10TotalLagrangian])
    def test_viscoelastic_region_is_trained_with_its_instantaneous_response(
        self, element: type[Element], joint: bool
    ) -> None:
        """Known limit: only before a time step has been set, afterwards ValueError."""
        mesh = make_box(element, cells=(2, 1, 1))
        domains = [region_domain(mesh, element, pair()) for pair in (mixed_pair, elastic_pair)]
        basis = random_basis(np.arange(mesh.n_dofs), mesh.n_dofs)
        U = basis.basis_matrix @ np.random.default_rng(6).normal(size=(5, 2))
        build = ContactAwareECSWTrainingMatrix.build_joint if joint else ECSWTrainingMatrix.build
        before = snapshot(domains[0])
        A, elastic = (build(domain, basis, U, include_stiffness=True)[0] for domain in domains)
        assert relative_error(A, elastic) < 1e-12
        assert_identical(snapshot(domains[0]), before)
        domains[0].set_time_step(0.01)
        with pytest.raises(ValueError):
            build(domains[0], basis, U)


# =============================================================================
# Elements that are not local
# =============================================================================


class TestFbarIsRefused:
    MATCH = "Tet4Fbar cannot be hyper-reduced"

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    @pytest.mark.parametrize("regions", [False, True], ids=["one", "regions"])
    def test_all_four(self, regions: bool, coupled: bool) -> None:
        mesh = make_box()
        materials = elastic_pair() if regions else brain()
        element = {t: Tet4Fbar(m) for t, m in materials.items()} if regions else Tet4Fbar(materials)
        domain = SolidDomain(mesh, materials, element)
        if coupled:
            domain = add_skin(domain)
        basis = random_basis(np.arange(domain.n_dofs), domain.n_dofs)
        U = 1e-3 * basis.basis_matrix
        with pytest.raises(ValueError, match=self.MATCH):
            ECSWTrainingMatrix.build(domain, basis, U)
        with pytest.raises(ValueError, match="supports SolidDomain only" if coupled else self.MATCH):
            ContactAwareECSWTrainingMatrix.build_joint(domain, basis, U)
        for kind in ("ecsw", "deim"):
            with pytest.raises(ValueError, match=self.MATCH):
                full_model(kind, domain, basis, None)

    @pytest.mark.parametrize("element", [*LOCAL_ELEMENTS, Tet4Fbar])
    def test_is_local(self, element: type[Element]) -> None:
        """Local means that the assembled force is the sum of the forces of the elements taken alone."""
        mesh, materials = make_box(element, cells=(2, 1, 1)), elastic_pair()
        domain, u = region_domain(mesh, element, materials), displacement_field(mesh.nodes)
        domain.update_state(u=u)
        everything = np.arange(mesh.n_elements)
        alone, _ = SingleElements(mesh, element, materials).evaluate(u, everything, np.ones(mesh.n_elements))
        difference = relative_error(alone, domain.assemble_internal_force_vector())
        assert domain.element_at(0).is_local == (difference < 1e-12)
        assert difference < 1e-12 or difference > 1e-2


def test_shell_element_at() -> None:
    shell = add_skin(SolidDomain(make_box(), mat := brain(), Tet4TotalLagrangian(mat))).shell_domain
    last = shell.mesh.n_elements - 1
    assert shell.element_at(0) is shell.element and shell.element_at(last) is shell.element
    for bad in (-1, last + 1):
        with pytest.raises(IndexError):
            shell.element_at(bad)


# =============================================================================
# Materials with history: a complete basis reproduces the full-order analyses
# =============================================================================


class Viscous:
    """Clamped box with two regions under a transverse body force that bends it by some millimetres."""

    def __init__(self, element: type[Element], pair: Callable[[], dict[int, Material]], coupled: bool = False) -> None:
        self.mesh = make_box(element, cells=(2, 1, 1))
        self.domain: Domain = region_domain(self.mesh, element, pair())
        if coupled:
            self.domain = add_skin(self.domain)
        self.dirichlet = clamp(self.mesh, self.domain.n_dofs)
        self.free = self.dirichlet.free_dofs
        M = self.domain.assemble_mass_matrix()
        acceleration = np.zeros(self.domain.n_dofs)
        acceleration[: self.mesh.n_dofs] = np.tile([3000.0, 0.0, -9810.0], self.mesh.n_nodes)
        self.f_ext = M @ acceleration

    def model(self, kind: str, damping: RayleighDamping | None = None) -> ReducedModel:
        basis = complete_basis(self.free, self.domain.n_dofs)
        return full_model(kind, self.domain, basis, self.dirichlet, damping=damping, f_ext_base=self.f_ext)

    def run_full(self, dt: float, n: int, rho: float, damping: RayleighDamping | None = None) -> None:
        result = NonlinearDynamicAnalysis(self.domain, damping=damping, spectral_radius=rho).solve(
            self.dirichlet, self.f_ext, dt, n, nr_tol=1e-10, verbose=False
        )
        assert result.converged and result.steps_completed == n

    def solver(self, model: ReducedModel, dt: float, rho: float) -> HyperReducedDynamicSolver:
        return HyperReducedDynamicSolver(model, dt, rho, nr_max_iter=30, nr_tol=1e-10)

    def run_reduced(self, model: ReducedModel, dt: float, n: int, rho: float) -> HyperReducedDynamicSolver:
        solver = self.solver(model, dt, rho)
        for _ in range(n):
            solver.step()
        assert solver.unconverged_steps == 0
        return solver

    def assert_reproduces(self, solver: HyperReducedDynamicSolver, reference: Viscous, tol: float) -> None:
        free = self.free
        assert np.abs(reference.domain.u[: self.mesh.n_dofs]).max() > 0.5  # mm: finite strain
        assert relative_error(solver.u_r, reference.domain.u[free]) < tol
        assert relative_error(solver.v_r, reference.domain.v[free]) < tol
        assert relative_error(solver.a_r, reference.domain.a[free]) < tol
        expected = reference.domain.get_history_variables()
        actual = self.domain.get_history_variables()
        assert actual.keys() == expected.keys() and expected
        for name, value in expected.items():
            assert np.linalg.norm(value) > 0.0
            assert relative_error(actual[name], value) < tol, name


DT, N_STEPS = 0.01, 8
RATES = [0.0, 0.5, 0.8, 1.0]
# Residual tolerance 1e-10 of the load; the acceleration is a0 = 1/(beta dt^2) times more sensitive than u
TRAJECTORY_TOL = 1e-6


@pytest.mark.parametrize("kind", ["ecsw", "deim"])
class TestReducedDynamics:
    @pytest.mark.parametrize("rho", RATES)
    def test_equals_full_order(self, kind: str, rho: float) -> None:
        full, reduced = (Viscous(Tet4TotalLagrangian, mixed_pair) for _ in range(2))
        full.run_full(DT, N_STEPS, rho)
        reduced.assert_reproduces(reduced.run_reduced(reduced.model(kind), DT, N_STEPS, rho), full, TRAJECTORY_TOL)

    @pytest.mark.parametrize("rho", [0.0, 1.0])
    def test_one_material(self, kind: str, rho: float) -> None:
        """A single viscoelastic material: the time handling of the solver without any region logic."""
        cases = []
        for _ in range(2):
            case = Viscous(Tet4TotalLagrangian, viscoelastic_pair)
            mat = Viscoelastic(brain(), PRONY_BRAIN)
            case.domain = SolidDomain(case.mesh, mat, Tet4TotalLagrangian(mat))
            cases.append(case)
        full, reduced = cases
        full.run_full(DT, N_STEPS, rho)
        reduced.assert_reproduces(reduced.run_reduced(reduced.model(kind), DT, N_STEPS, rho), full, TRAJECTORY_TOL)

    @pytest.mark.parametrize(
        ("element", "pair", "coupled"),
        [
            (Tet4UpdatedLagrangian, viscoelastic_pair, False),
            (Tet10TotalLagrangian, viscoelastic_pair, False),
            (Tet4TotalLagrangian, viscoelastic_pair, True),
        ],
        ids=["UL", "Tet10", "coupled"],
    )
    def test_other_elements(
        self, kind: str, element: type[Element], pair: Callable[[], dict[int, Material]], coupled: bool
    ) -> None:
        full, reduced = (Viscous(element, pair, coupled) for _ in range(2))
        full.run_full(DT, 4, 0.8)
        reduced.assert_reproduces(reduced.run_reduced(reduced.model(kind), DT, 4, 0.8), full, TRAJECTORY_TOL)

    @pytest.mark.parametrize("keep_history", [False, True], ids=["reset", "keep"])
    def test_on_a_used_domain_with_damping(self, kind: str, keep_history: bool) -> None:
        """
        Both cases have run before with another dt > 0. ``keep``: at rest at u = 0, but still relaxing.
        """
        damping = RayleighDamping(2.0, 0.01)
        cases = [Viscous(Tet4TotalLagrangian, viscoelastic_pair) for _ in range(2)]
        for case in cases:
            case.run_full(0.05, 3, 0.8)
            if keep_history:
                zero = np.zeros(case.domain.n_dofs)
                case.domain.update_state(u=zero, v=zero, a=zero)
            else:
                case.domain.reset_state()
        full, reduced = cases
        full.run_full(DT, N_STEPS, 0.8, damping)
        model = reduced.model(kind, damping)
        reduced.assert_reproduces(reduced.run_reduced(model, DT, N_STEPS, 0.8), full, TRAJECTORY_TOL)

    @pytest.mark.parametrize("dt", [None, 0.0, 0.2])
    def test_linear_operators_are_instantaneous(self, kind: str, dt: float | None) -> None:
        """K_r_0, C_r and the linear force of prescribed values equal those of the elastic materials (Prony g_0 = 1)."""
        case, elastic = Viscous(Tet4TotalLagrangian, viscoelastic_pair), Viscous(Tet4TotalLagrangian, elastic_pair)
        if dt is not None:
            case.domain.set_time_step(dt)
        dirichlet = clamp(case.mesh, values=0.3)
        free, fixed = dirichlet.free_dofs, dirichlet.prescribed_dofs
        assert np.all(dirichlet.prescribed_values == 0.3)
        damping = RayleighDamping(2.0, 0.01)
        basis = random_basis(free, case.domain.n_dofs)
        model = full_model(kind, case.domain, basis, dirichlet, damping=damping, f_ext_base=case.f_ext)
        K, M = (
            A.toarray() for A in (elastic.domain.assemble_stiffness_matrix(), elastic.domain.assemble_mass_matrix())
        )
        Phi = basis.basis_matrix
        assert relative_error(model.K_r_0, Phi.T @ K @ Phi) < 1e-12
        assert relative_error(model.C_r, Phi.T @ (2.0 * M + 0.01 * K) @ Phi) < 1e-12
        assert relative_error(model.f_r_base, Phi[free].T @ case.f_ext[free]) < 1e-12
        prescribed = -K[np.ix_(free, fixed)] @ np.full(len(fixed), 0.3)
        assert relative_error(model.f_r_prescribed, Phi[free].T @ prescribed) < 1e-12
        assert [mat.dt for mat in case.domain.history_materials] == [dt, dt]

    def test_reading_energies_changes_nothing(self, kind: str) -> None:
        """
        For rho = 0 (alpha_m = -1, alpha_f = 0) the balance is M (2 a_{n+1} - a_n) + f_int(u_{n+1}) = f,
        which gives f_int and the estimate u . f_int / 2 without the model.
        """
        quiet, read = (Viscous(Tet4TotalLagrangian, viscoelastic_pair) for _ in range(2))
        reference = quiet.run_reduced(quiet.model(kind), DT, N_STEPS, 0.0)
        solver = read.solver(model := read.model(kind), DT, 0.0)
        for _ in range(N_STEPS):
            solver.get_stats()
            a_old = solver.a_r.copy()
            solver.step()
            before, dt = snapshot(read.domain), [m.dt for m in read.domain.history_materials]
            read.domain.update_state(u=model.reconstruct_displacement(solver.u_r))
            stress = read.domain.compute_element_stresses()
            f_int = model.f_r_base - model.M_r @ (2.0 * solver.a_r - a_old)
            for energy in (solver.compute_strain_energy(), solver.get_stats().strain_energy):
                assert energy == pytest.approx(0.5 * solver.u_r @ f_int, rel=1e-7)
            solver.compute_total_energy()
            history = {k: v for k, v in snapshot(read.domain).items() if k not in "uva"}
            assert_identical(history, {k: v for k, v in before.items() if k not in "uva"})
            assert [m.dt for m in read.domain.history_materials] == dt
            assert_same(read.domain.compute_element_stresses(), stress)
        assert relative_error(solver.u_r, reference.u_r) < 1e-12
        assert relative_error(solver.v_r, reference.v_r) < 1e-12

    def test_reset_repeats_the_run(self, kind: str) -> None:
        case = Viscous(Tet4TotalLagrangian, viscoelastic_pair)
        model = case.model(kind, RayleighDamping(2.0, 0.01))
        solver = case.solver(model, DT, 0.8)
        runs = []
        for attempt in range(3):
            if attempt == 1:
                solver.reset_state()
            elif attempt == 2:
                model.reset_state()
                solver = case.solver(model, DT, 0.8)
            for _ in range(5):
                solver.step()
            runs.append([solver.u_r.copy(), solver.v_r.copy(), *case.domain.get_history_variables().values()])
        for run in runs[1:]:
            for actual, expected in zip(run, runs[0], strict=True):
                np.testing.assert_array_equal(actual, expected)

    def test_has_material_history(self, kind: str) -> None:
        for pair, expected in ((elastic_pair, False), (mixed_pair, True), (viscoelastic_pair, True)):
            assert Viscous(Tet4TotalLagrangian, pair).model(kind).has_material_history is expected


@pytest.mark.parametrize("kind", ["ecsw", "deim"])
class TestReducedQuasiStatics:
    @pytest.mark.parametrize(
        ("element", "pair"),
        [(Tet4TotalLagrangian, mixed_pair), (Tet10TotalLagrangian, viscoelastic_pair)],
        ids=["Tet4", "Tet10"],
    )
    @pytest.mark.parametrize("read", [False, True], ids=["quiet", "read"])
    def test_equals_full_order(
        self, kind: str, element: type[Element], pair: Callable[[], dict[int, Material]], read: bool
    ) -> None:
        full, reduced = (Viscous(element, pair) for _ in range(2))
        result = QuasiStaticAnalysis(full.domain).solve(
            full.dirichlet, full.f_ext, time_steps=TIME_STEPS, nr_tol=1e-10, verbose=False
        )
        assert result.converged
        solver = HyperReducedQuasiStaticSolver(reduced.model(kind), max_iter=30, tol=1e-10)
        for dt in TIME_STEPS:
            solver.step(dt)
            if read:  # equilibrium: f_int = f_ext, so the estimate is u . f_ext / 2
                energy = solver.get_stats().strain_energy
                assert energy == pytest.approx(0.5 * solver.u_r @ full.f_ext[full.free], rel=1e-8)
        assert np.abs(full.domain.u).max() > 0.5
        assert relative_error(solver.u_r, result.displacement[full.free]) < 1e-8
        actual = reduced.domain.get_history_variables()
        for name, value in full.domain.get_history_variables().items():
            assert relative_error(actual[name], value) < 1e-8, name

    def test_reset_repeats_the_run(self, kind: str) -> None:
        case = Viscous(Tet4TotalLagrangian, viscoelastic_pair)
        solver = HyperReducedQuasiStaticSolver(case.model(kind), max_iter=30, tol=1e-10)
        first = solver.solve(time_steps=TIME_STEPS).copy()
        solver.reset_state()
        np.testing.assert_array_equal(solver.solve(time_steps=TIME_STEPS), first)


# =============================================================================
# SolidDomain.copy
# =============================================================================


def copy_case(name: str) -> SolidDomain:
    mesh = make_box()
    mat = brain()
    if name == "one material":
        return SolidDomain(make_mesh(mesh.nodes, mesh.elements), mat, Tet4TotalLagrangian(mat))
    if name == "one tag":
        return region_domain(make_mesh(mesh.nodes, mesh.elements, np.full(mesh.n_elements, 9)), Tet4Fbar, {9: mat})
    if name == "single on tagged":
        return SolidDomain(mesh, mat, Tet4Fbar(mat))
    if name == "shared":
        tagged = shuffled_box(Tet4TotalLagrangian)
        return region_domain(tagged, Tet4TotalLagrangian, three_materials())
    if name == "shared viscoelastic":
        shared = Viscoelastic(mat, PRONY_BRAIN)
        return region_domain(mesh, Tet4UpdatedLagrangian, {BRAIN: shared, TUMOR: shared})
    if name == "viscoelastic":
        return region_domain(mesh, Tet4TotalLagrangian, viscoelastic_pair())
    if name == "viscoelastic F-bar":
        return region_domain(mesh, Tet4Fbar, mixed_pair())
    return region_domain(make_box(Tet10TotalLagrangian, (2, 1, 1)), Tet10TotalLagrangian, mixed_pair())


COPY_CASES = [
    "one material",
    "one tag",
    "single on tagged",
    "shared",
    "shared viscoelastic",
    "viscoelastic",
    "viscoelastic F-bar",
    "viscoelastic Tet10",
]


@pytest.mark.parametrize("name", COPY_CASES)
class TestCopy:
    def test_same_structure_and_values(self, name: str) -> None:
        domain = copy_case(name)
        clone = domain.copy()
        assert clone.mesh is not domain.mesh and not np.shares_memory(clone.mesh.nodes, domain.mesh.nodes)
        np.testing.assert_array_equal(clone.mesh.regions, domain.mesh.regions)
        assert clone.materials.keys() == domain.materials.keys()
        for tag, mat in domain.materials.items():
            assert type(clone.materials[tag]) is type(mat) and clone.materials[tag] is not mat
            for other, other_mat in domain.materials.items():
                assert (clone.materials[tag] is clone.materials[other]) == (mat is other_mat)
        for e in range(domain.mesh.n_elements):
            ours, theirs = clone.element_at(e), domain.element_at(e)
            assert type(ours) is type(theirs) and ours is not theirs
            assert ours.material is clone.materials[int(clone.mesh.regions[e])]
            assert theirs.material is domain.materials[int(domain.mesh.regions[e])]
        assert clone.get_history_variables().keys() == domain.get_history_variables().keys()
        u = displacement_field(domain.mesh.nodes)
        for d in (domain, clone):
            d.update_state(u=u)
        energy = not domain.has_material_history  # a viscoelastic material has none
        assert_same(evaluate_all(clone, energy), evaluate_all(domain, energy))

    def test_starts_at_rest_and_is_independent(self, name: str) -> None:
        domain, fresh = copy_case(name), copy_case(name)
        u = displacement_field(domain.mesh.nodes)
        domain.update_state(u=u, v=2.0 * u, a=3.0 * u)
        domain.set_time_step(0.1)
        domain.assemble_internal_force_vector()
        domain.commit_state()
        before, nodes = snapshot(domain), domain.mesh.nodes.copy()
        response = domain.assemble_internal_force_vector()
        domain.revert_state()

        clone = domain.copy()
        assert_identical(snapshot(clone), snapshot(fresh))  # at rest, no history
        assert [m.dt for m in clone.history_materials] == [0.1] * len(clone.history_materials)

        # Use the copy with another geometry, time step and displacement
        clone.mesh.nodes = 1.5 * clone.mesh.nodes
        clone.set_time_step(0.02)
        clone.update_state(u=0.5 * u)
        clone.assemble_internal_force_vector()
        clone.commit_state()
        fresh.mesh.nodes = 1.5 * nodes
        fresh.set_time_step(0.02)
        fresh.update_state(u=0.5 * u)
        f = fresh.assemble_internal_force_vector()
        fresh.commit_state()
        clone.revert_state()
        assert relative_error(clone.assemble_internal_force_vector(), fresh.assemble_internal_force_vector()) < 1e-12
        assert np.linalg.norm(f) > 0.0

        assert_identical(snapshot(domain), before)
        np.testing.assert_array_equal(domain.mesh.nodes, nodes)
        assert [m.dt for m in domain.history_materials] == [0.1] * len(domain.history_materials)
        np.testing.assert_array_equal(domain.assemble_internal_force_vector(), response)


# =============================================================================
# Target 11: stress-free configuration
# =============================================================================


GRAVITY = GravityLoad((0.0, 0.0, -4000.0))
SCAN_TOL = 1e-6  # mm
# Residual / largest force. At 1e-10 the line search of the forward Newton solve reaches the round-off of the
# energy and stalls; 1e-8 is a force error of about 2e-4 uN, or 2e-7 mm for these boxes (about 1e3 uN/mm).
STATIC_TOL = 1e-8


def forward(domain: SolidDomain, dirichlet: DirichletManager, analysis: str) -> np.ndarray:
    """Deformed nodes under gravity."""
    f = GRAVITY.compute_force_vector(mass_matrix=domain.assemble_mass_matrix())
    if analysis == "linear":
        result = LinearStaticAnalysis(domain).solve(dirichlet=dirichlet, f_ext=f, verbose=False)
    else:
        result = NonlinearStaticAnalysis(domain).solve(
            dirichlet=dirichlet, f_ext=f, n_steps=2, nr_iterations=30, nr_tol=STATIC_TOL, verbose=False
        )
        assert result.converged
    return domain.mesh.nodes + result.displacement.reshape(-1, 3)


def recover(domain: SolidDomain, dirichlet: DirichletManager, analysis: str, scan: np.ndarray) -> np.ndarray:
    settings = {"n_steps": 2, "nr_iterations": 30, "nr_tol": STATIC_TOL} if analysis == "nonlinear" else None
    result = StressFreeConfigurationSolver(
        domain,
        GRAVITY,
        dirichlet,
        relaxation_factor=1.0,
        tolerance=SCAN_TOL,
        max_iterations=60,
        analysis_type=analysis,
        nonlinear_kwargs=settings,
    ).solve(scan)
    assert result.converged
    return result.reference_nodes


@pytest.mark.parametrize(
    ("analysis", "element"),
    [("linear", Tet4Linear), ("nonlinear", Tet4TotalLagrangian), ("nonlinear", Tet4Fbar)],
    ids=["linear", "nonlinear", "nonlinear-fbar"],
)
class TestStressFree:
    def test_recovers_the_known_shape(self, analysis: str, element: type[Element]) -> None:
        true_shape = make_box(element, (2, 1, 1))
        dirichlet, X = clamp(true_shape), true_shape.nodes.copy()
        scan = forward(region_domain(true_shape, element, elastic_pair()), dirichlet, analysis)
        assert np.abs(scan - X).max() > 0.2  # mm

        scan_mesh = make_mesh(scan, true_shape.elements, true_shape.regions)
        recovered = recover(region_domain(scan_mesh, element, elastic_pair()), dirichlet, analysis, scan)
        # The fixed point contracts, so an error of SCAN_TOL in the scan is a few SCAN_TOL in the shape
        assert np.abs(recovered - X).max() < 10.0 * SCAN_TOL
        again = make_mesh(recovered, true_shape.elements, true_shape.regions)
        predicted = forward(region_domain(again, element, elastic_pair()), dirichlet, analysis)
        assert np.abs(predicted - scan).max() < 2.0 * SCAN_TOL

        # Every region counts: with either material everywhere the shape is another one
        for mat in (brain(), tumor()):
            homogeneous = recover(SolidDomain(scan_mesh, mat, element(mat)), dirichlet, analysis, scan)
            assert np.abs(homogeneous - X).max() > 1e3 * SCAN_TOL

    def test_caller_is_untouched(self, analysis: str, element: type[Element]) -> None:
        mesh = make_box(element, (2, 1, 1))
        pair = elastic_pair() if element is Tet4Linear else viscoelastic_pair()
        domain, dirichlet = region_domain(mesh, element, pair), clamp(mesh)
        u = displacement_field(mesh.nodes, 0.02)
        domain.update_state(u=u, v=u, a=u)
        domain.set_time_step(0.1)
        domain.assemble_internal_force_vector()
        domain.commit_state()
        before, nodes = snapshot(domain), mesh.nodes.copy()
        elements = [domain.element_at(e) for e in range(mesh.n_elements)]
        states = [{k: id(v) for k, v in vars(e).items()} for e in elements]
        parameters = {tag: copy.deepcopy(vars(mat.parameters)) for tag, mat in pair.items()}

        recovered = recover(domain, dirichlet, analysis, nodes)
        assert np.abs(recovered - nodes).max() > 0.1

        assert domain.mesh is mesh
        np.testing.assert_array_equal(mesh.nodes, nodes)
        assert_identical(snapshot(domain), before)
        assert [m.dt for m in domain.history_materials] == [0.1] * len(domain.history_materials)
        for tag, mat in pair.items():
            assert domain.materials[tag] is mat
            assert vars(mat.parameters) == parameters[tag]
        for e, elem in enumerate(elements):
            assert domain.element_at(e) is elem
            assert elem.material is pair[int(mesh.regions[e])]
            assert {k: id(v) for k, v in vars(elem).items()} == states[e]


def test_stress_free_with_relaxing_regions() -> None:
    """
    With a time step on the materials each load step relaxes over dt, and every forward solve starts
    without history: the shape is the one whose own forward solve, on a new domain, gives the scan.
    """
    shape, X = make_box(cells=(2, 1, 1)), make_box(cells=(2, 1, 1)).nodes
    dirichlet = clamp(shape)

    def relaxing(nodes: np.ndarray) -> SolidDomain:
        mesh = make_mesh(nodes, shape.elements, shape.regions)
        domain = region_domain(mesh, Tet4TotalLagrangian, viscoelastic_pair())
        domain.set_time_step(0.1)
        return domain

    scan = forward(relaxing(X), dirichlet, "nonlinear")
    elastic = forward(region_domain(shape, Tet4TotalLagrangian, elastic_pair()), dirichlet, "nonlinear")
    assert np.abs(scan - elastic).max() > 1e4 * SCAN_TOL
    recovered = recover(relaxing(scan), dirichlet, "nonlinear", scan)
    assert np.abs(recovered - X).max() < 10.0 * SCAN_TOL
