"""
Batched assembly of ``SolidDomain`` (contract ``batched_assembly.md``, phase 1).

The reference is always the single-element kernel, evaluated and assembled by a loop written here,
or a finite difference or closed form; never the batched code. Units: mm-g-s (stress in Pa).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_region_materials_phase2 import displacement_field, kuhn_grid, make_box, make_mesh

import psierra.domain.solid as solid_module
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.material.base import Material
from psierra.material.hgo import HGO
from psierra.material.hookean import Hookean
from psierra.material.mooney_rivlin import MooneyRivlin
from psierra.material.neohookean import NeoHookean
from psierra.material.ogden import Ogden
from psierra.material.parameters import (
    HGOParameters,
    IsotropicElasticParameters,
    MooneyRivlinParameters,
    OgdenParameters,
    YeohParameters,
)
from psierra.material.viscoelastic import Viscoelastic
from psierra.material.yeoh import Yeoh
from psierra.mesh.volumetric import VolumetricMesh

RTOL = 1e-11
RHO = 1040e-6  # g/mm^3
BLOCK = 1024  # contract §3.2
PRONY = ((0.3, 0.05), (0.2, 0.4))


def isotropic(E: float = 3000.0, nu: float = 0.45, rho: float = RHO) -> IsotropicElasticParameters:
    parameters = IsotropicElasticParameters()
    parameters.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=rho)
    return parameters


def hgo() -> HGO:
    parameters = HGOParameters()
    parameters.set_from_constants(
        c=900.0,
        k1=600.0,
        k2=0.8,
        kappa=0.1,
        fiber_directions=[[0.8, 0.6, 0.0], [0.0, 0.6, 0.8]],
        bulk_modulus=2.0e4,
        mass_density=RHO,
    )
    return HGO(parameters)


MATERIALS: dict[str, Callable[[], Material]] = {
    "neo-hookean": lambda: NeoHookean(isotropic()),
    "hookean": lambda: Hookean(isotropic(nu=0.3)),
    "mooney-rivlin": lambda: MooneyRivlin(MooneyRivlinParameters(600.0, 300.0, 2.0e4, 1900e-6)),
    "yeoh": lambda: Yeoh(YeohParameters(500.0, 80.0, 20.0, 2.0e4, RHO)),
    "ogden": lambda: Ogden(OgdenParameters([500.0, -80.0], [2.0, -3.0], 2.0e4, RHO)),
    "hgo": hgo,
    "viscoelastic": lambda: Viscoelastic(NeoHookean(isotropic()), PRONY),
    "viscoelastic deviatoric": lambda: Viscoelastic(MATERIALS["yeoh"](), PRONY, deviatoric_only=True),
}
WITH_ENERGY = [name for name in MATERIALS if not name.startswith("visco")]


def error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Largest difference relative to the largest entry."""
    assert actual.shape == expected.shape
    return float(np.abs(actual - expected).max() / np.abs(expected).max())


def assert_each_close(actual: np.ndarray, expected: np.ndarray, tol: float = RTOL) -> None:
    assert actual.shape == expected.shape
    for e, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert np.linalg.norm(a - b) <= tol * np.linalg.norm(b), f"element {e}"


def random_elements(p: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Tetrahedra of 0.3 to 30 mm near the origin; F = R (I + G) with a random rotation, |G_ij| <= 0.35, J > 0.2."""
    rng = np.random.default_rng(seed)
    X, u = [], []
    while len(X) < p:
        x = np.vstack([np.zeros(3), np.identity(3)]) + 0.25 * rng.uniform(-1.0, 1.0, (4, 3))
        x = x @ Rotation.random(rng=rng).as_matrix().T * 10.0 ** rng.uniform(-0.5, 1.5)
        F = Rotation.random(rng=rng).as_matrix() @ (np.identity(3) + 0.35 * rng.uniform(-1.0, 1.0, (3, 3)))
        if np.linalg.det(x[1:] - x[0]) > 0.0 and np.linalg.det(F) > 0.2:
            X.append(x)
            u.append(x @ F.T - x + rng.uniform(-5.0, 5.0, 3))
    return np.array(X), np.array(u)


def bar_mesh(n_elements: int, tags: str = "one") -> VolumetricMesh:
    """The first ``n_elements`` tetrahedra of an irregular grid of cubes (h = 10 mm), unused nodes removed."""
    n = int(np.ceil((n_elements / 6) ** (1 / 3)))
    grid, tets, _ = kuhn_grid((n, n, n))
    tets = tets[:n_elements]
    assert len(tets) == n_elements
    used, tets = np.unique(tets, return_inverse=True)
    X = 10.0 * (grid[used] + 0.1 * np.random.default_rng(3).uniform(-1.0, 1.0, (len(used), 3)))
    region = {"one": np.zeros(n_elements, int), "alternating": np.arange(n_elements) % 2}[tags]
    return make_mesh(X, tets.reshape(-1, 4), region)


def deformation(mesh: VolumetricMesh, amplitude: float = 0.06, angle: float = 0.9) -> np.ndarray:
    """Smooth non-affine displacement followed by a finite rotation."""
    X = mesh.nodes
    x = X + amplitude / 0.06 * displacement_field(X / X.max() * 10.0).reshape(-1, 3) * X.max() / 30.0
    return (x @ Rotation.from_rotvec([0.3 * angle, -0.5 * angle, 0.8 * angle]).as_matrix().T - X).ravel()


class Loop:
    """
    Element-by-element evaluation with its own material and element objects. ``mesh.nodes`` are read here at
    construction. ``elements``: element object of each region tag.
    """

    def __init__(self, mesh: VolumetricMesh, elements: dict[int, Element]) -> None:
        self.X, self.tets, self.elements = mesh.nodes.copy(), mesh.elements, elements
        self.tags = mesh.regions if len(elements) > 1 else np.zeros(len(self.tets), int)
        self.dofs = (3 * self.tets[:, :, None] + np.arange(3)).reshape(len(self.tets), -1)
        self.history = [m for m in {id(e.material): e.material for e in elements.values()}.values() if is_history(m)]
        for material in self.history:
            material.initialize_history(len(self.tets), next(iter(elements.values())).n_material_points)

    def __iter__(self) -> Any:
        return iter((e, self.elements[int(tag)]) for e, tag in enumerate(self.tags))

    def matrix(self, local: list[np.ndarray]) -> np.ndarray:
        """Dense for few nodes; otherwise the action on five fixed random vectors (columns)."""
        n = self.X.size
        if n <= 1500:
            A = np.zeros((n, n))
            for k, dofs in zip(local, self.dofs, strict=True):
                A[np.ix_(dofs, dofs)] += k
            return A
        probe = probes(n)
        A = np.zeros((n, probe.shape[1]))
        for k, dofs in zip(local, self.dofs, strict=True):
            A[dofs] += k @ probe[dofs]
        return A

    def evaluate(self, u: np.ndarray, energy: bool = True) -> dict[str, np.ndarray]:
        U = u.reshape(-1, 3)
        results = []
        for e, element in self:
            index = {"elem_index": e} if getattr(element, "supports_element_indexing", False) else {}
            results.append(
                element.compute_nonlinear_force_and_tangent_stiffness(self.X[self.tets[e]], U[self.tets[e]], **index)
            )
        f = np.zeros(self.X.size)
        for (_, f_e), dofs in zip(results, self.dofs, strict=True):
            f[dofs] += f_e
        out = {"force": f, "tangent": self.matrix([k for k, _ in results])}
        out["stiffness"] = self.matrix([el.compute_linear_stiffness_matrix(self.X[self.tets[e]]) for e, el in self])
        corner = [self.X[t[:4]] for t in self.tets]
        volumes = [np.linalg.det(x[1:] - x[0]) / 6.0 for x in corner]
        out["mass"] = self.matrix([element.compute_mass_matrix(volumes[e]) for e, element in self])
        if energy:
            Pi = sum(el.compute_strain_energy(self.X[self.tets[e]], U[self.tets[e]], elem_index=e) for e, el in self)
            out["energy"] = np.array([Pi])
        return out

    def stored_history(self) -> list[np.ndarray]:
        return [array for material in self.history for array in material.get_history_variables().values()]


def is_history(material: Material) -> bool:
    return hasattr(material, "commit_state")


def probes(n: int) -> np.ndarray:
    return np.random.default_rng(8).standard_normal((n, 5))


def evaluate_domain(domain: SolidDomain, energy: bool = True) -> dict[str, np.ndarray]:
    def action(A: Any) -> np.ndarray:
        return A.toarray() if A.shape[0] <= 1500 else A @ probes(A.shape[0])

    out = {
        "force": domain.assemble_internal_force_vector().copy(),
        "tangent": action(domain.assemble_tangent_stiffness_matrix()),
        "stiffness": action(domain.assemble_stiffness_matrix()),
        "mass": action(domain.assemble_mass_matrix()),
    }
    if energy:
        out["energy"] = np.array([domain.compute_strain_energy()])
    return out


def assert_same(actual: dict[str, np.ndarray], expected: dict[str, np.ndarray], tol: float = RTOL) -> None:
    assert actual.keys() == expected.keys()
    for name in expected:
        assert error(actual[name], expected[name]) < tol, name


def build(mesh: VolumetricMesh, element: type[Element], materials: list[Callable[[], Material]]) -> SolidDomain:
    if len(materials) == 1:
        material = materials[0]()
        return SolidDomain(mesh, material, element(material))
    objects = {tag: make() for tag, make in enumerate(materials)}
    return SolidDomain(mesh, objects, {tag: element(material) for tag, material in objects.items()})


def build_loop(mesh: VolumetricMesh, element: type[Element], materials: list[Callable[[], Material]]) -> Loop:
    return Loop(mesh, {tag: element(make()) for tag, make in enumerate(materials)})


# =============================================================================
# 1. Kernels: batched equals single
# =============================================================================


@pytest.mark.parametrize("name", MATERIALS)
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
class TestKernels:
    def test_equal_to_the_element_kernels(self, element: type[Element], name: str) -> None:
        X, u = random_elements(60)
        ids = np.random.default_rng(1).permutation(200)[:60]
        batch, single = element(MATERIALS[name]()), element(MATERIALS[name]())
        for form in (batch, single):
            if is_history(form.material):
                form.material.initialize_history(200)
                form.material.set_time_step(0.02)
        reference = batch.compute_batch_reference(X)
        for step in range(3):  # several steps: the history enters
            v = (0.5 + 0.25 * step) * u if element is Tet4Linear else u + 0.02 * step * np.roll(X, 1, axis=2)
            pairs = [
                single.compute_nonlinear_force_and_tangent_stiffness(
                    x, w, **({"elem_index": int(e)} if element is Tet4TotalLagrangian else {})
                )
                for x, w, e in zip(X, v, ids, strict=True)
            ]
            K, f = np.array([k for k, _ in pairs]), np.array([g for _, g in pairs])
            f_only = batch.compute_batch_forces(reference, v, ids)
            K_batch, f_batch = batch.compute_batch_forces_and_tangents(reference, v, ids)
            assert_each_close(K_batch, K)
            assert_each_close(f_batch, f)
            assert_each_close(f_only, f)
            if name in WITH_ENERGY:
                energies = [[single.compute_strain_energy(x, w)] for x, w in zip(X, v, strict=True)]
                assert_each_close(batch.compute_batch_strain_energies(reference, v)[:, None], np.array(energies))
            for form in (batch, single):
                if is_history(form.material):
                    form.material.commit_state()
        k = np.array([single.compute_linear_stiffness_matrix(x) for x in X])
        assert_each_close(batch.compute_batch_linear_stiffness_matrices(reference), k)
        V = np.array([single.compute_volume_and_gradients(x)[0] for x in X])
        np.testing.assert_allclose(reference.volumes, V, rtol=1e-12)
        assert_each_close(batch.compute_batch_mass_matrices(V), np.array([single.compute_mass_matrix(v) for v in V]))

    def test_finite_differences(self, element: type[Element], name: str) -> None:
        """energy -> force -> tangent by central differences, all elements at once, one DOF at a time."""
        X, u = random_elements(12, seed=5)
        form, ids = element(MATERIALS[name]()), np.arange(12)
        if is_history(form.material):
            form.material.initialize_history(12)
            form.material.set_time_step(0.03)
        reference = form.compute_batch_reference(X)
        form.compute_batch_forces(reference, 0.0 * u, ids)
        if is_history(form.material):
            form.compute_batch_forces(reference, 0.1 * np.roll(X, 1, axis=2), ids)
            form.material.commit_state()
        K, f = form.compute_batch_forces_and_tangents(reference, u, ids)
        assert_each_close(K, K.transpose(0, 2, 1))
        h = 1e-5 * np.cbrt(reference.volumes)
        K_fd, f_fd = np.zeros_like(K), np.zeros_like(f)
        for dof in range(12):
            du = np.zeros((12, 12))
            du[:, dof] = h
            plus, minus = u + du.reshape(12, 4, 3), u - du.reshape(12, 4, 3)
            forces = [form.compute_batch_forces(reference, v, ids) for v in (plus, minus)]
            K_fd[:, :, dof] = (forces[0] - forces[1]) / (2.0 * h[:, None])
            if name in WITH_ENERGY:
                energies = [form.compute_batch_strain_energies(reference, v) for v in (plus, minus)]
                f_fd[:, dof] = (energies[0] - energies[1]) / (2.0 * h)
        assert_each_close(K_fd, K, 1e-5)
        if name in WITH_ENERGY:
            assert_each_close(f_fd, f, 1e-5)


@pytest.mark.parametrize("name", MATERIALS)
def test_material_batches_equal_pointwise_law(name: str) -> None:
    X, u = random_elements(30, seed=2)
    F = np.array([(x[1:] - x[0] + v[1:] - v[0]).T @ np.linalg.inv((x[1:] - x[0]).T) for x, v in zip(X, u, strict=True)])
    batch, single = MATERIALS[name](), MATERIALS[name]()
    index: list[dict[str, int]] = [{}] * 30
    if is_history(batch):
        index = [{"elem_index": e} for e in range(30)]
        for material in (batch, single):
            material.initialize_history(30)
            material.set_time_step(0.02)
    pairs = [single.compute_stress_and_tangent(f, **i) for f, i in zip(F, index, strict=True)]
    C, S = batch.compute_batch_stresses_and_tangents(F, np.arange(30))
    assert_each_close(C, np.array([c for c, _ in pairs]))
    assert_each_close(S, np.array([s for _, s in pairs]))
    assert_each_close(batch.compute_batch_stresses(F, np.arange(30)), np.array([s for _, s in pairs]))
    if name in WITH_ENERGY:
        psi = np.array([[single.compute_strain_energy(f)] for f in F])
        assert_each_close(batch.compute_batch_strain_energies(F)[:, None], psi)


@pytest.mark.parametrize("name", WITH_ENERGY)
def test_rigid_rotation_and_translation(name: str) -> None:
    X, _ = random_elements(20)
    form = Tet4TotalLagrangian(MATERIALS[name]())
    u = X @ Rotation.from_rotvec([1.9, -1.1, 0.7]).as_matrix().T + [4.0, -3.0, 9.0] - X
    reference = form.compute_batch_reference(X)
    K, f = form.compute_batch_forces_and_tangents(reference, u)
    scale = np.linalg.norm(K, axis=(1, 2)) * np.cbrt(reference.volumes)
    assert np.all(np.linalg.norm(f, axis=1) < 1e-11 * scale)
    assert np.all(np.linalg.norm(form.compute_batch_forces(reference, u), axis=1) < 1e-11 * scale)
    assert np.all(np.abs(form.compute_batch_strain_energies(reference, u)) < 1e-11 * scale * np.cbrt(reference.volumes))


# =============================================================================
# 2. SolidDomain: values, block limits, regions
# =============================================================================


@pytest.mark.parametrize("name", MATERIALS)
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
def test_domain_equals_the_loop(element: type[Element], name: str) -> None:
    mesh = make_box(cells=(3, 2, 2))
    domain, loop = build(mesh, element, [MATERIALS[name]]), build_loop(mesh, element, [MATERIALS[name]])
    u = deformation(mesh)
    domain.update_state(u=u)
    assert_same(evaluate_domain(domain, name in WITH_ENERGY), loop.evaluate(u, name in WITH_ENERGY))


def test_block_size_of_the_contract() -> None:
    assert solid_module._BLOCK_SIZE == BLOCK


@pytest.mark.parametrize("n_elements", [BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 1])
def test_real_block_limits(n_elements: int) -> None:
    mesh = bar_mesh(n_elements)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    u = deformation(mesh)
    domain.update_state(u=u)
    assert_same(evaluate_domain(domain), build_loop(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]]).evaluate(u))


@pytest.mark.parametrize("n_elements", [1, 6, 7, 8, 13, 14, 15])
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
@pytest.mark.parametrize("tags", ["one", "alternating"])
def test_small_blocks(monkeypatch: pytest.MonkeyPatch, tags: str, element: type[Element], n_elements: int) -> None:
    """Blocks of 7 elements. Regions of alternating elements: their lengths differ by one for odd counts."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
    if tags == "alternating" and n_elements == 1:
        pytest.skip("one element has one region")
    mesh = bar_mesh(n_elements, tags)
    materials = [MATERIALS["neo-hookean"], MATERIALS["mooney-rivlin"]][: 1 if tags == "one" else 2]
    domain = build(mesh, element, materials)
    u = deformation(mesh)
    domain.update_state(u=u)
    assert_same(evaluate_domain(domain), build_loop(mesh, element, materials).evaluate(u))


@pytest.mark.parametrize("block", [1, 5, BLOCK])
@pytest.mark.parametrize(
    "pair",
    [("neo-hookean", "mooney-rivlin"), ("hookean", "hgo"), ("viscoelastic", "neo-hookean"), ("yeoh", "viscoelastic")],
)
def test_interleaved_regions(monkeypatch: pytest.MonkeyPatch, pair: tuple[str, str], block: int) -> None:
    """Different laws and densities on alternating elements, over two steps when one of them has a history."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh = bar_mesh(41, "alternating")
    materials = [MATERIALS[name] for name in pair]
    energy = all(name in WITH_ENERGY for name in pair)
    domain, loop = build(mesh, Tet4TotalLagrangian, materials), build_loop(mesh, Tet4TotalLagrangian, materials)
    for step, dt in enumerate((0.02, 0.1)):
        domain.set_time_step(dt)
        for material in loop.history:
            material.set_time_step(dt)
        u = deformation(mesh, 0.04 + 0.02 * step, 0.5 + step)
        domain.update_state(u=u)
        assert_same(evaluate_domain(domain, energy), loop.evaluate(u, energy))
        domain.commit_state()
        for material in loop.history:
            material.commit_state()
    assert_same_history(domain, loop)


def test_total_mass_and_weight_of_regions() -> None:
    """Closed form: the mass matrix applied to a unit translation sums to rho_0 V_0 + rho_1 V_1."""
    mesh = bar_mesh(50, "alternating")
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"], MATERIALS["mooney-rivlin"]])
    x = mesh.nodes[mesh.elements]
    V = np.linalg.det(x[:, 1:] - x[:, :1]) / 6.0
    unit = np.tile([1.0, 0.0, 0.0], mesh.n_nodes)
    assert unit @ domain.assemble_mass_matrix() @ unit == pytest.approx(RHO * V[::2].sum() + 1900e-6 * V[1::2].sum())


# =============================================================================
# 3. History
# =============================================================================


def assert_same_history(domain: SolidDomain, loop: Loop) -> None:
    mine = list(domain.get_history_variables().values())
    assert len(mine) == len(loop.stored_history())
    for a, b in zip(mine, loop.stored_history(), strict=True):
        assert np.abs(b).max() > 0.0
        assert error(a, b) < RTOL


@pytest.mark.parametrize("evaluation", ["force", "tangent"])
@pytest.mark.parametrize("name", ["viscoelastic", "viscoelastic deviatoric"])
class TestHistory:
    @staticmethod
    def evaluate(domain: SolidDomain, evaluation: str) -> None:
        if evaluation == "force":
            domain.assemble_internal_force_vector()
        else:
            domain.assemble_tangent_stiffness_matrix()

    def test_steps_equal_the_loop(self, monkeypatch: pytest.MonkeyPatch, name: str, evaluation: str) -> None:
        """One evaluation per step, then ``commit_state``: same forces and stored history as the loop."""
        monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
        mesh = bar_mesh(30)
        domain = build(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
        loop = build_loop(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
        for n, dt in enumerate((0.01, 0.05, 0.3, 0.02)):
            u = deformation(mesh, 0.06 * np.sin(1.0 + n), 0.4 * n)
            domain.set_time_step(dt)
            loop.history[0].set_time_step(dt)
            domain.update_state(u=u)
            self.evaluate(domain, evaluation)
            domain.commit_state()
            loop.evaluate(u, energy=False)
            loop.history[0].commit_state()
            assert_same_history(domain, loop)
        assert_same(evaluate_domain(domain, False), loop.evaluate(u, False))

    def test_repeated_evaluations_do_not_advance(self, name: str, evaluation: str) -> None:
        mesh = bar_mesh(30)
        histories = []
        for repeats in (1, 3):
            domain = build(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
            domain.set_time_step(0.05)
            for n in range(2):
                before = {k: v.copy() for k, v in domain.get_history_variables().items()}
                if repeats > 1:  # other trial states of the same step
                    domain.update_state(u=deformation(mesh, 0.09))
                    self.evaluate(domain, evaluation)
                domain.update_state(u=deformation(mesh, 0.03 * (n + 1)))
                forces = [domain.assemble_internal_force_vector().copy() for _ in range(repeats)]
                self.evaluate(domain, evaluation)
                for f in forces:
                    np.testing.assert_array_equal(f, forces[0])
                for key, value in domain.get_history_variables().items():
                    np.testing.assert_array_equal(value, before[key])  # nothing accepted before commit
                domain.commit_state()
            histories.append(domain.get_history_variables())
        for key, value in histories[0].items():
            np.testing.assert_array_equal(histories[1][key], value)

    @pytest.mark.parametrize("bad", [0, 16, 29])
    def test_revert_after_an_inversion(
        self, monkeypatch: pytest.MonkeyPatch, name: str, evaluation: str, bad: int
    ) -> None:
        """Earlier blocks have written their trial state when a later one raises; ``revert_state`` removes it."""
        monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
        mesh = separate_elements(30)
        domain = build(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
        domain.set_time_step(0.05)
        u = deformation(mesh, 0.03)
        domain.update_state(u=u)
        self.evaluate(domain, evaluation)
        domain.commit_state()
        before = domain.get_history_variables()
        domain.update_state(u=invert(mesh, 2.0 * u, bad))
        with pytest.raises(ValueError, match="inversion"):
            self.evaluate(domain, evaluation)
        domain.revert_state()
        domain.commit_state()  # stores the trial state, which must be the one before the failure
        for key, value in domain.get_history_variables().items():
            np.testing.assert_array_equal(value, before[key])


def test_force_writes_no_history_in_the_inverted_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Contract §4.3: the check comes before any history is written in that block."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 10)
    mesh = separate_elements(30)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["viscoelastic"]])
    domain.set_time_step(0.05)
    domain.update_state(u=invert(mesh, deformation(mesh, 0.05), 19))
    with pytest.raises(ValueError):
        domain.assemble_internal_force_vector()
    domain.commit_state()
    S0 = domain.get_history_variables()["S0_prev"]
    assert np.all(np.abs(S0[:10]).max(axis=(1, 2)) > 0.0)
    assert not S0[10:].any()


@pytest.mark.parametrize("dynamic", [False, True])
def test_viscoelastic_run_equals_a_loop_run(dynamic: bool) -> None:
    """Whole solves: an element class without batched kernels against the batched one."""
    mesh = make_box(cells=(3, 1, 1))
    x = mesh.nodes[:, 0]
    runs = []
    for element in (Tet4TotalLagrangian, OnlyForce):
        domain = build(mesh, element, [MATERIALS["viscoelastic"]])
        manager = DirichletManager(domain.n_dofs)
        manager.prescribe_dofs((3 * np.flatnonzero(x < 3.0)[:, None] + np.arange(3)).ravel(), 0.0)
        f = domain.assemble_mass_matrix() @ np.tile([0.0, 0.0, -3000.0], mesh.n_nodes)
        if dynamic:
            result = NonlinearDynamicAnalysis(domain).solve(manager, f, 5e-3, 5, nr_tol=1e-10, verbose=False)
        else:
            result = QuasiStaticAnalysis(domain).solve(manager, f, 0.3, 0.1, nr_tol=1e-10, verbose=False)
        assert result.converged
        runs.append((domain.u.copy(), *domain.get_history_variables().values()))
    for a, b in zip(*runs, strict=True):
        assert np.abs(b).max() > 0.0
        assert error(a, b) < 1e-9


# =============================================================================
# 4. Inversion and changed geometry
# =============================================================================


def separate_elements(n: int, tags: np.ndarray | None = None) -> VolumetricMesh:
    """n disconnected tetrahedra, so that a single one can be inverted."""
    mesh = bar_mesh(n)
    return make_mesh(mesh.nodes[mesh.elements].reshape(-1, 3), np.arange(4 * n).reshape(n, 4), tags)


def invert(mesh: VolumetricMesh, u: np.ndarray, bad: int) -> np.ndarray:
    """Mirrors the current shape of element ``bad``."""
    x = (mesh.nodes + u.reshape(-1, 3)).copy()
    nodes = mesh.elements[bad]
    x[nodes, 0] = -x[nodes, 0]
    return (x - mesh.nodes).ravel()


EVALUATIONS: dict[str, Callable[[SolidDomain], object]] = {
    "force": SolidDomain.assemble_internal_force_vector,
    "tangent": SolidDomain.assemble_tangent_stiffness_matrix,
    "energy": SolidDomain.compute_strain_energy,
}


@pytest.mark.parametrize("bad", [0, 6, 7, 17, 20, 21, 22])
@pytest.mark.parametrize("evaluation", EVALUATIONS)
@pytest.mark.parametrize("name", ["neo-hookean", "hookean", "yeoh"])
def test_inverted_element_raises(monkeypatch: pytest.MonkeyPatch, name: str, evaluation: str, bad: int) -> None:
    """23 elements in blocks of 7. The Saint Venant-Kirchhoff law itself accepts det F < 0; the element must not."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
    mesh = separate_elements(23)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
    u = deformation(mesh, 0.03)
    domain.update_state(u=u)
    EVALUATIONS[evaluation](domain)
    domain.update_state(u=invert(mesh, u, bad))
    with pytest.raises(ValueError, match="inversion"):
        EVALUATIONS[evaluation](domain)
    domain.update_state(u=u)
    EVALUATIONS[evaluation](domain)


@pytest.mark.parametrize("name", ["neo-hookean", "hookean"])
@pytest.mark.parametrize("evaluation", EVALUATIONS)
def test_flat_element_raises(evaluation: str, name: str) -> None:
    """det F = 0 exactly: a corner of the unit tetrahedron moved into the opposite face."""
    X = np.vstack([np.zeros(3), np.identity(3)])
    mesh = make_mesh(X, np.array([[0, 1, 2, 3]]))
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS[name]])
    domain.u[11] = -1.0
    with pytest.raises(ValueError, match="inversion"):
        EVALUATIONS[evaluation](domain)


@pytest.mark.parametrize("bad_region", [0, 1])
@pytest.mark.parametrize("evaluation", EVALUATIONS)
def test_inversion_in_either_region(evaluation: str, bad_region: int) -> None:
    mesh = separate_elements(12, np.arange(12) % 2)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"], MATERIALS["ogden"]])
    domain.update_state(u=invert(mesh, np.zeros(domain.n_dofs), 4 + bad_region))
    with pytest.raises(ValueError, match="inversion"):
        EVALUATIONS[evaluation](domain)


@pytest.mark.parametrize("how", ["replace", "in place"])
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
def test_changed_nodes_are_used(element: type[Element], how: str) -> None:
    mesh = make_box(cells=(2, 2, 1))
    domain = build(mesh, element, [MATERIALS["neo-hookean"]])
    u = deformation(mesh)
    domain.update_state(u=u)
    before = evaluate_domain(domain)
    new = mesh.nodes * [1.3, 0.9, 1.1] + 0.4 * np.sin(mesh.nodes[:, ::-1])
    if how == "replace":
        mesh.nodes = new
    else:
        mesh.ugrid.points[:] = new  # mesh.nodes is a copy, so editing it changes nothing
    np.testing.assert_array_equal(mesh.nodes, new)
    after = evaluate_domain(domain)
    assert_same(after, build_loop(mesh, element, [MATERIALS["neo-hookean"]]).evaluate(u))
    for name in before:
        assert error(after[name], before[name]) > 1e-3


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
@pytest.mark.parametrize(
    "evaluation", [*EVALUATIONS.values(), SolidDomain.assemble_stiffness_matrix], ids=[*EVALUATIONS, "stiffness"]
)
def test_negative_reference_volume_raises(element: type[Element], evaluation: Callable[[SolidDomain], object]) -> None:
    mesh = separate_elements(9)
    domain = build(mesh, element, [MATERIALS["neo-hookean"]])
    evaluation(domain)
    X = mesh.nodes.copy()
    X[mesh.elements[5]] *= [-1.0, 1.0, 1.0]
    mesh.nodes = X
    with pytest.raises(ValueError, match="volume"):
        evaluation(domain)


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
def test_changed_parameters_are_used(element: type[Element]) -> None:
    mesh = make_box(cells=(2, 1, 1))
    parameters = isotropic()
    material = NeoHookean(parameters)
    domain = SolidDomain(mesh, material, element(material))
    u = deformation(mesh)
    domain.update_state(u=u)
    evaluate_domain(domain)
    parameters.set_from_youngs_poisson(youngs_modulus=8000.0, poissons_ratio=0.3, mass_density=2.0 * RHO)
    expected = Loop(mesh, {0: element(NeoHookean(isotropic(8000.0, 0.3, 2.0 * RHO)))}).evaluate(u)
    assert_same(evaluate_domain(domain), expected)


# =============================================================================
# 5. Fallback to the element loop
# =============================================================================


@pytest.mark.parametrize(
    "element", [Tet4UpdatedLagrangian, Tet4Corotational, Tet10TotalLagrangian], ids=lambda e: e.__name__
)
def test_elements_without_a_batched_kernel(element: type[Element]) -> None:
    mesh = make_box(element, cells=(2, 1, 1))
    materials = [MATERIALS["neo-hookean"]]
    domain, loop = build(mesh, element, materials), build_loop(mesh, element, materials)
    u = deformation(mesh, 0.03, 0.5)
    domain.update_state(u=u)
    energy = has_energy(element)
    assert_same(evaluate_domain(domain, energy), loop.evaluate(u, energy))


def has_energy(element: type[Element]) -> bool:
    return element.compute_strain_energy is not Element.compute_strain_energy


def test_fbar_keeps_its_own_assembly() -> None:
    """One region per element: J-bar = J, so F-bar equals the plain element. One region: it must differ from it."""
    mesh = bar_mesh(18)
    u = deformation(mesh)
    results = {}
    for element in (Tet4Fbar, Tet4TotalLagrangian):
        domain = build(mesh, element, [MATERIALS["neo-hookean"]])
        domain.update_state(u=u)
        results[element] = evaluate_domain(domain)
    for name in ("force", "tangent", "energy"):
        assert error(results[Tet4Fbar][name], results[Tet4TotalLagrangian][name]) > 1e-3
    assert error(results[Tet4Fbar]["mass"], results[Tet4TotalLagrangian]["mass"]) < RTOL
    X = mesh.nodes[mesh.elements]
    material = NeoHookean(isotropic())
    x = X + u.reshape(-1, 3)[mesh.elements]
    J = np.linalg.det(x[:, 1:] - x[:, :1])
    J /= np.linalg.det(X[:, 1:] - X[:, :1])
    assert np.ptp(J) > 0.01
    separate = make_mesh(mesh.nodes, mesh.elements, np.arange(18))
    own = [lambda: material] * 18
    single = build(separate, Tet4Fbar, own)
    single.update_state(u=u)
    assert_same(evaluate_domain(single), build_loop(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]]).evaluate(u))


# --- Elements that change one single kernel ---


class OnlyForce(Tet4TotalLagrangian):
    """Same values as the parent; only the loop goes through this method."""

    calls = 0

    def compute_nonlinear_force_and_tangent_stiffness(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        type(self).calls += 1
        return super().compute_nonlinear_force_and_tangent_stiffness(*args, **kwargs)


def scaled(parent: type[Element], method: str, factor: float = 3.0) -> dict[str, Any]:
    """Class body that overrides one single kernel."""

    def override(self: Any, *args: Any, **kwargs: Any) -> Any:
        value = getattr(super(self.scaled_class, self), method)(*args, **kwargs)
        return tuple(factor * v for v in value) if isinstance(value, tuple) else factor * value

    return {method: override}


def make_subclass(parent: type, method: str, name: str = "Changed", bases: tuple[type, ...] = ()) -> type:
    cls = type(name, bases or (parent,), scaled(parent, method))
    cls.scaled_class = cls
    return cls


ELEMENT_KERNELS = [
    "compute_nonlinear_force_and_tangent_stiffness",
    "compute_strain_energy",
    "compute_linear_stiffness_matrix",
    "compute_mass_matrix",
]
MATERIAL_LAWS = ["compute_stress_and_tangent", "compute_strain_energy", "compute_constitutive_matrix"]


def check_against_loop(element: type[Element], material: Callable[[], Material]) -> dict[str, np.ndarray]:
    """Domain against the loop, and the loop itself against the unchanged Tet4TotalLagrangian + NeoHookean."""
    mesh = bar_mesh(20)
    domain, loop = build(mesh, element, [material]), build_loop(mesh, element, [material])
    u = deformation(mesh)
    domain.update_state(u=u)
    expected = loop.evaluate(u)
    assert_same(evaluate_domain(domain), expected)
    return expected


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("method", ELEMENT_KERNELS)
@pytest.mark.parametrize("parent", [Tet4TotalLagrangian, Tet4Linear])
def test_element_that_overrides_one_kernel(parent: type[Element], method: str, depth: int) -> None:
    cls = make_subclass(parent, method)
    if depth == 2:
        cls = type("Grandchild", (cls,), {})
    changed = check_against_loop(cls, MATERIALS["neo-hookean"])
    plain = check_against_loop(parent, MATERIALS["neo-hookean"])
    assert any(error(changed[name], plain[name]) > 0.1 for name in plain)


@pytest.mark.parametrize("method", ELEMENT_KERNELS)
@pytest.mark.parametrize("parent", [Tet4TotalLagrangian, Tet4Linear])
def test_element_changed_by_a_mixin(parent: type[Element], method: str) -> None:
    mixin = type("Mixin", (), scaled(parent, method))
    mixin.scaled_class = mixin
    changed = check_against_loop(type("Mixed", (mixin, parent), {}), MATERIALS["neo-hookean"])
    plain = check_against_loop(parent, MATERIALS["neo-hookean"])
    assert any(error(changed[name], plain[name]) > 0.1 for name in plain)


def test_diamond_of_elements() -> None:
    """MRO: C, B (single force changed), A (batched and single force defined), Tet4TotalLagrangian."""

    class A(Tet4TotalLagrangian):
        compute_nonlinear_force_and_tangent_stiffness = (
            Tet4TotalLagrangian.compute_nonlinear_force_and_tangent_stiffness
        )
        compute_batch_forces = Tet4TotalLagrangian.compute_batch_forces
        compute_batch_forces_and_tangents = Tet4TotalLagrangian.compute_batch_forces_and_tangents

    B = make_subclass(Tet4TotalLagrangian, "compute_nonlinear_force_and_tangent_stiffness", "B")
    check_against_loop(type("C", (B, A), {}), MATERIALS["neo-hookean"])
    check_against_loop(type("D", (A, B), {}), MATERIALS["neo-hookean"])


def test_batched_override_is_used() -> None:
    """A subclass may bring its own batched kernel only: it is called, and nothing else changes."""
    calls = []

    class Own(Tet4TotalLagrangian):
        def compute_batch_forces(self, *args: Any, **kwargs: Any) -> np.ndarray:
            calls.append(1)
            return super().compute_batch_forces(*args, **kwargs)

    check_against_loop(Own, MATERIALS["neo-hookean"])
    assert calls


@pytest.mark.parametrize(
    "helper",
    [
        "compute_volume_and_gradients",
        "compute_linear_B_matrix",
        "compute_nonlinear_B_matrix",
        "compute_geometric_matrix",
    ],
)
@pytest.mark.parametrize("parent", [Tet4TotalLagrangian, Tet4Linear])
def test_element_that_overrides_a_helper(parent: type[Element], helper: str) -> None:
    """The element kernels call these public methods, so a changed one changes the element."""
    if not hasattr(parent, helper):
        pytest.skip(f"{parent.__name__} has no {helper}")
    check_against_loop(make_subclass(parent, helper), MATERIALS["neo-hookean"])


# --- Materials that change one single law ---


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Linear])
@pytest.mark.parametrize("law", MATERIAL_LAWS)
@pytest.mark.parametrize("parent", [NeoHookean, Hookean])
def test_material_that_overrides_one_law(parent: type[Material], law: str, element: type[Element], depth: int) -> None:
    cls = make_subclass(parent, law)
    if depth == 2:
        cls = type("Grandchild", (cls,), {})
    check_against_loop(element, lambda: cls(isotropic()))


@pytest.mark.parametrize("law", MATERIAL_LAWS)
@pytest.mark.parametrize("parent", [NeoHookean, Hookean])
def test_material_changed_by_a_mixin(parent: type[Material], law: str) -> None:
    """The mixin is not a Material, so the new class has the law in its hierarchy but not in its own body."""
    mixin = type("Mixin", (), scaled(parent, law))
    mixin.scaled_class = mixin
    cls = type("Mixed", (mixin, parent), {})
    check_against_loop(Tet4TotalLagrangian, lambda: cls(isotropic()))


@pytest.mark.parametrize("law", MATERIAL_LAWS[:2])
@pytest.mark.parametrize("order", ["changed first", "vectorized first"])
def test_diamond_of_materials(order: str, law: str) -> None:
    """One parent changes the pointwise law, the other only repeats the vectorized ones of NeoHookean."""

    class Vectorized(NeoHookean):
        compute_batch_stresses = NeoHookean.compute_batch_stresses
        compute_batch_stresses_and_tangents = NeoHookean.compute_batch_stresses_and_tangents
        compute_batch_strain_energies = NeoHookean.compute_batch_strain_energies

    changed = make_subclass(NeoHookean, law)
    bases = (changed, Vectorized) if order == "changed first" else (Vectorized, changed)
    check_against_loop(Tet4TotalLagrangian, lambda: type("Both", bases, {})(isotropic()))


def test_vectorized_grandchild_of_a_changed_material() -> None:
    """A changes the stress; its subclass vectorizes stress and tangent. The force must come from the new law."""
    changed = make_subclass(NeoHookean, "compute_stress_and_tangent")

    class Fast(changed):  # type: ignore[misc, valid-type]
        def compute_batch_stresses_and_tangents(
            self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
            C, S = NeoHookean.compute_batch_stresses_and_tangents(self, deformation_gradients, elem_indices)
            return 3.0 * C, 3.0 * S

    check_against_loop(Tet4TotalLagrangian, lambda: Fast(isotropic()))


@pytest.mark.parametrize("kept", ["neo-hookean", "viscoelastic"])
def test_changed_base_of_a_viscoelastic_material(kept: str) -> None:
    changed = make_subclass(NeoHookean, "compute_stress_and_tangent")
    mesh = bar_mesh(15)
    make = {
        "neo-hookean": lambda: Viscoelastic(changed(isotropic()), PRONY),
        "viscoelastic": lambda: make_subclass(Viscoelastic, "compute_stress_and_tangent")(
            NeoHookean(isotropic()), PRONY
        ),
    }[kept]
    domain, loop = build(mesh, Tet4TotalLagrangian, [make]), build_loop(mesh, Tet4TotalLagrangian, [make])
    u = deformation(mesh)
    domain.update_state(u=u)
    domain.set_time_step(0.05)
    loop.history[0].set_time_step(0.05)
    assert_same(evaluate_domain(domain, False), loop.evaluate(u, False))


def test_the_loop_is_really_used_or_not() -> None:
    """The run comparison above needs an element that takes the loop; the plain one must not take it."""
    mesh = bar_mesh(10)
    OnlyForce.calls = 0
    domain = build(mesh, OnlyForce, [MATERIALS["neo-hookean"]])
    domain.assemble_internal_force_vector()
    domain.assemble_tangent_stiffness_matrix()
    assert OnlyForce.calls == 20


# =============================================================================
# 6. Speed
# =============================================================================


@pytest.mark.timing
def test_ten_times_faster_than_the_loop() -> None:
    mesh = bar_mesh(10_000)
    u = deformation(mesh)
    times = {}
    for element in (Tet4TotalLagrangian, OnlyForce):
        domain = build(mesh, element, [MATERIALS["neo-hookean"]])
        domain.update_state(u=u)
        for name in ("force", "tangent"):
            samples = []
            for _ in range(3 if element is Tet4TotalLagrangian else 1):
                start = time.perf_counter()
                EVALUATIONS[name](domain)
                samples.append(time.perf_counter() - start)
            times[element, name] = min(samples)
    for name in ("force", "tangent"):
        factor = times[OnlyForce, name] / times[Tet4TotalLagrangian, name]
        print(f"{name}: {factor:.0f} times faster")
        assert factor > 10.0, name
