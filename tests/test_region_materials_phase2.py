"""
Verification of phase 2 of the region-materials contract
(``.claude/memory/contracts/region_materials.md`` §5 items 1-8 and 10, §4.1 and §4.3).

Expected values come from sources outside the multi-region code:

- independent bodies, one per region, on their own mesh and scattered to the shared nodes;
- closed forms: strain energies, hereditary integral, creep compliance, bar in series,
  two-layer sphere;
- central differences, mass and force balances.

The tests of reduced and inverse models (``TestPhase3Consumers``) only check that they raise
for several regions; phase 3 replaces them. Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations
from pathlib import Path

import h5py
import numpy as np
import pytest
import pyvista as pv
import scipy.sparse as spsp

from psierra.analysis.interactive_dynamic import InteractiveDynamicSimulation
from psierra.analysis.linear_static import LinearStaticAnalysis
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.boundary.load import BuoyancyLoad, GravityLoad
from psierra.contact.surface import ContactSurface
from psierra.domain.base import Domain
from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.shell3_linear import Shell3Linear
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_linear import Tet10Linear
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.element.tet10_updated_lagrangian import Tet10UpdatedLagrangian
from psierra.exchange.checkpoint import SimulationCheckpoint
from psierra.exchange.writer import SimulationWriter
from psierra.hyperreduction.contact_ecsw import ContactAwareECSWTrainingMatrix
from psierra.hyperreduction.deim import DEIMForceBasis
from psierra.hyperreduction.deim_model import HyperReducedDEIMModel
from psierra.hyperreduction.ecsw import ECSWTrainingMatrix, ReducedIntegrationDomain
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.inverse.stress_free import StressFreeConfigurationSolver
from psierra.material.base import Material
from psierra.material.hookean import Hookean
from psierra.material.mooney_rivlin import MooneyRivlin
from psierra.material.neohookean import NeoHookean
from psierra.material.parameters import IsotropicElasticParameters, MooneyRivlinParameters
from psierra.material.viscoelastic import Viscoelastic
from psierra.mesh.volumetric import VolumetricMesh
from psierra.reduction.basis import PODBasis

BRAIN, TUMOR = 0, 1  # region tags
E_BRAIN, NU_BRAIN, RHO_BRAIN = 3000.0, 0.45, 1040e-6  # Pa, -, g/mm^3
C10, C01, BULK_TUMOR, RHO_TUMOR = 2200.0, 900.0, 4.0e4, 1900e-6  # Mooney-Rivlin; density far from RHO_BRAIN
PRONY_BRAIN = ((0.3, 0.05), (0.2, 0.4))  # (g_m, tau_m [s])
PRONY_TUMOR = ((0.55, 0.15),)
TIME_STEPS = (0.02, 0.05, 0.05, 0.3, 0.1)  # s, not uniform

TET4 = [Tet4Linear, Tet4Corotational, Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet4Fbar]
TET10 = [Tet10Linear, Tet10TotalLagrangian, Tet10UpdatedLagrangian]
HYPERELASTIC = [
    Tet4TotalLagrangian,
    Tet4UpdatedLagrangian,
    Tet4Fbar,
    Tet10TotalLagrangian,
    Tet10UpdatedLagrangian,
]  # finite-strain elements that evaluate Psi(F) and the material history


# =============================================================================
# Meshes
# =============================================================================


def make_mesh(X: np.ndarray, tets: np.ndarray, tags: np.ndarray | None = None) -> VolumetricMesh:
    n_nodes = tets.shape[1]
    kind = {4: pv.CellType.TETRA, 10: pv.CellType.QUADRATIC_TETRA}[n_nodes]
    cells = np.column_stack([np.full(len(tets), n_nodes), tets]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(tets), kind, np.uint8), np.asarray(X, dtype=float))
    if tags is not None:
        grid.cell_data["Region"] = tags
    return VolumetricMesh(grid)


def kuhn_grid(cells: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer grid points, positively oriented tetrahedra (six per cube) and the cube index of each."""
    shape = np.array(cells) + 1
    grid = np.array(list(np.ndindex(*shape)))
    tets, origins = [], []
    for origin in np.ndindex(*cells):
        for perm in permutations(range(3)):
            path = [np.array(origin)]
            for axis in perm:
                path.append(path[-1] + np.eye(3, dtype=int)[axis])
            if np.linalg.det(np.array(path[1:]) - path[0]) < 0.0:
                path[2], path[3] = path[3], path[2]
            tets.append([np.ravel_multi_index(tuple(p), tuple(shape)) for p in path])
            origins.append(origin)
    return grid, np.array(tets), np.array(origins)


def make_box(
    element: type[Element] = Tet4TotalLagrangian, cells: tuple[int, int, int] = (2, 2, 1), h: float = 10.0
) -> VolumetricMesh:
    """
    Irregular box; the tumor is the cube at the origin (x < h, y < h), so the interface has an edge.
    Mid-edge nodes for the Tet10 elements.
    """
    grid, tets, origins = kuhn_grid(cells)
    X = h * (grid + 0.12 * np.random.default_rng(3).uniform(-1.0, 1.0, grid.shape))
    tags = np.where((origins[:, 0] == 0) & (origins[:, 1] == 0), TUMOR, BRAIN)
    mesh = make_mesh(X, tets, tags)
    return mesh.to_quadratic() if element in TET10 else mesh


def make_bar(cells: tuple[int, int, int], n_tumor: int, h: float = 10.0, jitter: float = 0.0) -> VolumetricMesh:
    """
    Prismatic bar along x with a plane interface: the first ``n_tumor`` layers of cubes are tumor.
    ``jitter`` moves only nodes in the interior of a region.
    """
    grid, tets, origins = kuhn_grid(cells)
    shift = jitter * np.random.default_rng(1).uniform(-1.0, 1.0, grid.shape)
    shift[(grid[:, 0] == 0) | (grid[:, 0] == n_tumor) | (grid[:, 0] == cells[0]), 0] = 0.0
    for axis in (1, 2):
        shift[(grid[:, axis] == 0) | (grid[:, axis] == cells[axis]), axis] = 0.0
    return make_mesh(h * (grid + shift), tets, np.where(origins[:, 0] < n_tumor, TUMOR, BRAIN))


def make_sphere_octant(n: int, b: float = 20.0) -> VolumetricMesh:
    """
    Octant of a ball with n^3 tetrahedra and nodes exactly on the interface r = b/2 (n even).

    The simplex n >= i >= j >= k >= 0 of a Kuhn grid maps to barycentric directions
    s = (i-j, j-k, k)/n with s_1+s_2+s_3 = i/n, and x = b (i/n) s/|s|.
    """
    grid, tets, origins = kuhn_grid((n, n, n))
    inside = (grid[:, 0] >= grid[:, 1]) & (grid[:, 1] >= grid[:, 2])
    keep = inside[tets].all(axis=1)
    i, j, k = grid.T
    s = np.column_stack([i - j, j - k, k]).astype(float)
    norm = np.linalg.norm(s, axis=1, keepdims=True)
    X = b * (i[:, None] / n) * s / np.where(norm > 0.0, norm, 1.0)
    new_index = np.cumsum(inside) - 1
    X, tets, tags = X[inside], new_index[tets[keep]], np.where(origins[keep, 0] < n // 2, TUMOR, BRAIN)
    if np.linalg.det(X[tets[0, 1:]] - X[tets[0, 0]]) < 0.0:
        tets = tets[:, [0, 2, 1, 3]]
    return make_mesh(X, tets, tags)


def sub_body(mesh: VolumetricMesh, tag: int) -> tuple[VolumetricMesh, np.ndarray, np.ndarray]:
    """The elements of one region as an independent body: its mesh, element ids and node ids in the full mesh."""
    ids = np.flatnonzero(np.asarray(mesh.cell_data["Region"]) == tag)
    nodes, local = np.unique(mesh.elements[ids], return_inverse=True)
    return make_mesh(mesh.nodes[nodes], local.reshape(len(ids), -1)), ids, nodes


def face_load(mesh: VolumetricMesh, on_face: np.ndarray, traction: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    Consistent nodal force of a traction, constant on each triangle and given its outward unit normal.
    Corner nodes of a flat triangle carry A/3 for Tet4; for Tet10 the mid-edge nodes do.
    """
    X, f = mesh.nodes, np.zeros((mesh.n_nodes, 3))
    midside = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
    for elem in mesh.elements:
        for opposite in range(4):
            face = [a for a in range(4) if a != opposite]
            corners = elem[face]
            if not on_face[corners].all():
                continue
            normal = np.cross(X[corners[1]] - X[corners[0]], X[corners[2]] - X[corners[0]])
            normal *= -np.sign(normal @ (X[elem[opposite]] - X[corners[0]]))
            area = 0.5 * np.linalg.norm(normal)
            loaded = corners if len(elem) == 4 else elem[[midside[p] for p in midside if set(p) <= set(face)]]
            f[loaded] += area / 3.0 * traction(normal / (2.0 * area))
    return f.ravel()


# =============================================================================
# Materials and domains
# =============================================================================


def elastic_parameters(E: float, nu: float, rho: float = RHO_BRAIN) -> IsotropicElasticParameters:
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=rho)
    return params


def brain() -> NeoHookean:
    return NeoHookean(elastic_parameters(E_BRAIN, NU_BRAIN))


def tumor() -> MooneyRivlin:
    params = MooneyRivlinParameters()
    params.set_from_constants(c10=C10, c01=C01, bulk_modulus=BULK_TUMOR, mass_density=RHO_TUMOR)
    return MooneyRivlin(params)


def elastic_pair() -> dict[int, Material]:
    return {BRAIN: brain(), TUMOR: tumor()}


def viscoelastic_pair() -> dict[int, Material]:
    """A different Prony series in each region, with a different number of terms."""
    return {BRAIN: Viscoelastic(brain(), PRONY_BRAIN), TUMOR: Viscoelastic(tumor(), PRONY_TUMOR)}


def mixed_pair() -> dict[int, Material]:
    """Viscoelastic tumor in an elastic brain."""
    return {BRAIN: brain(), TUMOR: Viscoelastic(tumor(), PRONY_TUMOR)}


PAIRS = {"elastic": elastic_pair, "viscoelastic": viscoelastic_pair, "mixed": mixed_pair}


def region_domain(mesh: VolumetricMesh, element: type[Element], materials: dict[int, Material]) -> SolidDomain:
    return SolidDomain(mesh, materials, {tag: element(mat) for tag, mat in materials.items()})


def add_skin(
    solid: SolidDomain,
    shell: type[Element] = Shell3Linear,
    E: float = 2.0 * E_BRAIN,
    thickness: float = 1.0,
    rho: float = RHO_BRAIN,
) -> CoupledSolidShellDomain:
    skin = Hookean(elastic_parameters(E, 0.3, rho))
    return CoupledSolidShellDomain(solid, ShellDomain(solid.mesh.surface, skin, shell(skin, thickness=thickness)))


def displacement_field(X: np.ndarray, amplitude: float = 0.06) -> np.ndarray:
    """Smooth, non-affine displacement (n_dofs,): F differs in every element and J is not 1."""
    x, y, z = (np.asarray(X) / 10.0).T
    u = np.column_stack([0.9 * x + 0.5 * y * z + 0.3 * x * x, 0.7 * z - 0.5 * y + 0.4 * x * y, 0.6 * x * z - 0.3 * y])
    return 10.0 * amplitude * u.ravel()


def relative_error(actual: np.ndarray | spsp.spmatrix, expected: np.ndarray | spsp.spmatrix) -> float:
    a = actual.toarray() if spsp.issparse(actual) else np.asarray(actual)
    b = expected.toarray() if spsp.issparse(expected) else np.asarray(expected)
    assert a.shape == b.shape
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def evaluate_all(domain: SolidDomain, energy: bool = True) -> dict[str, np.ndarray]:
    """Every assembled quantity at the current displacement."""
    result = {
        "K": domain.assemble_stiffness_matrix().toarray(),
        "M": domain.assemble_mass_matrix().toarray(),
        "f_int": domain.assemble_internal_force_vector(),
        "K_tan": domain.assemble_tangent_stiffness_matrix().toarray(),
    }
    if energy:
        result["energy"] = np.array([domain.compute_strain_energy()])
    return result | domain.compute_element_stresses()


def assert_same(actual: dict[str, np.ndarray], expected: dict[str, np.ndarray], tol: float = 1e-12) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert relative_error(actual[name], value) < tol, name


class IndependentBodies:
    """
    Oracle for a multi-region domain: one single-material ``SolidDomain`` per region, on a mesh that holds
    only this region. Sums over regions are scattered to the shared nodes, element fields put back in place.
    """

    def __init__(self, mesh: VolumetricMesh, element: type[Element], materials: dict[int, Material]) -> None:
        self.mesh = mesh
        self.parts = []
        for tag, mat in materials.items():
            body, ids, nodes = sub_body(mesh, tag)
            dofs = (3 * nodes[:, None] + np.arange(3)).ravel()
            self.parts.append((SolidDomain(body, mat, element(mat)), ids, dofs))

    def update_state(self, u: np.ndarray) -> None:
        for domain, _, dofs in self.parts:
            domain.update_state(u=u[dofs])

    def set_time_step(self, dt: float) -> None:
        for domain, _, _ in self.parts:
            domain.set_time_step(dt)

    def commit_state(self) -> None:
        for domain, _, _ in self.parts:
            domain.commit_state()

    def internal_force(self) -> np.ndarray:
        f = np.zeros(self.mesh.n_dofs)
        for domain, _, dofs in self.parts:
            f[dofs] += domain.assemble_internal_force_vector()
        return f

    def evaluate_all(self, energy: bool = True) -> dict[str, np.ndarray]:
        n, n_e = self.mesh.n_dofs, self.mesh.n_elements
        total: dict[str, np.ndarray] = {}
        for domain, ids, dofs in self.parts:
            for name, value in evaluate_all(domain, energy).items():
                if name in ("K", "M", "K_tan"):
                    total.setdefault(name, np.zeros((n, n)))[np.ix_(dofs, dofs)] += value
                elif name == "f_int":
                    total.setdefault(name, np.zeros(n))[dofs] += value
                elif name == "energy":
                    total[name] = total.get(name, 0.0) + value
                else:
                    total.setdefault(name, np.zeros((n_e, *value.shape[1:])))[ids] = value
        return total


# =============================================================================
# Closed-form reference values
# =============================================================================


def reference_kinematics(mesh: VolumetricMesh, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V_e and F_e = Dx DX^-1 of Tet4 elements, from the edge matrices."""
    corners = mesh.elements[:, :4]
    X, x = mesh.nodes[corners], (mesh.nodes + u.reshape(-1, 3))[corners]
    DX = np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))
    Dx = np.transpose(x[:, 1:] - x[:, :1], (0, 2, 1))
    return np.linalg.det(DX) / 6.0, Dx @ np.linalg.inv(DX)


def neo_hookean_energy(F: np.ndarray, E: float = E_BRAIN, nu: float = NU_BRAIN) -> float:
    """Psi = mu/2 (J^(-2/3) I1 - 3) + K/2 ln(J)^2."""
    J = np.linalg.det(F)
    return 0.25 * E / (1.0 + nu) * (J ** (-2 / 3) * np.sum(F * F) - 3.0) + E / (6.0 * (1.0 - 2.0 * nu)) * np.log(J) ** 2


def mooney_rivlin_energy(F: np.ndarray) -> float:
    """Psi = c10 (J^(-2/3) I1 - 3) + c01 (J^(-4/3) I2 - 3) + K/2 ln(J)^2,  I2 = J^2 tr C^-1."""
    J = np.linalg.det(F)
    I2 = J**2 * np.trace(np.linalg.inv(F.T @ F))
    return (
        C10 * (J ** (-2 / 3) * np.sum(F * F) - 3.0)
        + C01 * (J ** (-4 / 3) * I2 - 3.0)
        + 0.5 * BULK_TUMOR * np.log(J) ** 2
    )


def numerical_pk2(energy: Callable[[np.ndarray], float], F: np.ndarray, step: float = 1e-5) -> np.ndarray:
    """S = F^-1 dPsi/dF by central differences of the closed-form energy."""
    P = np.zeros((3, 3))
    for idx in np.ndindex(3, 3):
        d = np.zeros((3, 3))
        d[idx] = step
        P[idx] = (energy(F + d) - energy(F - d)) / (2.0 * step)
    return np.linalg.solve(F, P)


def region_J_bar(mesh: VolumetricMesh, u: np.ndarray) -> np.ndarray:
    """Contract §1.1 written as loops: J averaged at (node, region), then over the nodes of the element."""
    V, F = reference_kinematics(mesh, u)
    J, tags = np.linalg.det(F), np.asarray(mesh.cell_data["Region"])
    weight: dict[tuple[int, int], float] = {}
    total: dict[tuple[int, int], float] = {}
    for e, conn in enumerate(mesh.elements):
        for a in conn:
            key = (int(a), int(tags[e]))
            weight[key] = weight.get(key, 0.0) + V[e] / 4.0
            total[key] = total.get(key, 0.0) + V[e] / 4.0 * J[e]
    return np.array(
        [
            np.mean([total[int(a), int(tags[e])] / weight[int(a), int(tags[e])] for a in conn])
            for e, conn in enumerate(mesh.elements)
        ]
    )


def hereditary_pk2(
    S0_history: list[np.ndarray], dts: tuple[float, ...], prony: tuple[tuple[float, float], ...]
) -> np.ndarray:
    """
    S(t_n) = g_inf S0(t_n) + sum_m g_m int_0^t_n exp(-(t_n - s)/tau_m) dS0/ds ds with S0 piecewise
    linear in time from S0(0) = 0; each interval in closed form (no recurrence).
    """
    t = np.concatenate([[0.0], np.cumsum(dts[: len(S0_history)])])
    S0 = [np.zeros_like(S0_history[0]), *S0_history]
    S = (1.0 - sum(g for g, _ in prony)) * S0[-1]
    for g, tau in prony:
        for k in range(1, len(t)):
            integral = tau * (np.exp(-(t[-1] - t[k]) / tau) - np.exp(-(t[-1] - t[k - 1]) / tau))
            S = S + g * integral / (t[k] - t[k - 1]) * (S0[k] - S0[k - 1])
    return S


def cauchy_voigt(F: np.ndarray, S: np.ndarray) -> np.ndarray:
    sigma = F @ S @ F.T / np.linalg.det(F)
    return sigma[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]


# =============================================================================
# Region tags of the mesh
# =============================================================================


class TestMeshRegions:
    def test_untagged_mesh_is_region_zero(self) -> None:
        grid, tets, _ = kuhn_grid((1, 1, 1))
        regions = make_mesh(grid, tets).regions
        assert regions.dtype == np.int64
        np.testing.assert_array_equal(regions, np.zeros(6))

    @pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.float32, np.float64])
    def test_integer_values_of_any_type(self, dtype: type) -> None:
        """Mesh files often store tags as floats."""
        grid, tets, _ = kuhn_grid((1, 1, 1))
        regions = make_mesh(grid, tets, np.array([0, 3, 3, 0, 7, 7], dtype=dtype)).regions
        assert regions.dtype == np.int64
        np.testing.assert_array_equal(regions, [0, 3, 3, 0, 7, 7])

    @pytest.mark.parametrize("bad", [0.5, np.nan, np.inf])
    def test_non_integer_values_raise(self, bad: float) -> None:
        grid, tets, _ = kuhn_grid((1, 1, 1))
        mesh = make_mesh(grid, tets, np.array([0, 0, 0, 1, 1, bad]))
        with pytest.raises(ValueError, match="Region"):
            _ = mesh.regions
        with pytest.raises(ValueError, match="Region"):
            SolidDomain(mesh, brain(), Tet4Linear(brain()))

    def test_vector_valued_tags_raise(self) -> None:
        grid, tets, _ = kuhn_grid((1, 1, 1))
        with pytest.raises(ValueError, match="Region"):
            _ = make_mesh(grid, tets, np.zeros((6, 3), dtype=int)).regions

    @pytest.mark.parametrize(
        "operation",
        [
            VolumetricMesh.copy,
            VolumetricMesh.to_quadratic,
            lambda m: m.to_quadratic(reorder=True),
            lambda m: m.to_quadratic().to_linear(),
            VolumetricMesh.reorder_nodes,
            lambda m: m.scale((2.0, 0.5, 3.0)) or m,
        ],
        ids=["copy", "to_quadratic", "to_quadratic_reordered", "to_linear", "reorder_nodes", "scale"],
    )
    def test_tags_stay_with_their_elements(self, operation: Callable[[VolumetricMesh], VolumetricMesh]) -> None:
        """The tag of an element is the one its position gives, whatever the new numbering."""
        mesh = make_bar((4, 2, 2), n_tumor=1)
        result = operation(mesh)
        length = np.ptp(result.nodes[:, 0])
        x = result.nodes[result.elements[:, :4], 0].mean(axis=1)
        np.testing.assert_array_equal(result.regions, np.where(x < 0.25 * length, TUMOR, BRAIN))

    def test_tags_survive_a_file(self, tmp_path: Path) -> None:
        mesh = make_box()
        mesh.save(tmp_path / "mesh.vtu")
        np.testing.assert_array_equal(VolumetricMesh(tmp_path / "mesh.vtu").regions, mesh.regions)


# =============================================================================
# Targets 1 and 6: assembly
# =============================================================================


class TestAssembly:
    @pytest.mark.parametrize("shared", [True, False], ids=["one_object", "equal_objects"])
    @pytest.mark.parametrize("element", [e for e in TET4 + TET10 if e is not Tet4Fbar])
    def test_same_material_everywhere_equals_single_domain(self, element: type[Element], shared: bool) -> None:
        mesh = make_box(element)
        u, mat = displacement_field(mesh.nodes), brain()
        single = SolidDomain(mesh, mat, element(mat))
        several = region_domain(mesh, element, {BRAIN: mat, TUMOR: mat if shared else brain()})
        single.update_state(u=u)
        several.update_state(u=u)
        assert_same(evaluate_all(several), evaluate_all(single))

    @pytest.mark.parametrize("element", TET4 + TET10)
    def test_two_materials_equal_the_sum_of_independent_bodies(self, element: type[Element]) -> None:
        """
        Pi, f, K and M are sums over regions (contract §1). For Tet4Fbar this also states §1.1: J is averaged
        as if the other region did not exist, for the linear stiffness, tangent, force, energy and stress.
        """
        mesh = make_box(element)
        u = displacement_field(mesh.nodes)
        bodies = IndependentBodies(mesh, element, elastic_pair())
        domain = region_domain(mesh, element, elastic_pair())
        bodies.update_state(u)
        domain.update_state(u=u)
        assert_same(evaluate_all(domain), bodies.evaluate_all())

    def test_fbar_with_one_region_per_element_is_the_plain_element(self) -> None:
        """If each element is its own region, its nodal averages contain only itself: J_bar = J, F_bar = F."""
        mesh = make_box()
        mesh.ugrid.cell_data["Region"] = np.arange(mesh.n_elements)
        materials = {e: brain() if e % 2 else tumor() for e in range(mesh.n_elements)}
        u = displacement_field(mesh.nodes)
        fbar, plain = (region_domain(mesh, element, materials) for element in (Tet4Fbar, Tet4TotalLagrangian))
        fbar.update_state(u=u)
        plain.update_state(u=u)
        assert_same(evaluate_all(fbar), evaluate_all(plain), tol=1e-11)

    @pytest.mark.parametrize("pair", ["elastic", "viscoelastic"])
    @pytest.mark.parametrize("element", [*TET4, Tet10TotalLagrangian])
    def test_element_order_does_not_matter(self, element: type[Element], pair: str) -> None:
        """Shuffled elements: the same matrices, and the element fields shuffled with them."""
        mesh = make_box(element)
        order = np.random.default_rng(11).permutation(mesh.n_elements)
        shuffled = make_mesh(mesh.nodes, mesh.elements[order], mesh.regions[order])
        results = []
        for m in (mesh, shuffled):
            domain = region_domain(m, element, PAIRS[pair]())
            for dt, amplitude in ((0.05, 0.03), (0.2, 0.06)):
                domain.set_time_step(dt)
                domain.update_state(u=displacement_field(m.nodes, amplitude))
                domain.assemble_internal_force_vector()
                domain.commit_state()
            results.append(evaluate_all(domain, energy=pair == "elastic"))
        expected = {
            k: v[order] if k.split()[-1] in ("Stress", "Pressure", "Strain") else v for k, v in results[0].items()
        }
        assert_same(results[1], expected)

    @pytest.mark.parametrize("tags", [(5, 900_000), (-7, 3), (2, -1)], ids=str)
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    def test_tag_values_do_not_matter(self, element: type[Element], tags: tuple[int, int]) -> None:
        """Non-contiguous and negative tags; (2, -1) also reverses the ascending order of the regions."""
        mesh, renamed = make_box(), make_box()
        new = dict(zip((BRAIN, TUMOR), tags, strict=True))
        renamed.ugrid.cell_data["Region"] = np.array([new[t] for t in mesh.regions.tolist()])
        results = []
        for m, materials in ((mesh, elastic_pair()), (renamed, {new[t]: mat for t, mat in elastic_pair().items()})):
            domain = region_domain(m, element, materials)
            domain.update_state(u=displacement_field(m.nodes))
            results.append(evaluate_all(domain))
        assert_same(results[1], results[0])

    @pytest.mark.parametrize("element", HYPERELASTIC)
    def test_materials_receive_global_element_indices(self, element: type[Element]) -> None:
        """Contract §4.1: the history arrays are indexed by the element number in the whole mesh."""

        class Recorder(Viscoelastic):
            seen: set[int]

            def compute_stress_and_tangent(
                self, deformation_gradient: np.ndarray, elem_index: int | None = None, quad_index: int | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
                self.seen.add(elem_index)
                return super().compute_stress_and_tangent(deformation_gradient, elem_index, quad_index)

            def compute_stress(self, deformation_gradient: np.ndarray, elem_index: int) -> np.ndarray:
                self.seen.add(elem_index)
                return super().compute_stress(deformation_gradient, elem_index)

        mesh = make_box(element)
        materials = {tag: Recorder(brain(), PRONY_BRAIN) for tag in (BRAIN, TUMOR)}
        domain = region_domain(mesh, element, materials)
        domain.set_time_step(0.1)
        for evaluate in (
            domain.assemble_internal_force_vector,
            domain.assemble_tangent_stiffness_matrix,
            domain.compute_element_stresses,
        ):
            for mat in materials.values():
                mat.seen = set()
            evaluate()
            for tag, mat in materials.items():
                assert mat.seen == set(np.flatnonzero(mesh.regions == tag).tolist())


# =============================================================================
# Targets 2 and 3: analytical solutions
# =============================================================================


def bar_supports(mesh: VolumetricMesh, n_dofs: int | None = None) -> DirichletManager:
    """Symmetry planes x = 0, y = 0, z = 0: no rigid motion, free lateral contraction."""
    manager = DirichletManager(mesh.n_dofs if n_dofs is None else n_dofs)
    for axis in range(3):
        manager.add_constraint(DirichletConstraint(np.flatnonzero(mesh.nodes[:, axis] < 1e-9), components=(axis,)))
    return manager


def bar_traction(mesh: VolumetricMesh, traction: float) -> np.ndarray:
    L = mesh.nodes[:, 0].max()
    return face_load(mesh, mesh.nodes[:, 0] > L - 1e-9, lambda n: traction * n)


class TestSeriesBar:
    """nu = 0: every section carries the traction t, so eps_r = t / E_r and u_end = t (L1/E1 + L2/E2)."""

    E = {TUMOR: 12000.0, BRAIN: 3000.0}

    @pytest.mark.parametrize("element", [Tet4Linear, Tet10Linear, Tet4Fbar])
    def test_displacement_and_stress(self, element: type[Element]) -> None:
        mesh = make_bar((3, 2, 2), n_tumor=1, jitter=0.15)
        mesh = mesh.to_quadratic() if element in TET10 else mesh
        materials = {tag: Hookean(elastic_parameters(E, 0.0)) for tag, E in self.E.items()}
        domain = region_domain(mesh, element, materials)
        t = 1e-3  # Pa: strains of 1e-7, so the stress output (finite strain) agrees to about 1e-6
        result = LinearStaticAnalysis(domain).solve(bar_supports(mesh), bar_traction(mesh, t), verbose=False)

        x = mesh.nodes[:, 0]
        u = np.zeros((mesh.n_nodes, 3))
        u[:, 0] = t * (np.minimum(x, 10.0) / self.E[TUMOR] + np.maximum(x - 10.0, 0.0) / self.E[BRAIN])
        assert relative_error(result.displacement, u.ravel()) < 1e-9
        assert result.displacement.reshape(-1, 3)[x > 30.0 - 1e-9, 0] == pytest.approx(
            t * (10.0 / self.E[TUMOR] + 20.0 / self.E[BRAIN]), rel=1e-9
        )

        domain.update_state(u=result.displacement)
        fields = domain.compute_element_stresses()
        np.testing.assert_allclose(fields["Cauchy Stress"][:, 0], t, rtol=1e-5)
        strain = np.where(mesh.regions == TUMOR, t / self.E[TUMOR], t / self.E[BRAIN])
        np.testing.assert_allclose(fields["Green-Lagrange Strain"][:, 0], strain, rtol=1e-5)

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar])
    def test_finite_strain(self, element: type[Element]) -> None:
        """
        St. Venant-Kirchhoff with nu = 0 at large load: per region the nominal stress P = E lam (lam^2 - 1)/2
        equals the dead traction, so u_end = sum_r L_r (lam_r - 1). F = diag(lam, 1, 1) is uniform per region,
        and region-wise averaging keeps J_bar = J; averaging across the interface would not.
        """
        mesh = make_bar((2, 1, 1), n_tumor=1)
        materials = {tag: Hookean(elastic_parameters(E, 0.0)) for tag, E in self.E.items()}
        domain = region_domain(mesh, element, materials)
        t = 700.0
        result = NonlinearStaticAnalysis(domain).solve(
            bar_supports(mesh), bar_traction(mesh, t), n_steps=2, nr_tol=1e-11, verbose=False
        )
        end = 0.0
        for E in self.E.values():
            roots = np.roots([0.5 * E, 0.0, -0.5 * E, -t])
            end += 10.0 * (max(r.real for r in roots if abs(r.imag) < 1e-12) - 1.0)
        ux = np.asarray(result.displacement).reshape(-1, 3)[mesh.nodes[:, 0] > 20.0 - 1e-9, 0]
        np.testing.assert_allclose(ux, end, rtol=1e-9)


class TwoLayerSphere:
    """
    u_r = A1 r in the core (r < a), A2 r + B2/r^2 in the layer, sigma_r(b) = -p.

    sigma_r = 3 K A - 4 G B / r^3 and sigma_theta = 3 K A + 2 G B / r^3 (Lame solution; Timoshenko &
    Goodier, Theory of Elasticity, §136). The mean stress 3 K_r A_r is uniform in each region and jumps at a.
    """

    a, b, p = 10.0, 20.0, 1.0
    E = {TUMOR: 15000.0, BRAIN: 3000.0}
    nu = {TUMOR: 0.3, BRAIN: 0.4}

    def __init__(self) -> None:
        self.K = {r: self.E[r] / (3.0 * (1.0 - 2.0 * self.nu[r])) for r in self.E}
        self.G = {r: self.E[r] / (2.0 * (1.0 + self.nu[r])) for r in self.E}
        K1, K2, G2, a, b = self.K[TUMOR], self.K[BRAIN], self.G[BRAIN], self.a, self.b
        system = [[a, -a, -1.0 / a**2], [3 * K1, -3 * K2, 4 * G2 / a**3], [0.0, 3 * K2, -4 * G2 / b**3]]
        A1, A2, B2 = np.linalg.solve(system, [0.0, 0.0, -self.p])
        self.A, self.B = {TUMOR: A1, BRAIN: A2}, {TUMOR: 0.0, BRAIN: B2}

    def u(self, r: np.ndarray, tag: int) -> np.ndarray:
        r = np.asarray(r, dtype=float)
        return self.A[tag] * r + (self.B[tag] / r**2 if tag == BRAIN else 0.0)

    def displacement(self, X: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(X, axis=1)
        safe = np.where(r > 0.0, r, 1.0)
        return ((np.where(r <= self.a, self.u(safe, TUMOR), self.u(safe, BRAIN)) / safe)[:, None] * X).ravel()

    def solve(self, element: type[Element], n: int) -> tuple[SolidDomain, np.ndarray]:
        mesh = make_sphere_octant(n, self.b)
        outer = np.linalg.norm(mesh.nodes, axis=1) > self.b * (1.0 - 1e-9)
        if element in TET10:
            mesh = mesh.to_quadratic()
            outer = np.concatenate([outer, np.zeros(mesh.n_nodes - len(outer), dtype=bool)])
        materials = {r: Hookean(elastic_parameters(self.E[r], self.nu[r])) for r in self.E}
        domain = region_domain(mesh, element, materials)
        f = face_load(mesh, outer, lambda normal: -self.p * normal)
        result = LinearStaticAnalysis(domain).solve(bar_supports(mesh), f, verbose=False)
        domain.update_state(u=result.displacement)
        return domain, result.displacement

    def errors(self, element: type[Element], n: int) -> tuple[float, float]:
        """Relative L2 errors (mass-weighted) of the displacement, and of the pressure per element."""
        domain, u = self.solve(element, n)
        mesh = domain.mesh
        exact = self.displacement(mesh.nodes)
        ones = Hookean(elastic_parameters(1.0, 0.0, rho=1.0))
        M = SolidDomain(mesh, ones, element(ones)).assemble_mass_matrix()
        error_u = np.sqrt((u - exact) @ M @ (u - exact) / (exact @ M @ exact))
        pressure = domain.compute_element_stresses()["Hydrostatic Pressure"]
        expected = np.where(mesh.regions == TUMOR, *(-3.0 * self.K[r] * self.A[r] for r in (TUMOR, BRAIN)))
        V = mesh.volumes
        return float(error_u), float(np.sqrt(V @ (pressure - expected) ** 2 / (V @ expected**2)))


class TestTwoLayerSphere:
    def test_reference_solution_satisfies_the_field_equations(self) -> None:
        """
        Stresses from Hooke's law applied to numerical derivatives of u_r: radial equilibrium
        d sigma_r/dr + 2 (sigma_r - sigma_theta)/r = 0, continuity at a, traction at b.
        """
        ref = TwoLayerSphere()

        def stress(r: float, tag: int, h: float = 1e-3) -> tuple[float, float]:
            eps_r = float(ref.u(r + h, tag) - ref.u(r - h, tag)) / (2 * h)
            eps_t = float(ref.u(r, tag)) / r
            lam = ref.K[tag] - 2.0 * ref.G[tag] / 3.0
            trace = eps_r + 2.0 * eps_t
            return lam * trace + 2 * ref.G[tag] * eps_r, lam * trace + 2 * ref.G[tag] * eps_t

        assert ref.u(ref.a, TUMOR) == pytest.approx(float(ref.u(ref.a, BRAIN)), rel=1e-12)
        assert stress(ref.a, TUMOR)[0] == pytest.approx(stress(ref.a, BRAIN)[0], rel=1e-6)
        assert stress(ref.b, BRAIN)[0] == pytest.approx(-ref.p, rel=1e-6)
        for r, tag in ((3.0, TUMOR), (12.0, BRAIN), (18.0, BRAIN)):
            slope = (stress(r + 0.01, tag)[0] - stress(r - 0.01, tag)[0]) / 0.02
            sigma_r, sigma_t = stress(r, tag)
            assert abs(slope + 2.0 * (sigma_r - sigma_t) / r) < 1e-5 * ref.p / ref.b
        # The two materials matter: both homogeneous spheres, u = -p r / (3 K), are far from it
        for tag in (TUMOR, BRAIN):
            assert abs(-ref.p * ref.b / (3 * ref.K[tag]) / ref.u(ref.b, BRAIN) - 1.0) > 0.05

    @pytest.mark.parametrize(
        ("element", "rate_u", "rate_p"),
        [(Tet4Linear, 2.0, 1.0), (Tet4Fbar, 2.0, 1.0), (Tet10Linear, 2.0, 2.0)],
    )
    def test_error_falls_under_refinement(self, element: type[Element], rate_u: float, rate_p: float) -> None:
        """
        Theory: h^2 for u and h for the stress of Tet4. Flat facets describe the sphere to h^2, which limits
        Tet10 to 2 as well. The meshes are too coarse for the full rate, which the u error of Tet4 approaches
        from below (1.6, 1.8, 1.9 for n = 8, 12, 16), so 0.6 below the theory is allowed.
        """
        ref = TwoLayerSphere()
        coarse, fine = ref.errors(element, 4), ref.errors(element, 8)
        assert np.log2(coarse[0] / fine[0]) > rate_u - 0.6
        assert np.log2(coarse[1] / fine[1]) > rate_p - 0.6
        assert fine[0] < 0.03


# =============================================================================
# Target 4: finite differences
# =============================================================================


class TestDerivatives:
    @pytest.mark.parametrize("element", HYPERELASTIC)
    def test_energy_force_tangent(self, element: type[Element]) -> None:
        """
        f = dPi/du along random directions, and K_tan = df/du column by column (Tet4) or along the same
        directions (Tet10). Element-wise random displacements are added so that no mode is smooth.
        """
        mesh = make_box(element)
        domain = region_domain(mesh, element, elastic_pair())
        rng = np.random.default_rng(8)
        u = displacement_field(mesh.nodes, 0.08) + 0.15 * rng.uniform(-1.0, 1.0, mesh.n_dofs)

        def at(w: np.ndarray, quantity: str) -> np.ndarray:
            domain.update_state(u=w)
            return getattr(domain, quantity)()

        f, K = at(u, "assemble_internal_force_vector"), at(u, "assemble_tangent_stiffness_matrix")
        assert abs(K - K.T).max() < 1e-11 * abs(K).max()
        directions = np.eye(mesh.n_dofs) if element in TET4 else rng.normal(size=(12, mesh.n_dofs))
        step = 1e-4 if element in TET4 else 2e-5  # mm, for edges of 10 mm
        slope, columns = [], []
        for d in directions:
            slope.append(
                (at(u + step * d, "compute_strain_energy") - at(u - step * d, "compute_strain_energy")) / (2 * step)
            )
            columns.append(
                (
                    at(u + step * d, "assemble_internal_force_vector")
                    - at(u - step * d, "assemble_internal_force_vector")
                )
                / (2 * step)
            )
        assert relative_error(np.array(slope), directions @ f) < 1e-6
        assert relative_error(np.array(columns), (K @ directions.T).T) < 1e-6

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet4Fbar])
    def test_energy_equals_closed_form(self, element: type[Element]) -> None:
        """Pi = sum_e V_e Psi_r(F_e), with F_bar = (J_bar/J)^(1/3) F and region-wise J_bar for F-bar."""
        mesh = make_box()
        u = displacement_field(mesh.nodes)
        domain = region_domain(mesh, element, elastic_pair())
        domain.update_state(u=u)
        V, F = reference_kinematics(mesh, u)
        if element is Tet4Fbar:
            F = np.cbrt(region_J_bar(mesh, u) / np.linalg.det(F))[:, None, None] * F
        psi = {BRAIN: neo_hookean_energy, TUMOR: mooney_rivlin_energy}
        tags = np.asarray(mesh.cell_data["Region"]).tolist()
        expected = sum(V[e] * psi[tag](F[e]) for e, tag in enumerate(tags))
        assert domain.compute_strain_energy() == pytest.approx(expected, rel=1e-11)

    def test_rigid_motion_gives_no_force_and_no_stress(self) -> None:
        mesh = make_box()
        Q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
        Q *= np.sign(np.linalg.det(Q))
        u = (mesh.nodes @ Q.T + [3.0, -8.0, 5.0] - mesh.nodes).ravel()
        for element in (Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet4Fbar):
            domain = region_domain(mesh, element, elastic_pair())
            domain.update_state(u=u)
            assert np.abs(domain.assemble_internal_force_vector()).max() < 1e-9 * E_BRAIN * 100.0
            assert np.abs(domain.compute_element_stresses()["Cauchy Stress"]).max() < 1e-9 * E_BRAIN


# =============================================================================
# Target 5: mass and gravity
# =============================================================================


class TestMass:
    RHO = {BRAIN: RHO_BRAIN, TUMOR: RHO_TUMOR}

    def element_masses(self, mesh: VolumetricMesh) -> np.ndarray:
        V, _ = reference_kinematics(mesh, np.zeros(mesh.n_dofs))
        return V * np.array([self.RHO[t] for t in np.asarray(mesh.cell_data["Region"]).tolist()])

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar, Tet10TotalLagrangian])
    def test_total_mass_centre_and_gravity(self, element: type[Element]) -> None:
        mesh = make_box(element)
        M = region_domain(mesh, element, elastic_pair()).assemble_mass_matrix()
        m = self.element_masses(mesh)
        centroids = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
        for axis in np.eye(3):
            rigid = np.tile(axis, mesh.n_nodes)
            assert rigid @ M @ rigid == pytest.approx(m.sum(), rel=1e-12)
            # First moment: the mass sits in the right region, not only in the right amount
            moments = (M @ rigid).reshape(-1, 3) @ axis @ mesh.nodes
            np.testing.assert_allclose(moments, m @ centroids, rtol=1e-12)
        g = np.array([1200.0, -300.0, -9810.0])
        force = GravityLoad(g).compute_force_vector(M).reshape(-1, 3)
        np.testing.assert_allclose(force.sum(axis=0), m.sum() * g, rtol=1e-12)
        torque = np.cross(mesh.nodes, force).sum(axis=0)
        np.testing.assert_allclose(torque, np.cross(m @ centroids, g), rtol=1e-10)

    def test_kinetic_energy_of_a_moving_tumor(self) -> None:
        """v = v0 on the tumor nodes only is not rigid; v = v0 everywhere is: E_k = m v0^2 / 2."""
        mesh = make_box()
        domain = region_domain(mesh, Tet4TotalLagrangian, elastic_pair())
        domain.update_state(v=np.tile([3.0, 4.0, 0.0], mesh.n_nodes))
        assert domain.compute_kinetic_energy() == pytest.approx(12.5 * self.element_masses(mesh).sum(), rel=1e-12)

    def test_coupled_mass(self) -> None:
        """Solid regions plus the skin, rho_s * thickness * area."""
        mesh = make_box()
        thickness, rho_skin = 0.7, 3000e-6
        domain = add_skin(region_domain(mesh, Tet4TotalLagrangian, elastic_pair()), thickness=thickness, rho=rho_skin)
        M = domain.assemble_mass_matrix()
        X = mesh.nodes[domain.shell_domain.mesh.node_indices[domain.shell_domain.mesh.elements]]
        area = 0.5 * np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1).sum()
        rigid = np.concatenate([np.tile([0.0, 0.0, 1.0], mesh.n_nodes), np.zeros(domain.n_dofs - mesh.n_dofs)])
        expected = self.element_masses(mesh).sum() + rho_skin * thickness * area
        assert rigid @ M @ rigid == pytest.approx(expected, rel=1e-10)

    def test_buoyancy_without_solid_density(self) -> None:
        """Archimedes: the buoyant force is rho_f V g, whatever the densities of the regions."""
        mesh = make_box()
        domain = region_domain(mesh, Tet4TotalLagrangian, elastic_pair())
        force = BuoyancyLoad(fluid_density=1000e-6).compute_force_vector(domain).reshape(-1, 3).sum(axis=0)
        V, _ = reference_kinematics(mesh, np.zeros(mesh.n_dofs))
        np.testing.assert_allclose(force, [0.0, 0.0, 1000e-6 * 9810.0 * V.sum()], atol=1e-9 * V.sum())


# =============================================================================
# Target 7: F-bar
# =============================================================================


class TestFbarRegions:
    def test_other_region_does_not_matter(self) -> None:
        """At fixed u, the brain's forces and stresses are the same with a stiffer tumor, also at the interface."""
        mesh = make_box()
        u = displacement_field(mesh.nodes)
        stiff = NeoHookean(elastic_parameters(50.0 * E_BRAIN, 0.3))
        in_brain = mesh.regions == BRAIN
        brain_only = np.setdiff1d(mesh.elements[in_brain], mesh.elements[~in_brain])
        forces, stresses = [], []
        for tumor_material in (tumor(), stiff):
            domain = region_domain(mesh, Tet4Fbar, {BRAIN: brain(), TUMOR: tumor_material})
            domain.update_state(u=u)
            f = domain.assemble_internal_force_vector().reshape(-1, 3)
            stresses.append(domain.compute_element_stresses()["Cauchy Stress"])
            forces.append(f)
        np.testing.assert_array_equal(stresses[0][in_brain], stresses[1][in_brain])
        np.testing.assert_allclose(forces[0][brain_only], forces[1][brain_only], rtol=1e-12)
        assert relative_error(stresses[0][~in_brain], stresses[1][~in_brain]) > 0.5

    def test_J_bar_jumps_at_the_interface(self) -> None:
        """
        A uniform dilatation of the tumor alone, extended by zero gradient jump: in a bar with F = diag(lam_r, 1, 1)
        per region, the pressure is uniform in each region and equals K_r ln(J_r) / J_r.
        """
        mesh = make_bar((4, 1, 1), n_tumor=2)
        x = mesh.nodes[:, 0]
        stretch = {TUMOR: 1.2, BRAIN: 0.9}
        u = np.zeros((mesh.n_nodes, 3))
        u[:, 0] = np.minimum(x, 20.0) * 0.2 + np.maximum(x - 20.0, 0.0) * (-0.1)
        domain = region_domain(mesh, Tet4Fbar, elastic_pair())
        domain.update_state(u=u.ravel())
        bulk = {BRAIN: E_BRAIN / (3.0 * (1.0 - 2.0 * NU_BRAIN)), TUMOR: BULK_TUMOR}
        expected = [-bulk[t] * np.log(stretch[t]) / stretch[t] for t in mesh.regions.tolist()]
        pressure = domain.compute_element_stresses()["Hydrostatic Pressure"]
        np.testing.assert_allclose(pressure, expected, rtol=1e-10)

    @pytest.mark.parametrize("nu", [0.45, 0.499])
    def test_never_stiffer_than_plain_tet4(self, nu: float) -> None:
        """
        K_Tet4 - K_Fbar is positive semidefinite. For small strain the two energies share the deviatoric part and
        differ in sum_e V_e K_r tr_e^2 / 2 against the same with averaged traces. The averaging operator M of a
        region has non-negative rows that sum to 1, and V_e M_ef is symmetric, so by Jensen's inequality it does
        not increase that sum. Hence region-wise averaging cannot lock more than Tet4, for any interface.
        """
        mesh = make_box(cells=(2, 2, 2))
        materials = {tag: NeoHookean(elastic_parameters(E, nu)) for tag, E in ((BRAIN, 3000.0), (TUMOR, 30000.0))}
        K = {e: region_domain(mesh, e, materials).assemble_stiffness_matrix().toarray() for e in (Tet4Linear, Tet4Fbar)}
        difference = np.linalg.eigvalsh(K[Tet4Linear] - K[Tet4Fbar])
        assert difference[0] > -1e-11 * difference[-1]
        assert np.linalg.eigvalsh(K[Tet4Fbar])[0] > -1e-11 * np.linalg.eigvalsh(K[Tet4Fbar])[-1]

    def test_single_element_evaluation_of_another_region_raises(self) -> None:
        """An element object must not evaluate an element of the other region with a missing J_bar."""
        mesh = make_box()
        domain = region_domain(mesh, Tet4Fbar, elastic_pair())
        domain.assemble_internal_force_vector()
        e = int(np.flatnonzero(mesh.regions == BRAIN)[0])
        wrong = domain.element_at(int(np.flatnonzero(mesh.regions == TUMOR)[0]))
        with pytest.raises(ValueError, match="region"):
            wrong.compute_nonlinear_force_and_tangent_stiffness(
                mesh.nodes[mesh.elements[e]], np.zeros((4, 3)), elem_index=e
            )

    def test_moved_nodes_reach_every_region(self) -> None:
        """Each region caches its geometry; replacing the coordinates must renew all caches."""
        mesh = make_box()
        domain = region_domain(mesh, Tet4Fbar, elastic_pair())
        domain.update_state(u=displacement_field(mesh.nodes))
        evaluate_all(domain)
        mesh.nodes = 1.7 * mesh.nodes
        fresh = region_domain(mesh.copy(), Tet4Fbar, elastic_pair())
        for d in (domain, fresh):
            d.update_state(u=displacement_field(mesh.nodes, 0.03))
        assert_same(evaluate_all(domain), evaluate_all(fresh))

    def test_inversion_reports_the_global_element(self) -> None:
        """The error names an element that is inverted in the numbering of the whole mesh, not of its region."""
        mesh = make_box()
        far = int(np.argmax(mesh.nodes @ [1.0, 1.0, 1.0]))  # corner of the brain, away from the tumor
        u = np.zeros((mesh.n_nodes, 3))
        u[far] = [-14.0, -14.0, -14.0]
        inverted = np.flatnonzero(np.linalg.det(reference_kinematics(mesh, u)[1]) <= 0.0)
        assert 0 < len(inverted) and np.all(mesh.regions[inverted] == BRAIN)
        domain = region_domain(mesh, Tet4Fbar, elastic_pair())
        domain.update_state(u=u.ravel())
        with pytest.raises(ValueError, match="element") as error:
            domain.assemble_internal_force_vector()
        reported = int(str(error.value).split("element ")[1].split(":")[0])
        assert reported == inverted[0]


# =============================================================================
# Target 8: material history
# =============================================================================


def history_path(domain: SolidDomain | IndependentBodies, n_steps: int, u_of: Callable[[int], np.ndarray]) -> None:
    """Advances the history over the first ``n_steps`` of TIME_STEPS; the last step is not committed."""
    for n in range(n_steps):
        domain.set_time_step(TIME_STEPS[n])
        domain.update_state(u=u_of(n))
        if isinstance(domain, IndependentBodies):
            domain.internal_force()
        else:
            domain.assemble_internal_force_vector()
        if n < n_steps - 1:
            domain.commit_state()


def ramp(mesh: VolumetricMesh) -> Callable[[int], np.ndarray]:
    amplitudes = (0.03, 0.06, 0.06, 0.02, 0.05)
    return lambda n: displacement_field(mesh.nodes, amplitudes[n])


class TestHistory:
    PRONY = {BRAIN: PRONY_BRAIN, TUMOR: PRONY_TUMOR}

    @pytest.mark.parametrize("pair", ["viscoelastic", "mixed"])
    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian])
    def test_each_region_follows_its_own_hereditary_integral(self, element: type[Element], pair: str) -> None:
        """S of each element = convolution of its elastic S0 = 2 dPsi_r/dC with the Prony series of its region."""
        mesh = make_box()
        domain = region_domain(mesh, element, PAIRS[pair]())
        u_of = ramp(mesh)
        history_path(domain, len(TIME_STEPS), u_of)
        F = [reference_kinematics(mesh, u_of(n))[1] for n in range(len(TIME_STEPS))]
        psi = {BRAIN: neo_hookean_energy, TUMOR: mooney_rivlin_energy}
        expected = []
        for e, tag in enumerate(np.asarray(mesh.cell_data["Region"]).tolist()):
            S = [numerical_pk2(psi[tag], F_n[e]) for F_n in F]
            relaxes = pair == "viscoelastic" or tag == TUMOR
            expected.append(
                cauchy_voigt(F[-1][e], hereditary_pk2(S, TIME_STEPS, self.PRONY[tag]) if relaxes else S[-1])
            )
        for _ in range(2):  # before and after the commit
            assert relative_error(domain.compute_element_stresses()["Cauchy Stress"], np.array(expected)) < 1e-7
            domain.commit_state()

    @pytest.mark.parametrize("pair", ["viscoelastic", "mixed"])
    @pytest.mark.parametrize("element", HYPERELASTIC)
    def test_equals_independent_bodies(self, element: type[Element], pair: str) -> None:
        mesh = make_box(element)
        domain, bodies = region_domain(mesh, element, PAIRS[pair]()), IndependentBodies(mesh, element, PAIRS[pair]())
        for d in (domain, bodies):
            history_path(d, 4, ramp(mesh))
        assert_same(evaluate_all(domain, energy=False), bodies.evaluate_all(energy=False))

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar, Tet10TotalLagrangian])
    def test_shared_material_object(self, element: type[Element]) -> None:
        """One viscoelastic object in both regions = two equal objects."""
        mesh, shared = make_box(element), Viscoelastic(brain(), PRONY_BRAIN)
        results = []
        for other in (shared, Viscoelastic(brain(), PRONY_BRAIN)):
            domain = region_domain(mesh, element, {BRAIN: shared, TUMOR: other})
            history_path(domain, 4, ramp(mesh))
            results.append(evaluate_all(domain, energy=False))
        assert_same(results[0], results[1])

    @pytest.mark.parametrize("element", HYPERELASTIC)
    def test_evaluation_changes_no_committed_state(self, element: type[Element]) -> None:
        mesh = make_box(element)
        domain = region_domain(mesh, element, viscoelastic_pair())
        reference = region_domain(mesh, element, viscoelastic_pair())
        for d in (domain, reference):
            history_path(d, 3, ramp(mesh))
        u, history = domain.u.copy(), domain.get_history_variables()
        first, second = (evaluate_all(domain, energy=False) for _ in range(2))
        for name in first:
            np.testing.assert_array_equal(first[name], second[name], err_msg=name)
        np.testing.assert_array_equal(domain.u, u)
        for name, value in domain.get_history_variables().items():
            np.testing.assert_array_equal(value, history[name], err_msg=name)
        domain.commit_state()
        reference.commit_state()
        for name, value in reference.get_history_variables().items():
            np.testing.assert_allclose(domain.get_history_variables()[name], value, rtol=1e-13, err_msg=name)

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_revert_restores_every_region(self, coupled: bool) -> None:
        """A rejected trial leaves no trace: the next accepted step is the one without the trial."""
        mesh = make_box()
        results = []
        for with_trial in (True, False):
            solid = region_domain(mesh, Tet4TotalLagrangian, viscoelastic_pair())
            domain = add_skin(solid) if coupled else solid

            def evaluate(dt: float, amplitude: float, domain: Domain = domain) -> np.ndarray:
                u = np.zeros(domain.n_dofs)
                u[: mesh.n_dofs] = displacement_field(mesh.nodes, amplitude)
                domain.set_time_step(dt)
                domain.update_state(u=u)
                return domain.assemble_internal_force_vector()

            evaluate(0.02, 0.03)
            domain.commit_state()
            if with_trial:
                evaluate(1.0, 0.1)
                domain.revert_state()
                domain.commit_state()  # commits the restored state, so nothing changes
            results.append(evaluate(0.1, 0.04))
        np.testing.assert_array_equal(results[0], results[1])

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_reset_returns_to_the_virgin_state(self, coupled: bool) -> None:
        mesh = make_box()

        def build() -> SolidDomain | CoupledSolidShellDomain:
            solid = region_domain(mesh, Tet4TotalLagrangian, viscoelastic_pair())
            return add_skin(solid) if coupled else solid

        used, fresh = build(), build()
        rng = np.random.default_rng(4)
        u = 0.3 * rng.uniform(-1.0, 1.0, used.n_dofs)
        used.set_time_step(0.1)
        used.update_state(u=u, v=u, a=u)
        used.assemble_internal_force_vector()
        used.commit_state()
        used.reset_state()
        for vector in (used.u, used.v, used.a, used.displacement):
            assert not np.any(vector)
        assert np.abs(used.assemble_internal_force_vector()).max() < 1e-8  # uN; round-off of F - I
        if coupled:
            assert not np.any(used.solid_domain.u)
            assert not np.any(used.shell_domain.u)
        assert not any(np.any(value) for value in used.get_history_variables().values())
        for d in (used, fresh):
            d.set_time_step(0.2)
            d.update_state(u=0.5 * u)
        np.testing.assert_array_equal(used.assemble_internal_force_vector(), fresh.assemble_internal_force_vector())

    def test_has_material_history(self) -> None:
        mesh = make_box()
        for pair, expected in (("elastic", False), ("mixed", True), ("viscoelastic", True)):
            solid = region_domain(mesh, Tet4TotalLagrangian, PAIRS[pair]())
            assert solid.has_material_history is expected
            assert add_skin(solid).has_material_history is expected


class TestCheckpoint:
    """Contract §4.1: keys, errors, and restart from a file."""

    def advanced(self, materials: dict[int, Material], element: type[Element] = Tet4TotalLagrangian) -> SolidDomain:
        mesh = make_box(element)
        domain = region_domain(mesh, element, materials)
        history_path(domain, 3, ramp(mesh))
        domain.commit_state()
        return domain

    def test_keys(self) -> None:
        def keys(materials: dict[int, Material]) -> set[str]:
            return set(self.advanced(materials).get_history_variables())

        shared = Viscoelastic(brain(), PRONY_BRAIN)
        assert keys(viscoelastic_pair()) == {"region0_Q", "region0_S0_prev", "region1_Q", "region1_S0_prev"}
        assert keys(mixed_pair()) == {"region1_Q", "region1_S0_prev"}
        assert keys({BRAIN: shared, TUMOR: shared}) == {"Q", "S0_prev"}
        assert keys(elastic_pair()) == set()

    def test_shared_material_is_stored_under_its_lowest_tag(self) -> None:
        mesh = make_box()
        tags = np.where(mesh.regions == TUMOR, 12, 4)
        tags[np.flatnonzero(mesh.regions == BRAIN)[:6]] = -3
        mesh.ugrid.cell_data["Region"] = tags
        shared, other = Viscoelastic(brain(), PRONY_BRAIN), Viscoelastic(tumor(), PRONY_TUMOR)
        domain = region_domain(mesh, Tet4TotalLagrangian, {12: shared, 4: other, -3: shared})
        assert set(domain.get_history_variables()) == {"region-3_Q", "region-3_S0_prev", "region4_Q", "region4_S0_prev"}

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Fbar, Tet10TotalLagrangian])
    def test_file_round_trip(self, element: type[Element], tmp_path: Path) -> None:
        """The restarted domain gives the same next step as the one that kept running."""
        domain = self.advanced(viscoelastic_pair(), element)
        with SimulationWriter(tmp_path / "run", mesh=domain.mesh, format="xdmf") as writer:
            writer.write_checkpoint(step=3, time=0.12, dt=0.05, domain=domain)
        restarted = region_domain(domain.mesh, element, viscoelastic_pair())
        SimulationCheckpoint.from_file(tmp_path / "run").apply_to_domain(restarted)
        np.testing.assert_array_equal(restarted.u, domain.u)
        assert_same(restarted.compute_element_stresses(), domain.compute_element_stresses())
        for d in (domain, restarted):
            d.set_time_step(0.3)
            d.update_state(u=displacement_field(d.mesh.nodes, 0.02))
        np.testing.assert_array_equal(
            restarted.assemble_internal_force_vector(), domain.assemble_internal_force_vector()
        )

    @pytest.mark.parametrize("mapping", [False, True], ids=["single", "shared_by_regions"])
    def test_old_single_material_file_loads(self, mapping: bool, tmp_path: Path) -> None:
        """
        A file with the plain names Q and S0_prev, written here by hand as the exact history after a step strain at
        t = 0 held for T: S0_prev = S0 and Q_m = g_m exp(-T/tau_m) S0. Held for another dt the stress is
        S0 (g_inf + sum_m g_m exp(-(T + dt)/tau_m)).
        """
        mesh = make_box()
        u, T, dt = displacement_field(mesh.nodes), 0.1, 0.25
        _, F = reference_kinematics(mesh, u)
        S0 = np.array([numerical_pk2(neo_hookean_energy, F_e) for F_e in F])
        with h5py.File(tmp_path / "old.h5", "w") as h5:
            group = h5.create_group("checkpoints/latest")
            group.attrs.update({"step": 4, "time": T, "dt": dt, "metadata_json": "{}"})
            for name, value in (("u", u), ("v", 0.0 * u), ("a", 0.0 * u)):
                group.create_dataset(name, data=value)
            history = group.create_group("history_variables")
            history.create_dataset("S0_prev", data=S0)
            history.create_dataset("Q", data=np.array([g * np.exp(-T / tau) * S0 for g, tau in PRONY_BRAIN]))

        mat = Viscoelastic(brain(), PRONY_BRAIN)
        element = Tet4TotalLagrangian(mat)
        domain = (
            region_domain(mesh, Tet4TotalLagrangian, {BRAIN: mat, TUMOR: mat})
            if mapping
            else SolidDomain(mesh, mat, element)
        )
        SimulationCheckpoint.from_file(tmp_path / "old.h5").apply_to_domain(domain)
        domain.assemble_internal_force_vector()
        g = 1.0 - sum(g for g, _ in PRONY_BRAIN) + sum(g * np.exp(-(T + dt) / tau) for g, tau in PRONY_BRAIN)
        expected = np.array([cauchy_voigt(F_e, g * S_e) for F_e, S_e in zip(F, S0, strict=True)])
        assert relative_error(domain.compute_element_stresses()["Cauchy Stress"], expected) < 1e-7

    def test_wrong_regions_raise(self) -> None:
        two = self.advanced(viscoelastic_pair())
        full = two.get_history_variables()
        mesh = two.mesh
        single = SolidDomain(mesh, mat := Viscoelastic(brain(), PRONY_BRAIN), Tet4TotalLagrangian(mat))
        missing = {k: v for k, v in full.items() if k != "region1_Q"}
        renamed = {k.replace("region1", "region7"): v for k, v in full.items()}
        for domain, history in (
            (two, missing),
            (two, renamed),
            (two, full | {"region2_Q": full["region0_Q"]}),
            (two, {}),
            (two, single.get_history_variables()),
            (single, full),
            (region_domain(mesh, Tet4TotalLagrangian, mixed_pair()), full),
            (region_domain(mesh, Tet4TotalLagrangian, elastic_pair()), full),
        ):
            before = domain.get_history_variables()
            with pytest.raises(ValueError, match="history"):
                domain.set_history_variables(history)
            for name, value in domain.get_history_variables().items():
                np.testing.assert_array_equal(value, before[name])

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_checkpoint_without_history_raises(self, coupled: bool) -> None:
        """For example the checkpoint of an elastic run, or of a coupled domain before phase 2."""
        mesh = make_box()
        domain = region_domain(mesh, Tet4TotalLagrangian, mixed_pair())
        target = add_skin(domain) if coupled else domain
        zeros = np.zeros(target.n_dofs)
        checkpoint = SimulationCheckpoint(step=1, time=0.1, dt=0.1, u=zeros, v=zeros, a=zeros)
        with pytest.raises(ValueError, match="history"):
            checkpoint.apply_to_domain(target)

    def test_refused_checkpoint_changes_nothing(self) -> None:
        """The history of the last region has a wrong shape: the first region, u, v and a keep their values."""
        domain = self.advanced(viscoelastic_pair())
        u, before = domain.u.copy(), domain.get_history_variables()
        history = {name: 2.0 * value for name, value in before.items()}
        history["region1_S0_prev"] = history["region1_S0_prev"][:-1]
        zeros = np.zeros(domain.n_dofs)
        checkpoint = SimulationCheckpoint(
            step=1, time=0.1, dt=0.1, u=zeros, v=zeros + 1.0, a=zeros + 1.0, history_variables=history
        )
        with pytest.raises(ValueError, match="shape"):
            checkpoint.apply_to_domain(domain)
        assert np.array_equal(domain.u, u) and not domain.v.any() and not domain.a.any()
        for name, value in domain.get_history_variables().items():
            np.testing.assert_array_equal(value, before[name])

    def test_overwritten_checkpoint_keeps_nothing_of_the_old_one(self, tmp_path: Path) -> None:
        """A run with one material, then a run with regions, written to the same place in one file."""
        two = self.advanced(viscoelastic_pair())
        single = SolidDomain(two.mesh, mat := Viscoelastic(brain(), PRONY_BRAIN), Tet4TotalLagrangian(mat))
        with h5py.File(tmp_path / "run.h5", "w") as h5:
            group = h5.create_group("checkpoints/latest")
            SimulationCheckpoint.from_domain(single, 1, 0.1, 0.1, f_ext=single.u).to_hdf5(group)
            SimulationCheckpoint.from_domain(two, 2, 0.2, 0.1).to_hdf5(group)
            loaded = SimulationCheckpoint.from_hdf5(group)
        assert loaded.f_ext is None
        restarted = region_domain(two.mesh, Tet4TotalLagrangian, viscoelastic_pair())
        loaded.apply_to_domain(restarted)
        for name, value in two.get_history_variables().items():
            np.testing.assert_array_equal(restarted.get_history_variables()[name], value)

    def test_elastic_regions_load_a_checkpoint_without_history(self) -> None:
        domain = region_domain(make_box(), Tet4TotalLagrangian, elastic_pair())
        u = displacement_field(domain.mesh.nodes)
        SimulationCheckpoint(step=1, time=0.1, dt=0.1, u=u, v=u, a=u).apply_to_domain(domain)
        np.testing.assert_array_equal(domain.u, u)


# =============================================================================
# Target 8: analyses with several viscoelastic regions
# =============================================================================


def creep_compliance(E: float, g: float, tau: float, t: np.ndarray | float) -> np.ndarray | float:
    """
    Strain per unit stress held from t = 0, for E(t) = E (g_inf + g exp(-t/tau)), g_inf = 1 - g:
    J(t) = (1/E) [1/g_inf - (1/g_inf - 1) exp(-g_inf t / tau)].
    """
    g_inf = 1.0 - g
    return (1.0 / g_inf - (1.0 / g_inf - 1.0) * np.exp(-g_inf * np.asarray(t) / tau)) / E


class CreepBar:
    """
    Series bar (nu = 0) with one Maxwell branch per region under a constant traction. Uniaxial and uniform per
    region, so u_end(t) = traction (L1 J1(t) + L2 J2(t)). Strains of 1e-4 make the nonlinear elements linear.
    The mass is negligible, so the dynamic analyses must follow the quasi-static solution.
    """

    # E0 [Pa], g, tau [s]: the stiff tumor creeps fast, the soft brain slowly
    REGIONS = {TUMOR: (9000.0, 0.6, 0.05), BRAIN: (3000.0, 0.4, 0.3)}
    TRACTION = 0.3
    DT, N_STEPS = 0.005, 40

    def __init__(self, element: type[Element], coupled: bool = False, elastic: tuple[int, ...] = ()) -> None:
        self.mesh = make_bar((2, 1, 1), n_tumor=1)
        self.elastic = elastic
        materials: dict[int, Material] = {}
        for tag, (E, g, tau) in self.REGIONS.items():
            base = NeoHookean(elastic_parameters(E, 0.0, rho=1e-12))
            materials[tag] = base if tag in elastic else Viscoelastic(base, ((g, tau),))
        self.domain: SolidDomain | CoupledSolidShellDomain = region_domain(self.mesh, element, materials)
        if coupled:  # a skin that carries about 1e-6 of the load
            self.domain = add_skin(self.domain, E=0.3, thickness=0.1, rho=1e-12)
        self.supports = bar_supports(self.mesh, self.domain.n_dofs)
        self.f_ext = np.zeros(self.domain.n_dofs)
        self.f_ext[: self.mesh.n_dofs] = bar_traction(self.mesh, self.TRACTION)
        self.end = 3 * int(np.argmax(self.mesh.nodes[:, 0]))

    def compliance(self, tag: int, t: np.ndarray | float) -> np.ndarray | float:
        E, g, tau = self.REGIONS[tag]
        return (
            np.full_like(np.asarray(t, dtype=float), 1.0 / E) if tag in self.elastic else creep_compliance(E, g, tau, t)
        )

    def displacement(self, t: float) -> np.ndarray:
        """All solid nodes at time t (n_dofs of the solid,)."""
        x = self.mesh.nodes[:, 0]
        u = np.zeros((self.mesh.n_nodes, 3))
        u[:, 0] = self.TRACTION * (
            np.minimum(x, 10.0) * self.compliance(TUMOR, t) + np.maximum(x - 10.0, 0.0) * self.compliance(BRAIN, t)
        )
        return u.ravel()

    def start_loaded(self) -> None:
        """The elastic response to the load at t = 0+; the analyses take it as an instantaneous strain."""
        u = np.zeros(self.domain.n_dofs)
        u[: self.mesh.n_dofs] = self.displacement(0.0)
        self.domain.update_state(u=u)

    def check_end_state(self) -> None:
        t = self.DT * self.N_STEPS
        u = self.domain.u[: self.mesh.n_dofs]
        growth = self.displacement(t) - self.displacement(0.0)
        # Relative to the creep, not to the total. The recurrence takes S0 as linear over a step: error O(dt^2)
        assert np.linalg.norm(u - self.displacement(t)) < 5e-3 * np.linalg.norm(growth)


VARIANTS = [
    pytest.param(Tet4TotalLagrangian, False, (), id="TL"),
    pytest.param(Tet4Fbar, False, (), id="Fbar"),
    pytest.param(Tet4TotalLagrangian, False, (BRAIN,), id="TL-elastic_brain"),
    pytest.param(Tet4TotalLagrangian, True, (), id="TL-coupled"),
    pytest.param(Tet4Fbar, True, (BRAIN,), id="Fbar-coupled-elastic_brain"),
]


class TestCreepAnalyses:
    def test_creep_compliance_inverts_the_relaxation_modulus(self) -> None:
        """Stress of the strain history J(t): E(t) J(0) + int_0^t E(t - s) J'(s) ds = 1."""
        E, g, tau = 3000.0, 0.4, 0.3
        for t in (0.05, 0.4, 2.0):
            s = np.linspace(0.0, t, 4001)
            J = creep_compliance(E, g, tau, s)
            modulus = E * (1.0 - g + g * np.exp(-(t - s) / tau))
            integral = np.sum(0.5 * (modulus[1:] + modulus[:-1]) * np.diff(J))
            assert modulus[0] * J[0] + integral == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize(("element", "coupled", "elastic"), VARIANTS)
    def test_quasi_static(self, element: type[Element], coupled: bool, elastic: tuple[int, ...]) -> None:
        bar = CreepBar(element, coupled, elastic)
        steps = [1e-7, *[bar.DT] * bar.N_STEPS]  # the load appears in a step much shorter than tau
        result = QuasiStaticAnalysis(bar.domain).solve(
            bar.supports, bar.f_ext, time_steps=steps, nr_tol=1e-8, verbose=False
        )
        assert result.converged
        bar.check_end_state()
        end = [u[bar.end] for u in result.displacement_history[1:]]
        t = np.concatenate([[0.0], bar.DT * np.arange(1, bar.N_STEPS + 1)])
        expected = np.array([bar.displacement(s)[bar.end] for s in t])
        np.testing.assert_allclose(end, expected, rtol=2e-3)

    @pytest.mark.parametrize(("element", "coupled", "elastic"), VARIANTS)
    def test_nonlinear_dynamic(self, element: type[Element], coupled: bool, elastic: tuple[int, ...]) -> None:
        bar = CreepBar(element, coupled, elastic)
        bar.start_loaded()
        result = NonlinearDynamicAnalysis(bar.domain, spectral_radius=0.0).solve(
            bar.supports, bar.f_ext, dt=bar.DT, n_steps=bar.N_STEPS, nr_tol=1e-8, verbose=False
        )
        assert result.converged
        bar.check_end_state()

    @pytest.mark.parametrize(("element", "coupled", "elastic"), VARIANTS)
    def test_interactive(self, element: type[Element], coupled: bool, elastic: tuple[int, ...]) -> None:
        bar = CreepBar(element, coupled, elastic)
        bar.start_loaded()
        # nr_tol is relative to max(|f|, 1 uN), and the load is 30 uN
        simulation = InteractiveDynamicSimulation(
            bar.domain,
            dirichlet=bar.supports,
            dt=bar.DT,
            spectral_radius=0.0,
            f_ext_base=bar.f_ext,
            nonlinear=True,
            nr_max_iter=10,
            nr_tol=1e-8,
        )
        simulation.solve(duration=bar.DT * bar.N_STEPS)
        bar.check_end_state()


class TestDynamicRuns:
    """Finite strain and inertia, starting at rest under a suddenly applied end load."""

    DT = 0.002

    def build(self, coupled: bool, element: type[Element] = Tet4TotalLagrangian) -> tuple:
        mesh = make_box()
        solid = region_domain(mesh, element, viscoelastic_pair())
        domain = add_skin(solid) if coupled else solid
        supports = DirichletManager(domain.n_dofs)
        supports.add_constraint(DirichletConstraint(np.flatnonzero(mesh.nodes[:, 0] < 3.0)))
        f_ext = np.zeros(domain.n_dofs)
        f_ext[3 * np.flatnonzero(mesh.nodes[:, 0] > 17.0) + 2] = -1.5e4
        return domain, supports, f_ext

    def run(self, domain: SolidDomain | CoupledSolidShellDomain, supports: object, f: np.ndarray, **kwargs) -> None:
        NonlinearDynamicAnalysis(domain).solve(supports, f, dt=self.DT, nr_tol=1e-11, verbose=False, **kwargs)

    @pytest.mark.parametrize(
        ("element", "coupled"), [(Tet4TotalLagrangian, False), (Tet4Fbar, False), (Tet4TotalLagrangian, True)]
    )
    def test_restart_from_a_file_gives_the_same_trajectory(
        self, element: type[Element], coupled: bool, tmp_path: Path
    ) -> None:
        straight, supports, f = self.build(coupled, element)
        self.run(straight, supports, f, n_steps=8)

        first, _, _ = self.build(coupled, element)
        self.run(first, supports, f, n_steps=4)
        checkpoint = SimulationCheckpoint.from_domain(first, step=4, time=4 * self.DT, dt=self.DT)
        with h5py.File(tmp_path / "run.h5", "w") as h5:
            checkpoint.to_archive(h5)

        second, _, _ = self.build(coupled, element)
        SimulationCheckpoint.from_file(tmp_path / "run.h5").apply_to_domain(second)
        self.run(second, supports, f, n_steps=4, initial_step=4, initial_time=4 * self.DT)

        assert np.abs(straight.displacement).max() > 0.5  # finite rotation and strain
        for a, b in ((second.u, straight.u), (second.v, straight.v), (second.a, straight.a)):
            assert relative_error(a, b) < 1e-8
        for name, value in straight.get_history_variables().items():
            assert relative_error(second.get_history_variables()[name], value) < 1e-8, name

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_interactive_equals_nonlinear_dynamic_and_repeats_after_reset(self, coupled: bool) -> None:
        """Both integrate the same generalized-alpha equations, so converged runs must agree."""
        reference, supports, f = self.build(coupled)
        self.run(reference, supports, f, n_steps=6)
        domain, _, _ = self.build(coupled)
        simulation = InteractiveDynamicSimulation(
            domain,
            dirichlet=supports,
            dt=self.DT,
            f_ext_base=f,
            nonlinear=True,
            nr_max_iter=30,
            nr_tol=1e-11,
            modified_newton=False,
        )
        for _ in range(2):
            simulation.solve(duration=6 * self.DT)
            assert relative_error(domain.u, reference.u) < 1e-8
            assert relative_error(domain.v, reference.v) < 1e-8
            simulation.reset()
            assert not np.any(domain.displacement)

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_linear_interactive_mode_refuses_one_viscoelastic_region(self, coupled: bool) -> None:
        solid = region_domain(make_box(), Tet4TotalLagrangian, mixed_pair())
        with pytest.raises(ValueError, match="nonlinear=True"):
            InteractiveDynamicSimulation(add_skin(solid) if coupled else solid)


# =============================================================================
# Target 10: coupled solid-shell domain
# =============================================================================


class TestCoupled:
    def state(self, domain: CoupledSolidShellDomain, amplitude: float = 0.06) -> np.ndarray:
        n_rot = domain.n_dofs - domain.solid_domain.n_dofs
        rotations = 0.03 * np.random.default_rng(5).uniform(-1.0, 1.0, n_rot)
        return np.concatenate([displacement_field(domain.mesh.nodes, amplitude), rotations])

    @pytest.mark.parametrize("shell", [Shell3Linear, Shell3Corotational])
    @pytest.mark.parametrize("element", TET4)
    def test_two_materials_minus_one_material_is_the_solid_alone(
        self, element: type[Element], shell: type[Element]
    ) -> None:
        """
        Two coupled domains with the same skin and other solids differ by the difference of the solids, in the
        solid block only. The solids are the independent bodies of ``IndependentBodies``.
        """
        mesh = make_box()
        pairs = (elastic_pair, lambda: {BRAIN: tumor(), TUMOR: brain()})
        coupled = [add_skin(region_domain(mesh, element, pair()), shell) for pair in pairs]
        bodies = [IndependentBodies(mesh, element, pair()) for pair in pairs]
        u = self.state(coupled[0])
        for c, b in zip(coupled, bodies, strict=True):
            c.update_state(u=u)
            b.update_state(u[: mesh.n_dofs])
        solids = [b.evaluate_all() for b in bodies]
        n = mesh.n_dofs
        for name, method in (
            ("K", "assemble_stiffness_matrix"),
            ("M", "assemble_mass_matrix"),
            ("K_tan", "assemble_tangent_stiffness_matrix"),
        ):
            difference = (getattr(coupled[0], method)() - getattr(coupled[1], method)()).toarray()
            assert relative_error(difference[:n, :n], solids[0][name] - solids[1][name]) < 1e-11, name
            assert not np.any(difference[n:]) and not np.any(difference[:, n:]), name
        force = coupled[0].assemble_internal_force_vector() - coupled[1].assemble_internal_force_vector()
        assert relative_error(force[:n], solids[0]["f_int"] - solids[1]["f_int"]) < 1e-11
        assert not np.any(force[n:])

    @pytest.mark.parametrize("pair", ["elastic", "viscoelastic"])
    @pytest.mark.parametrize("element", [Tet4Fbar, Tet4TotalLagrangian])
    def test_tangent_matches_finite_differences(self, element: type[Element], pair: str) -> None:
        """With a linear skin the whole tangent is exact; the viscoelastic one is taken in the second step."""
        domain = add_skin(region_domain(make_box(), element, PAIRS[pair]()))
        domain.set_time_step(0.05)
        domain.update_state(u=self.state(domain, 0.03))
        domain.assemble_internal_force_vector()
        domain.commit_state()
        domain.set_time_step(0.1)
        u, columns = self.state(domain), []
        for d in 1e-4 * np.eye(domain.n_dofs):
            sides = []
            for w in (u + d, u - d):
                domain.update_state(u=w)
                sides.append(domain.assemble_internal_force_vector())
            columns.append((sides[0] - sides[1]) / 2e-4)
        domain.update_state(u=u)
        assert relative_error(domain.assemble_tangent_stiffness_matrix(), np.array(columns).T) < 1e-6

    def test_energy_gradient(self) -> None:
        domain = add_skin(region_domain(make_box(), Tet4Fbar, elastic_pair()))
        u, rng = self.state(domain), np.random.default_rng(6)
        domain.update_state(u=u)
        f = domain.assemble_internal_force_vector()
        for d in rng.normal(size=(5, domain.n_dofs)):
            energies = []
            for sign in (1.0, -1.0):
                domain.update_state(u=u + sign * 1e-4 * d)
                energies.append(domain.compute_strain_energy())
            assert (energies[0] - energies[1]) / 2e-4 == pytest.approx(f @ d, rel=1e-6)

    def test_stress_output_per_region(self, tmp_path: Path) -> None:
        """Relaxed stresses of the core, in memory and in the exported file, equal those of independent bodies."""
        mesh = make_box()
        domain = add_skin(region_domain(mesh, Tet4TotalLagrangian, viscoelastic_pair()))
        bodies = IndependentBodies(mesh, Tet4TotalLagrangian, viscoelastic_pair())
        for n, amplitude in enumerate((0.03, 0.06, 0.06)):
            u = self.state(domain, amplitude)
            domain.set_time_step(TIME_STEPS[n])
            bodies.set_time_step(TIME_STEPS[n])
            domain.update_state(u=u)
            bodies.update_state(u[: mesh.n_dofs])
            domain.assemble_internal_force_vector()
            bodies.internal_force()
            expected = bodies.evaluate_all(energy=False)
            domain.commit_state()
            bodies.commit_state()
        domain.save_solid_state(tmp_path / "core.vtu", include_stresses=True)
        exported = pv.read(tmp_path / "core.vtu")
        for source in (domain.to_pyvista_solid(include_stresses=True), exported):
            np.testing.assert_array_equal(source.cell_data["Region"], mesh.regions)
            for name in ("Cauchy Stress", "Von Mises Stress", "Hydrostatic Pressure"):
                assert relative_error(source.cell_data[name], expected[name]) < 1e-6, name


# =============================================================================
# §4.3: one test per row, and the interface of SolidDomain
# =============================================================================


class TestInputErrors:
    def test_mesh_tag_without_material(self) -> None:
        mesh = make_box()  # 24 elements, 6 of them tumor
        with pytest.raises(ValueError, match=r"1 \(6 elements\)"):
            region_domain(mesh, Tet4TotalLagrangian, {BRAIN: brain()})
        mesh.ugrid.cell_data["Region"] = np.repeat([0, 4, 9], [5, 12, 7])
        with pytest.raises(ValueError, match=r"4 \(12 elements\).*9 \(7 elements\)"):
            region_domain(mesh, Tet4TotalLagrangian, {BRAIN: brain()})

    @pytest.mark.parametrize("tagged", [True, False])
    def test_material_for_a_tag_not_in_the_mesh(self, tagged: bool) -> None:
        mesh, materials = make_box(), elastic_pair() | {7: brain()}
        if not tagged:
            del mesh.ugrid.cell_data["Region"]
            materials = elastic_pair()
        with pytest.raises(ValueError, match="7" if tagged else "embedded_regions"):
            region_domain(mesh, Tet4TotalLagrangian, materials)

    def test_empty_mapping(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            SolidDomain(make_box(), {}, {})

    @pytest.mark.parametrize("tag", ["1", 1.0, True, None, (1,)], ids=repr)
    def test_non_integer_tag(self, tag: object) -> None:
        mat = tumor()
        materials, base = {BRAIN: brain(), tag: mat}, Tet4TotalLagrangian(mat)
        with pytest.raises(ValueError, match="integers"):
            SolidDomain(make_box(), materials, {BRAIN: Tet4TotalLagrangian(materials[BRAIN]), tag: base})

    def test_numpy_integer_tags_are_accepted(self) -> None:
        mesh = make_box()
        materials = dict(zip(np.unique(mesh.regions), elastic_pair().values(), strict=True))
        domain = region_domain(mesh, Tet4TotalLagrangian, materials)
        assert list(domain.materials) == [BRAIN, TUMOR]

    def test_material_and_element_have_different_tags(self) -> None:
        materials = elastic_pair()
        with pytest.raises(ValueError, match="differ"):
            SolidDomain(make_box(), materials, {BRAIN: Tet4TotalLagrangian(materials[BRAIN])})

    def test_only_one_of_them_is_a_mapping(self) -> None:
        materials = elastic_pair()
        elements = {tag: Tet4TotalLagrangian(mat) for tag, mat in materials.items()}
        with pytest.raises(ValueError, match="neither"):
            SolidDomain(make_box(), materials, elements[BRAIN])
        with pytest.raises(ValueError, match="neither"):
            SolidDomain(make_box(), materials[BRAIN], elements)

    def test_element_holds_another_material(self) -> None:
        """Swapped materials are the likely mistake; the equal but distinct object is rejected too."""
        materials = elastic_pair()
        swapped = {BRAIN: Tet4TotalLagrangian(materials[TUMOR]), TUMOR: Tet4TotalLagrangian(materials[BRAIN])}
        with pytest.raises(ValueError, match="Region 0"):
            SolidDomain(make_box(), materials, swapped)
        copy = {BRAIN: Tet4TotalLagrangian(materials[BRAIN]), TUMOR: Tet4TotalLagrangian(tumor())}
        with pytest.raises(ValueError, match="Region 1"):
            SolidDomain(make_box(), materials, copy)
        assert swapped[BRAIN].material is materials[TUMOR]  # a failed construction rebinds nothing

    def test_different_element_classes(self) -> None:
        materials = elastic_pair()
        elements = {BRAIN: Tet4TotalLagrangian(materials[BRAIN]), TUMOR: Tet4Fbar(materials[TUMOR])}
        with pytest.raises(ValueError, match="same element class"):
            SolidDomain(make_box(), materials, elements)

    def test_different_quadrature(self) -> None:
        materials = elastic_pair()
        elements = {
            BRAIN: Tet10TotalLagrangian(materials[BRAIN]),
            TUMOR: Tet10TotalLagrangian(materials[TUMOR], default_quadrature_order=5),
        }
        with pytest.raises(ValueError, match="quadrature"):
            SolidDomain(make_box(Tet10TotalLagrangian), materials, elements)

    def test_shared_element_object(self) -> None:
        mat = brain()
        element = Tet4Fbar(mat)
        with pytest.raises(ValueError, match="share"):
            SolidDomain(make_box(), {BRAIN: mat, TUMOR: mat}, {BRAIN: element, TUMOR: element})

    @pytest.mark.parametrize("element", [Tet4Fbar, Tet4TotalLagrangian])
    def test_single_material_on_a_tagged_mesh(self, element: type[Element]) -> None:
        """Allowed, equal to the untagged mesh (F-bar then averages over all elements), and shown in repr."""
        tagged, untagged = make_box(), make_box()
        del untagged.ugrid.cell_data["Region"]
        results = []
        for mesh in (tagged, untagged):
            mat = brain()
            domain = SolidDomain(mesh, mat, element(tumor()))  # the element is bound to ``material``
            domain.update_state(u=displacement_field(mesh.nodes))
            results.append(evaluate_all(domain))
            assert domain.material is mat and domain.element.material is mat
            assert domain.materials == ({0: mat, 1: mat} if mesh is tagged else {0: mat})
            assert ("shared by regions [0, 1]" in repr(domain)) is (mesh is tagged)
        assert_same(results[0], results[1])

    def test_shell_material_with_history(self) -> None:
        solid = region_domain(make_box(), Tet4TotalLagrangian, elastic_pair())
        skin = Viscoelastic(Hookean(elastic_parameters(E_BRAIN, 0.3)), PRONY_BRAIN)
        shell = ShellDomain(solid.mesh.surface, skin, Shell3Linear(skin, thickness=1.0))
        with pytest.raises(ValueError, match="history"):
            CoupledSolidShellDomain(solid, shell)

    def test_non_integer_region_array_with_mappings(self) -> None:
        mesh = make_box()
        mesh.ugrid.cell_data["Region"] = mesh.regions + 0.25
        with pytest.raises(ValueError, match="Region"):
            region_domain(mesh, Tet4TotalLagrangian, elastic_pair())

    def test_material_and_element_of_a_domain_with_several_regions(self) -> None:
        domain = region_domain(make_box(), Tet4TotalLagrangian, elastic_pair())
        for name in ("material", "element"):
            with pytest.raises(ValueError, match="element_at"):
                getattr(domain, name)


class TestInterface:
    def test_accessors(self) -> None:
        mesh, materials = make_box(), elastic_pair()
        elements = {tag: Tet4TotalLagrangian(mat) for tag, mat in materials.items()}
        domain = SolidDomain(mesh, materials, elements)
        assert domain.dofs_per_node == 3
        assert domain.materials == materials
        domain.materials.clear()  # a copy: the domain keeps its own
        assert domain.materials == materials
        for e, tag in enumerate(mesh.regions.tolist()):
            assert domain.element_at(e) is elements[tag]
            assert domain.element_at(e).material is materials[tag]
        for e in (-1, mesh.n_elements):
            with pytest.raises(IndexError):
                domain.element_at(e)

    @pytest.mark.parametrize("name", ["material", "element"])
    def test_material_and_element_are_read_only(self, name: str) -> None:
        mat = brain()
        domain = SolidDomain(make_box(), mat, Tet4TotalLagrangian(mat))
        with pytest.raises(AttributeError):
            setattr(domain, name, tumor())

    def test_mapping_with_one_region_behaves_like_a_single_material(self) -> None:
        mesh = make_box()
        mesh.ugrid.cell_data["Region"] = np.full(mesh.n_elements, 5)
        mat = brain()
        domain = region_domain(mesh, Tet4TotalLagrangian, {5: mat})
        assert domain.material is mat
        assert domain.element is domain.element_at(0)

    def test_repr_lists_each_region(self) -> None:
        mesh = make_box()
        V, _ = reference_kinematics(mesh, np.zeros(mesh.n_dofs))
        text = repr(region_domain(mesh, Tet4TotalLagrangian, elastic_pair()))
        for tag, name, count in ((BRAIN, "NeoHookean", 18), (TUMOR, "MooneyRivlin", 6)):
            line = next(row for row in text.splitlines() if row.split()[:2] == ["Region", str(tag)])
            assert name in line and f"{count} elements" in line
            assert f"{V[mesh.regions == tag].sum():.4e}" in line

    def test_contact_surface_of_a_domain_with_regions(self) -> None:
        mesh, mat = make_box(), brain()
        several = ContactSurface.from_domain(region_domain(mesh, Tet4TotalLagrangian, elastic_pair()))
        single = ContactSurface.from_domain(SolidDomain(mesh, mat, Tet4TotalLagrangian(mat)))
        np.testing.assert_array_equal(several.faces, single.faces)
        assert several.mean_edge_length == single.mean_edge_length


# =============================================================================
# Reduced and inverse models: they must raise until phase 3
# =============================================================================


class TestPhase3Consumers:
    """No silent fallback to one material (contract §0, goal 3). Replace by targets 9 and 11 in phase 3."""

    MATCH = "has regions"

    @staticmethod
    def basis(n_dofs: int) -> PODBasis:
        Phi, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(n_dofs, 3)))
        return PODBasis(Phi, np.ones(3), 1.0, 3.0)

    def domain(self, coupled: bool) -> SolidDomain | CoupledSolidShellDomain:
        solid = region_domain(make_box(), Tet4TotalLagrangian, elastic_pair())
        return add_skin(solid) if coupled else solid

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_ecsw(self, coupled: bool) -> None:
        domain = self.domain(coupled)
        basis = self.basis(domain.n_dofs)
        with pytest.raises(ValueError, match=self.MATCH):
            ECSWTrainingMatrix.build(domain, basis, 1e-3 * basis.basis_matrix)
        n = domain.mesh.n_elements
        with pytest.raises(ValueError, match=self.MATCH):
            HyperReducedECSWModel(domain, basis, ReducedIntegrationDomain(np.arange(n), np.ones(n), n, 0.0))

    @pytest.mark.parametrize("coupled", [False, True], ids=["solid", "coupled"])
    def test_deim(self, coupled: bool) -> None:
        domain = self.domain(coupled)
        basis = self.basis(domain.n_dofs)
        force_basis = DEIMForceBasis(basis.basis_matrix, np.arange(3), np.ones(3), 1.0, 3.0)
        with pytest.raises(ValueError, match=self.MATCH):
            HyperReducedDEIMModel(domain, basis, force_basis)

    def test_contact_aware_ecsw(self) -> None:
        domain = self.domain(coupled=False)
        basis = self.basis(domain.n_dofs)
        with pytest.raises(ValueError, match=self.MATCH):
            ContactAwareECSWTrainingMatrix.build_joint(domain, basis, 1e-3 * basis.basis_matrix)

    def test_stress_free(self) -> None:
        domain = self.domain(coupled=False)
        clamp = [DirichletConstraint(np.flatnonzero(domain.mesh.nodes[:, 0] < 3.0))]
        solver = StressFreeConfigurationSolver(domain, GravityLoad((0.0, 0.0, -9810.0)), clamp)
        with pytest.raises(ValueError, match=self.MATCH):
            solver.solve(domain.mesh)
