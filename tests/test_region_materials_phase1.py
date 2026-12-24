"""
Regression tests for phase 1 of the region-materials contract
(``.claude/memory/contracts/region_materials.md`` §4.2, §5 items 10 and 12).

Expected values come from central differences, closed-form constitutive laws written
out here, scaling laws, and equilibrium, not from the code under test:

1. ``CoupledSolidShellDomain``: the solid block of K and K_tan is the derivative of
   the solid force, for elements that couple neighbours (Tet4Fbar) and for materials
   with history (Viscoelastic).
2. ``SolidDomain.compute_element_stresses`` with ``Viscoelastic``: S of every element
   equals the hereditary integral, before and after ``commit_state``, and evaluating
   it changes nothing.
3. ``Tet4Fbar``: no geometry survives a change of the node coordinates.

Units: mm-g-s (stress in Pa, force in uN).
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import permutations

import numpy as np
import pytest
import pyvista as pv
import scipy.sparse as spsp

from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.boundary.load import GravityLoad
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
from psierra.inverse.stress_free import StressFreeConfigurationSolver
from psierra.material.base import Material
from psierra.material.hookean import Hookean
from psierra.material.mooney_rivlin import MooneyRivlin
from psierra.material.neohookean import NeoHookean
from psierra.material.parameters import IsotropicElasticParameters, MooneyRivlinParameters, YeohParameters
from psierra.material.viscoelastic import Viscoelastic
from psierra.material.yeoh import Yeoh
from psierra.mesh.volumetric import VolumetricMesh

E_TISSUE = 3000.0  # Pa
NU_TISSUE = 0.45
RHO_TISSUE = 1040e-6  # g/mm^3
PRONY = ((0.3, 0.05), (0.2, 0.4), (0.15, 3.0))  # (g_m, tau_m [s]): spread over the step sizes below
TIME_STEPS = (0.02, 0.05, 0.05, 0.3, 0.1)  # s, not uniform


# =============================================================================
# Procedural models
# =============================================================================


def make_box(cells: tuple[int, int, int] = (2, 1, 1), h: float = 10.0, jitter: float = 0.12) -> VolumetricMesh:
    """Box of cubes with edge h [mm], six Kuhn tetrahedra each, node positions perturbed by jitter * h."""
    nx, ny, nz = cells
    grid = np.array([[i, j, k] for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)], dtype=float)

    def node(p: np.ndarray) -> int:
        return int((p[0] * (ny + 1) + p[1]) * (nz + 1) + p[2])

    tets = []
    for origin in np.ndindex(nx, ny, nz):
        for perm in permutations(range(3)):
            p = np.array(origin)
            tet = [node(p)]
            for axis in perm:
                p = p + np.eye(3, dtype=int)[axis]
                tet.append(node(p))
            if np.linalg.det(grid[tet[1:]] - grid[tet[0]]) < 0.0:
                tet[2], tet[3] = tet[3], tet[2]
            tets.append(tet)
    X = h * (grid + jitter * np.random.default_rng(3).uniform(-1.0, 1.0, grid.shape))
    return make_mesh(X, np.array(tets))


def make_mesh(X: np.ndarray, tets: np.ndarray) -> VolumetricMesh:
    connectivity = np.column_stack([np.full(len(tets), 4), tets]).ravel()
    return VolumetricMesh(pv.UnstructuredGrid(connectivity, np.full(len(tets), pv.CellType.TETRA, np.uint8), X))


def elastic_parameters(E: float = E_TISSUE, nu: float = NU_TISSUE) -> IsotropicElasticParameters:
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=RHO_TISSUE)
    return params


def neo_hookean() -> NeoHookean:
    return NeoHookean(elastic_parameters())


def viscoelastic() -> Viscoelastic:
    return Viscoelastic(neo_hookean(), PRONY)


def solid_domain(
    element: type[Element], material: Material | None = None, mesh: VolumetricMesh | None = None
) -> SolidDomain:
    material = neo_hookean() if material is None else material
    return SolidDomain(make_box() if mesh is None else mesh, material, element(material))


def coupled_domain(
    element: type[Element],
    material: Material | None = None,
    shell: type[Element] = Shell3Linear,
    mesh: VolumetricMesh | None = None,
) -> CoupledSolidShellDomain:
    """Solid with a skin whose stiffness is comparable to the solid, so neither hides the other."""
    solid = solid_domain(element, material, mesh)
    skin = Hookean(elastic_parameters(E=2.0 * E_TISSUE, nu=0.3))
    return CoupledSolidShellDomain(solid, ShellDomain(solid.mesh.surface, skin, shell(skin, thickness=1.0)))


def displacement_field(X: np.ndarray, amplitude: float = 0.08) -> np.ndarray:
    """Smooth, non-affine displacement (n_dofs,): F differs in every element and J is not 1."""
    x, y, z = (X / 10.0).T
    u = np.column_stack([0.9 * x + 0.5 * y * z + 0.3 * x * x, 0.7 * z - 0.5 * y + 0.4 * x * y, 0.6 * x * z - 0.3 * y])
    return 10.0 * amplitude * u.ravel()


def coupled_state(domain: CoupledSolidShellDomain, amplitude: float = 0.08) -> np.ndarray:
    n_rot = domain.n_dofs - domain.solid_domain.n_dofs
    rotations = 0.5 * amplitude * np.random.default_rng(5).uniform(-1.0, 1.0, n_rot)
    return np.concatenate([displacement_field(domain.mesh.nodes, amplitude), rotations])


# =============================================================================
# Independent reference calculations
# =============================================================================


def difference_jacobian(force: Callable[[np.ndarray], np.ndarray], u: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """Central-difference Jacobian df/du; ``step`` in mm for elements of about 10 mm."""
    columns = []
    for i in range(len(u)):
        d = np.zeros_like(u)
        d[i] = step
        columns.append((force(u + d) - force(u - d)) / (2.0 * step))
    return np.array(columns).T


def force_at(domain: SolidDomain | CoupledSolidShellDomain) -> Callable[[np.ndarray], np.ndarray]:
    def force(u: np.ndarray) -> np.ndarray:
        domain.update_state(u=u)
        return domain.assemble_internal_force_vector()

    return force


def relative_error(actual: np.ndarray | spsp.spmatrix, expected: np.ndarray | spsp.spmatrix) -> float:
    a = actual.toarray() if spsp.issparse(actual) else np.asarray(actual)
    b = expected.toarray() if spsp.issparse(expected) else np.asarray(expected)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def reference_kinematics(mesh: VolumetricMesh, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V_e, dN_a/dX (n_e, 4, 3) and F_e from edge matrices: F = Dx DX^-1."""
    X, x = mesh.nodes[mesh.elements], (mesh.nodes + u.reshape(-1, 3))[mesh.elements]
    DX = np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))
    Dx = np.transpose(x[:, 1:] - x[:, :1], (0, 2, 1))
    DX_inv = np.linalg.inv(DX)
    gradients = np.concatenate([-DX_inv.sum(axis=1, keepdims=True), DX_inv], axis=1)
    return np.linalg.det(DX) / 6.0, gradients, Dx @ DX_inv


def neo_hookean_pk2(F: np.ndarray) -> np.ndarray:
    """S0 = mu J^(-2/3) (I - tr(C)/3 C^-1) + K ln(J) C^-1 for (n, 3, 3) F (Bonet & Wood, ch. 6)."""
    mu = E_TISSUE / (2.0 * (1.0 + NU_TISSUE))
    bulk = E_TISSUE / (3.0 * (1.0 - 2.0 * NU_TISSUE))
    C = np.transpose(F, (0, 2, 1)) @ F
    C_inv = np.linalg.inv(C)
    J = np.linalg.det(F)[:, None, None]
    trace = np.trace(C, axis1=1, axis2=2)[:, None, None]
    return mu * J ** (-2.0 / 3.0) * (np.eye(3) - trace / 3.0 * C_inv) + bulk * np.log(J) * C_inv


def hereditary_pk2(S0_history: list[np.ndarray], dts: tuple[float, ...]) -> np.ndarray:
    """
    S(t_n) = g_inf S0(t_n) + sum_m g_m int_0^t_n exp(-(t_n - s)/tau_m) dS0/ds ds with S0 piecewise
    linear in time from S0(0) = 0. Each interval is integrated in closed form (no recurrence).
    """
    t = np.concatenate([[0.0], np.cumsum(dts[: len(S0_history)])])
    S0 = [np.zeros_like(S0_history[0]), *S0_history]
    S = (1.0 - sum(g for g, _ in PRONY)) * S0[-1]
    for g, tau in PRONY:
        for k in range(1, len(t)):
            integral = tau * (np.exp(-(t[-1] - t[k]) / tau) - np.exp(-(t[-1] - t[k - 1]) / tau))
            S = S + g * integral / (t[k] - t[k - 1]) * (S0[k] - S0[k - 1])
    return S


def cauchy_from_pk2(F: np.ndarray, S: np.ndarray) -> np.ndarray:
    """sigma = F S F^T / J in the reported order (xx, yy, zz, xy, yz, zx)."""
    sigma = F @ S @ np.transpose(F, (0, 2, 1)) / np.linalg.det(F)[:, None, None]
    return sigma[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]


def force_from_cauchy(mesh: VolumetricMesh, u: np.ndarray, cauchy: np.ndarray) -> np.ndarray:
    """f_a = sum_e V_e P dN_a/dX with P = J sigma F^-T: the nodal force that the stresses carry."""
    V, gradients, F = reference_kinematics(mesh, u)
    sigma = cauchy[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
    P = np.linalg.det(F)[:, None, None] * sigma @ np.transpose(np.linalg.inv(F), (0, 2, 1))
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, mesh.elements, V[:, None, None] * gradients @ np.transpose(P, (0, 2, 1)))
    return f.ravel()


def reported_cauchy(domain: SolidDomain) -> np.ndarray:
    return domain.compute_element_stresses()["Cauchy Stress"]


def shell_block(domain: CoupledSolidShellDomain, K_shell: spsp.spmatrix) -> spsp.csr_matrix:
    """T^T K_shell T, with T from the coupled DOFs to the shell's own (u, theta) per surface node."""
    n_surface, n_solid = domain.shell_domain.mesh.n_nodes, domain.solid_domain.n_dofs
    parents = domain.shell_domain.mesh.node_indices
    node, axis = np.divmod(np.arange(3 * n_surface), 3)
    rows = np.concatenate([6 * node + axis, 6 * node + 3 + axis])
    cols = np.concatenate([3 * parents[node] + axis, n_solid + 3 * node + axis])
    T = spsp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(6 * n_surface, domain.n_dofs))
    return T.T @ K_shell @ T


def pad(K: spsp.spmatrix, n: int) -> spsp.csr_matrix:
    K = K.tocoo()
    return spsp.csr_matrix((K.data, (K.row, K.col)), shape=(n, n))


# =============================================================================
# 1. Coupled solid-shell domain
# =============================================================================

NONLINEAR_TETS = [Tet4Fbar, Tet4TotalLagrangian, Tet4UpdatedLagrangian]


class TestCoupledTangent:
    """The solid block is the derivative of the solid force."""

    @pytest.mark.parametrize("element", NONLINEAR_TETS)
    def test_tangent_matches_finite_differences_with_linear_shell(self, element: type[Element]) -> None:
        """A linear shell has an exact tangent, so the whole coupled matrix can be checked tightly."""
        domain = coupled_domain(element)
        u = coupled_state(domain)
        K_fd = difference_jacobian(force_at(domain), u)
        domain.update_state(u=u)
        assert relative_error(domain.assemble_tangent_stiffness_matrix(), K_fd) < 1e-7

    @pytest.mark.parametrize("element", NONLINEAR_TETS)
    def test_linear_stiffness_is_force_derivative_at_rest(self, element: type[Element]) -> None:
        domain = coupled_domain(element)
        K_fd = difference_jacobian(force_at(domain), np.zeros(domain.n_dofs))
        assert relative_error(domain.assemble_stiffness_matrix(), K_fd) < 1e-7

    def test_solid_block_matches_finite_differences_with_corotational_shell(self) -> None:
        """Subtracting a coupled domain with the same shell and another solid removes the shell exactly."""
        cube = make_box((1, 1, 1))
        fbar = coupled_domain(Tet4Fbar, shell=Shell3Corotational, mesh=cube)
        plain = coupled_domain(Tet4TotalLagrangian, shell=Shell3Corotational, mesh=cube)
        u = coupled_state(fbar)
        dK_fd = difference_jacobian(lambda w: force_at(fbar)(w) - force_at(plain)(w), u)
        fbar.update_state(u=u)
        plain.update_state(u=u)
        dK = fbar.assemble_tangent_stiffness_matrix() - plain.assemble_tangent_stiffness_matrix()
        assert relative_error(dK, dK_fd) < 1e-6

    @pytest.mark.parametrize("element", [Tet4Fbar, Tet4TotalLagrangian])
    def test_full_tangent_error_with_corotational_shell_is_the_shell_error(self, element: type[Element]) -> None:
        """
        Contract §5.10: the corotational shell tangent omits the variation of the element frame, which
        limits the full tangent. The relative size depends on the shell-to-solid stiffness ratio, so no
        fixed bound is used: the error must equal that of the ShellDomain alone, entry by entry.
        """
        domain = coupled_domain(element, shell=Shell3Corotational, mesh=make_box((1, 1, 1)))
        u = coupled_state(domain)
        K_fd = difference_jacobian(force_at(domain), u)
        domain.update_state(u=u)
        error = domain.assemble_tangent_stiffness_matrix().toarray() - K_fd

        shell = domain.shell_domain
        u_shell = shell.u.copy()
        K_shell_fd = difference_jacobian(force_at(shell), u_shell)
        shell.update_state(u=u_shell)
        shell_error = shell_block(domain, shell.assemble_tangent_stiffness_matrix() - spsp.csr_matrix(K_shell_fd))
        assert np.linalg.norm(error - shell_error.toarray()) < 1e-6 * np.linalg.norm(K_fd)

    @pytest.mark.parametrize("shell", [Shell3Linear, Shell3Corotational])
    @pytest.mark.parametrize("element", [*NONLINEAR_TETS, Tet4Corotational, Tet4Linear])
    def test_matrices_are_padded_solid_plus_shell(self, element: type[Element], shell: type[Element]) -> None:
        domain = coupled_domain(element, shell=shell)
        domain.update_state(u=coupled_state(domain))
        solid, skin, n = domain.solid_domain, domain.shell_domain, domain.n_dofs

        K = pad(solid.assemble_stiffness_matrix(), n) + shell_block(domain, skin.assemble_stiffness_matrix())
        assert relative_error(domain.assemble_stiffness_matrix(), K) < 1e-12
        K_tan = pad(solid.assemble_tangent_stiffness_matrix(), n) + shell_block(
            domain, skin.assemble_tangent_stiffness_matrix()
        )
        assert relative_error(domain.assemble_tangent_stiffness_matrix(), K_tan) < 1e-12

    def test_fbar_linear_stiffness_is_symmetric_and_semidefinite(self) -> None:
        """
        Unconstrained K: symmetric, no negative energy, and translations cost nothing. Rigid rotations
        are not checked: the drilling penalty of the flat shell resists them (it scales with drilling_factor).
        """
        domain = coupled_domain(Tet4Fbar)
        K = domain.assemble_stiffness_matrix().toarray()
        assert np.linalg.norm(K - K.T) < 1e-12 * np.linalg.norm(K)
        eigenvalues = np.linalg.eigvalsh(0.5 * (K + K.T))
        assert eigenvalues[0] > -1e-12 * eigenvalues[-1]
        n_rot = domain.n_dofs - domain.solid_domain.n_dofs
        for t in np.eye(3):
            mode = np.concatenate([np.tile(t, domain.mesh.n_nodes), np.zeros(n_rot)])
            assert np.linalg.norm(K @ mode) < 1e-12 * eigenvalues[-1] * np.linalg.norm(mode)


class TestCoupledViscoelastic:
    """Until phase 2 forwards them, the time step and the commit are set on ``solid_domain``."""

    @staticmethod
    def advance(domain: CoupledSolidShellDomain, n_steps: int) -> None:
        for n in range(n_steps):
            domain.solid_domain.set_time_step(TIME_STEPS[n])
            domain.update_state(u=coupled_state(domain, 0.03 * (n + 1)))
            domain.assemble_internal_force_vector()
            domain.solid_domain.commit_state()

    @pytest.mark.parametrize("element", NONLINEAR_TETS)
    def test_tangent_matches_finite_differences_after_history(self, element: type[Element]) -> None:
        domain = coupled_domain(element, viscoelastic())
        self.advance(domain, 2)
        domain.solid_domain.set_time_step(TIME_STEPS[2])
        u = coupled_state(domain, 0.1)
        K_fd = difference_jacobian(force_at(domain), u)
        domain.update_state(u=u)
        assert relative_error(domain.assemble_tangent_stiffness_matrix(), K_fd) < 1e-7

    @pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian])
    def test_force_follows_hereditary_integral_when_tangents_are_assembled(self, element: type[Element]) -> None:
        """Assembling the tangent last, as Newton does, must leave the right trial state for the commit."""
        domain = coupled_domain(element, viscoelastic())
        solid = domain.solid_domain
        S0_history: list[np.ndarray] = []
        for n, dt in enumerate(TIME_STEPS):
            solid.set_time_step(dt)
            domain.update_state(u=coupled_state(domain, 0.03 * (n + 1)))
            f_total = domain.assemble_internal_force_vector()
            domain.assemble_tangent_stiffness_matrix()
            solid.commit_state()

            _, _, F = reference_kinematics(solid.mesh, solid.u)
            S0_history.append(neo_hookean_pk2(F))
            cauchy = cauchy_from_pk2(F, hereditary_pk2(S0_history, TIME_STEPS))
            f_expected = pad_vector(force_from_cauchy(solid.mesh, solid.u, cauchy), domain.n_dofs)
            f_expected += shell_block(domain, domain.shell_domain.assemble_stiffness_matrix()) @ domain.u
            assert relative_error(f_total, f_expected) < 1e-11, f"step {n + 1}"


def pad_vector(f: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([f, np.zeros(n - len(f))])


# =============================================================================
# 2. Stress output with viscoelastic history
# =============================================================================

HISTORY_TETS = [Tet4TotalLagrangian, Tet4UpdatedLagrangian]
# Loading, unloading, a hold (relaxation at fixed u), and reloading.
AMPLITUDES = (0.05, 0.1, 0.02, 0.02, 0.08)


class ViscoelasticPath:
    """Drives a SolidDomain through AMPLITUDES and keeps the elastic stress history of the reference."""

    def __init__(self, element: type[Element] = Tet4TotalLagrangian, mesh: VolumetricMesh | None = None) -> None:
        self.domain = solid_domain(element, viscoelastic(), mesh)
        self.S0_history: list[np.ndarray] = []

    def evaluate(self, n: int) -> np.ndarray:
        """Force evaluation of step n; returns the expected Cauchy stresses."""
        self.domain.set_time_step(TIME_STEPS[n])
        self.domain.update_state(u=displacement_field(self.domain.mesh.nodes, AMPLITUDES[n]))
        self.domain.assemble_internal_force_vector()
        return self.expected()

    def expected(self) -> np.ndarray:
        _, _, F = reference_kinematics(self.domain.mesh, self.domain.u)
        return cauchy_from_pk2(F, hereditary_pk2([*self.S0_history, neo_hookean_pk2(F)], TIME_STEPS))

    def commit(self) -> None:
        _, _, F = reference_kinematics(self.domain.mesh, self.domain.u)
        self.S0_history.append(neo_hookean_pk2(F))
        self.domain.commit_state()


def assert_stress_equal(actual: np.ndarray, expected: np.ndarray, label: str = "") -> None:
    """Compares element by element, so that one wrong element is not averaged away."""
    errors = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert errors.max() < 1e-10, f"{label}: element {errors.argmax()}, relative error {errors.max():.2e}"


class TestViscoelasticStressOutput:
    @pytest.mark.parametrize("element", HISTORY_TETS)
    def test_every_element_matches_hereditary_integral_before_commit(self, element: type[Element]) -> None:
        path = ViscoelasticPath(element)
        for n in range(len(TIME_STEPS)):
            expected = path.evaluate(n)
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1}")
            # evaluate again, so that this test does not depend on the output leaving the state alone
            path.domain.assemble_internal_force_vector()
            path.commit()

    @pytest.mark.parametrize("element", HISTORY_TETS)
    def test_every_element_matches_hereditary_integral_after_commit(self, element: type[Element]) -> None:
        path = ViscoelasticPath(element)
        for n in range(len(TIME_STEPS)):
            expected = path.evaluate(n)
            path.commit()
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1}")

    def test_single_element_does_not_relax_after_commit(self) -> None:
        """One element: the history index is right by construction, so only the extra step is tested."""
        mesh = make_mesh(np.array([[0, 0, 0], [10, 1, 0], [1, 9, 0], [0, 2, 11.0]]), np.array([[0, 1, 2, 3]]))
        path = ViscoelasticPath(mesh=mesh)
        for n in range(len(TIME_STEPS)):
            expected = path.evaluate(n)
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1} before commit")
            path.commit()
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1} after commit")
            assert_stress_equal(reported_cauchy(path.domain), expected, f"step {n + 1} repeated")

    def test_step_strain_relaxes_with_prony_series(self) -> None:
        """Held strain after a very short ramp: S(t) = g(t) S0, g(t) = g_inf + sum g_m exp(-t / tau_m)."""
        domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        _, _, F = reference_kinematics(domain.mesh, domain.u)
        instantaneous = cauchy_from_pk2(F, neo_hookean_pk2(F))
        ramp, hold = 1e-9, 0.1
        for k in range(5):
            domain.set_time_step(ramp if k == 0 else hold)
            domain.assemble_internal_force_vector()
            domain.commit_state()
            g = 1.0 - sum(gm * (1.0 - np.exp(-k * hold / tau)) for gm, tau in PRONY)
            # the ramp of 1e-9 s changes g by at most ramp / min(tau) = 2e-8
            assert np.allclose(reported_cauchy(domain), g * instantaneous, rtol=1e-7, atol=1e-7 * E_TISSUE)

    @pytest.mark.parametrize("element", HISTORY_TETS)
    @pytest.mark.parametrize("committed", [False, True])
    def test_reported_stresses_carry_the_internal_force(self, element: type[Element], committed: bool) -> None:
        domain = solid_domain(element, viscoelastic())
        for n, dt in enumerate(TIME_STEPS):
            domain.set_time_step(dt)
            domain.update_state(u=displacement_field(domain.mesh.nodes, AMPLITUDES[n]))
            f_int = domain.assemble_internal_force_vector()
            if committed:
                domain.commit_state()
            assert relative_error(force_from_cauchy(domain.mesh, domain.u, reported_cauchy(domain)), f_int) < 1e-11
            if not committed:
                domain.assemble_internal_force_vector()
                domain.commit_state()

    def test_output_changes_no_material_array(self) -> None:
        path = ViscoelasticPath()
        path.evaluate(0)
        path.commit()
        path.evaluate(1)

        def arrays() -> dict[str, np.ndarray]:
            return {k: v.copy() for k, v in vars(path.domain.material).items() if isinstance(v, np.ndarray)}

        before = arrays()
        assert sum(v.ndim >= 3 for v in before.values()) >= 4  # history and trial, of Q and of S0
        path.domain.compute_element_stresses()
        path.domain.to_pyvista(include_stresses=True, smooth_to_nodes=True)
        for name, value in arrays().items():
            assert np.array_equal(value, before[name]), name

    def test_output_does_not_alter_the_trajectory(self) -> None:
        quiet, observed = ViscoelasticPath(), ViscoelasticPath()
        for n in range(len(TIME_STEPS)):
            quiet.evaluate(n)
            observed.evaluate(n)
            observed.domain.compute_element_stresses()  # between the force evaluation and the commit
            quiet.commit()
            observed.commit()
            observed.domain.compute_element_stresses()
            for key, value in quiet.domain.get_history_variables().items():
                assert np.array_equal(observed.domain.get_history_variables()[key], value), f"{key}, step {n + 1}"

    def test_stress_after_u_changed_since_last_force_evaluation(self) -> None:
        """A last Newton update without a new force evaluation: the stress belongs to the new u."""
        path = ViscoelasticPath()
        for n in range(2):
            path.evaluate(n)
            path.commit()
        path.evaluate(2)
        path.domain.update_state(u=displacement_field(path.domain.mesh.nodes, 0.06))
        assert_stress_equal(reported_cauchy(path.domain), path.expected())

    def test_stress_without_time_step_is_elastic(self) -> None:
        domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        _, _, F = reference_kinematics(domain.mesh, domain.u)
        expected = cauchy_from_pk2(F, neo_hookean_pk2(F))
        assert_stress_equal(reported_cauchy(domain), expected, "before any force evaluation")
        domain.assemble_internal_force_vector()
        domain.commit_state()
        assert_stress_equal(reported_cauchy(domain), expected, "after commit")

    def test_stress_survives_a_checkpoint(self) -> None:
        path = ViscoelasticPath()
        for n in range(3):
            expected = path.evaluate(n)
            path.commit()
        restarted = solid_domain(Tet4TotalLagrangian, viscoelastic())
        restarted.set_time_step(TIME_STEPS[3])
        restarted.set_history_variables(path.domain.get_history_variables())
        restarted.update_state(u=path.domain.u)
        assert_stress_equal(reported_cauchy(restarted), expected)

    def test_reported_stresses_balance_the_load_in_a_quasi_static_run(self) -> None:
        """
        End to end: in every accepted (already committed) step the reported stresses are in
        equilibrium with the applied load at the free nodes, while the body creeps.
        """
        domain = solid_domain(Tet4TotalLagrangian, viscoelastic())
        dirichlet = clamp_left(domain.mesh)
        tip = np.flatnonzero(domain.mesh.nodes[:, 0] > 15.0)
        f_ext = np.zeros((domain.mesh.n_nodes, 3))
        f_ext[tip] = np.array([1.0, -0.5, 0.3]) * 0.05 * E_TISSUE * 100.0 / len(tip)  # 5 % of E on 100 mm^2
        f_ext = f_ext.ravel()
        errors: list[float] = []
        tip_motion: list[float] = []

        def check(step: int, t: float, u: np.ndarray) -> None:
            f = force_from_cauchy(domain.mesh, u, reported_cauchy(domain))
            free = dirichlet.free_dofs
            errors.append(float(np.linalg.norm(f[free] - f_ext[free]) / np.linalg.norm(f_ext)))
            tip_motion.append(float(np.linalg.norm(u.reshape(-1, 3)[tip])))

        QuasiStaticAnalysis(domain).solve(
            dirichlet, f_ext, time_steps=TIME_STEPS, nr_tol=1e-9, verbose=False, save_history=False, callback=check
        )
        assert len(errors) == len(TIME_STEPS)
        assert np.all(np.diff(tip_motion) > 0.0)  # creep under constant load
        assert max(errors) < 1e-7


def hyperelastic_materials() -> list[Material]:
    mooney, yeoh = MooneyRivlinParameters(), YeohParameters()
    mooney.set_from_constants(c10=400.0, c01=100.0, bulk_modulus=1e4, mass_density=RHO_TISSUE)
    yeoh.set_from_constants(c10=500.0, c20=50.0, c30=10.0, bulk_modulus=1e4, mass_density=RHO_TISSUE)
    return [neo_hookean(), MooneyRivlin(mooney), Yeoh(yeoh), Hookean(elastic_parameters())]


@pytest.mark.parametrize("material", hyperelastic_materials(), ids=lambda m: type(m).__name__)
def test_hyperelastic_stress_is_the_energy_derivative(material: Material) -> None:
    """sigma = (1/J) dPsi/dF F^T with dPsi/dF from central differences, in every element."""
    domain = solid_domain(Tet4TotalLagrangian, material)
    domain.update_state(u=displacement_field(domain.mesh.nodes))
    _, _, F = reference_kinematics(domain.mesh, domain.u)
    P = np.zeros_like(F)
    h = 1e-5
    for i, j in np.ndindex(3, 3):
        dF = np.zeros((3, 3))
        dF[i, j] = h
        for e, F_e in enumerate(F):
            P[e, i, j] = (material.compute_strain_energy(F_e + dF) - material.compute_strain_energy(F_e - dF)) / (2 * h)
    expected = cauchy_from_pk2(F, np.linalg.inv(F) @ P)
    assert relative_error(reported_cauchy(domain), expected) < 1e-7


# =============================================================================
# 3. Tet4Fbar geometry cache
# =============================================================================


def clamp_left(mesh: VolumetricMesh) -> DirichletManager:
    manager = DirichletManager(mesh.n_dofs)
    left = np.flatnonzero(mesh.nodes[:, 0] < 5.0)
    manager.add_constraint(DirichletConstraint(node_indices=left, components=(0, 1, 2), value=0.0))
    return manager


def distort(X: np.ndarray) -> np.ndarray:
    """A change that is neither a scaling nor affine: every element gets different gradients."""
    x, y, z = X.T
    return np.column_stack([1.3 * x + 0.01 * y * z, 0.8 * y + 0.01 * x * x, z + 0.2 * x - 0.01 * x * y])


def replace_by_setter(mesh: VolumetricMesh, X: np.ndarray) -> None:
    mesh.nodes = X


def edit_grid_in_place(mesh: VolumetricMesh, X: np.ndarray) -> None:
    mesh.ugrid.points[:] = X


def move_one_node_in_place(mesh: VolumetricMesh, X: np.ndarray) -> None:
    mesh.ugrid.points[-1] = X[-1]


def evaluate_all(domain: SolidDomain) -> dict[str, np.ndarray]:
    return {
        "stiffness": domain.assemble_stiffness_matrix().toarray(),
        "tangent": domain.assemble_tangent_stiffness_matrix().toarray(),
        "force": domain.assemble_internal_force_vector(),
        "energy": np.array([domain.compute_strain_energy()]),
    }


class TestFbarGeometryChange:
    @pytest.mark.parametrize("quantity", ["stiffness", "tangent", "force", "energy"])
    @pytest.mark.parametrize("change", [replace_by_setter, edit_grid_in_place, move_one_node_in_place])
    def test_equals_fresh_domain_after_change(self, change: Callable, quantity: str) -> None:
        domain = solid_domain(Tet4Fbar)
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        evaluate_all(domain)  # fills the cache with the first geometry
        change(domain.mesh, distort(domain.mesh.nodes))

        fresh = solid_domain(Tet4Fbar, mesh=make_mesh(domain.mesh.nodes, domain.mesh.elements))
        fresh.update_state(u=domain.u)
        assert relative_error(evaluate_all(domain)[quantity], evaluate_all(fresh)[quantity]) < 1e-13

    @pytest.mark.parametrize("scale", [0.5, 2.0, 3.7])
    def test_scaling_laws(self, scale: float) -> None:
        """X -> sX, u -> su keeps F: K = int B^T C B dV scales with s, force with s^2, energy with s^3."""
        domain = solid_domain(Tet4Fbar)
        domain.update_state(u=displacement_field(domain.mesh.nodes))
        before = evaluate_all(domain)
        domain.mesh.nodes = scale * domain.mesh.nodes
        domain.update_state(u=scale * domain.u)
        after = evaluate_all(domain)
        for quantity, power in {"stiffness": 1, "tangent": 1, "force": 2, "energy": 3}.items():
            assert relative_error(after[quantity], scale**power * before[quantity]) < 1e-12, quantity

    def test_force_and_tangent_are_derivatives_on_the_new_geometry(self) -> None:
        domain = solid_domain(Tet4Fbar)
        domain.assemble_stiffness_matrix()
        domain.mesh.nodes = distort(domain.mesh.nodes)
        u = displacement_field(domain.mesh.nodes, 0.04)
        K_fd = difference_jacobian(force_at(domain), u)

        def energy(w: np.ndarray) -> np.ndarray:
            domain.update_state(u=w)
            return np.array([domain.compute_strain_energy()])

        f_fd = difference_jacobian(energy, u, step=1e-3).ravel()
        domain.update_state(u=u)
        assert relative_error(domain.assemble_tangent_stiffness_matrix(), K_fd) < 1e-7
        assert relative_error(domain.assemble_internal_force_vector(), f_fd) < 1e-6
        # dilatation u = a X has F = (1 + a) I everywhere, so Pi = V (K/2) (3 ln(1 + a))^2 on the new volume
        domain.update_state(u=0.05 * domain.mesh.nodes.ravel())
        bulk = E_TISSUE / (3.0 * (1.0 - 2.0 * NU_TISSUE))
        V, _, _ = reference_kinematics(domain.mesh, domain.u)
        assert domain.compute_strain_energy() == pytest.approx(
            V.sum() * 0.5 * bulk * (3.0 * np.log(1.05)) ** 2, rel=1e-10
        )

    def test_returning_to_the_first_geometry(self) -> None:
        domain = solid_domain(Tet4Fbar)
        X = domain.mesh.nodes
        K_first = domain.assemble_stiffness_matrix()
        domain.mesh.nodes = distort(X)
        K_second = domain.assemble_stiffness_matrix()
        domain.mesh.nodes = X
        assert relative_error(K_second, K_first) > 1e-2  # the change is large enough to see
        assert relative_error(domain.assemble_stiffness_matrix(), K_first) < 1e-14

    @pytest.mark.parametrize("restored", [lambda X: X, distort], ids=["first geometry", "third geometry"])
    def test_inverted_geometry_raises_every_time_and_can_be_repaired(self, restored: Callable) -> None:
        domain = solid_domain(Tet4Fbar)
        X = domain.mesh.nodes
        domain.assemble_stiffness_matrix()
        # push the first node of the LAST element through its opposite face: all others are processed before it
        tet = domain.mesh.elements[-1]
        bad = X.copy()
        bad[tet[0]] += 2.0 * (X[tet[1:]].mean(axis=0) - X[tet[0]])
        domain.mesh.nodes = bad
        for _ in range(2):
            with pytest.raises(ValueError, match="volume"):
                domain.assemble_stiffness_matrix()
            with pytest.raises(ValueError, match="volume"):
                domain.assemble_internal_force_vector()

        domain.mesh.nodes = restored(X)
        fresh = solid_domain(Tet4Fbar, mesh=make_mesh(restored(X), domain.mesh.elements))
        assert relative_error(domain.assemble_stiffness_matrix(), fresh.assemble_stiffness_matrix()) < 1e-13

    @pytest.mark.parametrize("analysis_type", ["linear", "nonlinear"])
    def test_stress_free_round_trip(self, analysis_type: str) -> None:
        """Sag a known reference under gravity, then recover it from the sagged shape."""
        truth = make_box()
        X_true, tets = truth.nodes, truth.elements
        dirichlet = clamp_left(truth)
        gravity = GravityLoad(acceleration=(0.0, -9810.0, 0.0))

        def sag(X: np.ndarray) -> np.ndarray:
            """Forward solve on a fresh mesh and element, so no cache can be involved."""
            domain = solid_domain(Tet4Fbar, mesh=make_mesh(X, tets))
            f_ext = gravity.compute_force_vector(domain.assemble_mass_matrix())
            if analysis_type == "linear":
                free = dirichlet.free_dofs
                u = np.zeros(domain.n_dofs)
                K = domain.assemble_stiffness_matrix().toarray()
                u[free] = np.linalg.solve(K[np.ix_(free, free)], f_ext[free])
            else:
                result = NonlinearStaticAnalysis(domain).solve(
                    dirichlet=dirichlet, f_ext=f_ext, n_steps=1, nr_tol=1e-10, verbose=False
                )
                assert result.converged
                u = result.displacement
            return X + u.reshape(-1, 3)

        X_scan = sag(X_true)
        sag_size = np.linalg.norm(X_scan - X_true, axis=1).max()
        assert sag_size > 0.3  # mm on a 20 mm body: a deflection the solver has to undo

        solver = StressFreeConfigurationSolver(
            domain=solid_domain(Tet4Fbar, mesh=make_mesh(X_scan, tets)),
            load=gravity,
            dirichlet=dirichlet,
            relaxation_factor=1.0,
            tolerance=1e-7,
            max_iterations=60,
            analysis_type=analysis_type,
            nonlinear_kwargs={"n_steps": 1, "nr_tol": 1e-10},
        )
        result = solver.solve(X_scan)
        assert result.converged
        assert np.abs(sag(result.reference_nodes) - X_scan).max() < 1e-6  # consistent with a fresh forward solve
        assert np.abs(result.reference_nodes - X_true).max() < 1e-6
