"""
Batched assembly of shells, coupled domains and viscoelastic solids (contract ``batched_assembly.md``, phase 2).

References: the single-element kernels, assembled by loops written here, and for the viscoelastic law an
update formula written here (``reference_update``), because the pointwise law shares its volumetric part with
the batched one. The in-plane rotation behaviour of the Shell3 stiffness itself is not judged here.
Units: mm-g-s (stress in Pa).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial.transform import Rotation
from test_batched_assembly_solid import (
    MATERIALS,
    PRONY,
    RTOL,
    Loop,
    OnlyForce,
    assert_each_close,
    bar_mesh,
    build,
    build_loop,
    deformation,
    error,
    evaluate_domain,
    invert,
    isotropic,
    make_subclass,
    random_elements,
    scaled,
    separate_elements,
)
from test_region_materials_phase2 import make_box

import psierra.domain.solid as solid_module
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.quasi_static import QuasiStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element, has_batch_kernel
from psierra.element.shell3_base import Shell3Base
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.shell3_linear import Shell3Linear
from psierra.element.shell6_linear import Shell6Linear
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_linear import Tet10Linear
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.element.tet10_updated_lagrangian import Tet10UpdatedLagrangian
from psierra.material.base import Material
from psierra.material.hookean import Hookean
from psierra.material.neohookean import NeoHookean
from psierra.material.viscoelastic import Viscoelastic
from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh

SKIN_E = 5.0e5  # Pa
BASES = ["neo-hookean", "hookean", "yeoh", "hgo"]  # the last two have no vectorized law
SPECTRA = {1: ((0.4, 0.1),), 2: PRONY, 4: ((0.2, 0.01), (0.1, 0.1), (0.25, 1.0), (0.3, 30.0))}
State = dict[str, np.ndarray]


class LoopShell(Shell3Corotational):
    """Same values as the parent; overriding the element kernel sends the domain to the loop."""

    calls = 0

    def compute_nonlinear_force_and_tangent_stiffness(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        type(self).calls += 1
        return super().compute_nonlinear_force_and_tangent_stiffness(*args, **kwargs)


class LoopViscoelastic(Viscoelastic):
    """Same values as the parent; overriding the pointwise law restores the default loop over the points."""

    calls = 0

    def compute_stress_and_tangent(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        type(self).calls += 1
        return super().compute_stress_and_tangent(*args, **kwargs)


# =============================================================================
# 1. Shell kernels
# =============================================================================


def random_triangles(p: int, shape: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Triangles of 0.05 to 50 mm in random planes within 100 mm of the origin; ``thin``: height 1/50 of the base.
    Large rigid rotation (frame and nodal rotations alike) plus 3 % strain and 0.05 rad of bending.
    """
    rng = np.random.default_rng(seed)
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.9, 0.0]]) + 0.2 * rng.uniform(-1.0, 1.0, (p, 3, 3))
    if shape == "thin":
        X = X * [1.0, 0.02, 0.02]
    size = 10.0 ** rng.uniform(-1.3, 1.7, (p, 1, 1))
    X = size * (X @ Rotation.random(p, rng=rng).as_matrix() + rng.uniform(-2.0, 2.0, (p, 1, 3)))
    axis = rng.standard_normal((p, 3))
    rotvec = axis / np.linalg.norm(axis, axis=1, keepdims=True) * rng.uniform(0.0, 2.8, (p, 1))
    R = Rotation.from_rotvec(rotvec).as_matrix()
    G = np.identity(3) + 0.03 * rng.uniform(-1.0, 1.0, (p, 3, 3))
    u = np.zeros((p, 3, 6))
    u[:, :, :3] = X @ (R @ G).transpose(0, 2, 1) + rng.uniform(-3.0, 3.0, (p, 1, 3)) - X
    u[:, :, 3:] = rotvec[:, None] + 0.05 * rng.uniform(-1.0, 1.0, (p, 3, 3))
    return X, u


@pytest.mark.parametrize("shape", ["regular", "thin"])
@pytest.mark.parametrize(
    ("nu", "thickness", "drilling"),
    [(0.0, 0.5, 1e-3), (0.3, 0.05, 1e-3), (0.45, 0.5, 0.0), (0.49, 5.0, 1.0), (-0.3, 0.5, 1e-6)],
)
def test_shell_kernels_equal_single(shape: str, nu: float, thickness: float, drilling: float) -> None:
    form = Shell3Corotational(Hookean(isotropic(SKIN_E, nu)), thickness, drilling)
    X, u = random_triangles(80, shape)
    reference = form.compute_batch_reference(X)
    singles = [form.compute_local_reference_stiffness(x) for x in X]
    assert_each_close(reference.K_loc, np.array([K for K, _ in singles]))
    assert_each_close(reference.frames, np.array([L for _, L in singles]))
    k = np.array([form.compute_linear_stiffness_matrix(x) for x in X])
    assert_each_close(form.compute_batch_linear_stiffness_matrices(reference), k)
    linear = Shell3Linear(Hookean(isotropic(SKIN_E, nu)), thickness, drilling)
    assert_each_close(linear.compute_batch_linear_stiffness_matrices(linear.compute_batch_reference(X)), k)
    pairs = [form.compute_nonlinear_force_and_tangent_stiffness(x, v) for x, v in zip(X, u, strict=True)]
    K, f = form.compute_batch_forces_and_tangents(reference, u)
    assert_each_close(K, np.array([K for K, _ in pairs]))
    # Height 1/50 of the base: one-ulp changes of X and u already move the single kernel's force by up to 9e-11
    assert_each_close(f, np.array([f for _, f in pairs]), 2e-10 if shape == "thin" else RTOL)


@pytest.mark.parametrize("change", ["youngs", "poisson", "thickness"])
def test_kept_reference_follows_the_shell_constants(change: str) -> None:
    """Reduced models keep the reference for the online stage; the domains rebuild it every time."""
    parameters = isotropic(SKIN_E, 0.3)
    form = Shell3Corotational(Hookean(parameters), 0.5)
    X, u = random_triangles(10, "regular")
    reference = form.compute_batch_reference(X)
    if change == "thickness":
        form.thickness = 0.9
    else:
        E, nu = (3.0 * SKIN_E, 0.3) if change == "youngs" else (SKIN_E, 0.1)
        parameters.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1e-3)
    K, f = form.compute_batch_forces_and_tangents(reference, u)
    pairs = [form.compute_nonlinear_force_and_tangent_stiffness(x, v) for x, v in zip(X, u, strict=True)]
    assert_each_close(K, np.array([K for K, _ in pairs]))
    assert_each_close(f, np.array([f for _, f in pairs]))


def test_shell_membrane_closed_form() -> None:
    """Uniform in-plane strain e without drilling: energy t A / 2 e^T D e."""
    E, nu, t = SKIN_E, 0.3, 0.4
    form = Shell3Corotational(Hookean(isotropic(E, nu)), t, 0.0)
    X, _ = random_triangles(30, "regular")
    D = E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    strain = np.array([2.0, -1.0, 3.0]) * 1e-3
    for x, K in zip(X, form.compute_batch_reference(X).K_loc, strict=True):
        a, b = x[1] - x[0], x[2] - x[0]
        area = 0.5 * np.linalg.norm(np.cross(a, b))
        e1 = a / np.linalg.norm(a)
        e2 = b - (b @ e1) * e1
        e2 /= np.linalg.norm(e2)
        px, py = (x - x[0]) @ e1, (x - x[0]) @ e2
        d = np.zeros((3, 6))
        d[:, 0], d[:, 1] = strain[0] * px, strain[1] * py + strain[2] * px
        assert 0.5 * d.ravel() @ K @ d.ravel() == pytest.approx(0.5 * t * area * strain @ D @ strain, rel=1e-9)


@pytest.mark.parametrize("where", ["reference", "current"])
def test_degenerate_triangle_raises(where: str) -> None:
    form = Shell3Corotational(Hookean(isotropic(SKIN_E, 0.3)), 0.5)
    X, _ = random_triangles(9, "regular")
    u = np.zeros((9, 3, 6))
    line = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    X[4] = line if where == "reference" else [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    u[4, :, :3] = line - X[4]
    with pytest.raises(ValueError, match="degenerate"):
        form.compute_batch_forces_and_tangents(form.compute_batch_reference(X), u)


# =============================================================================
# 2. ShellDomain and CoupledSolidShellDomain
# =============================================================================


def renumbered_surface(mesh: VolumetricMesh, seed: int = 4) -> SurfaceMesh:
    """The boundary of a Tet4 mesh with shuffled nodes, so that shell and solid numbering differ."""
    surface = mesh.surface
    order = np.random.default_rng(seed).permutation(surface.n_nodes)
    new = np.argsort(order)  # new number of an old node
    faces = np.column_stack([np.full(surface.n_elements, 3), new[surface.elements]]).ravel()
    result = SurfaceMesh(pv.PolyData(surface.nodes[order], faces), node_indices=surface.node_indices[order])
    np.testing.assert_allclose(mesh.nodes[result.node_indices], result.nodes, atol=1e-5)
    assert np.any(np.diff(result.node_indices) < 0)
    return result


def quadratic_surface(mesh: VolumetricMesh, seed: int = 4) -> SurfaceMesh:
    """The 6-node boundary triangles of a Tet10 mesh, nodes shuffled."""
    local = [[0, 2, 1, 6, 5, 4], [0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6]]
    faces = mesh.elements[:, local].reshape(-1, 6)
    _, first, count = np.unique(np.sort(faces[:, :3], axis=1), axis=0, return_index=True, return_counts=True)
    faces = faces[first[count == 1]]
    nodes = np.random.default_rng(seed).permutation(np.unique(faces))
    cells = np.argsort(nodes)[np.searchsorted(np.sort(nodes), faces)]
    grid = pv.UnstructuredGrid({pv.CellType.QUADRATIC_TRIANGLE: cells}, mesh.nodes[nodes])
    return SurfaceMesh(grid, node_indices=nodes)


def shell_state(X: np.ndarray, angle: float = 2.0, seed: int = 6) -> np.ndarray:
    """Large rotation plus small random displacements and nodal rotations, (n_nodes, 6)."""
    rng = np.random.default_rng(seed)
    rotvec = angle * np.array([0.6, -0.48, 0.64])
    u = np.empty((len(X), 6))
    u[:, :3] = X @ Rotation.from_rotvec(rotvec).as_matrix().T - X + 0.2 * rng.uniform(-1.0, 1.0, X.shape)
    u[:, 3:] = rotvec + 0.05 * rng.uniform(-1.0, 1.0, X.shape)
    return u


def shell_loop(form: Element, X: np.ndarray, triangles: np.ndarray, u: np.ndarray, dofs: np.ndarray, n: int) -> State:
    """Shell element kernels assembled one by one; ``dofs`` (n_shell_nodes, 6) are the global DOFs of each node."""
    out: State = {"force": np.zeros(n), "tangent": np.zeros((n, n)), "stiffness": np.zeros((n, n))}
    for nodes in triangles:
        K, f = form.compute_nonlinear_force_and_tangent_stiffness(X[nodes], u[nodes])
        index = dofs[nodes].ravel()
        out["force"][index] += f
        out["tangent"][np.ix_(index, index)] += K
        out["stiffness"][np.ix_(index, index)] += form.compute_linear_stiffness_matrix(X[nodes])
    return out


def evaluate(domain: ShellDomain | CoupledSolidShellDomain) -> State:
    return {
        "force": domain.assemble_internal_force_vector().copy(),
        "tangent": domain.assemble_tangent_stiffness_matrix().toarray(),
        "stiffness": domain.assemble_stiffness_matrix().toarray(),
    }


def assert_same(actual: State, expected: State, tol: float = RTOL) -> None:
    for name in expected:
        assert error(actual[name], expected[name]) < tol, name


def skin(form: type[Element], **options: Any) -> Element:
    return form(Hookean(isotropic(SKIN_E, 0.3)), thickness=0.5, **options)


SHELLS = [Shell3Corotational, Shell3Linear, Shell6Linear]


@pytest.mark.parametrize("block", [1, 7, 1024])
@pytest.mark.parametrize("form", SHELLS)
def test_shell_domain_equals_loop(monkeypatch: pytest.MonkeyPatch, form: type[Element], block: int) -> None:
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh = make_box(Tet10TotalLagrangian if form is Shell6Linear else Tet4TotalLagrangian, cells=(2, 1, 1))
    surface = quadratic_surface(mesh) if form is Shell6Linear else renumbered_surface(mesh)
    domain = ShellDomain(surface, Hookean(isotropic(SKIN_E, 0.3)), skin(form))
    u = shell_state(surface.nodes)
    domain.update_state(u=u.ravel())
    dofs = np.arange(domain.n_dofs).reshape(-1, 6)
    assert_same(evaluate(domain), shell_loop(skin(form), surface.nodes, surface.elements, u, dofs, domain.n_dofs))


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_shell_block_limits(monkeypatch: pytest.MonkeyPatch, extra: int) -> None:
    """One element fewer, as many, and one more than a block (and than two blocks)."""
    surface = renumbered_surface(make_box(cells=(2, 2, 1)))
    u = shell_state(surface.nodes)
    dofs = np.arange(6 * surface.n_nodes).reshape(-1, 6)
    expected = shell_loop(skin(Shell3Corotational), surface.nodes, surface.elements, u, dofs, dofs.size)
    for blocks in (1, 2):
        size = surface.n_elements // blocks - extra
        monkeypatch.setattr(solid_module, "_BLOCK_SIZE", size)
        domain = ShellDomain(surface, Hookean(isotropic(SKIN_E, 0.3)), skin(Shell3Corotational))
        domain.update_state(u=u.ravel())
        assert_same(evaluate(domain), expected)


def coupled(
    mesh: VolumetricMesh, surface: SurfaceMesh, form: Element, materials: list[Callable[[], Material]]
) -> CoupledSolidShellDomain:
    element = Tet10TotalLagrangian if mesh.is_quadratic else Tet4TotalLagrangian
    return CoupledSolidShellDomain(build(mesh, element, materials), ShellDomain(surface, form.material, form))


def coupled_loop(solid: Loop, surface: SurfaceMesh, form: Element, u: np.ndarray) -> State:
    """The solid loop of phase 1 plus the shell loop on the coupled DOFs (3 per solid node, then 3 per shell node)."""
    n_solid = solid.X.size
    dofs = np.column_stack(
        [
            3 * surface.node_indices[:, None] + np.arange(3),
            n_solid + 3 * np.arange(surface.n_nodes)[:, None] + np.arange(3),
        ]
    )
    out = shell_loop(form, solid.X[surface.node_indices], surface.elements, u[dofs], dofs, u.size)
    parts = solid.evaluate(u[:n_solid], energy=False)
    out["force"][:n_solid] += parts["force"]
    for name in ("tangent", "stiffness"):
        out[name][:n_solid, :n_solid] += parts[name]
    return out


def coupled_state(
    mesh: VolumetricMesh, surface: SurfaceMesh, amplitude: float = 0.04, angle: float = 1.5
) -> np.ndarray:
    u_solid = deformation(mesh, amplitude, angle)
    rotvec = angle * np.array([0.3, -0.5, 0.8])
    noise = 0.05 * np.random.default_rng(2).uniform(-1.0, 1.0, (surface.n_nodes, 3))
    return np.concatenate([u_solid, (rotvec + noise).ravel()])


@pytest.mark.parametrize("block", [5, 1024])
@pytest.mark.parametrize("form", SHELLS)
@pytest.mark.parametrize("material", ["neo-hookean", "viscoelastic", "viscoelastic deviatoric"])
def test_coupled_domain_equals_loop(
    monkeypatch: pytest.MonkeyPatch, material: str, form: type[Element], block: int
) -> None:
    """Two steps; the solid has interior nodes, so shell node i is not solid node i."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    quadratic = form is Shell6Linear
    mesh = make_box(
        Tet10TotalLagrangian if quadratic else Tet4TotalLagrangian, cells=(1, 1, 1) if quadratic else (2, 2, 2)
    )
    surface = quadratic_surface(mesh) if quadratic else renumbered_surface(mesh)
    assert surface.n_nodes < mesh.n_nodes
    domain = coupled(mesh, surface, skin(form), [MATERIALS[material]])
    loop = build_loop(mesh, type(domain.solid_domain.element), [MATERIALS[material]])
    for n, dt in enumerate((0.02, 0.2)):
        u = coupled_state(mesh, surface, 0.02 + 0.02 * n)
        domain.set_time_step(dt)
        for m in loop.history:
            m.set_time_step(dt)
        domain.update_state(u=u)
        assert_same(evaluate(domain), coupled_loop(loop, surface, skin(form), u))
        domain.commit_state()
        for m in loop.history:
            m.commit_state()


def test_coupled_state_reaches_the_shell_numbering() -> None:
    mesh = make_box(cells=(2, 2, 2))
    surface = renumbered_surface(mesh)
    domain = coupled(mesh, surface, skin(Shell3Corotational), [MATERIALS["neo-hookean"]])
    u = np.random.default_rng(0).standard_normal(domain.n_dofs)
    domain.update_state(u=u)
    for shell_node, solid_node in enumerate(surface.node_indices):
        np.testing.assert_array_equal(domain.shell_domain.displacement[shell_node], u[3 * solid_node :][:3])
        np.testing.assert_array_equal(
            domain.shell_domain.rotation[shell_node], u[3 * (mesh.n_nodes + shell_node) :][:3]
        )
    domain.reset_state()
    assert not domain.shell_domain.u.any()


@pytest.mark.parametrize("change", ["nodes", "thickness", "youngs", "material object"])
def test_changes_between_evaluations(change: str) -> None:
    """No stale reference data in the shell alone or in the coupled domain."""
    mesh = make_box(cells=(2, 2, 2))
    surface = renumbered_surface(mesh)
    parameters = isotropic(SKIN_E, 0.3)
    form = Shell3Corotational(Hookean(parameters), 0.5)
    both = coupled(mesh, surface, form, [MATERIALS["neo-hookean"]])
    own = renumbered_surface(mesh)  # the coupled domain follows the solid mesh, not its own surface
    alone = ShellDomain(own, form.material, form)
    u, u_shell = coupled_state(mesh, surface), shell_state(surface.nodes)
    both.update_state(u=u)
    alone.update_state(u=u_shell.ravel())
    before = [evaluate(both), evaluate(alone)]
    E, t = SKIN_E, 0.5
    if change == "nodes":
        new = mesh.nodes * [1.2, 0.9, 1.1]
        mesh.nodes, own.nodes = new, new[own.node_indices]
    elif change == "thickness":
        t = form.thickness = 0.8
    else:
        E = 2.0 * SKIN_E
        if change == "youngs":
            parameters.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=0.3, mass_density=1e-3)
        else:
            form.material = Hookean(isotropic(E, 0.3))
    fresh = Shell3Corotational(Hookean(isotropic(E, 0.3)), t)
    loop = build_loop(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    dofs = np.arange(u_shell.size).reshape(-1, 6)
    expected = [
        coupled_loop(loop, surface, fresh, u),
        shell_loop(fresh, own.nodes, own.elements, u_shell, dofs, dofs.size),
    ]
    for domain, old, new_values in zip((both, alone), before, expected, strict=True):
        after = evaluate(domain)
        assert_same(after, new_values)
        assert error(after["force"], old["force"]) > 1e-3


def test_force_evaluation_keeps_the_stiffness_result() -> None:
    """A tangent assembled before a force evaluation must not change afterwards."""
    surface = renumbered_surface(make_box(cells=(1, 1, 1)))
    domain = ShellDomain(surface, Hookean(isotropic(SKIN_E, 0.3)), skin(Shell3Corotational))
    domain.update_state(u=shell_state(surface.nodes).ravel())
    K = domain.assemble_tangent_stiffness_matrix()
    copy = K.toarray()
    f = domain.assemble_internal_force_vector()
    f_copy = f.copy()
    domain.update_state(u=np.zeros(domain.n_dofs))
    domain.assemble_internal_force_vector()
    domain.assemble_stiffness_matrix()
    np.testing.assert_array_equal(K.toarray(), copy)
    np.testing.assert_array_equal(f, f_copy)


# =============================================================================
# 3. Viscoelastic law
# =============================================================================


def random_F(p: int, seed: int = 0) -> np.ndarray:
    X, u = random_elements(p, seed)
    DX, Dx = X[:, 1:] - X[:, :1], (X + u)[:, 1:] - (X + u)[:, :1]
    return (np.linalg.inv(DX) @ Dx).transpose(0, 2, 1)


def volumetric_stress(base: Material, C: np.ndarray) -> np.ndarray:
    """S_vol = J U'(J) C^-1 with U'(J) = tr(S0) / (3 l) of the base law at F = l I, l = J^(1/3)."""
    J = np.sqrt(np.linalg.det(C))
    l = np.cbrt(J)
    _, S = base.compute_stress_and_tangent(l * np.identity(3))
    return J * np.trace(S) / (3.0 * l) * np.linalg.inv(C)


def reference_update(
    base: Material, F: np.ndarray, Q: np.ndarray, S_old: np.ndarray, prony: Any, dt: float, deviatoric: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    One point: Q_m <- e^(-dt/tau) Q_m + g beta (S - S_old), beta = (1 - e^(-dt/tau)) tau / dt.
    Returns tangent, stress, Q and the relaxing elastic stress; C_vol = 2 dS_vol/dC by central differences.
    """
    C0, S0 = base.compute_stress_and_tangent(F)
    C_vol, S_vol = np.zeros((6, 6)), np.zeros((3, 3))
    if deviatoric:
        C = F.T @ F
        S_vol = volumetric_stress(base, C)
        pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
        for b, (k, m) in enumerate(pairs):
            dC = np.zeros((3, 3))
            dC[k, m] = dC[m, k] = 1e-5 if k == m else 0.5e-5
            dS = (volumetric_stress(base, C + dC) - volumetric_stress(base, C - dC)) / 1e-5
            C_vol[:, b] = [dS[i, j] for i, j in pairs]
    S_relax = S0 - S_vol
    g, tau = np.array(prony).T
    ratio = dt / tau
    beta = np.where(ratio > 0.0, -np.expm1(-ratio) / np.where(ratio > 0.0, ratio, 1.0), 1.0)
    Q_new = np.exp(-ratio)[:, None, None] * Q + (g * beta)[:, None, None] * (S_relax - S_old)
    g_inf = 1.0 - g.sum()
    return C_vol + (g_inf + g @ beta) * (C0 - C_vol), S_vol + g_inf * S_relax + Q_new.sum(axis=0), Q_new, S_relax


@pytest.mark.parametrize("deviatoric", [False, True])
@pytest.mark.parametrize("terms", SPECTRA)
@pytest.mark.parametrize("base", BASES)
def test_viscoelastic_batch_equals_the_formula(base: str, terms: int, deviatoric: bool) -> None:
    """Steps of different length, 0 included; force and tangent evaluation; the stored history."""
    p, prony = 25, SPECTRA[terms]
    by_tangent, by_force = (Viscoelastic(MATERIALS[base](), prony, deviatoric) for _ in range(2))
    law = MATERIALS[base]()
    Q, S_old = np.zeros((terms, p, 3, 3)), np.zeros((p, 3, 3))
    for material in (by_tangent, by_force):
        material.initialize_history(p)
    for step, dt in enumerate((0.0, 0.02, 0.3, 50.0, 0.0, 0.01)):
        F = random_F(p, seed=step)
        points = [reference_update(law, F[e], Q[:, e], S_old[e], prony, dt, deviatoric) for e in range(p)]
        for material in (by_tangent, by_force):
            material.set_time_step(dt)
        C, S = by_tangent.compute_batch_stresses_and_tangents(F, np.arange(p))
        assert_each_close(S, np.array([point[1] for point in points]))
        assert_each_close(by_force.compute_batch_stresses(F, np.arange(p)), S)
        assert_each_close(C, np.array([point[0] for point in points]), 1e-7 if deviatoric else RTOL)
        Q, S_old = np.stack([point[2] for point in points], axis=1), np.array([point[3] for point in points])
        for material in (by_tangent, by_force):
            material.commit_state()
            history = material.get_history_variables()
            assert error(history["Q"], Q) < RTOL
            assert error(history["S0_prev"], S_old) < RTOL


@pytest.mark.parametrize("dt", [None, 0.0, 1e-14, 1e-7, 0.05, 1e4])
@pytest.mark.parametrize("deviatoric", [False, True])
@pytest.mark.parametrize("base", BASES)
def test_viscoelastic_batch_equals_pointwise(base: str, deviatoric: bool, dt: float | None) -> None:
    """Global, unordered ids in a larger history; ``dt`` None: elastic response and no history."""
    p, n = 20, 60
    ids = np.random.default_rng(1).permutation(n)[:p]
    batch, force, single = (Viscoelastic(MATERIALS[base](), PRONY, deviatoric) for _ in range(3))
    for material in (batch, force, single):
        material.initialize_history(n)
    rng = np.random.default_rng(5)
    for step in range(2):
        F = random_F(p, seed=10 + step)
        for material in (batch, force, single):
            if dt is not None:
                if step == 0:
                    Q = 200.0 * np.random.default_rng(9).standard_normal((2, n, 3, 3))
                    material.set_history_variables({"Q": Q + Q.transpose(0, 1, 3, 2)})
                material.set_time_step(dt)
        points = [single.compute_stress_and_tangent(f, elem_index=int(e)) for f, e in zip(F, ids, strict=True)]
        C, S = batch.compute_batch_stresses_and_tangents(F, ids)
        assert_each_close(C, np.array([c for c, _ in points]))
        assert_each_close(S, np.array([s for _, s in points]))
        assert_each_close(force.compute_batch_stresses(F, ids), np.array([s for _, s in points]))
        for material in (batch, force, single):
            material.commit_state()
        expected = single.get_history_variables()
        for material in (batch, force):
            for name, value in material.get_history_variables().items():
                np.testing.assert_allclose(value, expected[name], rtol=0.0, atol=1e-11 * np.abs(expected[name]).max())
        ids = rng.permutation(ids)
    if dt is None:
        assert not any(value.any() for value in batch.get_history_variables().values())


@pytest.mark.parametrize("deviatoric", [False, True])
@pytest.mark.parametrize("base", BASES)
def test_viscoelastic_tangent_finite_differences(base: str, deviatoric: bool) -> None:
    """C = 2 dS/dC: dS = C : dE for dE = sym(F^T dF), at fixed dt and history."""
    p = 12
    material = Viscoelastic(MATERIALS[base](), PRONY, deviatoric)
    material.initialize_history(p)
    material.set_time_step(0.04)
    material.compute_batch_stresses(random_F(p, 3), np.arange(p))
    material.commit_state()
    F, ids = random_F(p, 4), np.arange(p)
    C, _ = material.compute_batch_stresses_and_tangents(F, ids)
    voigt = ([0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2])
    for direction in np.random.default_rng(0).uniform(-1.0, 1.0, (4, p, 3, 3)):
        h = 1e-6
        plus, minus = (material.compute_batch_stresses(F + s * h * direction, ids) for s in (1.0, -1.0))
        dS = ((plus - minus) / (2.0 * h))[:, voigt[0], voigt[1]]
        E = F.transpose(0, 2, 1) @ direction
        E = (0.5 * (E + E.transpose(0, 2, 1)))[:, voigt[0], voigt[1]] * [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        assert_each_close(dS, np.einsum("eab,eb->ea", C, E), 1e-5)


@pytest.mark.parametrize("evaluation", ["compute_batch_stresses", "compute_batch_stresses_and_tangents"])
class TestElementIndices:
    @staticmethod
    def make(n: int, points: int = 1) -> Viscoelastic:
        material = Viscoelastic(MATERIALS["neo-hookean"](), PRONY)
        material.initialize_history(n, points)
        material.set_time_step(0.05)
        return material

    def test_missing(self, evaluation: str) -> None:
        with pytest.raises(ValueError, match="index of the element"):
            getattr(self.make(5), evaluation)(random_F(5))
        one, single = self.make(1), self.make(1)  # a single element is a single choice
        S = getattr(one, evaluation)(random_F(1))
        S = S[1] if isinstance(S, tuple) else S
        assert_each_close(S, single.compute_stress_and_tangent(random_F(1)[0])[1][None])

    def test_negative(self, evaluation: str) -> None:
        material = self.make(5)
        with pytest.raises(ValueError, match="negative"):
            getattr(material, evaluation)(random_F(3), np.array([2, -1, 4]))
        material.commit_state()
        assert not material.get_history_variables()["S0_prev"].any()

    def test_several_points_per_element_need_an_index(self, evaluation: str) -> None:
        with pytest.raises(ValueError, match="index of the point"):
            getattr(self.make(5, 4), evaluation)(random_F(3), np.arange(3))

    @pytest.mark.parametrize("ids", [[7], [1, 40, 9], [30, 5, 12, 0]])
    def test_history_grows(self, evaluation: str, ids: list[int]) -> None:
        """Existing values are kept, new points start from zero, as in the pointwise law."""
        batch, single = self.make(6), self.make(6)
        for material in (batch, single):
            material.compute_batch_stresses(random_F(6, 1), np.arange(6))
            material.commit_state()
        F = random_F(len(ids), 2)
        getattr(batch, evaluation)(F, np.array(ids))
        for f, e in zip(F, ids, strict=True):
            single.compute_stress_and_tangent(f, elem_index=e)
        for material in (batch, single):
            material.commit_state()
        n = max(ids) + 1
        for name, expected in single.get_history_variables().items():
            actual = batch.get_history_variables()[name]
            axis = actual.ndim - 3
            assert actual.shape[axis] >= n
            assert error(np.take(actual, range(n), axis), np.take(expected, range(n), axis)) < RTOL

    @pytest.mark.parametrize("deviatoric", [False, True])
    @pytest.mark.parametrize("base", ["neo-hookean", "hookean", "yeoh"])
    @pytest.mark.parametrize("bad", [0, 5, 10])
    def test_inversion_leaves_the_trial_history(self, evaluation: str, base: str, deviatoric: bool, bad: int) -> None:
        """The Hookean law itself accepts det F < 0, so it raises only where the volumetric split needs J > 0."""
        material = Viscoelastic(MATERIALS[base](), PRONY, deviatoric)
        material.initialize_history(11)
        material.set_time_step(0.05)
        material.compute_batch_stresses(random_F(11, 1), np.arange(11))
        F = random_F(11, 2)
        F[bad, 0] *= -1.0
        trial = [material._Q_trial.copy(), material._S0_trial.copy()]
        if base == "hookean" and not deviatoric:
            getattr(material, evaluation)(F, np.arange(11))
            return
        with pytest.raises(ValueError, match="inversion"):
            getattr(material, evaluation)(F, np.arange(11))
        np.testing.assert_array_equal(material._Q_trial, trial[0])
        np.testing.assert_array_equal(material._S0_trial, trial[1])


@pytest.mark.parametrize("deviatoric", [False, True])
def test_tet10_history_per_quadrature_point(deviatoric: bool) -> None:
    mesh = make_box(Tet10TotalLagrangian, cells=(1, 1, 1))
    make = [lambda: Viscoelastic(MATERIALS["neo-hookean"](), PRONY, deviatoric)]
    domain, loop = build(mesh, Tet10TotalLagrangian, make), build_loop(mesh, Tet10TotalLagrangian, make)
    assert domain.element.n_material_points > 1
    for n, dt in enumerate((0.02, 0.3)):
        u = deformation(mesh, 0.03 + 0.02 * n, 0.5)
        domain.set_time_step(dt)
        loop.history[0].set_time_step(dt)
        domain.update_state(u=u)
        assert_same(evaluate_domain(domain, False), loop.evaluate(u, False))
        domain.commit_state()
        loop.history[0].commit_state()
        for a, b in zip(domain.get_history_variables().values(), loop.stored_history(), strict=True):
            assert error(a, b) < RTOL


# =============================================================================
# 4. Viscoelastic SolidDomain: blocks, regions, geometry, inversion
# =============================================================================


@pytest.mark.parametrize("n_elements", [6, 7, 8, 15])
@pytest.mark.parametrize(
    "pair", [("viscoelastic",), ("viscoelastic deviatoric", "hookean"), ("viscoelastic", "viscoelastic")]
)
def test_blocks_and_regions(monkeypatch: pytest.MonkeyPatch, pair: tuple[str, ...], n_elements: int) -> None:
    """Blocks of 7; two regions alternate. Force evaluation only, then commit."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
    mesh = bar_mesh(n_elements, "one" if len(pair) == 1 else "alternating")
    materials = [MATERIALS[name] for name in pair]
    domain, loop = build(mesh, Tet4TotalLagrangian, materials), build_loop(mesh, Tet4TotalLagrangian, materials)
    for n, dt in enumerate((0.0, 0.05, 0.4)):
        if n == 2:
            mesh.nodes = mesh.nodes * [1.1, 0.95, 1.05]
            loop.X = mesh.nodes.copy()
        u = deformation(mesh, 0.03 + 0.02 * n, 0.6 * n)
        domain.set_time_step(dt)
        for m in loop.history:
            m.set_time_step(dt)
        domain.update_state(u=u)
        expected = loop.evaluate(u, False)
        assert error(domain.assemble_internal_force_vector(), expected["force"]) < RTOL
        domain.commit_state()
        for m in loop.history:
            m.commit_state()
        for a, b in zip(domain.get_history_variables().values(), loop.stored_history(), strict=True):
            assert error(a, b) < RTOL
    assert_same(evaluate_domain(domain, False), loop.evaluate(u, False))


@pytest.mark.parametrize("evaluation", ["assemble_internal_force_vector", "assemble_tangent_stiffness_matrix"])
@pytest.mark.parametrize("bad", [0, 13, 24])
def test_inverted_block_writes_nothing(monkeypatch: pytest.MonkeyPatch, bad: int, evaluation: str) -> None:
    """Blocks of 10 from 25 elements, Hookean base with the volumetric split."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 10)
    mesh = separate_elements(25)
    domain = build(mesh, Tet4TotalLagrangian, [lambda: Viscoelastic(MATERIALS["hookean"](), PRONY, True)])
    domain.set_time_step(0.05)
    u = deformation(mesh, 0.03)
    domain.update_state(u=u)
    getattr(domain, evaluation)()
    domain.commit_state()
    before = domain.get_history_variables()["S0_prev"]
    domain.update_state(u=invert(mesh, 2.0 * u, bad))
    with pytest.raises(ValueError, match="inversion"):
        getattr(domain, evaluation)()
    first = 10 * (bad // 10)
    trial = domain.history_materials[0]._S0_trial.copy()
    np.testing.assert_array_equal(trial[first:], before[first:])
    assert np.all(np.abs(trial[:first] - before[:first]).max(axis=(1, 2), initial=0.0) > 0.0)
    domain.revert_state()
    domain.commit_state()
    np.testing.assert_array_equal(domain.get_history_variables()["S0_prev"], before)


# =============================================================================
# 5. Trajectories
# =============================================================================


def cantilever(kind: str, looped: bool) -> tuple[Any, DirichletManager, np.ndarray]:
    """30 x 10 x 10 mm, clamped at x = 0, under its weight at 3000 mm/s^2; ``looped``: no batched kernel at all."""
    mesh = make_box(cells=(3, 1, 1))
    law = LoopViscoelastic if looped else Viscoelastic
    material = law(MATERIALS["neo-hookean"](), PRONY, kind == "deviatoric")
    domain: Any = SolidDomain(mesh, material, (OnlyForce if looped else Tet4TotalLagrangian)(material))
    f = domain.assemble_mass_matrix() @ np.tile([0.0, 0.0, -3000.0], mesh.n_nodes)
    if kind == "coupled":
        form = skin(LoopShell if looped else Shell3Corotational)
        domain = CoupledSolidShellDomain(domain, ShellDomain(renumbered_surface(mesh), form.material, form))
        f = np.concatenate([10.0 * f, np.zeros(domain.n_dofs - f.size)])
    manager = DirichletManager(domain.n_dofs)
    left = np.flatnonzero(mesh.nodes[:, 0] < 3.0)
    manager.prescribe_dofs((3 * left[:, None] + np.arange(3)).ravel(), 0.0)
    if kind == "coupled":
        clamped = np.flatnonzero(np.isin(domain.shell_domain.mesh.node_indices, left))
        manager.prescribe_dofs((3 * (mesh.n_nodes + clamped)[:, None] + np.arange(3)).ravel(), 0.0)
    return domain, manager, f


class Trajectory:
    """Output writer that keeps u and the history."""

    def __init__(self) -> None:
        self.states: list[list[np.ndarray]] = []

    def add_timestep(self, domain: Any, **_: object) -> None:
        self.states.append([domain.u.copy(), *domain.get_history_variables().values()])

    def write(self) -> None: ...

    def close(self) -> None: ...


@pytest.mark.parametrize("analysis", ["quasi-static", "dynamic"])
@pytest.mark.parametrize("kind", ["plain", "deviatoric", "coupled"])
def test_trajectory_equals_the_loop(kind: str, analysis: str) -> None:
    runs = []
    for looped in (False, True):
        domain, manager, f = cantilever(kind, looped)
        LoopShell.calls = LoopViscoelastic.calls = 0
        writer = Trajectory()
        if analysis == "dynamic":
            result = NonlinearDynamicAnalysis(domain).solve(
                manager, f, 5e-3, 5, nr_tol=1e-9, writer=writer, verbose=False
            )
        else:
            result = QuasiStaticAnalysis(domain).solve(manager, f, 0.4, 0.1, nr_tol=1e-9, writer=writer, verbose=False)
        assert result.converged
        assert (LoopViscoelastic.calls > 0) == looped
        assert (LoopShell.calls > 0) == (looped and kind == "coupled")
        runs.append(writer.states)
    assert len(runs[0]) == len(runs[1]) >= 4
    assert np.abs(runs[1][-1][0]).max() > 0.1
    for a, b in zip(zip(*runs[0], strict=True), zip(*runs[1], strict=True), strict=True):  # u, then each history array
        assert error(np.array(a), np.array(b)) < 1e-8


@pytest.mark.parametrize("kind", ["plain", "coupled"])
def test_failed_step_restores_the_state(kind: str) -> None:
    domain, manager, f = cantilever(kind, False)
    analysis = NonlinearDynamicAnalysis(domain)
    assert analysis.solve(manager, f, 5e-3, 3, nr_tol=1e-9, verbose=False).converged
    before = [domain.u.copy(), *domain.get_history_variables().values()]
    result = analysis.solve(manager, 200.0 * f, 5e-3, 1, nr_iterations=2, nr_tol=1e-12, verbose=False)
    assert not result.converged
    domain.commit_state()  # stores the trial state, which must have been restored as well
    for a, b in zip([domain.u, *domain.get_history_variables().values()], before, strict=True):
        assert error(a, b) < 1e-12


# =============================================================================
# 6. Subclasses keep their own formulas
# =============================================================================

SHELL_KERNELS = [
    "compute_nonlinear_force_and_tangent_stiffness",
    "compute_linear_stiffness_matrix",
    "compute_local_reference_stiffness",
]


def check_shell(form: type[Element]) -> State:
    surface = renumbered_surface(make_box(cells=(1, 1, 1)))
    element = skin(form)
    domain = ShellDomain(surface, element.material, element)
    u = shell_state(surface.nodes)
    domain.update_state(u=u.ravel())
    dofs = np.arange(domain.n_dofs).reshape(-1, 6)
    expected = shell_loop(skin(form), surface.nodes, surface.elements, u, dofs, dofs.size)
    assert_same(evaluate(domain), expected)
    return expected


class ScaledStiffnessShell(Shell3Corotational):
    def compute_local_reference_stiffness(self, node_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K, frame = super().compute_local_reference_stiffness(node_coords)
        return 3.0 * K, frame


class LargerAreaShell(Shell3Corotational):
    @staticmethod
    def compute_local_coordinate_system(node_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        frame, x, area = Shell3Base.compute_local_coordinate_system(node_coords)
        return frame, x, 2.0 * area


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("method", SHELL_KERNELS[:2])
@pytest.mark.parametrize("parent", [Shell3Corotational, Shell3Linear])
def test_shell_that_overrides_one_kernel(parent: type[Element], method: str, depth: int) -> None:
    cls = make_subclass(parent, method)
    if depth == 2:
        cls = type("Grandchild", (cls,), {})
    changed, plain = check_shell(cls), check_shell(parent)
    assert any(error(changed[name], plain[name]) > 0.1 for name in plain)


@pytest.mark.parametrize("form", [ScaledStiffnessShell, LargerAreaShell])
def test_shell_that_overrides_a_helper(form: type[Element]) -> None:
    changed, plain = check_shell(form), check_shell(Shell3Corotational)
    assert error(changed["force"], plain["force"]) > 0.1
    assert not has_batch_kernel(skin(form), "compute_batch_forces_and_tangents")


@pytest.mark.parametrize("method", SHELL_KERNELS[:2])
def test_shell_changed_by_a_mixin(method: str) -> None:
    mixin = type("Mixin", (), scaled(Shell3Corotational, method))
    mixin.scaled_class = mixin
    changed = check_shell(type("Mixed", (mixin, Shell3Corotational), {}))
    assert any(error(changed[name], value) > 0.1 for name, value in check_shell(Shell3Corotational).items())


KERNELS = {  # batched kernel -> (single kernel, domain method)
    "compute_batch_linear_stiffness_matrices": ("compute_linear_stiffness_matrix", "assemble_stiffness_matrix"),
    "compute_batch_mass_matrices": ("compute_mass_matrix", "assemble_mass_matrix"),
    "compute_batch_forces_and_tangents": (
        "compute_nonlinear_force_and_tangent_stiffness",
        "assemble_tangent_stiffness_matrix",
    ),
    "compute_batch_forces": ("compute_nonlinear_force_and_tangent_stiffness", "assemble_internal_force_vector"),
    "compute_batch_strain_energies": ("compute_strain_energy", "compute_strain_energy"),
}
STIFFNESS, MASS, FORCE_AND_TANGENT, _, _ = KERNELS
BATCHED: dict[type[Element], set[str]] = {
    Tet4Linear: set(KERNELS),
    Tet4TotalLagrangian: set(KERNELS),
    Tet4UpdatedLagrangian: {STIFFNESS, MASS},
    Tet4Corotational: {STIFFNESS, MASS},
    Tet4Fbar: {MASS},
    Tet10Linear: set(),
    Tet10TotalLagrangian: set(),
    Tet10UpdatedLagrangian: set(),
    Shell3Corotational: {STIFFNESS, FORCE_AND_TANGENT},
    Shell3Linear: {STIFFNESS},
    Shell6Linear: set(),
}


def element_of(form: type[Element]) -> Element:
    return skin(form) if form in SHELLS else form(Hookean(isotropic()))


@pytest.mark.parametrize("form", BATCHED)
def test_table_of_batched_kernels(form: type[Element]) -> None:
    """A silent fallback to the loop gives right results, so only this table and the next test can see it."""
    assert {name for name in KERNELS if has_batch_kernel(element_of(form), name)} == BATCHED[form]


DISPATCH = [
    (form, name, in_coupled)
    for form, names in BATCHED.items()
    for name in KERNELS
    if name in names
    for in_coupled in ([False, True] if form in SHELLS else [False])
]


@pytest.mark.parametrize(("form", "kernel", "in_coupled"), DISPATCH)
def test_domain_does_not_call_the_single_kernel(
    monkeypatch: pytest.MonkeyPatch, form: type[Element], kernel: str, in_coupled: bool
) -> None:
    """The single kernel raises, in the class that defines it, so the table above is unchanged."""
    single, method = KERNELS[kernel]
    mesh = make_box(cells=(1, 1, 1))
    element = element_of(form)
    if in_coupled:
        solid = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
        domain: Any = CoupledSolidShellDomain(solid, ShellDomain(renumbered_surface(mesh), element.material, element))
    elif form in SHELLS:
        domain = ShellDomain(renumbered_surface(mesh), element.material, element)
    else:
        domain = SolidDomain(mesh, element.material, element)

    def fail(*_: object, **__: object) -> None:
        raise AssertionError(f"{single} was called")

    owner = next(c for c in form.__mro__ if single in vars(c))
    monkeypatch.setattr(owner, single, fail)
    assert has_batch_kernel(element, kernel)
    getattr(domain, method)()


@pytest.mark.parametrize("cls", [NeoHookean, Hookean, Viscoelastic])
def test_vectorized_laws_are_not_replaced_by_the_default_loop(cls: type[Material]) -> None:
    names = ["compute_batch_stresses_and_tangents", "compute_batch_stresses"]
    if cls is not Viscoelastic:  # no strain energy for a law with history
        names.append("compute_batch_strain_energies")
    for name in names:
        assert getattr(cls, name) is not getattr(Material, name)
    for name in names[:2]:
        assert getattr(LoopViscoelastic, name) is getattr(Material, name)


@pytest.mark.parametrize("deviatoric", [False, True])
@pytest.mark.parametrize("evaluation", ["compute_batch_stresses", "compute_batch_stresses_and_tangents"])
@pytest.mark.parametrize("cls", [NeoHookean, Hookean])
def test_viscoelastic_does_not_call_a_pointwise_law(
    monkeypatch: pytest.MonkeyPatch, cls: type[Material], evaluation: str, deviatoric: bool
) -> None:
    material = Viscoelastic(cls(isotropic()), PRONY, deviatoric)
    material.initialize_history(5)
    material.set_time_step(0.1)

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("pointwise law was called")

    monkeypatch.setattr(cls, "compute_stress_and_tangent", fail)
    monkeypatch.setattr(Viscoelastic, "compute_stress_and_tangent", fail)
    getattr(material, evaluation)(random_F(5), np.arange(5))


def doubled_stress(parent: type[Viscoelastic], how: str) -> type[Viscoelastic]:
    if how == "mixin":
        mixin = type("Mixin", (), scaled(parent, "compute_stress_and_tangent"))
        mixin.scaled_class = mixin
        return type("Mixed", (mixin, parent), {})
    cls = make_subclass(parent, "compute_stress_and_tangent")
    return type("Grandchild", (cls,), {}) if how == "grandchild" else cls


@pytest.mark.parametrize("deviatoric", [False, True])
@pytest.mark.parametrize("how", ["child", "grandchild", "mixin", "base material"])
def test_viscoelastic_that_overrides_the_pointwise_law(how: str, deviatoric: bool) -> None:
    mesh = bar_mesh(12)

    def make() -> Material:
        if how == "base material":
            return Viscoelastic(make_subclass(NeoHookean, "compute_stress_and_tangent")(isotropic()), PRONY, deviatoric)
        return doubled_stress(Viscoelastic, how)(NeoHookean(isotropic()), PRONY, deviatoric)

    domain, loop = build(mesh, Tet4TotalLagrangian, [make]), build_loop(mesh, Tet4TotalLagrangian, [make])
    plain = build(mesh, Tet4TotalLagrangian, [lambda: Viscoelastic(NeoHookean(isotropic()), PRONY, deviatoric)])
    for n in range(2):
        u = deformation(mesh, 0.03 * (n + 1))
        for d in (domain, plain):
            d.set_time_step(0.05)
            d.update_state(u=u)
        loop.history[0].set_time_step(0.05)
        assert_same(evaluate_domain(domain, False), loop.evaluate(u, False))
        changed = domain.assemble_internal_force_vector()
        assert error(changed, plain.assemble_internal_force_vector()) > 0.1
        domain.commit_state()
        loop.history[0].commit_state()
    for a, b in zip(domain.get_history_variables().values(), loop.stored_history(), strict=True):
        assert error(a, b) < RTOL


# =============================================================================
# 7. Speed
# =============================================================================


def timed_domain(kind: str, looped: bool) -> Any:
    if kind == "shell":
        n = 71  # 10 082 triangles
        x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
        X = np.column_stack([x.ravel(), y.ravel(), 3.0 * np.sin(x.ravel() / 9.0)])
        corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
        triangles = np.vstack(
            [
                np.column_stack([corner, corner + n + 1, corner + 1]),
                np.column_stack([corner + n + 1, corner + n + 2, corner + 1]),
            ]
        )
        surface = SurfaceMesh(pv.PolyData(X, np.column_stack([np.full(len(triangles), 3), triangles]).ravel()))
        form = skin(LoopShell if looped else Shell3Corotational)
        domain: Any = ShellDomain(surface, form.material, form)
        domain.update_state(u=shell_state(X).ravel())
        return domain
    mesh = bar_mesh(10_000)
    law = LoopViscoelastic if looped else Viscoelastic
    material = law(NeoHookean(isotropic()), PRONY, kind == "viscoelastic deviatoric")
    domain = SolidDomain(mesh, material, (OnlyForce if looped else Tet4TotalLagrangian)(material))
    domain.set_time_step(0.05)
    domain.update_state(u=deformation(mesh))
    return domain


@pytest.mark.timing
@pytest.mark.parametrize("kind", ["shell", "viscoelastic", "viscoelastic deviatoric"])
def test_ten_times_faster_than_the_loop(kind: str) -> None:
    factors = {}
    fast, slow = timed_domain(kind, False), timed_domain(kind, True)
    for name in ("assemble_internal_force_vector", "assemble_tangent_stiffness_matrix"):
        times = []
        for domain, repeats in ((fast, 5), (slow, 1)):
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                getattr(domain, name)()
                samples.append(time.perf_counter() - start)
            times.append(min(samples))
        factors[name] = times[1] / times[0]
        print(f"{kind} {name}: {1e3 * times[1]:.0f} ms -> {1e3 * times[0]:.0f} ms, {factors[name]:.1f} times faster")
    assert min(factors.values()) > 10.0, factors
