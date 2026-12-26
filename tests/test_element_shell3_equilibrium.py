"""
Equilibrium, rigid-body and bending tests of the shell elements, derived from mechanics.

Rotations follow the right-hand rule. A rigid rotation phi gives u = phi x X and th = phi at every node.
Kirchhoff bending of a surface w(x, y) in the local z direction: th_x = dw/dy, th_y = -dw/dx, and in the
plane th_z = (dv/dx - du/dy) / 2. Units: mm-g-s (stress in Pa, force in uN, energy in nJ).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import pyvista as pv
import scipy.sparse.linalg as spla
from scipy.spatial.transform import Rotation
from test_region_materials_phase2 import make_box

from psierra.domain.coupled import CoupledSolidShellDomain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.shell3_linear import Shell3Linear
from psierra.element.shell6_linear import Shell6Linear
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.material.hookean import Hookean
from psierra.material.parameters import IsotropicElasticParameters
from psierra.mesh.surface import SurfaceMesh

E = 1.0e6  # Pa
SHELL3 = [Shell3Linear, Shell3Corotational]
SHELLS = [*SHELL3, Shell6Linear]
# (nu, thickness, drilling factor)
CONSTANTS = [(0.0, 0.5, 1e-3), (0.3, 0.05, 1e-3), (0.45, 0.5, 0.0), (0.49, 5.0, 1.0), (-0.3, 0.5, 1e-6)]
PATHS = [(form, path) for form in SHELL3 for path in ("single", "batched")] + [(Shell6Linear, "single")]


def make_shell(form: type, nu: float = 0.3, thickness: float = 0.5, drilling: float = 1e-3) -> Any:
    parameters = IsotropicElasticParameters()
    parameters.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1e-3)
    return form(Hookean(parameters), thickness, drilling)


def flat_triangles(form: type, shape: str, p: int = 20, seed: int = 0) -> np.ndarray:
    """Triangles of unit size in the x-y plane, (p, k, 3); ``thin``: height 1/50 of the base."""
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.9, 0.0]])
    X = X + 0.2 * np.random.default_rng(seed).uniform(-1.0, 1.0, (p, 3, 3)) * [1.0, 1.0, 0.0]
    if shape == "thin":
        X = X * [1.0, 0.02, 1.0]
    return np.concatenate([X, 0.5 * (X + np.roll(X, -1, axis=1))], axis=1) if form is Shell6Linear else X


def triangles(form: type, shape: str, p: int = 20, seed: int = 0) -> np.ndarray:
    """The same in random planes, about one unit away from the origin."""
    rng = np.random.default_rng(seed + 100)
    R = Rotation.random(p, rng=rng).as_matrix()
    return flat_triangles(form, shape, p, seed) @ R.transpose(0, 2, 1) + rng.uniform(-1.0, 1.0, (p, 1, 3))


def stiffness(element: Any, X: np.ndarray, path: str) -> np.ndarray:
    if path == "batched":
        return element.compute_batch_linear_stiffness_matrices(element.compute_batch_reference(X))
    return np.array([element.compute_linear_stiffness_matrix(x) for x in X])


def corotational_forces(element: Any, X: np.ndarray, u: np.ndarray, path: str) -> np.ndarray:
    if path == "batched":
        f = element.compute_batch_forces_and_tangents(element.compute_batch_reference(X), u)[1]
    else:
        f = np.array(
            [element.compute_nonlinear_force_and_tangent_stiffness(x, v)[1] for x, v in zip(X, u, strict=True)]
        )
    return f.reshape(len(X), -1, 6)


def rigid_rotation(X: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """u = phi x X, th = phi; X (..., 3) -> (..., 6)."""
    return np.concatenate([np.cross(axis, X), np.broadcast_to(axis, X.shape)], axis=-1)


def resultants(x: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Force and moment about the origin of nodal forces and moments (..., n, 6)."""
    moment = np.cross(x, f[..., :3]) + f[..., 3:]
    return f[..., :3].sum(axis=-2), moment.sum(axis=-2)


def norms(a: np.ndarray) -> np.ndarray:
    """Norm of every element's array."""
    return np.linalg.norm(a.reshape(len(a), -1), axis=1)


# =============================================================================
# 1. Rigid motions and balance of one element
# =============================================================================


@pytest.mark.parametrize(("nu", "thickness", "drilling"), CONSTANTS)
@pytest.mark.parametrize("shape", ["regular", "thin"])
@pytest.mark.parametrize(("form", "path"), PATHS)
def test_rigid_rotation_costs_no_force(
    form: type, path: str, shape: str, nu: float, thickness: float, drilling: float
) -> None:
    """In the plane of the element and tilted: rotation about each axis, relative to |K| |u|."""
    element = make_shell(form, nu, thickness, drilling)
    for X in (flat_triangles(form, shape), triangles(form, shape)):
        K = stiffness(element, X, path)
        for axis in np.identity(3):
            u = rigid_rotation(X, axis).reshape(len(X), -1, 1)
            assert np.all(norms(K @ u) < 1e-13 * norms(K) * norms(u))


@pytest.mark.parametrize("drilling", [1e-3, 1.0])
@pytest.mark.parametrize("term", ["drilling", "bending"])
@pytest.mark.parametrize(("form", "path"), PATHS)
def test_rigid_rotation_costs_no_energy_of_the_small_terms(form: type, path: str, term: str, drilling: float) -> None:
    """|K| is dominated by the membrane, so each small term is also compared with its own size."""
    t = 0.01
    element = make_shell(form, 0.3, t, drilling)
    X = flat_triangles(form, "regular")
    K = stiffness(element, X, path)
    axis = np.array([0.0, 0.0, 1.0]) if term == "drilling" else np.array([0.6, -0.8, 0.0])
    u = rigid_rotation(X, axis).reshape(len(X), -1)
    scale = drilling * E * t if term == "drilling" else E * t**3
    assert np.all(np.abs(np.einsum("ea,eab,eb->e", u, K, u)) < 1e-8 * scale)


@pytest.mark.parametrize(("form", "path"), PATHS)
@pytest.mark.parametrize("shape", ["regular", "thin"])
def test_only_rigid_modes_are_free(form: type, path: str, shape: str) -> None:
    """
    Positive semi-definite with six eigenvalues at roundoff, well separated from the seventh. (That one is small
    for a thin 6-node triangle, 8e-13 of the largest: a stiffness of the 3-point rule, not roundoff.)
    """
    X = triangles(form, shape, 8)
    for K in stiffness(make_shell(form, 0.3, 0.5 if shape == "regular" else 0.02, 1.0), X, path):
        values = np.linalg.eigvalsh(K)
        assert np.abs(values[:6]).max() < 2e-15 * values[-1]
        assert values[6] > 100.0 * np.abs(values[:6]).max()


@pytest.mark.parametrize(("nu", "thickness", "drilling"), CONSTANTS)
@pytest.mark.parametrize("shape", ["regular", "thin"])
@pytest.mark.parametrize(("form", "path"), PATHS)
def test_linear_forces_and_moments_balance(
    form: type, path: str, shape: str, nu: float, thickness: float, drilling: float
) -> None:
    """Arbitrary nodal displacements and rotations: sum f = 0 and sum (X x f + m) = 0."""
    X = triangles(form, shape)
    K = stiffness(make_shell(form, nu, thickness, drilling), X, path)
    u = np.random.default_rng(1).standard_normal((len(X), X.shape[1] * 6, 1))
    force, moment = resultants(X, (K @ u).reshape(len(X), -1, 6))
    scale = 1e-13 * norms(K) * norms(u)
    assert np.all(norms(force) < scale)
    assert np.all(norms(moment) < 10.0 * scale)  # arms up to about 3


def finite_motion(X: np.ndarray, amplitude: float, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Rigid rotation up to 2.8 rad and translation, with random nodal u and th of size ``amplitude`` before it."""
    rng = np.random.default_rng(seed)
    axis = rng.standard_normal((len(X), 3))
    R = Rotation.from_rotvec(axis / norms(axis)[:, None] * rng.uniform(0.5, 2.8, (len(X), 1))).as_matrix()
    noise = amplitude * rng.uniform(-1.0, 1.0, (*X.shape[:2], 6))
    return move(X, noise, R, rng.uniform(-3.0, 3.0, (len(X), 1, 3))), R


def move(X: np.ndarray, u: np.ndarray, R: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """State u followed by the rigid motion x -> R x + shift; the nodal rotations compose."""
    nodal = Rotation.from_rotvec(u[..., 3:].reshape(-1, 3)).as_matrix().reshape(*X.shape, 3)
    out = np.empty_like(u)
    out[..., :3] = (X + u[..., :3]) @ R.transpose(0, 2, 1) + shift - X
    out[..., 3:] = Rotation.from_matrix((R[:, None] @ nodal).reshape(-1, 3, 3)).as_rotvec().reshape(X.shape)
    return out


@pytest.mark.parametrize("path", ["single", "batched"])
@pytest.mark.parametrize("shape", ["regular", "thin"])
def test_corotational_balance(shape: str, path: str) -> None:
    """
    Exact: sum f = 0, and moments about the reference triangle carried along by the element frame,
    x_ref = Lambda_def^T Lambda_0 X. About the deformed nodes the residual is sum (x - x_ref) x f, which is
    second order in the deformation (ten times smaller amplitude, hundred times smaller residual).
    """
    element = make_shell(Shell3Corotational)
    X = triangles(Shell3Corotational, shape)
    size = 1.0 if shape == "regular" else 0.02
    ratios = []
    for amplitude in (1e-2 * size, 1e-3 * size, 1e-4 * size):
        u, _ = finite_motion(X, amplitude)
        x = X + u[..., :3]
        f = corotational_forces(element, X, u, path)
        frames = [np.array([Shell3Linear.compute_local_coordinate_system(y)[0] for y in Y]) for Y in (X, x)]
        carried = (X - X[:, :1]) @ (frames[1].transpose(0, 2, 1) @ frames[0]).transpose(0, 2, 1)
        shift = (x - carried).mean(axis=1, keepdims=True)
        force, exact = resultants(carried, f)
        roundoff = 1e-14 * norms(stiffness(element, X, path)) * np.abs(x).max()  # of K (x - x_ref)
        assert np.all(norms(force) < roundoff)
        assert np.all(norms(exact) < roundoff)
        assert np.all(roundoff < 0.01 * norms(f))
        moment = resultants(x - shift, f)[1]
        expected = np.cross(x - shift - carried, f[..., :3]).sum(axis=1)
        assert np.all(norms(moment - expected) < roundoff)
        ratios.append(norms(moment).max())
    assert ratios[0] / ratios[1] == pytest.approx(100.0, rel=0.1)
    assert ratios[1] / ratios[2] == pytest.approx(100.0, rel=0.1)


@pytest.mark.parametrize("path", ["single", "batched"])
def test_corotational_force_turns_with_the_element(path: str) -> None:
    """Objectivity: a rigid motion after the deformation turns forces and moments and changes nothing else."""
    element = make_shell(Shell3Corotational)
    X = triangles(Shell3Corotational, "regular")
    u = 0.05 * np.random.default_rng(5).uniform(-1.0, 1.0, (len(X), 3, 6))
    R = Rotation.random(len(X), rng=np.random.default_rng(6)).as_matrix()
    before = corotational_forces(element, X, u, path).reshape(-1, 6, 3)
    after = corotational_forces(element, X, move(X, u, R, np.ones((len(X), 1, 3))), path).reshape(-1, 6, 3)
    assert np.all(norms(after - before @ R.transpose(0, 2, 1)) < 1e-11 * norms(before))


# =============================================================================
# 2. Patch tests
# =============================================================================


def surface(X: np.ndarray, faces: np.ndarray, form: type) -> SurfaceMesh:
    """Triangle mesh; for the 6-node shell with mid-side nodes on the straight sides."""
    if form is not Shell6Linear:
        return SurfaceMesh(pv.PolyData(X, np.column_stack([np.full(len(faces), 3), faces]).ravel()))
    sides = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, index = np.unique(sides, axis=0, return_inverse=True)
    X = np.vstack([X, X[unique].mean(axis=1)])
    cells = np.column_stack([faces, len(X) - len(unique) + index.reshape(-1, 3)])
    return SurfaceMesh(pv.UnstructuredGrid({pv.CellType.QUADRATIC_TRIANGLE: cells}, X))


def grid(nx: int, ny: int, lx: float, ly: float, distortion: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Flat lx x ly rectangle; interior nodes moved by up to ``distortion`` cells."""
    i, j = (a.ravel() for a in np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), indexing="ij"))
    X = np.column_stack([i * lx / nx, j * ly / ny, np.zeros(i.size)])
    inside = (i > 0) & (i < nx) & (j > 0) & (j < ny)
    noise = np.random.default_rng(8).uniform(-distortion, distortion, (i.size, 2)) * [lx / nx, ly / ny]
    X[inside, :2] += noise[inside]
    n = (np.arange(nx)[:, None] * (ny + 1) + np.arange(ny)).ravel()
    a, b, c, d = n, n + ny + 1, n + ny + 2, n + 1
    return X, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


def domain_of(mesh: SurfaceMesh, element: Any) -> ShellDomain:
    return ShellDomain(mesh, element.material, element)


STATES = {  # e_xx, e_yy, g_xy, omega, w_xx, w_yy, w_xy
    "stretch": (1.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0),
    "shear with rotation": (0.0, 0.0, 1.0, 0.7, 0.0, 0.0, 0.0),
    "bending x": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    "bending y": (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    "twist": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    "all": (0.5, 0.3, -0.6, 0.4, 0.8, -0.5, 0.7),
}


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("nu", [0.0, 0.3])
@pytest.mark.parametrize("form", [Shell3Linear, Shell6Linear])
def test_constant_strain_and_curvature_patch(form: type, nu: float, state: str) -> None:
    """
    Irregular mesh in a tilted plane, exact nodal values: no force at interior nodes, and
    energy A/2 (t e D e + t^3/12 k D k), k = (w_xx, w_yy, 2 w_xy), without a drilling part.
    """
    t, lx, ly = 0.2, 4.0, 3.0
    X, faces = grid(4, 3, lx, ly, distortion=0.3)
    flat = surface(X, faces, form)
    X = flat.nodes
    x, y = X[:, 0], X[:, 1]
    e_xx, e_yy, g_xy, omega, w_xx, w_yy, w_xy = STATES[state]
    u = np.zeros((len(X), 6))
    u[:, 0] = e_xx * x + (0.5 * g_xy - omega) * y
    u[:, 1] = (0.5 * g_xy + omega) * x + e_yy * y
    u[:, 2] = 0.5 * w_xx * x**2 + 0.5 * w_yy * y**2 + w_xy * x * y
    u[:, 3] = w_yy * y + w_xy * x  # dw/dy
    u[:, 4] = -(w_xx * x + w_xy * y)  # -dw/dx
    u[:, 5] = omega
    R = Rotation.from_rotvec([0.5, -1.1, 0.8]).as_matrix()
    flat.nodes = X @ R.T
    K = domain_of(flat, make_shell(form, nu, t, 1.0)).assemble_stiffness_matrix()
    u = (u.reshape(-1, 2, 3) @ R.T).ravel()
    D = E / (1.0 - nu**2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
    strain, curvature = np.array([e_xx, e_yy, g_xy]), np.array([w_xx, w_yy, 2.0 * w_xy])
    energy = 0.5 * lx * ly * (t * strain @ D @ strain + t**3 / 12.0 * curvature @ D @ curvature)
    assert 0.5 * u @ K @ u == pytest.approx(energy, rel=1e-9)
    inside = (x > 1e-9) & (x < lx - 1e-9) & (y > 1e-9) & (y < ly - 1e-9)
    f = (K @ u).reshape(-1, 6)
    assert inside.sum() >= 6
    assert np.abs(f[inside]).max() < 1e-10 * np.abs(f[~inside]).max()


# =============================================================================
# 3. Beams: sign and size of the rotations
# =============================================================================


L, WIDTH, THICKNESS = 100.0, 10.0, 1.0
EI = E * WIDTH * THICKNESS**3 / 12.0  # nu = 0


def end_weights(X: np.ndarray, end: np.ndarray, form: type) -> np.ndarray:
    """Share of a uniform line load for each node of an end with nodes at equal distances along y."""
    order = end[np.argsort(X[end, 1])]
    share = np.zeros(len(X))
    n = len(end) - 1
    pattern = [1.0, 4.0, 1.0] if form is Shell6Linear else [1.0, 1.0]
    step = len(pattern) - 1
    for k in range(0, n, step):
        share[order[k : k + step + 1]] += pattern
    return share / share.sum()


def solve_linear(domain: Any, f: np.ndarray, clamped: np.ndarray) -> np.ndarray:
    free = np.setdiff1d(np.arange(domain.n_dofs), (6 * clamped[:, None] + np.arange(6)).ravel())
    u = np.zeros(domain.n_dofs)
    u[free] = spla.spsolve(domain.assemble_stiffness_matrix()[free][:, free].tocsc(), f.ravel()[free])
    return u.reshape(-1, 6)


@pytest.mark.parametrize("turn", [0.0, 90.0, 215.0])
@pytest.mark.parametrize("load", ["force", "moment"])
@pytest.mark.parametrize("form", [Shell3Linear, Shell6Linear])
def test_cantilever_rotation_has_the_sign_of_beam_theory(form: type, load: str, turn: float) -> None:
    """
    Strip along x, turned by ``turn`` degrees about z, nu = 0. Tip force P along +z: w = P L^3 / 3 EI and
    th_y = -P L^2 / 2 EI. Tip moment M about +y: th_y = M L / EI and w = -M L^2 / 2 EI (constant curvature: exact).
    """
    X, faces = grid(20, 2, L, WIDTH)
    mesh = surface(X, faces, form)
    X = mesh.nodes
    R = Rotation.from_euler("z", turn, degrees=True).as_matrix()
    mesh.nodes = X @ R.T
    tip = np.flatnonzero(X[:, 0] > L - 1e-6)
    f = np.zeros((len(X), 6))
    column, value = (2, 3.0 * EI / L**3) if load == "force" else (4, EI / L)
    f[:, column] = value * end_weights(X, tip, form)
    f = (f.reshape(-1, 2, 3) @ R.T).reshape(-1, 6)
    u = solve_linear(domain_of(mesh, make_shell(form, 0.0, THICKNESS)), f, np.flatnonzero(X[:, 0] < 1e-6))
    u = (u.reshape(-1, 2, 3) @ R).reshape(-1, 6)[tip]
    w, th_y, tolerance = (1.0, -1.5 / L, 5e-3) if load == "force" else (-0.5 * L, 1.0, 1e-7)
    np.testing.assert_allclose(u[:, 2], w, rtol=tolerance)
    np.testing.assert_allclose(u[:, 4], th_y, rtol=tolerance)
    assert np.abs(u[:, [3, 5]]).max() < 0.02 * abs(th_y)


# =============================================================================
# 4. Folded and curved shells
# =============================================================================


def bracket(form: type, a: float = 50.0, b: float = 30.0) -> tuple[SurfaceMesh, np.ndarray]:
    """Strip along x of length a, then folded upwards along z for a length b; also s, the length along it."""
    n = 16
    X, faces = grid(n, 2, a + b, WIDTH)
    mesh = surface(X, faces, form)
    s = mesh.nodes[:, 0].copy()
    mesh.nodes = np.column_stack([np.minimum(s, a), mesh.nodes[:, 1], np.maximum(s - a, 0.0)])
    return mesh, s


def arch(form: type) -> tuple[SurfaceMesh, np.ndarray]:
    """Irregular strip on a twisted half circle: every facet has another plane."""
    X, faces = grid(12, 3, np.pi, 1.0, 0.2)
    mesh = surface(X, faces, Shell3Linear)
    s, y = X[:, 0], X[:, 1]
    X = np.column_stack([5.0 * np.cos(s), y * 5.0 + 2.0 * s, 5.0 * np.sin(s) + y * s])
    return surface(X, mesh.elements, form), s


@pytest.mark.parametrize("drilling", [1e-3, 1.0])
@pytest.mark.parametrize("shape", [bracket, arch])
@pytest.mark.parametrize("form", SHELLS)
def test_assembled_shell_is_free_to_rotate(form: type, shape: Any, drilling: float) -> None:
    mesh, _ = shape(form)
    domain = domain_of(mesh, make_shell(form, 0.3, 0.5, drilling))
    K = domain.assemble_stiffness_matrix()
    size = np.abs(K).sum(axis=1).max()
    rng = np.random.default_rng(0)
    for axis in np.identity(3):
        u = rigid_rotation(mesh.nodes, axis).ravel()
        assert np.abs(K @ u).max() < 1e-13 * size * np.abs(u).max()
    f = (K @ rng.standard_normal(domain.n_dofs)).reshape(-1, 6)
    force, moment = resultants(mesh.nodes, f)
    assert np.abs(force).max() < 1e-11 * np.abs(f).max()
    assert np.abs(moment).max() < 1e-11 * np.abs(f).max() * np.abs(mesh.nodes).max()


@pytest.mark.parametrize("shape", [bracket, arch])
def test_assembled_corotational_shell_finite_rotation(shape: Any) -> None:
    mesh, _ = shape(Shell3Corotational)
    domain = domain_of(mesh, make_shell(Shell3Corotational, 0.3, 0.5, 1.0))
    X = mesh.nodes
    rotvec = np.array([1.2, -1.5, 0.9])
    u = np.column_stack([X @ Rotation.from_rotvec(rotvec).as_matrix().T - X, np.tile(rotvec, (len(X), 1))])
    domain.update_state(u=u.ravel())
    size = np.abs(domain.assemble_stiffness_matrix()).sum(axis=1).max()
    assert np.abs(domain.assemble_internal_force_vector()).max() < 1e-13 * size * np.abs(u).max()


@pytest.mark.parametrize("form", [Shell3Linear, Shell6Linear])
def test_bracket_carries_the_moment_around_the_fold(form: type) -> None:
    """
    Arm a along x, then b along z; force F along +x at the top; nu = 0, fold along y.
    Arm a has the constant moment M_y = F b: th_y(fold) = F b a / EI, w(fold) = -F b a^2 / 2 EI.
    Top: u_x = th_y b + F b^3 / 3 EI and th_y = F b a / EI + F b^2 / 2 EI. Axial strain is about 1e-4 of this.
    """
    a, b = 50.0, 30.0
    mesh, s = bracket(form, a, b)
    X = mesh.nodes
    top, fold = np.flatnonzero(s > a + b - 1e-6), np.flatnonzero(np.abs(s - a) < 1e-6)
    f = np.zeros((len(X), 6))
    F = EI / (a * b) * 0.01
    f[:, 0] = F * end_weights(X, top, form)
    domain = domain_of(mesh, make_shell(form, 0.0, THICKNESS))
    u = solve_linear(domain, f, np.flatnonzero(s < 1e-6))
    th = F * b * a / EI
    np.testing.assert_allclose(u[fold, 4], th, rtol=5e-3)
    np.testing.assert_allclose(u[fold, 2], -0.5 * th * a, rtol=5e-3)
    np.testing.assert_allclose(u[top, 0], th * b + F * b**3 / (3.0 * EI), rtol=5e-3)
    np.testing.assert_allclose(u[top, 4], th + F * b**2 / (2.0 * EI), rtol=5e-3)


@pytest.mark.parametrize("form", SHELL3)
def test_coupled_domain_is_free_to_rotate(form: type) -> None:
    """Closed skin with edges and corners on a solid box: linear parts with u = phi x X, others with a finite rotation."""
    solid_mesh = make_box(cells=(2, 2, 2))
    element = make_shell(form, 0.3, 0.5, 1.0)
    solid = Tet4Linear if form is Shell3Linear else Tet4TotalLagrangian
    skin = domain_of(solid_mesh.surface, element)
    domain = CoupledSolidShellDomain(SolidDomain(solid_mesh, element.material, solid(element.material)), skin)
    X = solid_mesh.nodes
    size = np.abs(domain.assemble_stiffness_matrix()).sum(axis=1).max()
    for axis in np.vstack([np.identity(3), [0.5, -0.6, 0.7]]):
        u = np.cross(axis, X)
        if form is Shell3Corotational:
            u = X @ Rotation.from_rotvec(axis).as_matrix().T - X
        domain.update_state(u=np.concatenate([u.ravel(), np.tile(axis, skin.mesh.n_nodes)]))
        assert np.abs(domain.assemble_internal_force_vector()).max() < 1e-13 * size * np.abs(u).max()


# =============================================================================
# 5. Large deflection
# =============================================================================


def strip(nx: int) -> tuple[ShellDomain, np.ndarray, np.ndarray, np.ndarray]:
    X, faces = grid(nx, 2, L, WIDTH)
    mesh = surface(X, faces, Shell3Corotational)
    root, tip = np.flatnonzero(X[:, 0] < 1e-6), np.flatnonzero(X[:, 0] > L - 1e-6)
    return domain_of(mesh, make_shell(Shell3Corotational, 0.0, THICKNESS)), root, tip, end_weights(X, tip, Shell3Linear)


def solve_large(domain: ShellDomain, f: np.ndarray, root: np.ndarray, steps: int) -> np.ndarray:
    """Full Newton steps to a relative residual of 1e-7 in every load step, no line search."""
    free = np.setdiff1d(np.arange(domain.n_dofs), (6 * root[:, None] + np.arange(6)).ravel())
    for step in range(1, steps + 1):
        for _ in range(60):
            r = (step / steps * f.ravel() - domain.assemble_internal_force_vector())[free]
            if np.linalg.norm(r) < 1e-7 * np.linalg.norm(f):
                break
            du = np.zeros(domain.n_dofs)
            du[free] = spla.spsolve(domain.assemble_tangent_stiffness_matrix()[free][:, free].tocsc(), r)
            domain.update_state(u=domain.u + du)
        else:
            raise AssertionError(f"no convergence in load step {step}, residual {np.linalg.norm(r):.2e}")
    return domain.u.reshape(-1, 6)


@pytest.mark.parametrize(("k", "w", "shortening", "steps"), [(1.0, 0.3017, 0.0564, 40), (2.0, 0.4935, 0.1606, 80)])
def test_large_deflection_cantilever(k: float, w: float, shortening: float, steps: int) -> None:
    """Dead tip load k = P L^2 / EI: Bisshopp and Drucker (1945), Quart. Appl. Math. 3, 272-275."""
    domain, root, tip, share = strip(10)
    f = np.zeros((len(share), 6))
    f[:, 2] = k * EI / L**2 * share
    u = solve_large(domain, f, root, steps)[tip]
    np.testing.assert_allclose(u[:, 2] / L, w, rtol=0.01)
    np.testing.assert_allclose(-u[:, 0] / L, shortening, rtol=0.015)
    assert np.all(u[:, 4] < 0.0)


@pytest.mark.parametrize("angle", [0.25 * np.pi, 0.5 * np.pi])
def test_tip_moment_bends_the_strip_to_a_circle(angle: float) -> None:
    """
    M = EI angle / L about +y gives an arc of radius L / angle below the axis, with th_y = angle at the tip.
    Limited to a quarter circle: the element tangent omits the variation of the element frame, so Newton
    converges linearly, with 36 iterations per step here and more than 400 beyond 3/4 pi.
    """
    domain, root, tip, share = strip(20)
    f = np.zeros((len(share), 6))
    f[:, 4] = EI * angle / L * share
    u = solve_large(domain, f, root, 40)[tip]
    radius = L / angle
    np.testing.assert_allclose(u[:, 4], angle, rtol=2e-3)
    np.testing.assert_allclose(u[:, 0], radius * np.sin(angle) - L, rtol=0.01)
    np.testing.assert_allclose(u[:, 2], -radius * (1.0 - np.cos(angle)), rtol=0.01)
