"""Phase 3 gate (D1): strain energy Π_int with ∇Π_int = f_int (contact contract §3.1).

Independent checks (no use of the author's FD script):
- central finite differences of ``compute_strain_energy`` against the assembled
  internal force ``assemble_internal_force_vector`` (full gradient, every DOF), at
  random finite deformations (affine stretch/shear/rotation + nodal noise,
  det F > 0 checked), on irregular (jittered) meshes; relative error < 1e-6;
- material level: P = ∂Ψ/∂F by central differences against P = F S from
  ``compute_stress_and_tangent``;
- closed-form energies: Saint Venant–Kirchhoff Ψ = (λ/2)(tr E)² + μ E:E at a
  uniaxial stretch; compressible Neo-Hookean / Mooney–Rivlin / Yeoh at a pure
  dilatation F = sI (isochoric part vanishes, Ψ = (K/2)(3 ln s)²);
- Π_int(0) = 0; translation invariance for all elements; finite-rotation
  invariance Π_int(RX + t − X) = 0 for the nonlinear (TL, UL, corotational)
  elements, and the expected non-invariance of the linear ones;
- linear elements: Π_int = ½ uᵀ K u exactly;
- domain level: SolidDomain, ShellDomain (Shell3Linear, Shell6Linear),
  CoupledSolidShellDomain (Shell3Linear skin), MultiBodySystem;
- the classes without an energy (Tet4Fbar, Shell3Corotational, Viscoelastic)
  raise NotImplementedError, and their exclusion is justified independently:
  a force field is a gradient only if its Jacobian is symmetric (Tet4Fbar,
  Shell3Corotational: FD Jacobian asymmetry measured), and a stored energy
  Ψ(F) cannot exist if the stress at a given F depends on the loading path
  (Viscoelastic).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import pyvista as pv

from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import (
    Shell3Corotational,
    Shell3Linear,
    Shell6Linear,
    Tet4Corotational,
    Tet4Fbar,
    Tet4Linear,
    Tet4TotalLagrangian,
    Tet4UpdatedLagrangian,
    Tet10Linear,
    Tet10TotalLagrangian,
    Tet10UpdatedLagrangian,
)
from psierra.material import (
    HGO,
    HGOParameters,
    Hookean,
    IsotropicElasticParameters,
    MooneyRivlin,
    MooneyRivlinParameters,
    NeoHookean,
    Ogden,
    OgdenParameters,
    PronyTerm,
    Viscoelastic,
    Yeoh,
    YeohParameters,
)
from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher.order import upgrade_tet4_to_tet10
from psierra.multibody.system import MultiBodySystem

FD_RTOL = 1e-6


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------


def _iso(E: float = 1.0e3, nu: float = 0.3) -> IsotropicElasticParameters:
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1.0)
    return p


MATERIALS: dict[str, Callable[[], object]] = {
    "hookean_svk": lambda: Hookean(_iso()),
    "neohookean": lambda: NeoHookean(_iso(nu=0.45)),
    "mooney_rivlin": lambda: MooneyRivlin(
        MooneyRivlinParameters(c10=200.0, c01=50.0, bulk_modulus=3.0e3, mass_density=1.0)
    ),
    "yeoh": lambda: Yeoh(YeohParameters(c10=200.0, c20=-20.0, c30=50.0, bulk_modulus=3.0e3, mass_density=1.0)),
    "ogden_1_log": lambda: Ogden(_iso(), order=1),
    "ogden_2_quadratic": lambda: Ogden(_iso(), order=2, volumetric_model="quadratic"),
    "ogden_3_custom": lambda: Ogden(
        OgdenParameters(mu=[300.0, -20.0, 5.0], alpha=[1.5, -2.0, 5.0], bulk_modulus=3.0e3, mass_density=1.0)
    ),
    "hgo_tension_only": lambda: HGO(
        HGOParameters.from_constants(
            c=300.0,
            k1=900.0,
            k2=5.0,
            kappa=0.1,
            fiber_directions=[[1.0, 1.0, 0.0], [1.0, -1.0, 0.3]],
            bulk_modulus=3.0e3,
            mass_density=1.0,
        )
    ),
    "hgo_full_quadratic": lambda: HGO(
        HGOParameters.from_constants(
            c=300.0,
            k1=900.0,
            k2=5.0,
            kappa=0.2,
            fiber_directions=[[0.3, 1.0, 0.2]],
            bulk_modulus=3.0e3,
            mass_density=1.0,
        ),
        tension_only=False,
        volumetric_model="quadratic",
    ),
}

ELEMENTS: dict[str, tuple[type, int]] = {
    "Tet4Linear": (Tet4Linear, 1),
    "Tet4TotalLagrangian": (Tet4TotalLagrangian, 1),
    "Tet4UpdatedLagrangian": (Tet4UpdatedLagrangian, 1),
    "Tet4Corotational": (Tet4Corotational, 1),
    "Tet10Linear": (Tet10Linear, 2),
    "Tet10TotalLagrangian": (Tet10TotalLagrangian, 2),
    "Tet10UpdatedLagrangian": (Tet10UpdatedLagrangian, 2),
}
NONLINEAR = [
    "Tet4TotalLagrangian",
    "Tet4UpdatedLagrangian",
    "Tet4Corotational",
    "Tet10TotalLagrangian",
    "Tet10UpdatedLagrangian",
]
LINEAR = ["Tet4Linear", "Tet10Linear"]


def _box_grid(dims: tuple[int, int, int] = (3, 2, 2), jitter: float = 0.1, seed: int = 0) -> pv.UnstructuredGrid:
    """Irregular Tet4 mesh of a box (structured cells split into tets, nodes jittered)."""
    grid = pv.UnstructuredGrid(pv.ImageData(dimensions=dims, spacing=(1.0, 1.0, 1.0)).triangulate())
    rng = np.random.default_rng(seed)
    grid.points = grid.points + jitter * rng.uniform(-1.0, 1.0, grid.points.shape)
    return grid


def _volume_mesh(order: int, dims: tuple[int, int, int] = (3, 2, 2)) -> VolumetricMesh:
    grid = _box_grid(dims)
    if order == 2:
        grid = upgrade_tet4_to_tet10(grid)
    return VolumetricMesh(grid)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


DEFORMATIONS = {
    # finite shear/stretch with a 40° rotation, plus nodal noise
    "shear_rotation": (
        np.diag([1.25, 0.9, 1.1]) + np.array([[0.0, 0.3, 0.0], [0.0, 0.0, -0.2], [0.1, 0.0, 0.0]]),
        40.0,
    ),
    # large uniaxial stretch with lateral contraction
    "uniaxial_stretch": (np.diag([1.6, 0.82, 0.8]), -25.0),
    # compression
    "compression": (np.diag([0.7, 1.15, 1.1]) + np.array([[0.0, 0.0, 0.15], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]), 15.0),
}


def _deformed_displacement(X: np.ndarray, key: str, seed: int = 1, noise: float = 0.03) -> np.ndarray:
    U, angle = DEFORMATIONS[key]
    A = _rotation(np.array([1.0, 2.0, 0.5]), np.deg2rad(angle)) @ U
    rng = np.random.default_rng(seed)
    x = X @ A.T + noise * rng.uniform(-1.0, 1.0, X.shape)
    return (x - X).ravel()


def _min_jacobian(domain: SolidDomain) -> float:
    """Smallest det F over Tet4 corner tets (sanity: no inverted elements)."""
    X = domain.mesh.nodes
    x = X + domain.displacement
    worst = np.inf
    for conn in domain.mesh.elements:
        c = conn[:4]
        D0 = (X[c[1:]] - X[c[0]]).T
        D = (x[c[1:]] - x[c[0]]).T
        worst = min(worst, float(np.linalg.det(D) / np.linalg.det(D0)))
    return worst


def _fd_gradient(energy: Callable[[np.ndarray], float], u: np.ndarray, h: float) -> np.ndarray:
    g = np.zeros_like(u)
    for i in range(len(u)):
        up, um = u.copy(), u.copy()
        up[i] += h
        um[i] -= h
        g[i] = (energy(up) - energy(um)) / (2.0 * h)
    return g


def _domain_energy(domain: object) -> Callable[[np.ndarray], float]:
    def f(u: np.ndarray) -> float:
        domain.update_state(u=u)
        return domain.compute_strain_energy()

    return f


def _gradient_error(domain: object, u: np.ndarray, h: float = 1e-6) -> tuple[float, float]:
    domain.update_state(u=u)
    f_int = np.asarray(domain.assemble_internal_force_vector(), dtype=float)
    g_fd = _fd_gradient(_domain_energy(domain), u, h)
    domain.update_state(u=u)
    return float(np.linalg.norm(g_fd - f_int) / np.linalg.norm(f_int)), float(np.linalg.norm(f_int))


# ---------------------------------------------------------------------------
# Material level
# ---------------------------------------------------------------------------


def _random_F(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        F = np.eye(3) + 0.3 * rng.standard_normal((3, 3))
        if np.linalg.det(F) > 0.4:
            return F


@pytest.mark.parametrize("name", list(MATERIALS))
@pytest.mark.parametrize("seed", [3, 4, 5])
def test_material_first_piola_is_energy_derivative(name: str, seed: int) -> None:
    """P = ∂Ψ/∂F (central differences) equals F S from compute_stress_and_tangent."""
    mat = MATERIALS[name]()
    F = _random_F(seed)
    _, S = mat.compute_stress_and_tangent(F)
    P = F @ S
    h = 1e-6
    P_fd = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[i, j] += h
            Fm[i, j] -= h
            P_fd[i, j] = (mat.compute_strain_energy(Fp) - mat.compute_strain_energy(Fm)) / (2.0 * h)
    assert np.linalg.norm(P_fd - P) / np.linalg.norm(P) < FD_RTOL


@pytest.mark.parametrize("name", list(MATERIALS))
def test_material_energy_zero_and_stress_free_at_identity(name: str) -> None:
    mat = MATERIALS[name]()
    assert abs(mat.compute_strain_energy(np.eye(3))) < 1e-12
    R = _rotation(np.array([0.2, -1.0, 0.7]), 1.1)
    # Frame indifference: Ψ(R F) = Ψ(F).
    F = _random_F(11)
    assert mat.compute_strain_energy(R @ F) == pytest.approx(mat.compute_strain_energy(F), rel=1e-11, abs=1e-12)
    assert abs(mat.compute_strain_energy(R)) < 1e-10 * mat.compute_strain_energy(F)


def test_hookean_energy_is_saint_venant_kirchhoff_closed_form() -> None:
    p = _iso(E=2.0e3, nu=0.3)
    mat = Hookean(p)
    lam, mu = p.lame_parameter_1, p.shear_modulus
    for e in (0.05, 0.4, -0.3):
        F = np.diag([1.0 + e, 1.0, 1.0])
        E11 = 0.5 * ((1.0 + e) ** 2 - 1.0)
        assert mat.compute_strain_energy(F) == pytest.approx((0.5 * lam + mu) * E11**2, rel=1e-13)
    # Simple shear F = I + γ e1⊗e2: E = ½[[0, γ, 0], [γ, γ², 0], [0, 0, 0]].
    g = 0.7
    F = np.eye(3)
    F[0, 1] = g
    trE = 0.5 * g**2
    EE = 2 * (0.5 * g) ** 2 + (0.5 * g**2) ** 2
    assert mat.compute_strain_energy(F) == pytest.approx(0.5 * lam * trE**2 + mu * EE, rel=1e-13)


@pytest.mark.parametrize("name", ["neohookean", "mooney_rivlin", "yeoh"])
@pytest.mark.parametrize("s", [0.8, 1.0, 1.3])
def test_isochoric_split_energy_under_pure_dilatation(name: str, s: float) -> None:
    """F = s I: J = s³, Ī₁ = 3, Ī₂ = 3, so Ψ = (K/2) (ln J)² exactly."""
    mat = MATERIALS[name]()
    K = mat._parameters.bulk_modulus
    assert mat.compute_strain_energy(s * np.eye(3)) == pytest.approx(
        0.5 * K * (3.0 * np.log(s)) ** 2, rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize("name", ["neohookean", "mooney_rivlin", "yeoh", "ogden_1_log", "hgo_tension_only"])
def test_hyperelastic_energy_rejects_inverted_F(name: str) -> None:
    mat = MATERIALS[name]()
    with pytest.raises(ValueError):
        mat.compute_strain_energy(np.diag([1.0, 1.0, -0.5]))


# ---------------------------------------------------------------------------
# Element × material, domain level (SolidDomain)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("material", list(MATERIALS))
@pytest.mark.parametrize("element", list(ELEMENTS))
@pytest.mark.parametrize("deformation", list(DEFORMATIONS))
def test_solid_domain_energy_gradient_equals_internal_force(element: str, material: str, deformation: str) -> None:
    """Gate: ∇Π_int = f_int by central differences, relative error < 1e-6."""
    E_cls, order = ELEMENTS[element]
    mat = MATERIALS[material]()
    dims = (3, 2, 2) if order == 1 else (2, 2, 2)
    domain = SolidDomain(_volume_mesh(order, dims), mat, E_cls(mat))
    u = _deformed_displacement(domain.mesh.nodes, deformation)
    domain.update_state(u=u)
    assert _min_jacobian(domain) > 0.2
    err, scale = _gradient_error(domain, u)
    assert scale > 0.0
    assert err < FD_RTOL, f"{element} × {material} ({deformation}): relative FD error {err:.3e}"


@pytest.mark.parametrize("material", ["hookean_svk", "neohookean", "ogden_3_custom", "hgo_tension_only"])
@pytest.mark.parametrize("element", list(ELEMENTS))
def test_element_energy_matches_element_force(element: str, material: str) -> None:
    """Element API directly: d Π_e / d u = f_int from compute_nonlinear_force_and_tangent_stiffness."""
    E_cls, order = ELEMENTS[element]
    mat = MATERIALS[material]()
    elem = E_cls(mat)
    mesh = _volume_mesh(order, (2, 2, 2))
    conn = mesh.elements[0]
    X = mesh.nodes[conn]
    u = _deformed_displacement(X, "shear_rotation", seed=7).reshape(-1, 3)
    if element in LINEAR:
        f = elem.compute_linear_stiffness_matrix(X) @ u.ravel()
    else:
        _, f = elem.compute_nonlinear_force_and_tangent_stiffness(X, u)

    def energy(v: np.ndarray) -> float:
        return elem.compute_strain_energy(X, v.reshape(-1, 3))

    g = _fd_gradient(energy, u.ravel(), 1e-6)
    assert np.linalg.norm(g - f) / np.linalg.norm(f) < FD_RTOL


@pytest.mark.parametrize("element", list(ELEMENTS))
def test_energy_zero_at_rest_and_translation_invariant(element: str) -> None:
    E_cls, order = ELEMENTS[element]
    mat = MATERIALS["neohookean"]()
    domain = SolidDomain(_volume_mesh(order, (2, 2, 2)), mat, E_cls(mat))
    # Energy scale for comparison: μ V at unit strain (V = 1 for the 2×2×2-node box).
    scale = mat._parameters.shear_modulus * 1.0
    domain.update_state(u=np.zeros(domain.n_dofs))
    assert abs(domain.compute_strain_energy()) < 1e-13 * scale  # F = Xᵀ H = I up to roundoff
    t = np.array([0.7, -1.3, 2.1])
    domain.update_state(u=np.tile(t, domain.mesh.n_nodes))
    assert abs(domain.compute_strain_energy()) < 1e-12 * scale


@pytest.mark.parametrize(
    "material", ["hookean_svk", "neohookean", "mooney_rivlin", "ogden_3_custom", "hgo_tension_only"]
)
@pytest.mark.parametrize("element", NONLINEAR)
@pytest.mark.parametrize("angle", [30.0, 90.0, 170.0])
def test_nonlinear_energy_invariant_under_finite_rigid_rotation(element: str, material: str, angle: float) -> None:
    """Π_int(R X + t − X) = 0 and Π_int(R(X+u) + t − X) = Π_int(u) for TL, UL and corotational elements."""
    E_cls, order = ELEMENTS[element]
    mat = MATERIALS[material]()
    domain = SolidDomain(_volume_mesh(order, (2, 2, 2)), mat, E_cls(mat))
    X = domain.mesh.nodes
    R = _rotation(np.array([1.0, -0.4, 0.8]), np.deg2rad(angle))
    t = np.array([0.3, 1.0, -0.5])
    domain.update_state(u=(X @ R.T + t - X).ravel())
    rigid = domain.compute_strain_energy()
    u = _deformed_displacement(X, "compression", seed=3)
    domain.update_state(u=u)
    e_u = domain.compute_strain_energy()
    assert e_u > 0.0
    assert abs(rigid) < 1e-10 * e_u
    x = X + u.reshape(-1, 3)
    domain.update_state(u=(x @ R.T + t - X).ravel())
    assert domain.compute_strain_energy() == pytest.approx(e_u, rel=1e-10)


@pytest.mark.parametrize("element", LINEAR)
def test_linear_energy_is_half_uKu_and_not_rotation_invariant(element: str) -> None:
    """Linear elements: Π = ½ uᵀ K u exactly; a finite rotation is (correctly) not stress free."""
    E_cls, order = ELEMENTS[element]
    mat = MATERIALS["hookean_svk"]()
    domain = SolidDomain(_volume_mesh(order, (2, 2, 2)), mat, E_cls(mat))
    u = _deformed_displacement(domain.mesh.nodes, "shear_rotation", seed=2)
    domain.update_state(u=u)
    K = domain.assemble_stiffness_matrix()
    assert domain.compute_strain_energy() == pytest.approx(0.5 * float(u @ (K @ u)), rel=1e-12)
    X = domain.mesh.nodes
    R = _rotation(np.array([0.0, 0.0, 1.0]), np.deg2rad(60.0))
    domain.update_state(u=(X @ R.T - X).ravel())
    assert domain.compute_strain_energy() > 1e-3 * mat._parameters.shear_modulus


# ---------------------------------------------------------------------------
# Shell, coupled and multibody domains
# ---------------------------------------------------------------------------


def _shell3_domain(element_cls: type = Shell3Linear) -> ShellDomain:
    plate = pv.Plane(i_size=2.0, j_size=1.0, i_resolution=3, j_resolution=2).triangulate()
    rng = np.random.default_rng(4)
    pts = plate.points.copy()
    pts[:, :2] += 0.08 * rng.uniform(-1.0, 1.0, (len(pts), 2))
    pts[:, 2] += 0.15 * np.sin(pts[:, 0]) * np.cos(pts[:, 1])  # curved, non-flat shell
    plate.points = pts
    mat = Hookean(_iso(E=2.0e3))
    return ShellDomain(SurfaceMesh(plate), mat, element_cls(mat, thickness=0.05))


def _shell6_domain() -> ShellDomain:
    """Four quadratic triangles (VTK order: corners, then midsides 01, 12, 20) on a warped square."""
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], dtype=float)
    tris = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    pts = [list(c) for c in corners]
    key: dict[tuple[int, int], int] = {}
    cells = []
    for a, b, c in tris:
        mids = []
        for i, j in ((a, b), (b, c), (c, a)):
            k = (min(i, j), max(i, j))
            if k not in key:
                key[k] = len(pts)
                pts.append(list(0.5 * (corners[i] + corners[j])))
            mids.append(key[k])
        cells.append([a, b, c, *mids])
    P = np.array(pts)
    P3 = np.column_stack([P, 0.1 * P[:, 0] * P[:, 1]])
    grid = pv.UnstructuredGrid(
        np.hstack([np.full((len(cells), 1), 6), np.array(cells)]).ravel(),
        np.full(len(cells), pv.CellType.QUADRATIC_TRIANGLE),
        P3,
    )
    mat = Hookean(_iso(E=2.0e3))
    return ShellDomain(SurfaceMesh(grid), mat, Shell6Linear(mat, thickness=0.05))


@pytest.mark.parametrize("builder", [_shell3_domain, _shell6_domain], ids=["Shell3Linear", "Shell6Linear"])
def test_shell_domain_energy_gradient_equals_internal_force(builder: Callable[[], ShellDomain]) -> None:
    domain = builder()
    rng = np.random.default_rng(5)
    u = 0.05 * rng.standard_normal(domain.n_dofs)
    err, _ = _gradient_error(domain, u)
    assert err < FD_RTOL
    domain.update_state(u=np.zeros(domain.n_dofs))
    assert abs(domain.compute_strain_energy()) < 1e-14 * domain.material._parameters.shear_modulus
    domain.update_state(u=u)
    K = domain.assemble_stiffness_matrix()
    assert domain.compute_strain_energy() == pytest.approx(0.5 * float(u @ (K @ u)), rel=1e-11)


def _coupled_domain(solid_element: type = Tet4TotalLagrangian) -> CoupledSolidShellDomain:
    vmesh = VolumetricMesh(_box_grid((2, 2, 2), seed=3))
    smat = NeoHookean(_iso(E=1.0e3, nu=0.4))
    solid = SolidDomain(vmesh, smat, solid_element(smat))
    shmat = Hookean(_iso(E=5.0e3))
    shell = ShellDomain(vmesh.surface, shmat, Shell3Linear(shmat, thickness=0.05))
    return CoupledSolidShellDomain(solid, shell)


@pytest.mark.parametrize("solid_element", [Tet4Linear, Tet4TotalLagrangian])
def test_coupled_solid_shell_energy_gradient_equals_internal_force(solid_element: type) -> None:
    domain = _coupled_domain(solid_element)
    rng = np.random.default_rng(6)
    u = 0.04 * rng.standard_normal(domain.n_dofs)
    err, _ = _gradient_error(domain, u)
    assert err < FD_RTOL
    domain.update_state(u=np.zeros(domain.n_dofs))
    assert abs(domain.compute_strain_energy()) < 1e-13 * domain.solid_domain.material._parameters.shear_modulus


def test_coupled_solid_shell_energy_is_sum_of_parts() -> None:
    """Π_coupled = Π_solid(u_s) + Σ_e Π_shell,e(u_s translations, θ) on the surface."""
    domain = _coupled_domain()
    rng = np.random.default_rng(8)
    u = 0.04 * rng.standard_normal(domain.n_dofs)
    domain.update_state(u=u)
    n_s = 3 * domain.solid_domain.mesh.n_nodes
    domain.solid_domain.update_state(u=u[:n_s])
    e_solid = domain.solid_domain.compute_strain_energy()
    idx = domain.shell_domain.mesh.node_indices
    shell_u = np.zeros((len(idx), 6))
    shell_u[:, :3] = u[:n_s].reshape(-1, 3)[idx]
    shell_u[:, 3:] = u[n_s:].reshape(-1, 3)
    domain.shell_domain.update_state(u=shell_u.ravel())
    e_shell = domain.shell_domain.compute_strain_energy()
    domain.update_state(u=u)
    assert domain.compute_strain_energy() == pytest.approx(e_solid + e_shell, rel=1e-12)


def test_multibody_energy_gradient_equals_internal_force() -> None:
    m1 = NeoHookean(_iso(E=1.0e3, nu=0.4))
    b1 = SolidDomain(_volume_mesh(1, (2, 2, 2)), m1, Tet4TotalLagrangian(m1))
    m2 = Yeoh(YeohParameters(c10=200.0, c20=-20.0, c30=50.0, bulk_modulus=3.0e3, mass_density=1.0))
    b2 = SolidDomain(_volume_mesh(2, (2, 2, 2)), m2, Tet10TotalLagrangian(m2))
    b3 = _shell3_domain()
    system = MultiBodySystem([b1, b2, b3])
    u = np.zeros(system.n_dofs)
    for i, body in enumerate((b1, b2)):
        sl = system.get_body_dof_slice(i)
        u[sl] = _deformed_displacement(body.mesh.nodes, "shear_rotation", seed=10 + i)
    sl = system.get_body_dof_slice(2)
    u[sl] = 0.03 * np.random.default_rng(12).standard_normal(sl.stop - sl.start)
    err, _ = _gradient_error(system, u)
    assert err < FD_RTOL
    system.update_state(u=u)
    parts = [b.compute_strain_energy() for b in system.bodies]
    assert system.compute_strain_energy() == pytest.approx(sum(parts), rel=1e-12)


def test_multibody_without_energy_raises() -> None:
    m1 = NeoHookean(_iso())
    b1 = SolidDomain(_volume_mesh(1, (2, 2, 2)), m1, Tet4TotalLagrangian(m1))
    system = MultiBodySystem([b1, _shell3_domain(Shell3Corotational)])
    with pytest.raises(NotImplementedError):
        system.compute_strain_energy()


# ---------------------------------------------------------------------------
# Classes without an energy: NotImplementedError, and why
# ---------------------------------------------------------------------------


def _jacobian_asymmetry(domain: object, u: np.ndarray, h: float = 1e-6) -> float:
    """‖J − Jᵀ‖ / ‖J‖ of the FD Jacobian J = ∂f_int/∂u (zero up to FD error for a gradient field)."""
    n = len(u)
    J = np.zeros((n, n))
    for i in range(n):
        up, um = u.copy(), u.copy()
        up[i] += h
        um[i] -= h
        domain.update_state(u=up)
        fp = np.asarray(domain.assemble_internal_force_vector(), dtype=float)
        domain.update_state(u=um)
        fm = np.asarray(domain.assemble_internal_force_vector(), dtype=float)
        J[:, i] = (fp - fm) / (2.0 * h)
    domain.update_state(u=u)
    return float(np.linalg.norm(J - J.T) / np.linalg.norm(J))


@pytest.mark.parametrize("deformation", ["shear_rotation", "compression"])
def test_fbar_energy_gradient_and_hessian(deformation: str) -> None:
    """Tet4Fbar: f_int = ∇Π_int and K = ∂f_int/∂u through the nodal J̄ coupling.

    Regression: the previous Tet4Fbar force was not the gradient of any energy
    (FD Jacobian asymmetry ~6.5e-2) and 0401 --fbar did not converge.
    """
    mat = NeoHookean(_iso(nu=0.45))
    fbar = SolidDomain(VolumetricMesh(_box_grid()), mat, Tet4Fbar(mat))
    u = _deformed_displacement(fbar.mesh.nodes, deformation, seed=5)
    fd, f = _gradient_error(fbar, u)
    assert fd < 1e-6, f"‖∇Π − f_int‖/‖f_int‖ = {fd:.2e}"
    assert _jacobian_asymmetry(fbar, u) < 1e-7
    # Analytical tangent against central differences of the force.
    fbar.update_state(u=u)
    K = fbar.assemble_tangent_stiffness_matrix().toarray()
    n, h = len(u), 1e-6
    K_fd = np.zeros((n, n))
    for i in range(n):
        up, um = u.copy(), u.copy()
        up[i] += h
        um[i] -= h
        fbar.update_state(u=up)
        fp = fbar.assemble_internal_force_vector()
        fbar.update_state(u=um)
        K_fd[:, i] = (fp - fbar.assemble_internal_force_vector()) / (2.0 * h)
    assert np.linalg.norm(K - K_fd) / np.linalg.norm(K_fd) < 1e-5


@pytest.mark.parametrize("amplitude", [1e-2, 1e-1])
def test_shell3_corotational_has_no_energy_and_its_force_is_not_a_gradient(amplitude: float) -> None:
    domain = _shell3_domain(Shell3Corotational)
    with pytest.raises(NotImplementedError):
        domain.compute_strain_energy()
    u = amplitude * np.random.default_rng(1).standard_normal(domain.n_dofs)
    asym = _jacobian_asymmetry(domain, u)
    control = _jacobian_asymmetry(_shell3_domain(Shell3Linear), u)
    assert control < 1e-7
    assert asym > 1e-3, f"Shell3Corotational Jacobian asymmetry {asym:.2e}"


def test_viscoelastic_has_no_energy_and_its_stress_is_path_dependent() -> None:
    """S at the same F differs between two loading paths, so no Ψ(F) with S = 2∂Ψ/∂C exists."""
    base = NeoHookean(_iso())
    with pytest.raises(NotImplementedError):
        Viscoelastic(base, [PronyTerm(0.5, 0.1)]).compute_strain_energy(np.eye(3))

    F_end = np.diag([1.3, 0.95, 0.9])
    F_mid = np.diag([1.6, 0.9, 0.85])

    def stress_at_end(path: list[np.ndarray]) -> np.ndarray:
        mat = Viscoelastic(NeoHookean(_iso()), [PronyTerm(0.5, 0.1)])
        mat.initialize_history(1)
        mat.set_time_step(0.05)
        S = np.zeros((3, 3))
        for F in path:
            _, S = mat.compute_stress_and_tangent(F, elem_index=0)
            mat.commit_state()
        return S

    S_direct = stress_at_end([F_end])
    S_detour = stress_at_end([F_mid, F_end])
    rel = np.linalg.norm(S_direct - S_detour) / np.linalg.norm(S_direct)
    assert rel > 1e-2

    mat = Viscoelastic(NeoHookean(_iso()), [PronyTerm(0.5, 0.1)])
    dom = SolidDomain(VolumetricMesh(_box_grid((2, 2, 2))), mat, Tet4TotalLagrangian(mat))
    with pytest.raises(NotImplementedError):
        dom.compute_strain_energy()
