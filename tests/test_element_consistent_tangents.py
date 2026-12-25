"""
Adversarial verification of the consistent tangents of Tet4Corotational and Tet4Fbar.

Expected values come from theory, not from the implementation:

Tet4Corotational (Felippa & Haugen 2005; Crisfield vol. 2 ch. 17)
    Pi_e(u) = V/2 (U - I):C:(U - I),  F = R U (polar),  C = small-strain isotropic matrix.
    * f_int = dPi_e/du  (central FD of the energy)
    * k_tan = df_int/du (central FD of the force), large rotations 60-120 deg
    * objectivity of a frame-invariant potential Pi(Q x) = Pi(x):
        f(Q x) = Q f(x),  K(Q x) = Q_blk K(x) Q_blk^T
        sum_a f_a = 0,  sum_a x_a x f_a = 0          (balance of linear / angular momentum)
        K t = 0 for translations t
        K (Omega x) = Omega f                        (first variation of f(Q x) = Q f)
        w^T K w = -f . (Omega^2 x),  w = Omega x    (second variation of Pi(exp(th Omega) x))

Tet4Fbar (de Souza Neto et al. 1996; Bonet & Burton 1998)
    Pi(u) = sum_e V_e Psi(Fbar_e), Fbar_e = (Jbar_e/J_e)^(1/3) F_e, nodal-averaged Jbar.
    * assembled force = FD gradient of assembled energy, assembled tangent = FD of force,
      tangent symmetric; same frame-invariance identities as above at the domain level
    * homogeneous deformation x = A X: Jbar_e = J_e (averaging weights are a partition of
      unity), so Pi = Pi_TL; moreover the force equals the Total Lagrangian force because
      M^T (V J-weighted) p = p for p_e proportional to V_e (sum_e V_e M_ee' = V_e').
    * a single-element mesh: Jbar = J identically, so energy, force and tangent are TL.

Units mm-g-s (E in Pa, rho in g/mm^3, forces in uN).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import pyvista as pv
from scipy.linalg import polar
from scipy.spatial.transform import Rotation

from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.boundary.load import NodalForce
from psierra.boundary.selector import select_nodes_by_plane
from psierra.domain.solid import SolidDomain
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.material.hookean import Hookean
from psierra.material.neohookean import NeoHookean
from psierra.material.parameters import IsotropicElasticParameters
from psierra.mesh.volumetric import VolumetricMesh

E_SILICONE = 21000.0  # Pa = g/(mm s^2)
RHO_SILICONE = 1100e-6  # g/mm^3


# =============================================================================
# Helpers
# =============================================================================


def make_material(kind: str, nu: float, E: float = E_SILICONE) -> Hookean | NeoHookean:
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=RHO_SILICONE)
    return Hookean(params) if kind == "hookean" else NeoHookean(params)


def irregular_tet(seed: int = 0, h: float = 2.0) -> np.ndarray:
    """Random, well-shaped, positively oriented tetrahedron (mm)."""
    rng = np.random.default_rng(seed)
    X = h * (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) + 0.2 * rng.standard_normal((4, 3)))
    if np.linalg.det(X[1:] - X[0]) < 0.0:
        X[[1, 2]] = X[[2, 1]]
    return X


def rotation(angle_deg: float, axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, float)
    return Rotation.from_rotvec(np.deg2rad(angle_deg) * axis / np.linalg.norm(axis)).as_matrix()


def skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def block_diag_rot(Q: np.ndarray, n_nodes: int) -> np.ndarray:
    return np.kron(np.eye(n_nodes), Q)


def kuhn_mesh(nx: int, ny: int, nz: int, h: float = 2.0, jitter: float = 0.15, seed: int = 3) -> VolumetricMesh:
    """
    Conforming Kuhn (6 tets per cube) mesh of an nx*ny*nz box of cubes of edge h (mm),
    with all nodes randomly perturbed by jitter*h so element volumes and shapes differ.
    """
    rng = np.random.default_rng(seed)
    idx = {}
    nodes = []
    for k, j, i in itertools.product(range(nz + 1), range(ny + 1), range(nx + 1)):
        idx[(i, j, k)] = len(nodes)
        nodes.append([i * h, j * h, k * h])
    nodes = np.array(nodes) + jitter * h * rng.uniform(-1.0, 1.0, (len(nodes), 3))
    tets = []
    for i, j, k in itertools.product(range(nx), range(ny), range(nz)):
        for perm in itertools.permutations(range(3)):
            p = np.array([i, j, k])
            path = [idx[tuple(p)]]
            for ax in perm:
                p = p.copy()
                p[ax] += 1
                path.append(idx[tuple(p)])
            if np.linalg.det(nodes[path[1:]] - nodes[path[0]]) < 0.0:
                path[1], path[2] = path[2], path[1]
            tets.append(path)
    cells = np.hstack([[4] + t for t in tets]).astype(np.int64)
    ugrid = pv.UnstructuredGrid(cells, np.full(len(tets), pv.CellType.TETRA, np.uint8), nodes)
    mesh = VolumetricMesh(ugrid)
    assert np.all(mesh.volumes > 0.0)
    return mesh


def single_tet_mesh(X: np.ndarray) -> VolumetricMesh:
    cells = np.array([4, 0, 1, 2, 3], dtype=np.int64)
    return VolumetricMesh(pv.UnstructuredGrid(cells, np.array([pv.CellType.TETRA], np.uint8), X))


def fd_gradient(fun, u: np.ndarray, h: float) -> np.ndarray:
    g = np.zeros(u.size)
    for i in range(u.size):
        e = np.zeros(u.size)
        e[i] = h
        g[i] = (fun(u + e) - fun(u - e)) / (2.0 * h)
    return g


def fd_jacobian(fun, u: np.ndarray, h: float) -> np.ndarray:
    cols = []
    for i in range(u.size):
        e = np.zeros(u.size)
        e[i] = h
        cols.append((fun(u + e) - fun(u - e)) / (2.0 * h))
    return np.array(cols).T


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# =============================================================================
# Tet4Corotational
# =============================================================================

# (rotation angle in degrees, rotation axis, stretch U, translation)
CR_STATES = [
    (60.0, [1.0, 2.0, -1.0], np.diag([1.10, 0.95, 1.02]), [0.3, -0.2, 0.5]),
    (90.0, [0.0, 0.0, 1.0], np.array([[1.05, 0.08, 0.00], [0.08, 0.92, 0.03], [0.00, 0.03, 1.15]]), [1.0, 0.0, 0.0]),
    (
        120.0,
        [-1.0, 0.5, 2.0],
        np.array([[0.85, -0.10, 0.05], [-0.10, 1.20, 0.07], [0.05, 0.07, 1.00]]),
        [0.0, 2.0, -1.0],
    ),
    (75.0, [1.0, 1.0, 1.0], np.array([[1.30, 0.15, 0.0], [0.15, 0.80, 0.0], [0.0, 0.0, 0.9]]), [0.0, 0.0, 0.0]),
]


def cr_displacement(X: np.ndarray, angle: float, axis: list[float], U: np.ndarray, t: list[float]) -> np.ndarray:
    """u such that x = R U (X - X0) + X0 + t (homogeneous F = R U for the Tet4)."""
    F = rotation(angle, axis) @ U
    X0 = X.mean(axis=0)
    x = (X - X0) @ F.T + X0 + np.asarray(t)
    return x - X


@pytest.fixture(params=["hookean", "neohookean"])
def cr_element(request: pytest.FixtureRequest) -> Tet4Corotational:
    return Tet4Corotational(make_material(request.param, 0.35))


class TestCorotationalConsistentTangent:
    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_energy_matches_polar_formula(self, cr_element: Tet4Corotational, state: int) -> None:
        """Pi_e = V/2 (U-I):C:(U-I) with U from an independent polar decomposition (scipy)."""
        X = irregular_tet(state)
        u = cr_displacement(X, *CR_STATES[state])
        V = abs(np.linalg.det(X[1:] - X[0])) / 6.0
        # Independent F from the edge vectors: dx = F dX
        F = np.linalg.solve((X[1:] - X[0]), ((X + u)[1:] - (X + u)[0])).T
        R, U = polar(F, side="right")
        assert np.linalg.det(R) > 0.0
        e = U - np.eye(3)
        e_v = np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[0, 1], 2 * e[1, 2], 2 * e[2, 0]])
        C = cr_element._material.compute_constitutive_matrix()
        expected = 0.5 * V * e_v @ C @ e_v
        assert cr_element.compute_strain_energy(X, u) == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_force_is_fd_gradient_of_energy(self, cr_element: Tet4Corotational, state: int) -> None:
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state]).ravel()
        _, f = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0.reshape(4, 3))
        f_fd = fd_gradient(lambda v: cr_element.compute_strain_energy(X, v.reshape(4, 3)), u0, 1e-6)
        assert rel(f_fd, f) < 1e-6

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_tangent_is_fd_jacobian_of_force(self, cr_element: Tet4Corotational, state: int) -> None:
        """Large rotation 60-120 deg plus stretch/shear: k_tan = d f_int / du (rel. err < 1e-5)."""
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state]).ravel()
        k, _ = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0.reshape(4, 3))
        k_fd = fd_jacobian(
            lambda v: cr_element.compute_nonlinear_force_and_tangent_stiffness(X, v.reshape(4, 3))[1], u0, 1e-6
        )
        assert rel(k, k_fd) < 1e-5, f"rel err {rel(k, k_fd):.3e}"
        # The FD Jacobian of a gradient is symmetric: the claim of a symmetric Hessian.
        assert rel(k_fd, k_fd.T) < 1e-6
        assert np.allclose(k, k.T, rtol=0.0, atol=1e-12 * np.abs(k).max())

    def test_tangent_differs_from_warped_stiffness_under_load(self, cr_element: Tet4Corotational) -> None:
        """Sanity: with nonzero stress the rotation-variation term R Omega sigma is present."""
        X = irregular_tet(1)
        angle, axis, U, t = CR_STATES[1]
        u0 = cr_displacement(X, angle, axis, U, t)
        k, _ = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        R = rotation(angle, axis)
        Rb = block_diag_rot(R, 4)
        k_warp = Rb @ cr_element.compute_linear_stiffness_matrix(X) @ Rb.T
        assert rel(k, k_warp) > 1e-3

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_translations_are_zero_modes(self, cr_element: Tet4Corotational, state: int) -> None:
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state])
        k, _ = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        for d in range(3):
            t = np.zeros((4, 3))
            t[:, d] = 1.0
            assert np.linalg.norm(k @ t.ravel()) < 1e-10 * np.linalg.norm(k)

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_force_balance_and_moment_balance(self, cr_element: Tet4Corotational, state: int) -> None:
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state])
        _, f = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        f = f.reshape(4, 3)
        x = X + u0
        scale = np.linalg.norm(f)
        assert np.linalg.norm(f.sum(axis=0)) < 1e-11 * scale
        lever = np.linalg.norm(x - x.mean(axis=0), axis=1).max()
        moment = np.cross(x, f).sum(axis=0)
        assert np.linalg.norm(moment) < 1e-10 * scale * max(lever, np.linalg.norm(x, axis=1).max())

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    @pytest.mark.parametrize("w", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.7, 0.4]])
    def test_rotation_curvature_identities(self, cr_element: Tet4Corotational, state: int, w: list[float]) -> None:
        """K (Omega x) = Omega f  and  w^T K w = -f . (Omega^2 x) for w = Omega x."""
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state])
        k, f = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        Om = skew(np.asarray(w))
        x = X + u0
        x = x - x.mean(axis=0) + np.array([5.0, -3.0, 2.0])  # identities hold about any origin
        wv = (x @ Om.T).ravel()
        Kw = k @ wv
        rhs = (f.reshape(4, 3) @ Om.T).ravel()
        assert np.linalg.norm(Kw - rhs) < 1e-9 * np.linalg.norm(k) * np.linalg.norm(wv)
        lhs = float(wv @ Kw)
        expected = -float(f @ (x @ (Om @ Om).T).ravel())
        assert lhs == pytest.approx(expected, rel=1e-8, abs=1e-12 * np.linalg.norm(k) * wv @ wv)

    @pytest.mark.parametrize("state", range(len(CR_STATES)))
    def test_objectivity(self, cr_element: Tet4Corotational, state: int) -> None:
        X = irregular_tet(state)
        u0 = cr_displacement(X, *CR_STATES[state])
        Q = rotation(137.0, [0.2, -1.0, 0.6])
        x = X + u0
        u_rot = x @ Q.T + np.array([0.7, 0.1, -2.0]) - X
        k, f = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        k_q, f_q = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u_rot)
        Qb = block_diag_rot(Q, 4)
        assert rel(f_q, Qb @ f) < 1e-11
        assert rel(k_q, Qb @ k @ Qb.T) < 1e-11
        assert cr_element.compute_strain_energy(X, u_rot) == pytest.approx(
            cr_element.compute_strain_energy(X, u0), rel=1e-11
        )

    def test_rigid_rotation_zero_force_and_energy(self, cr_element: Tet4Corotational) -> None:
        X = irregular_tet(5)
        u0 = cr_displacement(X, 110.0, [1.0, -2.0, 0.5], np.eye(3), [3.0, 1.0, -1.0])
        k, f = cr_element.compute_nonlinear_force_and_tangent_stiffness(X, u0)
        k0 = cr_element.compute_linear_stiffness_matrix(X)
        assert np.linalg.norm(f) < 1e-10 * np.linalg.norm(k0) * np.linalg.norm(X)
        # roundoff bound: the energy of a strain of 1e-7 (E V eps^2 / 2 with eps = 1e-7)
        V = abs(np.linalg.det(X[1:] - X[0])) / 6.0
        assert abs(cr_element.compute_strain_energy(X, u0)) < 0.5 * E_SILICONE * V * 1e-14
        # stress-free: consistent tangent equals the rotated linear stiffness
        Rb = block_diag_rot(rotation(110.0, [1.0, -2.0, 0.5]), 4)
        assert rel(k, Rb @ k0 @ Rb.T) < 1e-10

    @pytest.mark.parametrize("offset", [0.0, 100.0])
    def test_small_strain_energy_after_rigid_motion_far_from_origin(
        self, cr_element: Tet4Corotational, offset: float
    ) -> None:
        """
        Pi_e must be resolved for a small strain (1e-5) superposed on a finite rotation and
        translation when the nodes sit ``offset`` mm from the origin (scanner coordinates
        of a medical mesh are typically 50-300 mm). Pi_e = V/2 e:C:e depends only on U;
        a translation-dependent roundoff of eps |K_0| |X|^2 is not a property of the
        potential. Reference: same formula evaluated from the exact U. The
        Total Lagrangian element meets the same bound (its deviation is the physical
        O(eps) Green-Lagrange vs. small-strain difference, here ~1e-5).
        """
        X = irregular_tet(5) + offset
        V = abs(np.linalg.det(X[1:] - X[0])) / 6.0
        e = 1e-5 * np.array([[1.0, 0.3, 0.0], [0.3, -0.5, 0.2], [0.0, 0.2, 0.7]])
        u = cr_displacement(X, 110.0, [1.0, -2.0, 0.5], np.eye(3) + e, [3.0, 1.0, -1.0])
        e_v = np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[0, 1], 2 * e[1, 2], 2 * e[2, 0]])
        expected = 0.5 * V * e_v @ cr_element._material.compute_constitutive_matrix() @ e_v
        tl = Tet4TotalLagrangian(cr_element._material).compute_strain_energy(X, u)
        assert tl == pytest.approx(expected, rel=1e-4)  # control: TL resolves it
        actual = cr_element.compute_strain_energy(X, u)
        assert actual == pytest.approx(expected, rel=1e-4), (
            f"offset {offset} mm: Pi_e = {actual:.6e}, expected {expected:.6e}, rel err {(actual - expected) / expected:.3e}"
        )


# =============================================================================
# Tet4Fbar
# =============================================================================


def fbar_domain(mesh: VolumetricMesh, kind: str, nu: float) -> tuple[SolidDomain, Tet4Fbar]:
    mat = make_material(kind, nu)
    elem = Tet4Fbar(mat)
    return SolidDomain(mesh, mat, elem), elem


def fbar_state(mesh: VolumetricMesh, angle: float = 70.0, noise: float = 0.06, seed: int = 11) -> np.ndarray:
    """Finite rotation + homogeneous stretch/shear + random nodal noise (varying J_e)."""
    rng = np.random.default_rng(seed)
    X = mesh.nodes
    A = rotation(angle, [1.0, -0.4, 0.8]) @ np.array([[1.08, 0.10, 0.0], [0.0, 0.93, 0.05], [0.04, 0.0, 1.03]])
    h = float(np.cbrt(mesh.volumes.mean() * 6.0))
    u = X @ A.T - X + noise * h * rng.standard_normal(X.shape)
    return u.ravel()


FBAR_CASES = [("neohookean", 0.35), ("neohookean", 0.499), ("hookean", 0.35), ("hookean", 0.499)]


@pytest.fixture(scope="module")
def small_mesh() -> VolumetricMesh:
    return kuhn_mesh(2, 2, 1)  # 18 nodes, 24 tets


@pytest.fixture(scope="module")
def interior_mesh() -> VolumetricMesh:
    return kuhn_mesh(2, 2, 2)  # 27 nodes (one interior), 48 tets


class TestFbarPotential:
    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_force_is_fd_gradient_of_energy(self, interior_mesh: VolumetricMesh, kind: str, nu: float) -> None:
        mesh = interior_mesh
        _, elem = fbar_domain(mesh, kind, nu)
        u0 = fbar_state(mesh)
        f = elem.assemble_internal_force_vector(mesh, u0)
        f_fd = fd_gradient(lambda v: elem.assemble_strain_energy(mesh, v), u0, 1e-6)
        assert rel(f_fd, f) < 1e-5, f"rel err {rel(f_fd, f):.3e}"

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_tangent_is_fd_jacobian_and_symmetric(self, small_mesh: VolumetricMesh, kind: str, nu: float) -> None:
        mesh = small_mesh
        _, elem = fbar_domain(mesh, kind, nu)
        u0 = fbar_state(mesh)
        K = elem.assemble_tangent_stiffness_matrix(mesh, u0).toarray()
        K_fd = fd_jacobian(lambda v: elem.assemble_internal_force_vector(mesh, v), u0, 1e-6)
        assert rel(K, K_fd) < 1e-5, f"rel err {rel(K, K_fd):.3e}"
        assert np.abs(K - K.T).max() < 1e-12 * np.abs(K).max()
        # FD Jacobian of the force is symmetric only if the force is a gradient.
        assert rel(K_fd, K_fd.T) < 1e-6

    def test_jbar_coupling_is_nonlocal(self, small_mesh: VolumetricMesh) -> None:
        """The tangent must couple DOFs that share no element (2-ring through J_bar)."""
        mesh = small_mesh
        _, elem = fbar_domain(mesh, "neohookean", 0.45)
        u0 = fbar_state(mesh)
        K = elem.assemble_tangent_stiffness_matrix(mesh, u0).toarray()
        share = np.zeros((mesh.n_nodes, mesh.n_nodes), bool)
        for t in mesh.elements:
            share[np.ix_(t, t)] = True
        far = np.kron(~share, np.ones((3, 3), bool))
        assert far.any()
        assert np.abs(K[far]).max() > 1e-6 * np.abs(K).max()

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_domain_interface_consistency(self, small_mesh: VolumetricMesh, kind: str, nu: float) -> None:
        """SolidDomain routes to the same potential; repeated evaluation is state-free."""
        mesh = small_mesh
        domain, elem = fbar_domain(mesh, kind, nu)
        u0 = fbar_state(mesh)
        domain.update_state(u=u0)
        e1, f1, K1 = (
            domain.compute_strain_energy(),
            domain.assemble_internal_force_vector(),
            domain.assemble_tangent_stiffness_matrix(),
        )
        # evaluate a different state in between, then come back
        elem.assemble_internal_force_vector(mesh, 0.5 * u0)
        e2, f2, K2 = (
            domain.compute_strain_energy(),
            domain.assemble_internal_force_vector(),
            domain.assemble_tangent_stiffness_matrix(),
        )
        assert e1 == e2
        np.testing.assert_array_equal(f1, f2)
        np.testing.assert_array_equal(K1.toarray(), K2.toarray())
        np.testing.assert_allclose(f1, elem.assemble_internal_force_vector(mesh, u0), rtol=0, atol=0)

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_rigid_motion_zero_force_and_energy(self, interior_mesh: VolumetricMesh, kind: str, nu: float) -> None:
        mesh = interior_mesh
        _, elem = fbar_domain(mesh, kind, nu)
        X = mesh.nodes
        K0 = elem.assemble_stiffness_matrix(mesh)
        f_scale = abs(K0).max() * np.abs(X).max()
        e_scale = 0.5 * abs(K0).max() * np.abs(X).max() ** 2
        for angle, t in [(0.0, [3.0, -1.0, 7.0]), (95.0, [0.0, 0.0, 0.0]), (170.0, [12.0, -4.0, 1.0])]:
            u = (X @ rotation(angle, [0.3, 1.0, -0.5]).T + np.asarray(t) - X).ravel()
            f = elem.assemble_internal_force_vector(mesh, u)
            e = elem.assemble_strain_energy(mesh, u)
            assert np.abs(f).max() < 1e-10 * f_scale, f"angle {angle}: max|f| = {np.abs(f).max():.3e}"
            assert abs(e) < 1e-12 * e_scale, f"angle {angle}: energy = {e:.3e}"

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_momentum_balance_and_rotation_identities(
        self, interior_mesh: VolumetricMesh, kind: str, nu: float
    ) -> None:
        """sum f = 0, sum x x f = 0, K t = 0, K(Omega x) = Omega f, w^T K w = -f.(Omega^2 x)."""
        mesh = interior_mesh
        _, elem = fbar_domain(mesh, kind, nu)
        u0 = fbar_state(mesh, angle=100.0, seed=5)
        x = mesh.nodes + u0.reshape(-1, 3)
        f = elem.assemble_internal_force_vector(mesh, u0)
        K = elem.assemble_tangent_stiffness_matrix(mesh, u0)
        fn = f.reshape(-1, 3)
        Lx = np.abs(x).max()
        scale = np.abs(fn).sum()
        assert np.linalg.norm(fn.sum(axis=0)) < 1e-11 * scale
        assert np.linalg.norm(np.cross(x, fn).sum(axis=0)) < 1e-11 * scale * Lx
        Knorm = abs(K).max()
        for d in range(3):
            t = np.zeros_like(x)
            t[:, d] = 1.0
            assert np.abs(K @ t.ravel()).max() < 1e-11 * Knorm * mesh.n_nodes
        for w in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, -0.2, 0.9]):
            Om = skew(np.asarray(w))
            wv = (x @ Om.T).ravel()
            Kw = K @ wv
            rhs = (fn @ Om.T).ravel()
            assert np.linalg.norm(Kw - rhs) < 1e-9 * np.linalg.norm(Kw), (
                f"w={w}: ||K w - Omega f|| / ||K w|| = {np.linalg.norm(Kw - rhs) / np.linalg.norm(Kw):.3e}"
            )
            assert float(wv @ Kw) == pytest.approx(-float(f @ (x @ (Om @ Om).T).ravel()), rel=1e-8)

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_homogeneous_deformation_equals_total_lagrangian(
        self, interior_mesh: VolumetricMesh, kind: str, nu: float
    ) -> None:
        """x = A X: all J_e equal -> J_bar = J, F_bar = F; energy and force equal TL."""
        mesh = interior_mesh
        domain, elem = fbar_domain(mesh, kind, nu)
        tl_domain = SolidDomain(mesh, elem._material, Tet4TotalLagrangian(elem._material))
        A = rotation(40.0, [1.0, 1.0, 0.0]) @ np.array([[1.15, 0.12, 0.0], [0.0, 0.88, 0.07], [0.05, 0.0, 0.97]])
        u = (mesh.nodes @ A.T - mesh.nodes + np.array([1.0, 2.0, 3.0])).ravel()
        domain.update_state(u=u)
        tl_domain.update_state(u=u)
        assert domain.compute_strain_energy() == pytest.approx(tl_domain.compute_strain_energy(), rel=1e-12)
        f_fb = domain.assemble_internal_force_vector()
        f_tl = tl_domain.assemble_internal_force_vector()
        assert rel(f_fb, f_tl) < 1e-10

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_single_element_mesh_equals_total_lagrangian(self, kind: str, nu: float) -> None:
        """One element: v0_a = V/4, J_node = J, J_bar = J for every u -> TL potential."""
        X = irregular_tet(7)
        mesh = single_tet_mesh(X)
        domain, elem = fbar_domain(mesh, kind, nu)
        tl = Tet4TotalLagrangian(elem._material)
        u = cr_displacement(
            X, 80.0, [0.0, 1.0, 1.0], np.array([[1.2, 0.1, 0.0], [0.1, 0.85, 0.0], [0.0, 0.0, 1.1]]), [1.0, 0, 0]
        )
        domain.update_state(u=u.ravel())
        k_tl, f_tl = tl.compute_nonlinear_force_and_tangent_stiffness(X, u)
        assert domain.compute_strain_energy() == pytest.approx(tl.compute_strain_energy(X, u), rel=1e-12)
        assert rel(domain.assemble_internal_force_vector(), f_tl) < 1e-10
        assert rel(domain.assemble_tangent_stiffness_matrix().toarray(), k_tl) < 1e-10

    @pytest.mark.parametrize("kind,nu", FBAR_CASES)
    def test_standalone_element_equals_total_lagrangian(self, kind: str, nu: float) -> None:
        X = irregular_tet(9)
        mat = make_material(kind, nu)
        u = cr_displacement(
            X, 65.0, [1.0, 0.0, 1.0], np.array([[0.9, 0.05, 0.0], [0.05, 1.15, 0.1], [0.0, 0.1, 1.05]]), [0, 0, 2.0]
        )
        k_tl, f_tl = Tet4TotalLagrangian(mat).compute_nonlinear_force_and_tangent_stiffness(X, u)
        fb = Tet4Fbar(mat)
        k_fb, f_fb = fb.compute_nonlinear_force_and_tangent_stiffness(X, u)
        assert rel(f_fb, f_tl) < 1e-10
        assert rel(k_fb, k_tl) < 1e-10
        assert fb.compute_strain_energy(X, u) == pytest.approx(
            Tet4TotalLagrangian(mat).compute_strain_energy(X, u), rel=1e-12
        )
        # standalone tangent is the FD Jacobian of the standalone force
        k_fd = fd_jacobian(
            lambda v: fb.compute_nonlinear_force_and_tangent_stiffness(X, v.reshape(4, 3))[1], u.ravel(), 1e-6
        )
        assert rel(k_fb, k_fd) < 1e-5


# =============================================================================
# Newton convergence (quadratic rate with the consistent tangent)
# =============================================================================


def beam_mesh(nx: int = 6, h: float = 2.0) -> VolumetricMesh:
    """nx x 1 x 1 cubes of edge h (mm), unperturbed (clean clamp planes)."""
    return kuhn_mesh(nx, 1, 1, h=h, jitter=0.0)


def asymptotic_orders(r: list[float], floor: float = 0.0) -> list[float]:
    """
    Convergence orders q_k = log(e_{k+1}) / log(e_k), e = r / r_0, over consecutive
    decreasing values in the asymptotic range (e_k < 0.1) and above the roundoff floor.
    Quadratic convergence (e_{k+1} ~ e_k^2) gives q ~ 2; linear convergence gives q -> 1.
    """
    e = np.asarray(r) / r[0]
    return [
        float(np.log(e[k + 1]) / np.log(e[k]))
        for k in range(len(e) - 1)
        if e[k] < 0.1 and r[k + 1] < r[k] and r[k + 1] > floor
    ]


class DecrementRecorder:
    """
    Observation-only wrapper of IncrementalPotentialSolver._solve_descent: records the
    Newton decrement lambda_k = sqrt(-g_f . d_f) = ||g_f||_{K^-1} of every Newton
    direction and whether the descent regularization (K + tau I) changed the direction.

    lambda is the affine-invariant (energy-norm) residual. Quadratic convergence of
    Newton's method with the exact Hessian holds in this norm (Deuflhard, Newton Methods
    for Nonlinear Problems, ch. 2; Nocedal & Wright, Numerical Optimization, Thm. 3.5).
    The Euclidean ||g_f|| of an ill-conditioned system (soft bending modes vs. stiff bulk
    at nu = 0.45) mixes modes of very different stiffness, so its apparent order near the
    floor is biased (observed 1.71 for Tet4Fbar while the FD tangent error is 5e-10).
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from psierra.analysis.newton import IncrementalPotentialSolver

        self.decrements: list[float] = []
        self.regularized: list[bool] = []
        original = IncrementalPotentialSolver._solve_descent
        recorder = self

        def wrapped(solver, K_ff, rhs, g_f, predictor):  # noqa: ANN001, ANN202
            d = original(solver, K_ff, rhs, g_f, predictor)
            if d is not None and not predictor:
                d_plain = solver.linear_solver.solve(K_ff, rhs)
                recorder.regularized.append(not np.allclose(d, d_plain, rtol=1e-12, atol=0.0))
                recorder.decrements.append(float(np.sqrt(max(-float(g_f @ d), 0.0))))
            return d

        monkeypatch.setattr(IncrementalPotentialSolver, "_solve_descent", wrapped)

    def split(self, newton_history: list) -> list[tuple[list[float], list[bool]]]:
        """
        Per load step: the directions that were followed by a step. The last direction of a load step may
        only have been computed to check that the remaining correction is negligible (residual at roundoff).
        """
        out, i = [], 0
        for nh in newton_history:
            n = len(nh.step_history)
            out.append((self.decrements[i : i + n], self.regularized[i : i + n]))
            assert len(nh.hessian_history) - n in (0, 1)
            i += len(nh.hessian_history)
        assert i == len(self.decrements)
        return out


def solve_cantilever(elem_cls: type, nu: float, n_steps: int = 4, max_it: int = 25):  # noqa: ANN201
    mesh = beam_mesh()
    mat = make_material("neohookean", nu)
    domain = SolidDomain(mesh, mat, elem_cls(mat))
    clamp = DirichletConstraint(
        node_indices=select_nodes_by_plane(mesh, plane="yz", bound="min"), components=(0, 1, 2), value=0.0
    )
    dirichlet = DirichletManager(mesh.n_dofs)
    dirichlet.add_constraint(clamp)
    tip = select_nodes_by_plane(mesh, plane="yz", bound="max")
    # Euler-Bernoulli tip deflection P L^3 / (3 E I) with b = h = 2 mm set to 1.5 L;
    # the coarse Tet4 beam is 2.5-5x stiffer, giving 0.3-0.5 L (tip slope 25-40 deg).
    L, I = 12.0, 2.0**4 / 12.0
    P = 1.5 * L * 3.0 * E_SILICONE * I / L**3
    f_ext = NodalForce(node_indices=tip, force_vector=[0.0, 0.0, -P / len(tip)]).compute_force_vector(mesh.n_dofs)
    result = NonlinearStaticAnalysis(domain).solve(
        dirichlet=dirichlet,
        f_ext=f_ext,
        n_steps=n_steps,
        nr_iterations=max_it,
        nr_tol=1e-11,
        verbose=False,
        save_history=False,
    )
    # Roundoff floor of the free residual: each force row is a sum of terms of size
    # |K_ij u_j|, so its absolute error is ~ eps sum_j |K_ij||u_j| (a pure Newton loop from
    # the converged state stagnates at 0.1-1x this value for both elements).
    K = domain.assemble_tangent_stiffness_matrix()
    free = dirichlet.free_dofs
    floor = np.finfo(float).eps * float(np.linalg.norm(abs(K[free]) @ np.abs(domain.u)))
    tip_w = float(np.mean(domain.displacement[tip, 2]))
    return result, floor, tip_w, L


@pytest.mark.parametrize("elem_cls,nu", [(Tet4Corotational, 0.35), (Tet4Fbar, 0.45)])
def test_newton_quadratic_convergence_cantilever(elem_cls: type, nu: float, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = DecrementRecorder(monkeypatch)
    result, floor, tip_w, L = solve_cantilever(elem_cls, nu)
    assert result.converged, result.failure_reason
    assert tip_w < -0.25 * L, f"tip deflection {tip_w:.3f} mm is not large"
    print(f"\n{elem_cls.__name__}: tip deflection {tip_w:.3f} mm (L = {L} mm), residual floor {floor:.2e}")
    for k, (nh, (lam, reg)) in enumerate(zip(result.newton_history, rec.split(result.newton_history))):
        r = nh.residual_history
        assert nh.converged
        assert len(r) <= 10, f"step {k}: {len(r)} iterations, residuals {r}"
        q_res = asymptotic_orders(r, floor)
        q_lam = asymptotic_orders(lam)
        print(
            f"  step {k}: ||g_f|| {['%.2e' % v for v in r]} (orders {['%.2f' % v for v in q_res]})\n"
            f"          lambda {['%.2e' % v for v in lam]} (orders {['%.2f' % v for v in q_lam]}), alpha {nh.step_history}"
        )
        assert not any(reg), f"step {k}: descent regularization changed the Newton direction"
        assert nh.step_history[-1] == 1.0, "the asymptotic iteration must take the full Newton step"
        assert q_lam, f"step {k}: no asymptotic decrement pair: {lam}"
        assert q_lam[-1] > 1.8, f"step {k}: decrement orders {q_lam}, lambda {lam}"


def test_newton_control_warped_corotational_tangent_is_not_quadratic(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Control for the test above: with the old "warped" tangent R_blk K_0 R_blk^T (rotation
    variation dropped) the same cantilever must NOT show a quadratic order, otherwise the
    convergence test would not discriminate the consistent tangent. Patched in the test only.
    """

    def warped(self: Tet4Corotational, V: float, H: np.ndarray, R: np.ndarray, U: np.ndarray) -> np.ndarray:
        BL = self.compute_linear_B_matrix(H)
        K0 = BL.T @ self._material.compute_constitutive_matrix() @ BL * V
        Rb = block_diag_rot(R, 4)
        return Rb @ K0 @ Rb.T

    monkeypatch.setattr(Tet4Corotational, "_compute_consistent_tangent", warped)
    rec = DecrementRecorder(monkeypatch)
    result, floor, _, _ = solve_cantilever(Tet4Corotational, 0.35, n_steps=1, max_it=60)
    assert result.converged
    lam, _ = rec.split(result.newton_history)[0]
    r = result.newton_history[0].residual_history
    q_lam, q_res = asymptotic_orders(lam), asymptotic_orders(r, floor)
    print("\nwarped ||g_f||", ["%.2e" % v for v in r], "orders", ["%.2f" % v for v in q_res])
    print("warped lambda", ["%.2e" % v for v in lam], "orders", ["%.2f" % v for v in q_lam])
    assert q_lam and q_lam[-1] < 1.5
    assert q_res and q_res[-1] < 1.5
