"""Independent verification of ``DirectSolver`` / ``Factorization`` (PARDISO and SuperLU).

Expected values come from prescribed solutions x (b = A x), hand-solved 2x2 systems,
the bonded-bar solution of linear elasticity, and plain ``scipy.sparse.linalg.spsolve``
as an independent implementation. Behaviour, checks and limits: docs/06, section 1.4. Units: mm-g-s (stress in Pa, force in µN).
"""

from __future__ import annotations

import copy
import functools
import gc
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as spsp
import scipy.sparse.linalg as spspla
from _contact_solver_helpers import block_mesh, iso, neohookean_block, scenario, top_bottom

from psierra.analysis.linear_static import LinearStaticAnalysis
from psierra.analysis.newton import IncrementalPotential
from psierra.boundary.dirichlet import DirichletManager
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import Shell3Linear, Tet4Fbar, Tet4Linear, Tet4TotalLagrangian, Tet10Linear, Tet10TotalLagrangian
from psierra.material import Hookean, NeoHookean
from psierra.solver import DirectSolver

PARDISO_PLATFORM = sys.platform == "linux" and platform.machine() == "x86_64"
needs_pardiso = pytest.mark.skipif(not PARDISO_PLATFORM, reason="PARDISO has no package for this platform")
BACKENDS = [pytest.param("pardiso", marks=needs_pardiso), "superlu"]
ALUMINIUM, BRAIN = 70e9, 2500.0  # Young's moduli [Pa]


@pytest.fixture(params=BACKENDS)
def backend(request) -> str:  # noqa: ANN001
    return request.param


def _free_dofs(X: np.ndarray, n_dofs: int) -> np.ndarray:
    """All DOFs except the translations of the bottom face."""
    bottom = np.flatnonzero(np.isclose(X[:, 2], X[:, 2].min()))
    return np.setdiff1d(np.arange(n_dofs), (3 * bottom[:, None] + np.arange(3)).ravel())


def _cut(K: spsp.spmatrix, free: np.ndarray) -> spsp.csc_matrix:
    return K.tocsr()[free][:, free].tocsc()


def _perturb(dom, amplitude: float = 0.01) -> np.ndarray:  # noqa: ANN001
    """A finite, inhomogeneous deformation (about 1 % of the size), so that tangents are not K_0."""
    X = dom.mesh.nodes
    u = amplitude * np.sin(3.0 * X[:, [1, 2, 0]] + np.array([0.3, 1.1, 2.0]))
    return u.ravel()


def _contact_block(friction: float) -> spsp.csc_matrix:
    """Block 0.03 above a plane (d̂ ≈ 0.057) pushed closer and slid, top x/y held, bottom in contact."""
    dom = neohookean_block((3, 3, 3), origin=(0.0, 0.0, 0.03))
    X = dom.mesh.nodes
    contact = ObstacleContact(
        ContactSurface.from_domain(dom),
        [PlaneObstacle([0, 0, 0], [0, 0, 1])],
        youngs_modulus=1e3,
        n_dofs=dom.n_dofs,
        friction=friction,
    )
    potential = IncrementalPotential(dom, [contact])
    start = np.zeros(dom.n_dofs)
    start[2::3] = -0.015
    u = start + 0.1 * _perturb(dom)
    u[0::3] += 0.01  # slide
    x_start, x = X + start.reshape(-1, 3), X + u.reshape(-1, 3)
    contact.update_candidates(x)
    contact.update_lagged_state(x, x_start)
    H = potential.compute_hessian(u)
    assert abs(contact.compute_hessian(x)).max() > 0.0, "the scenario must be in contact"
    top, _ = top_bottom(X)
    return _cut(H, np.setdiff1d(np.arange(dom.n_dofs), np.concatenate([3 * top, 3 * top + 1, 3 * top + 2])))


@functools.cache
def _system(name: str) -> spsp.csc_matrix:
    if name in ("static", "dynamic", "mass", "fbar", "tet10"):
        mesh = block_mesh((3, 3, 4), (1.0, 1.0, 1.5))
        mat = NeoHookean(iso(BRAIN, 0.45, 1040e-6))
        kind = {"fbar": Tet4Fbar, "tet10": Tet10TotalLagrangian}.get(name, Tet4TotalLagrangian)
        dom = SolidDomain(mesh.to_quadratic() if name == "tet10" else mesh, mat, kind(mat))
        dom.update_state(u=_perturb(dom))
        free = _free_dofs(dom.mesh.nodes, dom.n_dofs)
        if name == "mass":
            return _cut(dom.assemble_mass_matrix(), free)
        K = dom.assemble_tangent_stiffness_matrix()
        if name == "dynamic":  # Newmark, β = 1/4: K + 4/Δt² M
            K = K + 4.0 / 1e-3**2 * dom.assemble_mass_matrix()
        return _cut(K, free)
    if name == "shell":
        mesh = block_mesh((3, 3, 3), (10.0, 10.0, 10.0))
        soft, skin = Hookean(iso(BRAIN, 0.45, 1040e-6)), Hookean(iso(1e6, 0.4, 1100e-6))
        solid = SolidDomain(mesh, soft, Tet4Linear(soft))
        dom = CoupledSolidShellDomain(solid, ShellDomain(mesh.surface, skin, Shell3Linear(skin, thickness=0.5)))
        return _cut(dom.assemble_stiffness_matrix(), _free_dofs(mesh.nodes, dom.n_dofs))
    if name == "surface_contact_exact":
        dom, contacts, manager, f, _ = scenario("two_blocks")
        potential = IncrementalPotential(dom, contacts, linear_term=f)
        contacts[0].update_candidates(potential.set_state(np.zeros(dom.n_dofs)))
        return _cut(potential.compute_hessian(np.zeros(dom.n_dofs), project=False), manager.free_dofs)
    return _contact_block(friction=0.4 if name == "friction" else 0.0)


SYSTEMS = [
    "static", "dynamic", "mass", "tet10", "fbar", "shell",
    "barrier", "friction", "surface_contact_exact",
]  # fmt: skip


# ------------------------------------------------- agreement on real systems


@pytest.mark.parametrize("name", SYSTEMS)
def test_real_systems_agree_with_spsolve_and_prescribed_solution(name: str, backend: str) -> None:
    A = _system(name)
    if name == "surface_contact_exact":  # the exact Hessian of edge and point pairs is indefinite here
        assert np.linalg.eigvalsh(A.toarray())[0] < 0.0
    x_true = np.random.default_rng(7).normal(size=A.shape[0])
    b = A @ x_true
    x = DirectSolver(backend).solve(A, b)
    reference = spspla.spsolve(A, b)
    assert np.linalg.norm(x - reference) <= 1e-9 * np.linalg.norm(reference)
    assert np.linalg.norm(x - x_true) <= 1e-9 * np.linalg.norm(x_true)


# ------------------------------------------------- valid stiff-soft models


def _bonded_bar(lower: float, upper: float, cells: tuple, size: tuple, quadratic: bool, nu: float = 0.0):  # noqa: ANN202
    """Two bonded layers of equal height, clamped at the bottom: (domain, free DOFs)."""
    mesh = block_mesh(cells, size)
    mesh = mesh.to_quadratic() if quadratic else mesh
    z = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)[:, 2]
    mesh._ugrid.cell_data["Region"] = (z > size[2] / 2).astype(np.int64)  # noqa: SLF001
    materials = {0: Hookean(iso(lower, nu)), 1: Hookean(iso(upper, nu))}
    element = Tet10Linear if quadratic else Tet4Linear
    dom = SolidDomain(mesh, materials, {tag: element(mat) for tag, mat in materials.items()})
    return dom, _free_dofs(mesh.nodes, dom.n_dofs)


@pytest.mark.parametrize("quadratic", [False, True], ids=["tet4", "tet10"])
@pytest.mark.parametrize("cells,size", [((3, 3, 4), (1.0, 1.0, 1.0)), ((6, 6, 10), (10.0, 10.0, 10.0))])
@pytest.mark.parametrize("lower,upper", [(ALUMINIUM, BRAIN), (BRAIN, ALUMINIUM)], ids=["brain_on_alu", "alu_on_brain"])
def test_bonded_aluminium_and_brain_is_not_singular(
    lower: float, upper: float, cells: tuple, size: tuple, quadratic: bool, backend: str
) -> None:
    """Uniaxial bar, ν = 0: u_z = p z/E₁ below and p (H/2E₁ + (z − H/2)/E₂) above the interface.

    The strain is constant in each layer, so Tet4 and Tet10 represent it exactly. The error of a
    direct solution is bounded by about eps · cond(A) ≈ 2e-16 · 1e9 to 1e10; 1e-5 leaves a margin.
    The lateral load (shear and bending) has no simple solution; the model is as valid, so it must
    only be solved, with the reciprocity f_z · u_x = f_x · u_z of a symmetric stiffness.
    """
    p = 100.0
    dom, free = _bonded_bar(lower, upper, cells, size, quadratic)
    X, half = dom.mesh.nodes, size[2] / 2
    u_z = p * np.where(X[:, 2] <= half, X[:, 2] / lower, half / lower + (X[:, 2] - half) / upper)
    top = np.flatnonzero(np.isclose(X[:, 2], size[2]))
    # Consistent nodal loads of the traction p: ∫N dA over the top faces is a third of the area
    # for each corner (Tet4), or for each mid-edge node and zero for the corners (Tet10).
    on_top, area_share = np.isclose(X[:, 2], size[2]), np.zeros(dom.mesh.n_nodes)
    for conn in dom.mesh.elements:
        corners = conn[:4][on_top[conn[:4]]]
        if len(corners) == 3:
            a, b, c = X[corners]
            loaded = conn[4:][on_top[conn[4:]]] if quadratic else corners
            area_share[loaded] += 0.5 * np.linalg.norm(np.cross(b - a, c - a)) / 3.0
    assert area_share.sum() == pytest.approx(size[0] * size[1])
    f_z, f_x = np.zeros(dom.n_dofs), np.zeros(dom.n_dofs)
    f_z[2::3], f_x[0::3] = p * area_share, p * area_share

    A = _cut(dom.assemble_stiffness_matrix(), free)
    solver = DirectSolver(backend)
    axial = np.zeros(dom.n_dofs)
    axial[free] = solver.solve(A, f_z[free])
    np.testing.assert_allclose(axial[3 * top + 2], u_z[top], rtol=1e-5)

    lateral = np.zeros(dom.n_dofs)
    lateral[free] = solver.solve(A, f_x[free])
    assert f_x @ lateral > 0.0
    assert abs(f_z @ lateral - f_x @ axial) <= 1e-5 * np.sqrt((f_x @ lateral) * (f_z @ axial))


def _refined_solution(A: spsp.csc_matrix, B: np.ndarray) -> np.ndarray:
    """A⁻¹ B by iterative refinement with extended-precision residuals (Higham 2002, ch. 12).

    The error shrinks by about eps · cond(A) per step, down to eps_extended · cond(A) ≈ 1e-19 · 1e10 = 1e-9.
    """
    lu, entries = spspla.splu(A), A.tocoo()
    X = np.zeros(B.shape, dtype=np.longdouble)
    for _ in range(5):
        R = B.astype(np.longdouble)
        np.subtract.at(R, entries.row, entries.data.astype(np.longdouble)[:, None] * X[entries.col])
        step = lu.solve(R.astype(np.float64))
        X += step
    assert np.all(np.linalg.norm(step, axis=0) <= 1e-8 * np.linalg.norm(X.astype(np.float64), axis=0))
    return X.astype(np.float64)


@pytest.mark.skipif(np.finfo(np.longdouble).eps > 1e-18, reason="needs extended precision")
def test_accurate_solutions_with_a_large_residual_are_accepted(backend: str) -> None:
    """Aluminium on brain, ν = 0.45, body forces in x, y, z: ‖Ax − b‖ > 1e-6 ‖b‖, but x is accurate.

    Columns of very different size, and b = 0, must be judged one by one.
    """
    dom, free = _bonded_bar(BRAIN, ALUMINIUM, (6, 6, 10), (10.0, 10.0, 10.0), quadratic=True, nu=0.45)
    A = _cut(dom.assemble_stiffness_matrix(), free)
    B = np.zeros((dom.n_dofs, 4))
    for axis, size in enumerate((1.0, 1e-9, 1e6)):
        B[axis::3, axis] = size
    B = B[free]
    X = DirectSolver(backend).solve(A, B)
    norm = np.linalg.norm(B[:, :3], axis=0)
    residual = np.linalg.norm(A @ X - B, axis=0)[:3] / norm
    assert residual.max() > 1e-6, "the second check is not reached"
    reference = _refined_solution(A, B[:, :3] / norm) * norm
    error = np.linalg.norm(X[:, :3] - reference, axis=0) / np.linalg.norm(reference, axis=0)
    assert error.max() <= 1e-4, f"errors {error}, residuals {residual}"  # the documented limit of the correction
    np.testing.assert_array_equal(X[:, 3], 0.0)


def test_too_slender_soft_column_is_refused(backend: str) -> None:
    """Documented limit: 1×1×20 mm, lateral load. The correction is 1e-3 and more, as for singular systems."""
    dom, free = _bonded_bar(BRAIN, ALUMINIUM, (2, 2, 20), (1.0, 1.0, 20.0), quadratic=True, nu=0.45)
    f = np.zeros(dom.n_dofs)
    f[0::3] = 1.0
    with pytest.raises(np.linalg.LinAlgError, match="badly conditioned"):
        DirectSolver(backend).solve(_cut(dom.assemble_stiffness_matrix(), free), f[free])


# ----------------------------------------------------------- known solutions


def _laplace(n: int, shift: float = 0.0) -> spsp.csr_matrix:
    """tridiag(−1, 2 − shift, −1): eigenvalues 2 − 2 cos(kπ/(n+1)) − shift."""
    e = np.ones(n - 1)
    return spsp.diags([-e, np.full(n, 2.0 - shift), -e], [-1, 0, 1], format="csr")


def test_hand_solved_and_trivial_systems(backend: str) -> None:
    solver = DirectSolver(backend)
    np.testing.assert_allclose(solver.solve(spsp.csr_matrix([[-4.0]]), np.array([2.0])), [-0.5], rtol=1e-15)
    # Indefinite, no diagonal entry stored at all: needs a 2x2 pivot (or row exchange).
    swap = spsp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    np.testing.assert_allclose(solver.solve(swap, np.array([3.0, 5.0])), [5.0, 3.0], rtol=1e-15)
    # [[2,1],[1,-1]] x = (4,-1): x = (1, 2).
    np.testing.assert_allclose(
        solver.solve(spsp.coo_matrix(np.array([[2.0, 1.0], [1.0, -1.0]])), np.array([4.0, -1.0])), [1.0, 2.0]
    )
    zero = solver.solve(_laplace(5), np.zeros(5))
    np.testing.assert_array_equal(zero, np.zeros(5))
    np.testing.assert_array_equal(solver.solve(_laplace(5), np.zeros((5, 2))), np.zeros((5, 2)))


@pytest.mark.parametrize("case", ["definite", "shifted", "saddle_point", "fem_between_eigenfrequencies"])
def test_prescribed_solution_one_and_many_columns(case: str, backend: str) -> None:
    if case == "saddle_point":  # [[K, Bᵀ], [B, 0]]: 200 positive and 40 negative eigenvalues
        B = spsp.random(40, 200, 0.1, random_state=2) + spsp.eye(40, 200)
        A = spsp.bmat([[_laplace(200), B.T], [B, None]]).tocsr()
    elif case == "fem_between_eigenfrequencies":  # K − ω² M between two eigenvalues
        import scipy.linalg

        K, M = _system("static").toarray(), _system("mass").toarray()
        w = scipy.linalg.eigh(K, M, eigvals_only=True)
        k = 10 + int(np.argmax(np.diff(w[10:40]) / w[10:39]))
        A = spsp.csr_matrix(_system("static") - 0.5 * (w[k] + w[k + 1]) * _system("mass"))
    else:
        A = _laplace(200, {"definite": 0.0, "shifted": 0.5}[case])
    if case != "definite":
        w = np.linalg.eigvalsh(A.toarray())
        assert w[0] < 0.0 < w[-1]
        assert np.abs(w).max() / np.abs(w).min() < 1e7
    X = np.random.default_rng(1).normal(size=(A.shape[0], 4)) * np.array([1.0, 1e-9, 1e6, 0.0])  # last column: b = 0
    B = A @ X
    solver = DirectSolver(backend)
    many = solver.solve(A, B)
    assert many.shape == X.shape
    for j in range(3):
        assert np.linalg.norm(many[:, j] - X[:, j]) <= 1e-9 * np.linalg.norm(X[:, j])
    np.testing.assert_array_equal(many[:, 3], 0.0)
    assert np.linalg.norm(solver.solve(A, B[:, 0]) - X[:, 0]) <= 1e-9 * np.linalg.norm(X[:, 0])
    assert solver.solve(A, B[:, :1]).shape == (A.shape[0], 1)
    np.testing.assert_allclose(solver.solve(A, np.asfortranarray(B)), many, rtol=1e-9, atol=1e-20)


def test_zero_diagonal_is_refused_by_pardiso_and_solved_by_superlu(backend: str) -> None:
    """Documented limit (docs/06, section 1.4): tridiag(−1, 0, −1) is regular, eigenvalues −2 cos(kπ/201), cond 128."""
    A = _laplace(200, 2.0)
    x = np.random.default_rng(1).normal(size=200)
    if backend == "pardiso":
        with pytest.raises(np.linalg.LinAlgError, match="pivot"):
            DirectSolver(backend).solve(A, A @ x)
    else:
        np.testing.assert_allclose(DirectSolver(backend).solve(A, A @ x), x, rtol=0, atol=1e-12)


# ---------------------------------------------- singular and invalid systems


def _loose_pair() -> tuple[spsp.csr_matrix, np.ndarray]:
    A = spsp.block_diag([_laplace(30), 7.0 * np.array([[1.0, -1.0], [-1.0, 1.0]]), _laplace(30)]).tocsr()
    return A, np.ones(62)  # the pair carries a net load of 2


def _unsupported(cells: tuple[int, int, int]) -> tuple[spsp.csr_matrix, np.ndarray]:
    dom = neohookean_block(cells, size=(10.0, 10.0, 10.0), E=BRAIN, nu=0.45, rho=1040e-6)
    gravity = np.tile([0.0, 0.0, -9810.0], dom.mesh.n_nodes)
    return dom.assemble_stiffness_matrix(), dom.assemble_mass_matrix() @ gravity


def _empty_row() -> tuple[spsp.csr_matrix, np.ndarray]:
    return spsp.block_diag([_laplace(4), np.zeros((1, 1)), _laplace(4)]).tocsr(), np.ones(9)


SINGULAR = {
    "loose_pair": _loose_pair,
    "unsupported_coarse": lambda: _unsupported((3, 3, 3)),
    "unsupported_fine": lambda: _unsupported((8, 8, 8)),
    "unsupported_flat": lambda: _unsupported((7, 5, 2)),
    "zero_matrix": lambda: (spsp.csr_matrix((6, 6)), np.ones(6)),
    "empty_row": _empty_row,
}


@pytest.mark.parametrize("case", SINGULAR)
def test_singular_system_raises_and_solver_stays_usable(case: str, backend: str) -> None:
    A, b = SINGULAR[case]()
    solver = DirectSolver(backend)
    with pytest.raises(np.linalg.LinAlgError):
        solver.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError):
        solver.factorize(A).solve(b)
    x = np.linspace(1.0, 2.0, 50)
    np.testing.assert_allclose(solver.solve(_laplace(50), _laplace(50) @ x), x, rtol=1e-10)


def test_many_small_singular_systems_raise(backend: str) -> None:
    """Free bodies and bodies held in x and y only: small systems are the hardest for the correction limit.

    The random loads have a part along the rigid motions, so no x solves A x = b.
    """
    rng, solver, accepted = np.random.default_rng(11), DirectSolver(backend), []
    for cells in np.ndindex(3, 3, 3):
        cells = tuple(c + 1 for c in cells)
        for materials in ((BRAIN, BRAIN), (BRAIN, ALUMINIUM), (ALUMINIUM, BRAIN)):
            if materials[0] != materials[1] and cells[2] != 2:
                continue  # two layers only where the interface lies between elements
            if materials[0] == materials[1]:
                dom = neohookean_block(cells, size=(3.0, 3.0, 3.0), E=BRAIN, nu=0.45)
            else:
                dom, _ = _bonded_bar(*materials, cells, (3.0, 3.0, 3.0), quadratic=False, nu=0.45)
            K = dom.assemble_stiffness_matrix().tocsr()
            top, _ = top_bottom(dom.mesh.nodes)
            sliding = np.setdiff1d(np.arange(dom.n_dofs), np.concatenate([3 * top, 3 * top + 1]))
            for A in (K, K[sliding][:, sliding]):
                for b in rng.normal(size=(4, A.shape[0])):
                    try:
                        solver.solve(A, b)
                        accepted.append((cells, materials, A.shape[0]))
                    except np.linalg.LinAlgError:
                        pass
    assert not accepted


def test_one_bad_column_is_not_hidden_by_good_ones(backend: str) -> None:
    """A held body beside a free one that passes the pivot check. The good columns load only the held body."""
    dom, _ = _bonded_bar(BRAIN, ALUMINIUM, (4, 4, 4), (3.0, 3.0, 3.0), quadratic=False, nu=0.3)
    held = _system("static")
    A = spsp.block_diag([held, dom.assemble_stiffness_matrix()]).tocsr()
    good, bad = np.zeros(A.shape[0]), np.zeros(A.shape[0])
    good[: held.shape[0]] = 1e12
    bad[held.shape[0] + 2 :: 3] = 1e-15  # net force on the free body
    factorization = DirectSolver(backend).factorize(A)
    assert np.all(np.isfinite(factorization.solve(np.column_stack([good, good]))))
    for columns in ([bad], [good, good, bad], [bad, good, good]):
        with pytest.raises(np.linalg.LinAlgError):
            factorization.solve(np.column_stack(columns))


@needs_pardiso
@pytest.mark.parametrize("part", ["pair", "block"])
def test_pardiso_finds_a_loose_part_under_balanced_loads(part: str) -> None:
    """A x = b has solutions, so x passes the residual check; only the pivots show the loose part."""
    if part == "pair":
        loose = spsp.csr_matrix(7.0 * np.array([[1.0, -1.0], [-1.0, 1.0]]))
        load = np.array([1.0, -1.0])
    else:
        dom = neohookean_block((3, 3, 3), size=(10.0, 10.0, 10.0), E=BRAIN, nu=0.45)
        loose, X = dom.assemble_stiffness_matrix(), dom.mesh.nodes
        load = np.zeros(dom.n_dofs)
        load[0::3] = X[:, 0] - X[:, 0].mean()  # stretching: no net force, and no moment by symmetry of the grid
        assert np.abs(np.cross(X, load.reshape(-1, 3)).sum(axis=0)).max() < 1e-9 * np.abs(load).sum() * 10.0
    held = _system("static")
    A = spsp.block_diag([held, loose]).tocsr()
    b = np.concatenate([np.ones(held.shape[0]), load])
    solver = DirectSolver("pardiso")
    with pytest.raises(np.linalg.LinAlgError, match="pivot"):
        solver.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError, match="pivot"):
        solver.factorize(A)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_raises(bad: float, backend: str) -> None:
    A = _laplace(6)
    solver = DirectSolver(backend)
    b = np.ones(6)
    b[2] = bad
    with pytest.raises(np.linalg.LinAlgError):
        solver.solve(A, b)
    with pytest.raises(np.linalg.LinAlgError):
        solver.factorize(A).solve(b)
    for row, col in ((3, 3), (4, 1)):  # on the diagonal and in the lower triangle, which PARDISO never sees
        broken = A.tolil()
        broken[row, col] = bad
        with pytest.raises(np.linalg.LinAlgError):
            solver.solve(broken.tocsr(), np.ones(6))


@pytest.mark.parametrize("row,col", [(9, 8), (8, 9), (15, 2)], ids=["lower_value", "upper_value", "lower_pattern"])
def test_unsymmetric_matrix_raises(row: int, col: int, backend: str) -> None:
    A = _laplace(20).tolil()
    A[row, col] += 1e-8  # max|A| = 2: relative 5e-9, above the limit 1e-10
    for method in (lambda s, M: s.solve(M, np.ones(20)), lambda s, M: s.factorize(M)):
        with pytest.raises(np.linalg.LinAlgError, match="symmetric"):
            method(DirectSolver(backend), A.tocsr())
    A[row, col] += 1e-11 - 1e-8  # roundoff of an assembly (relative 5e-12) is accepted
    assert np.all(np.isfinite(DirectSolver(backend).solve(A.tocsr(), np.ones(20))))


def test_wrong_shapes_raise(backend: str) -> None:
    solver = DirectSolver(backend)
    with pytest.raises(ValueError):
        solver.solve(spsp.csr_matrix(np.ones((3, 4))), np.ones(3))
    with pytest.raises(ValueError):
        solver.solve(_laplace(4), np.ones(5))
    with pytest.raises(ValueError):
        DirectSolver("umfpack")


# ------------------------------------------------------- kept factorizations


def test_factorizations_are_independent(backend: str) -> None:
    rng = np.random.default_rng(4)
    solver = DirectSolver(backend)
    A1, A2, A3 = _system("static").copy(), _system("mass"), _laplace(77)
    x1, x2, x3 = (rng.normal(size=(A.shape[0], 5)) for A in (A1, A2, A3))
    B1, B2, B3 = A1 @ x1, A2 @ x2, A3 @ x3

    def check(factorization, B: np.ndarray, x: np.ndarray, j: int) -> None:  # noqa: ANN001
        b = B[:, j].copy()
        got = factorization.solve(b)
        assert np.linalg.norm(got - x[:, j]) <= 1e-9 * np.linalg.norm(x[:, j])
        np.testing.assert_array_equal(b, B[:, j])  # b is not overwritten

    f1 = solver.factorize(A1)
    A1.data *= 3.0  # a later change to A must not matter
    f2 = solver.factorize(A2)
    for j in range(5):
        check(f1, B1, x1, j)
        np.testing.assert_allclose(solver.solve(A3, B3[:, j]), x3[:, j], rtol=1e-8, atol=1e-10)
        check(f2, B2, x2, j)
    with pytest.raises(np.linalg.LinAlgError):
        solver.solve(spsp.csr_matrix((6, 6)), np.ones(6))
    del f2, solver  # releasing one handle must not touch the other
    gc.collect()
    check(f1, B1, x1, 0)


def test_input_is_not_modified(backend: str) -> None:
    A = spsp.csr_matrix(
        (np.array([1.0, 3.0, 1.0, 2.0]), np.array([1, 0, 0, 1]), np.array([0, 2, 4])), shape=(2, 2)
    )  # [[3,1],[1,2]] with unsorted columns in row 0
    before = (A.data.copy(), A.indices.copy(), A.indptr.copy())
    np.testing.assert_allclose(DirectSolver(backend).solve(A, np.array([5.0, 5.0])), [1.0, 2.0], rtol=1e-14)
    for new, old in zip((A.data, A.indices, A.indptr), before, strict=True):
        np.testing.assert_array_equal(new, old)


def test_copy_and_pickle_are_refused(backend: str) -> None:
    solver = DirectSolver(backend)
    solver.solve(_laplace(5), np.ones(5))
    for thing in (solver, solver.factorize(_laplace(5))):
        for operation in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                operation(thing)


# -------------------------------------------------------------------- memory


_MEMORY_SCRIPT = """
import gc, os, sys
import numpy as np, scipy.sparse as sp
from psierra.solver import DirectSolver
backend, m = sys.argv[1], 16
T, I = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m)), sp.identity(m)
A = (sp.kron(sp.kron(T, I), I) + sp.kron(sp.kron(I, T), I) + sp.kron(sp.kron(I, I), T)).tocsr()  # n = 4096
b = np.ones(m**3)

def resident():
    return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

def create_and_drop(count):
    for k in range(count):
        DirectSolver(backend).solve(A, b) if k % 2 else DirectSolver(backend).factorize(A).solve(b)
    gc.collect()

create_and_drop(6)  # buffers that the library keeps once
start = resident()
alive = [DirectSolver(backend).factorize(A) for _ in range(5)]
five = resident() - start
alive.clear()
create_and_drop(4)
start = resident()
create_and_drop(100)
print(five, resident() - start)
"""


def _run_script(source: str, tmp_path: Path, argument: str, **variables: str) -> str:
    """Output of a script in a new Python process that imports the same ``psierra``."""
    script = tmp_path / "script.py"
    script.write_text(source)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **variables}
    run = subprocess.run([sys.executable, str(script), argument], env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.mark.skipif(not Path("/proc/self/statm").exists(), reason="needs /proc")
def test_released_factorizations_return_their_memory(backend: str, tmp_path: Path) -> None:
    """In a new process: the heap left by other tests would hide the size of a factorization."""
    five, growth = map(int, _run_script(_MEMORY_SCRIPT, tmp_path, backend, MKL_NUM_THREADS="1").split())
    assert five > 5e6, "the matrix is too small for this measurement"
    assert growth < five, f"100 released factorizations grew the process by {growth / 1e6:.0f} MB"


# ----------------------------------------------------- backends and fallback


def test_auto_is_pardiso_here() -> None:
    if not PARDISO_PLATFORM:
        pytest.skip("only for Linux x86-64")
    assert DirectSolver().backend == "pardiso"
    assert DirectSolver("superlu").backend == "superlu"


def test_factorize_chooses_the_backend_by_size(monkeypatch) -> None:  # noqa: ANN001
    """docs/06, section 1.4: "auto" keeps small factorizations (n < 2000) in SuperLU, explicit choices are honoured."""
    superlu_sizes = []
    original = spspla.splu

    def recorded(A, *args: object, **kwargs: object):  # noqa: ANN001, ANN202
        superlu_sizes.append(A.shape[0])
        return original(A, *args, **kwargs)

    monkeypatch.setattr(spspla, "splu", recorded)
    large = DirectSolver().backend  # "superlu" where PARDISO is not available
    explicit = ["superlu"] + (["pardiso"] if large == "pardiso" else [])
    for n in (1, 1999, 2000, 2001):
        A, x = _laplace(n, shift=-1.0), np.linspace(1.0, 2.0, n)
        for choice in ("auto", *explicit):
            expected = choice if choice != "auto" else ("superlu" if n < 2000 else large)
            superlu_sizes.clear()
            solver = DirectSolver(choice)
            factorization = solver.factorize(A)
            assert factorization.backend == expected, (n, choice)
            assert superlu_sizes == ([n] if expected == "superlu" else []), (n, choice)
            np.testing.assert_allclose(factorization.solve(A @ x), x, rtol=1e-12)
            superlu_sizes.clear()
            np.testing.assert_allclose(solver.solve(A, A @ x), x, rtol=1e-12)
            one_shot = large if choice == "auto" else choice
            assert superlu_sizes == ([n] if one_shot == "superlu" else []), (n, choice)
            assert solver.backend == one_shot


_FALLBACK_SCRIPT = """
import sys, warnings
if sys.argv[1] == "missing package":
    sys.modules["pypardiso"] = None  # import raises ImportError
import numpy as np, scipy.sparse as sp
from psierra.solver import DirectSolver
A, b = sp.csr_matrix(np.array([[2.0, 1.0], [1.0, -1.0]])), np.array([4.0, -1.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    DirectSolver("superlu")
    assert not caught, "an explicit choice of SuperLU must not warn"
    solvers = [DirectSolver() for _ in range(3)]
    for s in solvers:
        assert s.backend == "superlu"
        assert np.allclose(s.solve(A, b), [1.0, 2.0], rtol=1e-14)
        assert np.allclose(s.factorize(A).solve(b), [1.0, 2.0], rtol=1e-14)
    assert [w.category for w in caught] == [RuntimeWarning], [str(w.message) for w in caught]
    assert "slower" in str(caught[0].message)
try:
    DirectSolver("pardiso")
except ImportError:
    print("fallback ok")
"""


@pytest.mark.parametrize("cause", ["missing package", "library does not load"])
def test_fallback_when_pardiso_is_unavailable(cause: str, tmp_path: Path) -> None:
    """In a new process, because availability is decided once per process."""
    variables = {}
    if cause == "library does not load":
        broken = tmp_path / "libmkl_rt.so"
        broken.write_text("not a library")
        variables["PYPARDISO_MKL_RT"] = str(broken)
    assert "fallback ok" in _run_script(_FALLBACK_SCRIPT, tmp_path, cause, **variables)


@needs_pardiso
@pytest.mark.parametrize("case", ["loose_pair", "unsupported_coarse"])
def test_pardiso_failure_never_calls_superlu(case: str, monkeypatch) -> None:  # noqa: ANN001
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("SuperLU was called after PARDISO failed")

    for name in ("splu", "spsolve", "factorized", "spilu"):
        monkeypatch.setattr(spspla, name, forbidden)
    A, b = SINGULAR[case]()
    with pytest.raises(np.linalg.LinAlgError):
        DirectSolver("auto").solve(A, b)


@needs_pardiso
@pytest.mark.parametrize("code,expected", [(-2, MemoryError), (-4, np.linalg.LinAlgError), (-1, np.linalg.LinAlgError)])
def test_pardiso_error_codes_are_converted(code: int, expected: type, monkeypatch) -> None:  # noqa: ANN001
    """MKL documentation: −1 input inconsistent, −2 not enough memory, −4 zero pivot."""
    from pypardiso.pardiso_wrapper import PyPardisoError, PyPardisoSolver

    solver = DirectSolver("pardiso")
    original = PyPardisoSolver._call_pardiso  # noqa: SLF001

    def failing(self, A, b):  # noqa: ANN001, ANN202
        if self.phase in (12, 13, 22, 23):
            raise PyPardisoError(code)
        return original(self, A, b)

    monkeypatch.setattr(PyPardisoSolver, "_call_pardiso", failing)
    with pytest.raises(expected):
        solver.solve(_laplace(10), np.ones(10))
    with pytest.raises(expected):
        solver.factorize(_laplace(10))


# ------------------------------------------------------------ linear statics


def test_linear_static_without_supports_raises(backend: str) -> None:
    mat = Hookean(iso(BRAIN, 0.45, 1040e-6))
    dom = SolidDomain(block_mesh((3, 3, 3), (10.0, 10.0, 10.0)), mat, Tet4Linear(mat))
    f = dom.assemble_mass_matrix() @ np.tile([0.0, 0.0, -9810.0], dom.mesh.n_nodes)
    with pytest.raises(np.linalg.LinAlgError):
        LinearStaticAnalysis(dom, DirectSolver(backend)).solve(DirichletManager(dom.n_dofs), f, verbose=False)


# --------------------------------------------------------------------- speed


def _best_time(function, repeats: int) -> float:  # noqa: ANN001
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


@needs_pardiso
@pytest.mark.timing
def test_speed_against_spsolve() -> None:
    def block(cells: tuple[int, int, int]) -> tuple[spsp.csc_matrix, np.ndarray]:
        dom = neohookean_block(cells, E=BRAIN, nu=0.45)
        A = _cut(dom.assemble_stiffness_matrix(), _free_dofs(dom.mesh.nodes, dom.n_dofs))
        return A, np.ones(A.shape[0])

    solver = DirectSolver("pardiso")
    A, b = block((5, 5, 5))
    assert 500 < A.shape[0] < 700
    solver.solve(A, b)
    small = _best_time(lambda: solver.solve(A, b), 20), _best_time(lambda: spspla.spsolve(A, b), 20)
    A, b = block((18, 18, 18))
    assert 18_000 < A.shape[0] < 22_000
    large = _best_time(lambda: solver.solve(A, b), 2), _best_time(lambda: spspla.spsolve(A, b), 1)
    print(f"\n600 DOFs: {small[0]:.2e} s vs {small[1]:.2e} s; 20 000 DOFs: {large[0]:.2f} s vs {large[1]:.2f} s")
    assert small[0] <= 2.0 * small[1]
    assert 5.0 * large[0] <= large[1]
