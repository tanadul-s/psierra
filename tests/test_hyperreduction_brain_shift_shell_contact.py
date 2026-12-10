"""
Tests for Hyper-Reduced Brain Shift with Coupled Solid-Shell Meninges & Dual Contact.
======================================================================================
Validates:
1. Coupled Solid-Shell Domain (Tet4 + Shell3) ECSW Virtual Work Conservation:
   sum_{e=1}^{N_e} A[:, e] == b to machine precision.
2. ECSW Cubature Optimization:
   Selects a compact Reduced Integration Domain (RID) with strictly positive weights w_e > 0
   retaining both 3D solid continuum and 2D surface shell elements.
3. Strict Tangent Stiffness Symmetry:
   ||K_r - K_r^T||_F == 0.0 preserved identically across nonlinear evaluation states.
4. Two-obstacle penalty contact (``ReducedObstacleContact``, contract §3.5) on the coupled
   solid-shell model equals the Galerkin projection of the full-order ``ObstacleContact``
   (translational DOFs of the solid surface; shell rotation DOFs carry no contact force).
5. Dynamic relaxation with reduced penalty contact reaches the static equilibrium
   f_int,r(u_r) = f_ext,r + f_c,r(u_r).

Deleted with the removed ``HyperReducedRigidContact`` (Uzawa / CollisionDetector API):
the generalised-α dynamic smoke test (only asserted finiteness and a wall-clock rate) and
the obstacle on/off toggling test (it mutated ``CollisionDetector._obstacles`` and read
multiplier telemetry, neither of which exists any more; pose changes of shared obstacles are
covered in ``test_hyperreduction_reduced_contact.py``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import Shell3Corotational, Tet4TotalLagrangian
from psierra.hyperreduction.contact import ReducedObstacleContact
from psierra.hyperreduction.dynamic_relaxation import HyperReducedDynamicRelaxationSolver
from psierra.hyperreduction.ecsw import (
    ECSWOptimizer,
    ECSWTrainingMatrix,
    ReducedIntegrationDomain,
)
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.reduction.basis import PODBasis


@pytest.fixture(scope="module")
def coupled_test_domain() -> tuple[CoupledSolidShellDomain, VolumetricMesh]:
    """Sets up a lightweight coupled solid-shell domain for unit testing."""
    mesh_path = Path("data/beam1/mesh/beam1.vtk")
    if not mesh_path.exists():
        mesh_path = Path("psierra") / mesh_path
    assert mesh_path.exists(), f"Mesh not found: {mesh_path}"

    mesh = VolumetricMesh(mesh_path)

    # 3D Solid Core
    params_solid = IsotropicElasticParameters()
    params_solid.set_from_youngs_poisson(
        youngs_modulus=100.0,
        poissons_ratio=0.30,
        mass_density=1.0e-6,
    )
    mat_solid = NeoHookean(params_solid)
    elem_solid = Tet4TotalLagrangian(mat_solid)
    solid_domain = SolidDomain(mesh, mat_solid, elem_solid)

    # 2D Surface Shell Skin (Meninges membrane)
    params_shell = IsotropicElasticParameters()
    params_shell.set_from_youngs_poisson(
        youngs_modulus=500.0,
        poissons_ratio=0.30,
        mass_density=1.0e-6,
    )
    mat_shell = NeoHookean(params_shell)
    elem_shell = Shell3Corotational(mat_shell, thickness=0.5)
    shell_domain = ShellDomain(mesh.surface, mat_shell, elem_shell)

    coupled_domain = CoupledSolidShellDomain(solid_domain, shell_domain)
    return coupled_domain, mesh


def test_coupled_ecsw_training_matrix_conservation(coupled_test_domain):
    """Verifies exact elemental virtual work conservation on CoupledSolidShellDomain."""
    coupled_dom, mesh = coupled_test_domain
    n_dofs = coupled_dom.n_dofs
    r = 4

    np.random.seed(42)
    # Generate mock displacement snapshots
    snapshots = [np.random.randn(n_dofs) * 0.02 for _ in range(3)]
    snap_mat = np.column_stack(snapshots)

    # Orthonormal basis
    q, _ = np.linalg.qr(np.column_stack([snap_mat, np.random.randn(n_dofs, r - len(snapshots))]))
    basis = PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=1.0)

    A, b = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots, include_stiffness=True)

    # Check conservation: sum_{e=1}^{N_e} A[:, e] == b
    sum_A = A.sum(axis=1)
    conservation_error = float(np.linalg.norm(sum_A - b))
    assert conservation_error < 1e-12, f"Virtual work conservation violated: {conservation_error:.2e}"
    assert A.shape[1] == mesh.n_elements + mesh.surface.n_elements

    # normalize_snapshots: every snapshot's target has unit norm, its rows are otherwise unchanged
    A, b = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots)
    A_n, b_n = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots, normalize_snapshots=True)
    norms = np.linalg.norm(b.reshape(-1, r), axis=1)
    np.testing.assert_allclose(np.linalg.norm(b_n.reshape(-1, r), axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(A_n * np.repeat(norms, r)[:, None], A, rtol=1e-12, atol=1e-14 * np.abs(A).max())


def test_coupled_ecsw_optimizer_and_rid(coupled_test_domain):
    """Verifies that ECSWOptimizer produces a valid RID with positive weights."""
    coupled_dom, mesh = coupled_test_domain
    n_dofs = coupled_dom.n_dofs
    r = 3

    np.random.seed(123)
    snapshots = [np.random.randn(n_dofs) * 0.01 for _ in range(4)]
    q, _ = np.linalg.qr(np.column_stack(snapshots)[:, :r])
    basis = PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=1.0)

    A, b = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots, include_stiffness=False)
    optimizer = ECSWOptimizer(tolerance=0.05, max_elements=20)
    rid = optimizer.optimize(A, b)

    assert rid.n_selected > 0
    assert rid.n_selected <= 20
    assert np.all(rid.weights > 0.0)
    assert rid.relative_error <= 0.05
    assert rid.n_total_elements == mesh.n_elements + mesh.surface.n_elements


def test_coupled_hyperreduced_model_symmetry(coupled_test_domain):
    """Verifies that HyperReducedECSWModel preserves exact tangent stiffness symmetry."""
    coupled_dom, mesh = coupled_test_domain
    n_dofs = coupled_dom.n_dofs
    r = 4

    np.random.seed(99)
    snapshots = [np.random.randn(n_dofs) * 0.02 for _ in range(3)]
    q, _ = np.linalg.qr(np.column_stack([np.column_stack(snapshots), np.random.randn(n_dofs, 1)]))
    basis = PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=1.0)

    A, b = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots, include_stiffness=True)
    rid = ECSWOptimizer(tolerance=0.03, max_elements=15).optimize(A, b)

    model = HyperReducedECSWModel(coupled_dom, basis, rid)

    # Evaluate at multiple reduced displacement states
    test_states = [
        np.zeros(r),
        np.array([0.05, -0.03, 0.02, -0.01]),
        np.array([-0.08, 0.04, -0.02, 0.05]),
    ]

    for u_r in test_states:
        f_r, K_r = model.compute_forces_and_stiffness(u_r)
        assert f_r.shape == (r,)
        assert K_r.shape == (r, r)
        symmetry_error = float(np.linalg.norm(K_r - K_r.T, ord="fro"))
        assert symmetry_error == 0.0, f"Tangent stiffness symmetry violated: {symmetry_error}"


def _coupled_obstacle_contact(coupled_dom, obstacles) -> ObstacleContact:  # noqa: ANN001
    """Penalty contact on the solid boundary; solid translations are the first 3·N_solid DOFs."""
    surf = ContactSurface.from_domain(coupled_dom.solid_domain)
    return ObstacleContact(surf, obstacles, youngs_modulus=100.0, n_dofs=coupled_dom.n_dofs, potential="penalty")


def test_coupled_dual_obstacle_contact(coupled_test_domain):
    """Floor plane + spherical indenter on the coupled model: f_r, K_r equal Φᵀ(−∇E), ΦᵀHΦ of the
    full-order contact at x = X + u_solid; K_r symmetric PSD; rotation rows of Φ do not contribute."""
    coupled_dom, mesh = coupled_test_domain
    n_dofs = coupled_dom.n_dofs
    r = 3

    rng = np.random.default_rng(77)
    q, _ = np.linalg.qr(rng.standard_normal((n_dofs, r)))
    basis = PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=1.0)
    n_el = mesh.n_elements + mesh.surface.n_elements
    model = HyperReducedECSWModel(coupled_dom, basis, ReducedIntegrationDomain(np.array([0]), np.ones(1), n_el, 0.0))

    # Beam: x, y in [-60, 60], z in [0..200] (approximately); both obstacles penetrate it.
    floor = PlaneObstacle([0.0, -58.0, 0.0], [0.0, 1.0, 0.0])
    indenter = SphereObstacle([0.0, 60.0 + 15.0 - 3.0, 100.0], 15.0)
    oc = _coupled_obstacle_contact(coupled_dom, [floor, indenter])
    contact = ReducedObstacleContact(model, oc)

    u_r = q.T @ (0.3 * rng.standard_normal(n_dofs))
    f_r_c, K_r_c = contact.compute_reduced_forces_and_stiffness(u_r)

    u = model.reconstruct_displacement(u_r)
    n_solid = mesh.n_nodes
    x = mesh.nodes + u[: 3 * n_solid].reshape(-1, 3)
    oc.update_candidates(x)
    g = oc.compute_gradient(x)
    H = oc.compute_hessian(x).toarray()
    assert oc.compute_diagnostics(x).n_active > 0
    assert np.all(g[3 * n_solid :] == 0.0)  # no contact force on shell rotations
    np.testing.assert_allclose(f_r_c, -q.T @ g, rtol=1e-12, atol=1e-12 * np.abs(q.T @ g).max())
    np.testing.assert_allclose(K_r_c, q.T @ H @ q, rtol=1e-12, atol=1e-12 * np.abs(K_r_c).max())
    assert np.array_equal(K_r_c, K_r_c.T)
    assert np.linalg.eigvalsh(K_r_c).min() >= -1e-12 * np.abs(K_r_c).max()


def test_coupled_hyperreduced_dynamic_relaxation_solver(coupled_test_domain):
    """Verifies HyperReducedDynamicRelaxationSolver explicit static equilibrium convergence."""
    coupled_dom, mesh = coupled_test_domain
    n_dofs = coupled_dom.n_dofs
    r = 3

    np.random.seed(66)
    snapshots = [np.random.randn(n_dofs) * 0.01 for _ in range(3)]
    q, _ = np.linalg.qr(np.column_stack(snapshots))
    basis = PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=1.0)

    A, b = ECSWTrainingMatrix.build(coupled_dom, basis, snapshots)
    rid = ECSWOptimizer(tolerance=0.05, max_elements=10).optimize(A, b)
    model = HyperReducedECSWModel(coupled_dom, basis, rid)

    # 1. Kinetic Damping Relaxation without contact
    dr_solver = HyperReducedDynamicRelaxationSolver(
        model=model,
        damping_type="kinetic",
        dt=1.0,
        tol=1e-4,
        max_steps=150,
    )

    f_ext_r = np.array([5.0, -2.5, 1.0])
    u_r_eq = dr_solver.relax(f_ext_r)
    assert dr_solver.converged
    assert dr_solver.kinetic_peaks > 0
    assert np.all(np.isfinite(u_r_eq))

    # Verify residual at equilibrium
    f_int, _ = model.compute_forces_and_stiffness(u_r_eq)
    res_err = float(np.linalg.norm(f_ext_r - f_int) / np.linalg.norm(f_ext_r))
    assert res_err <= 1e-4

    # 2. Dynamic Relaxation with reduced penalty obstacle contact
    obs = PlaneObstacle([0.0, -58.0, 0.0], [0.0, 1.0, 0.0])  # 2 mm into the beam face y = -60
    contact = ReducedObstacleContact(model, _coupled_obstacle_contact(coupled_dom, [obs]))
    dr_contact_solver = HyperReducedDynamicRelaxationSolver(
        model=model,
        contact=contact,
        damping_type="kinetic",
        dt=1.0,
        tol=1e-6,
        max_steps=5000,
    )

    f_load = np.array([0.0, -10.0, 0.0])
    u_r_contact = dr_contact_solver.relax(f_load)
    assert dr_contact_solver.converged
    f_int, _ = model.compute_forces_and_stiffness(u_r_contact)
    f_c, _ = contact.compute_reduced_forces_and_stiffness(u_r_contact)
    assert np.linalg.norm(f_c) > 0.0, "the plane must be in contact at equilibrium"
    res = float(np.linalg.norm(f_load + f_c - f_int) / np.linalg.norm(f_load))
    assert res <= 1e-6
    stats = dr_contact_solver.get_stats()
    print(f"hyper-reduced DR with contact: {stats.effective_hz:.0f} Hz, not asserted")
