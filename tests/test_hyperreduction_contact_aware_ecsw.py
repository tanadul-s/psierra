"""Contact-aware ECSW machinery with physical contact training data (contract §3.5).

Ported from the ``HyperReducedRigidContact`` era. Changes:

* Contact training data are full-order penalty contact solves (rigid sphere probe
  indenting a clamped block at three positions): the contact forces are
  f_c = −∇E_c at converged states, i.e. distributed physical contact tractions,
  not fabricated single-node point forces (contract §3.5).
* The training-matrix test checks the targets against independently assembled
  full-order quantities (Φᵀ f_int from ``SolidDomain.assemble_internal_force_vector``,
  Φᵀ f_c from ``ObstacleContact``), and the equilibrium identity
  b_vol = b_contact / α_c that converged snapshots must satisfy.
* Deleted: the dynamic smoke test (only asserted finiteness and a wall-clock rate)
  and the Uzawa/augmented-Lagrangian contact usage.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as spsp

sys.path.insert(0, str(Path(__file__).parent))
from _contact_solver_helpers import neohookean_block  # noqa: E402

from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis  # noqa: E402
from psierra.boundary.dirichlet import DirichletManager  # noqa: E402
from psierra.contact.model import ObstacleContact  # noqa: E402
from psierra.contact.obstacle import SphereObstacle  # noqa: E402
from psierra.contact.surface import ContactSurface  # noqa: E402
from psierra.hyperreduction.contact import ReducedObstacleContact  # noqa: E402
from psierra.hyperreduction.contact_ecsw import (  # noqa: E402
    ContactAwareECSWOptimizer,
    ContactAwareECSWTrainingMatrix,
    ContactAwareHyperReducedModel,
    ContactAwareReducedIntegrationDomain,
)
from psierra.reduction.basis import EnrichedPODBasis  # noqa: E402

PROBES = ((0.35, 0.5), (0.5, 0.5), (0.65, 0.45))
R_PROBE, DELTA = 0.3, 0.04


@pytest.fixture(scope="module")
def probe_training() -> SimpleNamespace:
    """Block 1×1×0.5 (Tet4 TL NeoHookean, E = 1e3), bottom clamped; sphere R = 0.3 pressed
    0.04 into the top at three positions; penalty contact, full-order Newton to 1e-10."""
    dom = neohookean_block((4, 4, 2), size=(1.0, 1.0, 0.5))
    X = dom.mesh.nodes
    bot = np.flatnonzero(np.isclose(X[:, 2], 0.0))
    top = np.flatnonzero(np.isclose(X[:, 2], 0.5))
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1, 3 * bot + 2]), 0.0)
    sphere = SphereObstacle([0.0, 0.0, 0.5 + R_PROBE], R_PROBE)
    oc = ObstacleContact(
        ContactSurface.from_domain(dom), [sphere], youngs_modulus=1e3, n_dofs=dom.n_dofs, potential="penalty"
    )
    U, Fc = [], []
    for p in PROBES:
        sphere.set_pose([p[0], p[1], -DELTA])
        dom.update_state(u=np.zeros(dom.n_dofs))
        res = NonlinearStaticAnalysis(dom).solve(
            mgr, contact=[oc], n_steps=1, nr_iterations=60, nr_tol=1e-10, verbose=False, save_history=False
        )
        assert res.converged, res.failure_reason
        u = dom.u.copy()
        x = X + u.reshape(-1, 3)
        oc.update_candidates(x)
        U.append(u)
        Fc.append(-oc.compute_gradient(x))
    U, Fc = np.column_stack(U), np.column_stack(Fc)
    assert np.all(np.linalg.norm(Fc, axis=0) > 0.0)

    # Linear stiffness at u = 0 with Dirichlet rows/columns replaced by identity (nonsingular).
    dom.update_state(u=np.zeros(dom.n_dofs))
    K0 = dom.assemble_stiffness_matrix().tolil()
    p_dofs = mgr.prescribed_dofs
    K0[p_dofs, :] = 0.0
    K0[:, p_dofs] = 0.0
    K0[p_dofs, p_dofs] = 1.0
    return SimpleNamespace(
        dom=dom, mgr=mgr, oc=oc, sphere=sphere, U=U, Fc=Fc, K0=spsp.csr_matrix(K0), top=top, prescribed=p_dofs
    )


def _enriched(t: SimpleNamespace) -> EnrichedPODBasis:
    """All snapshot modes kept (u_k ∈ span Φ) plus the compliance modes K₀⁻¹ f_c."""
    return EnrichedPODBasis.from_snapshots_and_contact(
        bulk_snapshots=t.U,
        contact_forces=t.Fc,
        K_0=t.K0,
        energy_threshold_bulk=1.0,
        energy_threshold_contact=1.0,
    )


class TestEnrichedPODBasis:
    def test_orthonormal_partitioned_and_contains_compliance_modes(self, probe_training) -> None:  # noqa: ANN001
        t = probe_training
        basis = _enriched(t)
        Phi = basis.basis_matrix
        assert basis.n_bulk_modes == len(PROBES) and basis.n_contact_modes >= 1
        assert np.linalg.norm(Phi.T @ Phi - np.eye(basis.n_modes)) < 1e-12
        assert np.linalg.norm(basis.bulk_basis.T @ basis.contact_basis) < 1e-12
        # Every static compliance response ψ = K₀⁻¹ f_c lies in span(Φ) (no truncation requested).
        Psi = spsp.linalg.spsolve(t.K0.tocsc(), t.Fc)
        resid = Psi - Phi @ (Phi.T @ Psi)
        assert np.linalg.norm(resid, axis=0).max() <= 1e-8 * np.linalg.norm(Psi, axis=0).min()
        # Zero rows at clamped DOFs, as required by the reduced kinematics
        # (``HyperReducedECSWModel.reconstruct_displacement`` and ``ReducedObstacleContact``).
        assert np.abs(Phi[t.prescribed]).max() < 1e-12


class TestContactAwareECSWTrainingMatrix:
    def test_targets_equal_independent_full_order_projections(self, probe_training) -> None:  # noqa: ANN001
        t = probe_training
        dom = t.dom
        basis = _enriched(t)
        Phi = basis.basis_matrix
        r = basis.n_modes
        A, b, info = ContactAwareECSWTrainingMatrix.build_joint(
            domain=dom,
            basis=basis,
            snapshots=t.U,
            contact_forces=t.Fc,
            contact_nodes=t.top,
        )
        n_vol, n_con, alpha = info["n_vol_rows"], info["n_contact_rows"], info["alpha_c"]
        assert A.shape == (n_vol + n_con, dom.mesh.n_elements)
        np.testing.assert_allclose(b, A.sum(axis=1), rtol=1e-12, atol=1e-12 * np.abs(b).max())

        scale = np.abs(Phi.T @ t.Fc).max()
        for k in range(t.U.shape[1]):
            dom.update_state(u=t.U[:, k])
            f_int = dom.assemble_internal_force_vector()
            # Volumetric targets: Φᵀ f_int(u_k) assembled by the domain.
            np.testing.assert_allclose(b[k * r : (k + 1) * r], Phi.T @ f_int, rtol=0, atol=1e-10 * scale)
            # Contact targets: α_c Φᵀ f_c,k (every node with nonzero force is a top-face node).
            b_c = b[n_vol + k * r : n_vol + (k + 1) * r] / alpha
            np.testing.assert_allclose(b_c, Phi.T @ t.Fc[:, k], rtol=0, atol=1e-12 * scale)
            # Equilibrium of a converged snapshot: Φᵀ (f_int − f_c) = Φ_fᵀ r_f ≈ 0.
            assert np.linalg.norm(Phi.T @ f_int - b_c) <= 1e-8 * np.linalg.norm(b_c)
        dom.update_state(u=np.zeros(dom.n_dofs))

        # Elements without top-face nodes carry no contact virtual work.
        top = set(t.top.tolist())
        bulk = [e for e in range(dom.mesh.n_elements) if not top.intersection(dom.mesh.elements[e].tolist())]
        assert len(bulk) > 0
        assert np.all(A[n_vol : n_vol + n_con][:, bulk] == 0.0)
        assert set(info["contact_elements"].tolist()) == set(range(dom.mesh.n_elements)) - set(bulk)


class TestContactAwareECSWOptimizer:
    def test_rid_weights_clustering_and_model_consistency(self, probe_training) -> None:  # noqa: ANN001
        t = probe_training
        basis = _enriched(t)
        tol = 0.05
        A, b, info = ContactAwareECSWTrainingMatrix.build_joint(
            domain=t.dom,
            basis=basis,
            snapshots=t.U,
            contact_forces=t.Fc,
            contact_nodes=t.top,
        )
        rid = ContactAwareECSWOptimizer(
            tolerance=tol, contact_priority_weight=2.0, min_contact_elements=2, verbose=False
        ).optimize(A=A, b=b, contact_elements=info["contact_elements"])
        assert isinstance(rid, ContactAwareReducedIntegrationDomain)
        assert np.all(rid.weights > 0.0)
        assert np.linalg.norm(A[:, rid.element_indices] @ rid.weights - b) <= tol * np.linalg.norm(b) * (1 + 1e-12)
        assert rid.relative_error <= tol
        assert rid.n_contact_selected >= 2
        assert len(rid.contact_element_indices) + len(rid.bulk_element_indices) == rid.n_selected

        # The hyper-reduced internal force at a training snapshot (u_k ∈ span Φ) is exactly the
        # weighted training-matrix row block: f_r,int(Φᵀu_k) = A_vol,k w.
        model = ContactAwareHyperReducedModel(t.dom, basis, rid, dirichlet=t.mgr)
        r = basis.n_modes
        for k in range(t.U.shape[1]):
            u_r = basis.basis_matrix.T @ t.U[:, k]
            assert np.linalg.norm(basis.basis_matrix @ u_r - t.U[:, k]) <= 1e-10 * np.linalg.norm(t.U[:, k])
            f_r, _ = model.compute_forces_and_stiffness(u_r)
            expected = A[k * r : (k + 1) * r][:, rid.element_indices] @ rid.weights
            np.testing.assert_allclose(f_r, expected, rtol=0, atol=1e-10 * np.abs(expected).max())

    def test_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / "test_contact_ecsw_rid.npz"
            rid = ContactAwareReducedIntegrationDomain(
                element_indices=np.array([1, 4, 10, 25, 40], dtype=np.int64),
                weights=np.array([1.2, 0.8, 2.0, 1.5, 0.5], dtype=np.float64),
                n_total_elements=100,
                relative_error=0.012,
                contact_element_indices=np.array([1, 4], dtype=np.int64),
                bulk_element_indices=np.array([10, 25, 40], dtype=np.int64),
                n_contact_elements_in_full_mesh=15,
                metadata={"test": "persistence"},
            )
            assert rid.save(archive_path).is_file()
            loaded = ContactAwareReducedIntegrationDomain.load(archive_path)
            assert loaded.n_selected == 5
            assert loaded.n_contact_selected == 2
            assert loaded.n_bulk_selected == 3
            assert loaded.n_contact_elements_in_full_mesh == 15
            assert loaded.contact_cluster_ratio == 2 / 15
            np.testing.assert_array_equal(loaded.contact_element_indices, np.array([1, 4]))
            np.testing.assert_array_equal(loaded.weights, rid.weights)


class TestContactAwareHyperReducedModel:
    def test_total_residual_vanishes_at_trained_equilibrium(self, probe_training) -> None:  # noqa: ANN001
        """Full RID (all elements, w = 1): R_r = f_c,r − f_int,r = Φᵀ(f_c − f_int) ≈ 0 at each converged
        training state; K_r = K_int + K_c is symmetric and K_c PSD."""
        t = probe_training
        basis = _enriched(t)
        n = t.dom.mesh.n_elements
        rid = ContactAwareReducedIntegrationDomain(
            element_indices=np.arange(n),
            weights=np.ones(n),
            n_total_elements=n,
            relative_error=0.0,
            contact_element_indices=np.array([], dtype=np.int64),
            bulk_element_indices=np.arange(n),
            n_contact_elements_in_full_mesh=0,
        )
        model = ContactAwareHyperReducedModel(t.dom, basis, rid, dirichlet=t.mgr)
        model.contact = ReducedObstacleContact(model, t.oc)
        assert model.is_enriched
        for k, p in enumerate(PROBES):
            t.sphere.set_pose([p[0], p[1], -DELTA])
            u_r = basis.basis_matrix.T @ t.U[:, k]
            R_r, K_r = model.compute_total_residual_and_tangent(u_r, f_ext_r=np.zeros(basis.n_modes))
            f_c, K_c = model.compute_contact(u_r)
            np.testing.assert_allclose(f_c, basis.basis_matrix.T @ t.Fc[:, k], rtol=1e-10)
            assert np.linalg.norm(R_r) <= 1e-8 * np.linalg.norm(f_c)
            assert np.array_equal(K_r, K_r.T)
            assert np.linalg.eigvalsh(K_c).min() >= -1e-12 * np.abs(K_c).max()
