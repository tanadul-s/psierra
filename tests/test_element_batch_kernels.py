"""Batched element and material kernels, and their use in ``HyperReducedECSWModel``.

The batched kernels must reproduce the element-by-element kernels to round-off,
and the Tet4 one must be the gradient/Hessian of the strain energy (finite
differences).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import Shell3Corotational, Tet4TotalLagrangian
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.hyperreduction.ecsw import ReducedIntegrationDomain
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel, _supports_batch_evaluation
from psierra.material import Hookean, IsotropicElasticParameters, NeoHookean, PronyTerm, Viscoelastic
from psierra.material.base import Material
from psierra.material.hgo import HGO
from psierra.material.mooney_rivlin import MooneyRivlin
from psierra.material.ogden import Ogden
from psierra.material.yeoh import Yeoh
from psierra.mesh import VolumetricMesh
from psierra.reduction.basis import PODBasis

RTOL = 1e-11


def _params(E: float = 2500.0, nu: float = 0.45) -> IsotropicElasticParameters:
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=1040e-6)
    return p


def _assert_close(actual: np.ndarray, expected: np.ndarray, rtol: float = RTOL) -> None:
    assert actual.shape == expected.shape
    assert np.linalg.norm(actual - expected) <= rtol * np.linalg.norm(expected)


# ---------------------------------------------------------------------------
# Shell3Corotational
# ---------------------------------------------------------------------------


def _random_shells(seed: int, p: int = 40, rotation: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Random triangles with a large rigid rotation (frame and nodal rotations alike) plus a small deformation."""
    rng = np.random.default_rng(seed)
    X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.9, 0.0]]) + 0.15 * rng.standard_normal((p, 3, 3))
    X = X @ Rotation.random(p, rng=rng).as_matrix() + 20.0 * rng.standard_normal((p, 1, 3))
    rotvec = rng.standard_normal((p, 3))
    rotvec *= rotation * rng.uniform(0.0, 1.0, (p, 1)) / np.linalg.norm(rotvec, axis=1, keepdims=True)
    R = Rotation.from_rotvec(rotvec).as_matrix()
    u = np.zeros((p, 3, 6))
    u[:, :, :3] = X @ R.transpose(0, 2, 1) - X + 0.02 * rng.standard_normal((p, 3, 3))
    u[:, :, 3:] = rotvec[:, None] + 0.02 * rng.standard_normal((p, 3, 3))
    return X, u


def _shell_loop(form: Shell3Corotational, X: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    results = [form.compute_nonlinear_force_and_tangent_stiffness(x, v) for x, v in zip(X, u, strict=True)]
    return np.stack([K for K, _ in results]), np.stack([f for _, f in results])


@pytest.mark.parametrize("rotation", [0.0, 0.1, 1.5, 3.0])
def test_shell_batch_equals_element_kernel(rotation: float) -> None:
    form = Shell3Corotational(NeoHookean(_params(5e5)), thickness=0.15)
    X, u = _random_shells(0, rotation=rotation)
    u[0] = 0.0  # undeformed element
    u[1, :, 3:] = 0.0  # zero nodal rotations
    K, f = form.compute_batch_forces_and_tangents(form.compute_batch_reference(X), u)
    K0, f0 = _shell_loop(form, X, u)
    for e in range(len(X)):
        _assert_close(K[e], K0[e])
        scale = np.linalg.norm(K0[e]) * max(np.linalg.norm(u[e]), 1.0)
        assert np.linalg.norm(f[e] - f0[e]) <= RTOL * scale
    np.testing.assert_array_equal(K, K.transpose(0, 2, 1))


def test_shell_batch_rigid_motion_gives_no_force() -> None:
    form = Shell3Corotational(NeoHookean(_params(5e5)), thickness=0.15)
    X, _ = _random_shells(2)
    rotvec = np.array([0.9, -0.4, 0.7])
    u = np.zeros((len(X), 3, 6))
    u[:, :, :3] = X @ Rotation.from_rotvec(rotvec).as_matrix().T + np.array([3.0, -1.0, 2.0]) - X
    u[:, :, 3:] = rotvec
    K, f = form.compute_batch_forces_and_tangents(form.compute_batch_reference(X), u)
    assert np.abs(f).max() <= 1e-9 * np.abs(K).max()


@pytest.mark.parametrize("change", ["modulus", "poisson", "thickness"])
def test_shell_batch_follows_parameter_changes(change: str) -> None:
    """Parameter identification changes the constants of an existing material; the stored stiffness must follow."""
    params = _params(5e5, 0.45)
    form = Shell3Corotational(NeoHookean(params), thickness=0.15)
    X, u = _random_shells(3, p=8)
    reference = form.compute_batch_reference(X)
    K_before, _ = form.compute_batch_forces_and_tangents(reference, u)
    match change:
        case "modulus":
            params.set_from_youngs_poisson(youngs_modulus=8e5, poissons_ratio=0.45, mass_density=1040e-6)
        case "poisson":
            params.set_from_youngs_poisson(youngs_modulus=5e5, poissons_ratio=0.3, mass_density=1040e-6)
        case "thickness":
            form.thickness = 0.4
    K, f = form.compute_batch_forces_and_tangents(reference, u)
    K0, f0 = _shell_loop(form, X, u)
    _assert_close(K, K0)
    _assert_close(f, f0, rtol=1e-9)
    assert np.linalg.norm(K - K_before) > 1e-2 * np.linalg.norm(K)


def test_shell_batch_rejects_degenerate_triangle() -> None:
    form = Shell3Corotational(NeoHookean(_params()), thickness=0.15)
    X, u = _random_shells(4, p=3)
    reference = form.compute_batch_reference(X)
    u[1, 2, :3] = X[1, 0] - X[1, 2]  # node 3 moves onto node 1
    u[1, 0, :3] = 0.0
    with pytest.raises(ValueError, match="degenerate"):
        form.compute_batch_forces_and_tangents(reference, u)


# ---------------------------------------------------------------------------
# Tet4TotalLagrangian and materials
# ---------------------------------------------------------------------------

MATERIALS: dict[str, Callable[[], Material]] = {
    "hookean": lambda: Hookean(_params()),
    "neohookean": lambda: NeoHookean(_params()),
    "neohookean_nearly_incompressible": lambda: NeoHookean(_params(nu=0.499)),
    "mooney_rivlin": lambda: MooneyRivlin(_params()),
    "yeoh": lambda: Yeoh(_params()),
    "ogden": lambda: Ogden(_params()),
    "hgo": lambda: HGO(_params()),
}


def _random_tets(seed: int, p: int = 40, strain: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = (
        np.vstack([np.zeros(3), np.eye(3)])
        + 0.08 * rng.standard_normal((p, 4, 3))
        + 20.0 * rng.standard_normal((p, 1, 3))
    )
    R = Rotation.random(p, rng=rng).as_matrix()
    u = X @ R.transpose(0, 2, 1) - X + strain * rng.uniform(-1.0, 1.0, (p, 4, 3))
    return X, u


@pytest.mark.parametrize("name", MATERIALS)
def test_tet4_batch_equals_element_kernel(name: str) -> None:
    form = Tet4TotalLagrangian(MATERIALS[name]())
    X, u = _random_tets(1)
    K, f = form.compute_batch_forces_and_tangents(form.compute_batch_reference(X), u)
    for e in range(len(X)):
        K0, f0 = form.compute_nonlinear_force_and_tangent_stiffness(X[e], u[e])
        _assert_close(K[e], K0)
        _assert_close(f[e], f0)


def test_neohookean_batch_equals_single_stress_and_tangent() -> None:
    material = NeoHookean(_params(nu=0.49))
    rng = np.random.default_rng(8)
    F = np.eye(3) + 0.3 * rng.uniform(-1.0, 1.0, (60, 3, 3))
    F = F[np.linalg.det(F) > 0.1]
    C, S = material.compute_batch_stresses_and_tangents(F)
    for e, F_e in enumerate(F):
        C0, S0 = material.compute_stress_and_tangent(F_e)
        _assert_close(C[e], C0)
        _assert_close(S[e], S0)


def test_tet4_batch_matches_energy_finite_differences() -> None:
    form = Tet4TotalLagrangian(NeoHookean(_params()))
    X, u = _random_tets(5, p=6)
    X -= X[:, :1]  # avoid round-off of large coordinates in the differences
    reference = form.compute_batch_reference(X)
    K, f = form.compute_batch_forces_and_tangents(reference, u)
    h = 1e-6
    f_fd, K_fd = np.zeros_like(f), np.zeros_like(K)
    for a in range(12):
        du = np.zeros((4, 3))
        du.flat[a] = h
        for e in range(len(X)):
            f_fd[e, a] = (form.compute_strain_energy(X[e], u[e] + du) - form.compute_strain_energy(X[e], u[e] - du)) / (
                2 * h
            )
        f_plus = form.compute_batch_forces_and_tangents(reference, u + du)[1]
        f_minus = form.compute_batch_forces_and_tangents(reference, u - du)[1]
        K_fd[:, :, a] = (f_plus - f_minus) / (2 * h)
    for e in range(len(X)):
        _assert_close(f_fd[e], f[e], rtol=1e-5)
        _assert_close(K_fd[e], K[e], rtol=1e-5)


def test_tet4_batch_passes_element_indices_to_history_materials() -> None:
    """Each element keeps its own viscoelastic history over several steps, also with non-contiguous indices."""

    def run(batched: bool) -> list[tuple[np.ndarray, np.ndarray]]:
        material = Viscoelastic(NeoHookean(_params()), [PronyTerm(relative_modulus=0.5, relaxation_time=0.1)])
        material.set_time_step(0.02)
        form = Tet4TotalLagrangian(material)
        X, u = _random_tets(6, p=5)
        ids = np.array([7, 2, 11, 0, 5])
        reference = form.compute_batch_reference(X)
        out = []
        for factor in (0.2, 0.6, 0.6, 0.1):
            v = np.array(factor * (u - u.mean(axis=1, keepdims=True)) * 0.2)
            if batched:
                K, f = form.compute_batch_forces_and_tangents(reference, v, ids)
            else:
                pairs = [
                    form.compute_nonlinear_force_and_tangent_stiffness(X[e], v[e], elem_index=int(ids[e]))
                    for e in range(5)
                ]
                K, f = np.stack([q[0] for q in pairs]), np.stack([q[1] for q in pairs])
            out.append((K, f))
            material.commit_state()
        return out

    results = list(zip(run(True), run(False), strict=True))
    for (K, f), (K0, f0) in results:
        _assert_close(K, K0)
        _assert_close(f, f0)
    f_second, f_third = results[1][0][1], results[2][0][1]
    assert np.linalg.norm(f_third - f_second) > 1e-3 * np.linalg.norm(f_second), "history must matter in this test"


@pytest.mark.parametrize("bad", [0, 3])
def test_tet4_batch_rejects_inversion(bad: int) -> None:
    form = Tet4TotalLagrangian(NeoHookean(_params()))
    X, u = _random_tets(7, p=4)
    u[bad] = -2.0 * X[bad]  # point reflection: det F = −1
    with pytest.raises(ValueError, match="inversion"):
        form.compute_batch_forces_and_tangents(form.compute_batch_reference(X), u)


# ---------------------------------------------------------------------------
# HyperReducedECSWModel
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mesh() -> VolumetricMesh:
    return VolumetricMesh(Path("data/beam1/mesh/beam1.vtk"))


def _rid(n_total: int, n_selected: int, seed: int = 0) -> ReducedIntegrationDomain:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n_total, n_selected, replace=False))
    return ReducedIntegrationDomain(idx, rng.uniform(0.5, 8.0, n_selected), n_total, 0.0)


def _basis(n_dofs: int, r: int = 5) -> PODBasis:
    q, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((n_dofs, r)))
    return PODBasis(basis=q, singular_values=np.ones(r), cumulative_energy=1.0, total_energy=float(r))


def _loop_only(model: HyperReducedECSWModel, u_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    batches, loop = model._batches, model._loop_elements
    model._batches, model._loop_elements = [], model._cached_elements
    try:
        return model.compute_forces_and_stiffness(u_r)
    finally:
        model._batches, model._loop_elements = batches, loop


def test_coupled_model_batches_equal_element_loop(mesh: VolumetricMesh) -> None:
    solid_mat, shell_mat = NeoHookean(_params(100.0, 0.3)), NeoHookean(_params(500.0, 0.3))
    domain = CoupledSolidShellDomain(
        SolidDomain(mesh, solid_mat, Tet4TotalLagrangian(solid_mat)),
        ShellDomain(mesh.surface, shell_mat, Shell3Corotational(shell_mat, thickness=0.5)),
    )
    n_solid, n_shell = mesh.n_elements, mesh.surface.n_elements
    # elements of both kinds, deliberately interleaved
    rng = np.random.default_rng(4)
    idx = rng.permutation(
        np.concatenate([rng.choice(n_solid, 30, replace=False), n_solid + rng.choice(n_shell, 20, replace=False)])
    )
    rid = ReducedIntegrationDomain(idx, rng.uniform(0.5, 8.0, 50), n_solid + n_shell, 0.0)
    model = HyperReducedECSWModel(domain, _basis(domain.n_dofs), rid)
    assert sorted(len(b.weights) for b in model._batches) == [20, 30]
    assert model._loop_elements == []
    for seed in range(4):
        u_r = (0.0, 0.5, 5.0, 20.0)[seed] * np.random.default_rng(seed).standard_normal(model.r)
        f, K = model.compute_forces_and_stiffness(u_r)
        f0, K0 = _loop_only(model, u_r)
        _assert_close(K, K0)
        assert np.linalg.norm(f - f0) <= RTOL * max(np.linalg.norm(f0), np.linalg.norm(K0) * 1.0)
        np.testing.assert_array_equal(K, K.T)


def test_solid_model_batch_equals_element_loop(mesh: VolumetricMesh) -> None:
    material = NeoHookean(_params(100.0, 0.3))
    domain = SolidDomain(mesh, material, Tet4TotalLagrangian(material))
    model = HyperReducedECSWModel(domain, _basis(domain.n_dofs), _rid(mesh.n_elements, 40))
    u_r = 10.0 * np.random.default_rng(2).standard_normal(model.r)
    f, K = model.compute_forces_and_stiffness(u_r)
    f0, K0 = _loop_only(model, u_r)
    assert np.linalg.norm(f0) > 0.0
    _assert_close(f, f0)
    _assert_close(K, K0)


def test_fbar_is_not_evaluated_with_the_inherited_tet4_batch(mesh: VolumetricMesh) -> None:
    """Tet4Fbar inherits Tet4TotalLagrangian's batched kernel but has a different element kernel."""
    material = NeoHookean(_params(100.0, 0.45))
    form = Tet4Fbar(material)
    assert not _supports_batch_evaluation(form)
    assert _supports_batch_evaluation(Tet4TotalLagrangian(material))
    assert _supports_batch_evaluation(Shell3Corotational(material, thickness=0.1))
    domain = SolidDomain(mesh, material, form)
    with pytest.raises(ValueError, match="Tet4Fbar cannot be hyper-reduced"):
        HyperReducedECSWModel(domain, _basis(domain.n_dofs), _rid(mesh.n_elements, 10))


def test_model_propagates_element_inversion(mesh: VolumetricMesh) -> None:
    """Dynamic relaxation relies on this error to step back."""
    material = NeoHookean(_params(100.0, 0.3))
    domain = SolidDomain(mesh, material, Tet4TotalLagrangian(material))
    model = HyperReducedECSWModel(domain, _basis(domain.n_dofs), _rid(mesh.n_elements, 40))
    with pytest.raises(ValueError, match="inversion"):
        model.compute_forces_and_stiffness(1e6 * np.ones(model.r))
