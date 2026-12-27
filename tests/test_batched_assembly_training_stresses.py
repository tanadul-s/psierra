"""
ECSW training and element stresses in batches (contract ``batched_assembly.md``, phase 3).

References: the single-element kernels and pointwise material laws, projected by loops written here, and
closed forms or balance equations; never the batched code. Units: mm-g-s (stress in Pa).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_batched_assembly_shell_viscoelastic import (
    SHELLS,
    SKIN_E,
    coupled,
    coupled_state,
    quadratic_surface,
    renumbered_surface,
    shell_state,
    skin,
)
from test_batched_assembly_solid import (
    BLOCK,
    MATERIALS,
    PRONY,
    RTOL,
    Loop,
    assert_each_close,
    bar_mesh,
    build,
    build_loop,
    deformation,
    error,
    invert,
    is_history,
    isotropic,
    make_subclass,
    scaled,
    separate_elements,
)
from test_region_materials_phase2 import make_box

import psierra.domain.solid as solid_module
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element.base import Element
from psierra.element.shell3_corotational import Shell3Corotational
from psierra.element.shell6_linear import Shell6Linear
from psierra.element.tet4_corotational import Tet4Corotational
from psierra.element.tet4_fbar import Tet4Fbar
from psierra.element.tet4_linear import Tet4Linear
from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.element.tet4_updated_lagrangian import Tet4UpdatedLagrangian
from psierra.element.tet10_linear import Tet10Linear
from psierra.element.tet10_total_lagrangian import Tet10TotalLagrangian
from psierra.element.tet10_updated_lagrangian import Tet10UpdatedLagrangian
from psierra.hyperreduction.contact_ecsw import ContactAwareECSWOptimizer, ContactAwareECSWTrainingMatrix
from psierra.hyperreduction.ecsw import ECSWOptimizer, ECSWTrainingMatrix
from psierra.hyperreduction.training import compute_projected_stiffness
from psierra.material.base import Material
from psierra.material.hgo import HGO
from psierra.material.hookean import Hookean
from psierra.material.neohookean import NeoHookean
from psierra.material.parameters import HGOParameters
from psierra.material.viscoelastic import Viscoelastic
from psierra.mesh.volumetric import VolumetricMesh
from psierra.reduction.basis import PODBasis

Parts = list[tuple[Element, np.ndarray, np.ndarray]]  # element object, node coordinates, global DOFs
TET10 = (Tet10Linear, Tet10TotalLagrangian, Tet10UpdatedLagrangian)
ELEMENTS = [Tet4TotalLagrangian, Tet4Linear, Tet4UpdatedLagrangian, Tet4Corotational, *TET10]
CASES = [(element, "neo-hookean") for element in ELEMENTS] + [
    (element, name)
    for element in (Tet4TotalLagrangian, Tet10TotalLagrangian)
    for name in MATERIALS
    if name != "neo-hookean"
]
CASES.append((Tet4TotalLagrangian, "hgo without switch"))
LAWS: dict[str, Callable[[], Material]] = MATERIALS | {
    "hgo without switch": lambda: HGO(MATERIALS["hgo"]().parameters, tension_only=False)
}
R = 4  # modes


def random_basis(n: int, r: int = R) -> PODBasis:
    Phi, _ = np.linalg.qr(np.random.default_rng(12).standard_normal((n, r)))
    return PODBasis(Phi, np.ones(r), 1.0, 1.0)


def alternating_mesh(element: type[Element], n: int = 20) -> VolumetricMesh:
    mesh = bar_mesh(6 if element in TET10 else n, "alternating")
    return mesh.to_quadratic() if element in TET10 else mesh


def solid_mesh(element: type[Element]) -> VolumetricMesh:
    return make_box(element, cells=(2, 1, 1)) if element in TET10 else bar_mesh(20)


def snapshots_of(mesh: VolumetricMesh) -> np.ndarray:
    return np.column_stack([deformation(mesh, a, angle) for a, angle in ((0.06, 0.9), (0.03, 0.2), (0.04, 2.0))])


def solid_parts(loop: Loop) -> Parts:
    return [(element, loop.X[loop.tets[e]], loop.dofs[e]) for e, element in loop]


def rms(A: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(A**2, axis=1))))


def training_loop(parts: Parts, Phi: np.ndarray, snapshots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phi_e^T f_e(u) as (m, r, N_e) and the upper triangle of Phi_e^T K_e(0) Phi_e as (r (r + 1) / 2, N_e)."""
    m, r = snapshots.shape[1], Phi.shape[1]
    force = np.zeros((m, r, len(parts)))
    stiffness = np.zeros((r * (r + 1) // 2, len(parts)))
    for e, (element, X, dofs) in enumerate(parts):
        for k, u in enumerate(snapshots.T):
            _, f = element.compute_nonlinear_force_and_tangent_stiffness(X, u[dofs].reshape(len(X), -1))
            force[k, :, e] = Phi[dofs].T @ f.ravel()
        K, _ = element.compute_nonlinear_force_and_tangent_stiffness(X, np.zeros((len(X), len(dofs) // len(X))))
        stiffness[:, e] = (Phi[dofs].T @ K @ Phi[dofs])[np.triu_indices(r)]
    return force, stiffness


def assert_blocks_close(A: np.ndarray, blocks: list[np.ndarray], tol: float = RTOL) -> None:
    """Every element column of every block, relative to its own norm; small elements must not hide."""
    assert A.shape == (sum(len(block) for block in blocks), blocks[0].shape[1])
    start = 0
    for block in blocks:
        assert_each_close(A[start : start + len(block)].T, block.T, tol)
        start += len(block)


def has_jump_at_rest(element: Element) -> bool:
    """
    Tension-only HGO fibers: the tangent jumps at E_fiber = 0, i.e. at u = 0, so round-off in F = X^T H
    decides which fibers are active, in the loop as well (one-ulp changes of X move K_e(0) by 1.8 %).
    """
    return isinstance(element.material, HGO) and element.material.tension_only


def check_training(domain: Any, parts: Parts, snapshots: np.ndarray, r: int = R, contact: bool = True) -> None:
    basis = random_basis(domain.n_dofs, r)
    force, stiffness = training_loop(parts, basis.basis_matrix, snapshots)
    A_force = force.reshape(-1, len(parts))
    blocks = [*force, stiffness * rms(A_force) / rms(stiffness)]
    with_stiffness = not any(has_jump_at_rest(element) for element, _, _ in parts)
    if not with_stiffness:  # see test_rest_stiffness_of_tension_only_fibers
        blocks.pop()
    A, b = ECSWTrainingMatrix.build(domain, basis, snapshots, include_stiffness=with_stiffness)
    assert_blocks_close(A, blocks)
    np.testing.assert_allclose(b, A.sum(axis=1), rtol=1e-12, atol=1e-12 * np.abs(A).max())
    if contact:
        A, b, _ = ContactAwareECSWTrainingMatrix.build_joint(domain, basis, snapshots, include_stiffness=with_stiffness)
        assert_blocks_close(A, blocks)
        np.testing.assert_allclose(b, A.sum(axis=1), rtol=1e-12, atol=1e-12 * np.abs(A).max())


# =============================================================================
# 1. Training matrices equal the loop
# =============================================================================


@pytest.mark.parametrize(("element", "name"), CASES)
def test_training_equals_loop(element: type[Element], name: str) -> None:
    mesh = solid_mesh(element)
    domain = build(mesh, element, [LAWS[name]])
    check_training(domain, solid_parts(build_loop(mesh, element, [LAWS[name]])), snapshots_of(mesh))


@pytest.mark.parametrize("block", [1, 7, BLOCK])
@pytest.mark.parametrize(
    "pair", [("neo-hookean", "hookean"), ("viscoelastic", "yeoh"), ("hgo", "viscoelastic deviatoric")]
)
def test_training_of_interleaved_regions(monkeypatch: pytest.MonkeyPatch, pair: tuple[str, str], block: int) -> None:
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh, materials = bar_mesh(29, "alternating"), [MATERIALS[name] for name in pair]
    domain = build(mesh, Tet4TotalLagrangian, materials)
    check_training(domain, solid_parts(build_loop(mesh, Tet4TotalLagrangian, materials)), snapshots_of(mesh))


@pytest.mark.parametrize("n_elements", [BLOCK - 1, BLOCK, BLOCK + 1])
def test_training_and_stresses_at_the_real_block_limits(n_elements: int) -> None:
    mesh, material = bar_mesh(n_elements), MATERIALS["neo-hookean"]
    domain = build(mesh, Tet4TotalLagrangian, [material])
    loop = build_loop(mesh, Tet4TotalLagrangian, [material])
    u = deformation(mesh)
    check_training(domain, solid_parts(loop), u[:, None], r=2, contact=False)
    domain.update_state(u=u)
    assert_stresses(domain.compute_element_stresses(), stress_loop(loop, u))


@pytest.mark.parametrize("block", [5, BLOCK])
@pytest.mark.parametrize("form", SHELLS)
def test_training_of_shells(monkeypatch: pytest.MonkeyPatch, form: type[Element], block: int) -> None:
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh = make_box(Tet10TotalLagrangian if form is Shell6Linear else Tet4TotalLagrangian, cells=(2, 1, 1))
    surface = quadratic_surface(mesh) if form is Shell6Linear else renumbered_surface(mesh)
    domain = ShellDomain(surface, Hookean(isotropic(SKIN_E, 0.3)), skin(form))
    snapshots = np.column_stack([shell_state(surface.nodes, angle).ravel() for angle in (0.3, 2.0)])
    parts = [
        (skin(form), surface.nodes[nodes], (6 * nodes[:, None] + np.arange(6)).ravel()) for nodes in surface.elements
    ]
    check_training(domain, parts, snapshots, contact=False)


@pytest.mark.parametrize("form", SHELLS)
@pytest.mark.parametrize("materials", [("viscoelastic",), ("yeoh", "neo-hookean")])
def test_training_of_coupled_domains(
    monkeypatch: pytest.MonkeyPatch, materials: tuple[str, ...], form: type[Element]
) -> None:
    """Columns: solid elements first, then shell elements; shell numbering differs from the solid one."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 5)
    element = Tet10TotalLagrangian if form is Shell6Linear else Tet4TotalLagrangian
    mesh = alternating_mesh(element)
    surface = quadratic_surface(mesh) if form is Shell6Linear else renumbered_surface(mesh)
    laws = [MATERIALS[name] for name in materials]
    domain = coupled(mesh, surface, skin(form), laws)
    parts = solid_parts(build_loop(mesh, element, laws))
    n_solid = 3 * mesh.n_nodes
    for nodes in surface.elements:
        dofs = [[*(3 * surface.node_indices[s] + np.arange(3)), *(n_solid + 3 * s + np.arange(3))] for s in nodes]
        parts.append((skin(form), mesh.nodes[surface.node_indices[nodes]], np.array(dofs).ravel()))
    snapshots = np.column_stack([coupled_state(mesh, surface, a, angle) for a, angle in ((0.04, 1.5), (0.02, 0.3))])
    check_training(domain, parts, snapshots, contact=False)


@pytest.mark.parametrize("in_coupled", [False, True])
def test_options_of_build(in_coupled: bool) -> None:
    """free_dofs zeroes the basis rows, each snapshot is divided by ||b_k||, then the stiffness block is scaled."""
    mesh, law = bar_mesh(20), MATERIALS["neo-hookean"]
    parts = solid_parts(build_loop(mesh, Tet4TotalLagrangian, [law]))
    snapshots = snapshots_of(mesh)
    snapshots[:, 1] = 0.0  # no force: must not be scaled up
    if in_coupled:
        surface = renumbered_surface(mesh)
        domain: Any = coupled(mesh, surface, skin(Shell3Corotational), [law])
        snapshots = np.vstack([snapshots, np.zeros((3 * surface.n_nodes, 3))])
        for nodes in surface.elements:
            dofs = [
                [*(3 * surface.node_indices[s] + np.arange(3)), *(3 * mesh.n_nodes + 3 * s + np.arange(3))]
                for s in nodes
            ]
            parts.append((skin(Shell3Corotational), mesh.nodes[surface.node_indices[nodes]], np.ravel(dofs)))
    else:
        domain = build(mesh, Tet4TotalLagrangian, [law])
    basis, free = random_basis(domain.n_dofs), np.arange(domain.n_dofs)[7::2]
    Phi = np.zeros_like(basis.basis_matrix)
    Phi[free] = basis.basis_matrix[free]
    force, stiffness = training_loop(parts, Phi, snapshots)
    for k in (0, 2):
        force[k] /= np.linalg.norm(force[k].sum(axis=1))
    stiffness *= 0.3 * rms(force.reshape(-1, len(parts))) / rms(stiffness)
    before = basis.basis_matrix.copy()
    for given in (snapshots, list(snapshots.T)):
        A, b = ECSWTrainingMatrix.build(
            domain, basis, given, free, include_stiffness=True, stiffness_weight=0.3, normalize_snapshots=True
        )
        assert_blocks_close(np.delete(A, np.s_[R : 2 * R], axis=0), [force[0], force[2], stiffness])
        assert np.abs(A[R : 2 * R]).max() < 1e-7  # µN: 1e-16 times stiffness 1e5 times length 10, unscaled
        assert b == pytest.approx(A.sum(axis=1), rel=1e-12, abs=1e-12)
    assert np.array_equal(basis.basis_matrix, before)


def test_column_sums_are_the_projected_global_quantities() -> None:
    """A 1 = Phi^T f_int(u), and the stiffness rows sum to a common multiple of Phi^T K_T(0) Phi."""
    mesh = bar_mesh(40, "alternating")
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"], MATERIALS["yeoh"]])
    basis, snapshots = random_basis(domain.n_dofs), snapshots_of(mesh)
    _, b = ECSWTrainingMatrix.build(domain, basis, snapshots, include_stiffness=True)
    for k, u in enumerate(snapshots.T):
        domain.update_state(u=u)
        assert error(b[k * R : (k + 1) * R], basis.basis_matrix.T @ domain.assemble_internal_force_vector()) < RTOL
    domain.update_state(u=np.zeros(domain.n_dofs))
    K = basis.basis_matrix.T @ domain.assemble_tangent_stiffness_matrix().toarray() @ basis.basis_matrix
    ratio = b[3 * R :] / K[np.triu_indices(R)]
    assert ratio == pytest.approx(ratio[0], rel=1e-10)


def test_rest_stiffness_of_tension_only_fibers() -> None:
    """Each element has one of the four one-sided tangents: fiber family 1 on or off, family 2 on or off."""
    mesh = bar_mesh(60)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["hgo"]])
    basis = random_basis(domain.n_dofs)
    given = domain.material.parameters

    def stiffness(families: list[int]) -> np.ndarray:
        parameters = HGOParameters()
        parameters.set_from_constants(
            c=given.c,
            k1=given.k1,
            k2=given.k2,
            kappa=given.kappa,
            fiber_directions=[given.fiber_directions[i] for i in families],
            bulk_modulus=given.bulk_modulus,
            mass_density=given.mass_density,
        )
        loop = build_loop(mesh, Tet4TotalLagrangian, [lambda: HGO(parameters, tension_only=False)])
        return training_loop(solid_parts(loop), basis.basis_matrix, np.zeros((domain.n_dofs, 0)))[1]

    first, second, both = stiffness([0]), stiffness([1]), stiffness([0, 1])
    candidates = np.array([both, first, second, first + second - both])  # the tangent is a sum over the families
    A = compute_projected_stiffness(domain, basis.basis_matrix)
    difference = np.linalg.norm(candidates - A, axis=1).min(axis=0)
    assert np.all(difference < 1e-11 * np.linalg.norm(A, axis=0))


# =============================================================================
# 2. Contact block
# =============================================================================


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet10TotalLagrangian])
@pytest.mark.parametrize("nodes", ["inferred", "subset", "none touched"])
@pytest.mark.parametrize("alpha", [None, 2.5])
def test_contact_block(element: type[Element], nodes: str, alpha: float | None) -> None:
    """Each candidate node gives f_i / valence_i to each of its elements; other nodes give nothing."""
    mesh = solid_mesh(element)
    domain = build(mesh, element, [MATERIALS["neo-hookean"]])
    rng = np.random.default_rng(1)
    loaded = rng.permutation(mesh.n_nodes)[:6]
    f_c = np.zeros((mesh.n_nodes, 3, 2))
    f_c[loaded] = rng.standard_normal((6, 3, 2))
    f_c[loaded[0], :, 0] = 0.0  # active in the second snapshot only
    candidates = {"inferred": loaded, "subset": loaded[:3], "none touched": np.array([], int)}[nodes]
    given = None if nodes == "inferred" else [*candidates, *candidates[:1]]  # repeated nodes count once
    free = np.arange(domain.n_dofs)[5:]
    basis, snapshots = random_basis(domain.n_dofs), snapshots_of(mesh)
    Phi = basis.basis_matrix.copy()
    Phi[:5] = 0.0

    force, stiffness = training_loop(solid_parts(build_loop(mesh, element, [MATERIALS["neo-hookean"]])), Phi, snapshots)
    contact = np.zeros((2, R, mesh.n_elements))
    for i in candidates:
        touching = [e for e in range(mesh.n_elements) if i in mesh.elements[e]]
        for e in touching:
            contact[:, :, e] += (Phi[3 * i : 3 * i + 3].T @ f_c[i]).T / len(touching)
    touched = [e for e in range(mesh.n_elements) if set(mesh.elements[e]) & set(candidates)]
    A_f, A_c = force.reshape(3 * R, -1), contact.reshape(2 * R, -1)
    scale = alpha if alpha is not None else rms(A_f) / rms(A_c) if len(candidates) else 1.0
    A_joint = np.vstack([A_f, scale * A_c])
    stiffness *= 0.7 * rms(A_joint) / rms(stiffness)

    for forces in (f_c.reshape(-1, 2), list(f_c.reshape(-1, 2).T)):
        A, b, info = ContactAwareECSWTrainingMatrix.build_joint(
            domain, basis, snapshots, forces, given, alpha, True, stiffness_weight=0.7, free_dofs=free
        )
        assert_blocks_close(A, [*force, *(scale * contact), stiffness])
        assert info["alpha_c"] == pytest.approx(scale, rel=1e-11)
        assert info["n_contact_elements"] == len(touched)
        np.testing.assert_array_equal(info["contact_elements"], touched)
        assert (info["n_vol_rows"], info["n_contact_rows"], info["n_total_rows"]) == (3 * R, 2 * R, len(A))
        # Balance: the elements carry the whole force of the candidate nodes
        kept = np.zeros_like(f_c)
        kept[candidates] = f_c[candidates]
        balance = scale * (Phi.T @ kept.reshape(-1, 2)).T.ravel()
        np.testing.assert_allclose(b[3 * R : 5 * R], balance, rtol=0.0, atol=1e-11 * max(np.abs(balance).max(), 1.0))


@pytest.mark.parametrize("forces", [None, []])
def test_without_contact_forces(forces: list[np.ndarray] | None) -> None:
    mesh = bar_mesh(20)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    basis = random_basis(domain.n_dofs)
    A, _, info = ContactAwareECSWTrainingMatrix.build_joint(domain, basis, snapshots_of(mesh), forces, [0, 1])
    assert_blocks_close(A, [ECSWTrainingMatrix.build(domain, basis, snapshots_of(mesh))[0]])
    assert info["n_contact_rows"] == 0
    assert info["n_contact_elements"] == 0


def test_error_bound_of_the_selected_elements() -> None:
    """NNLS on the batched matrix; the error is judged with the matrix of the loop."""
    mesh = bar_mesh(200)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    basis, snapshots = random_basis(domain.n_dofs), snapshots_of(mesh)
    parts = solid_parts(build_loop(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]]))
    reference = training_loop(parts, basis.basis_matrix, snapshots)[0].reshape(3 * R, -1)
    A, b = ECSWTrainingMatrix.build(domain, basis, snapshots)
    f_c = np.zeros((domain.n_dofs, 1))
    f_c[:30] = 1.0
    A_joint, b_joint, info = ContactAwareECSWTrainingMatrix.build_joint(domain, basis, snapshots, f_c)
    rids = [
        ECSWOptimizer(tolerance=0.01, verbose=False).optimize(A, b),
        ContactAwareECSWOptimizer(tolerance=0.01, verbose=False).optimize(A_joint, b_joint, info["contact_elements"]),
    ]
    for rid, matrix in zip(rids, (reference, np.vstack([reference, A_joint[3 * R :]])), strict=True):
        assert np.all(rid.weights > 0.0)
        assert rid.n_selected < 100
        target = matrix.sum(axis=1)
        residual = matrix[:, rid.element_indices] @ rid.weights - target
        assert np.linalg.norm(residual) <= 0.01 * np.linalg.norm(target)


# =============================================================================
# 3. Training: history, inversion, changed input, refusals
# =============================================================================


def train_both(domain: SolidDomain, u: np.ndarray, **options: Any) -> list[Callable[[], Any]]:
    basis = random_basis(domain.n_dofs)
    return [
        lambda: ECSWTrainingMatrix.build(domain, basis, u, **options),
        lambda: ContactAwareECSWTrainingMatrix.build_joint(domain, basis, u, **options),
    ]


def all_history(domain: Any) -> list[np.ndarray]:
    """Committed and trial arrays of every material with history."""
    return [
        np.array(array)
        for material in domain.history_materials
        for array in (material._Q, material._S0_prev, material._Q_trial, material._S0_trial)
    ]


def assert_same_arrays(actual: list[np.ndarray], expected: list[np.ndarray]) -> None:
    for a, b in zip(actual, expected, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet10TotalLagrangian])
@pytest.mark.parametrize("visco_first", [True, False])
def test_training_after_a_time_step_raises(element: type[Element], visco_first: bool) -> None:
    mesh = alternating_mesh(element)
    names = ["viscoelastic", "hookean"][:: 1 if visco_first else -1]
    domain = build(mesh, element, [MATERIALS[name] for name in names])
    u = deformation(mesh)
    elastic = build(mesh, element, [MATERIALS[name.replace("viscoelastic", "neo-hookean")] for name in names])
    for viscous, plain in zip(train_both(domain, u), train_both(elastic, u), strict=True):
        assert_blocks_close(viscous()[0], [plain()[0]])
    assert not any(array.any() for array in all_history(domain))
    assert all(material.dt is None for material in domain.history_materials)
    domain.set_time_step(0.1)
    domain.update_state(u=0.5 * u)
    domain.assemble_internal_force_vector()
    before = all_history(domain)
    for train in (*train_both(domain, u), *train_both(domain, u, include_stiffness=True)):
        with pytest.raises(ValueError):
            train()
        assert_same_arrays(all_history(domain), before)


def test_training_a_coupled_domain_after_a_time_step_raises() -> None:
    mesh = bar_mesh(20)
    domain = coupled(mesh, renumbered_surface(mesh), skin(Shell3Corotational), [MATERIALS["viscoelastic"]])
    domain.set_time_step(0.1)
    with pytest.raises(ValueError):
        ECSWTrainingMatrix.build(domain, random_basis(domain.n_dofs), np.zeros(domain.n_dofs))


@pytest.mark.parametrize("bad", [0, 9, 19])
@pytest.mark.parametrize("name", ["neo-hookean", "hookean", "viscoelastic"])
def test_training_with_an_inverted_element_raises(monkeypatch: pytest.MonkeyPatch, name: str, bad: int) -> None:
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7)
    mesh = separate_elements(20)
    domain = build(mesh, Tet4TotalLagrangian, [LAWS[name]])
    u = deformation(mesh)
    for train in train_both(domain, np.column_stack([u, invert(mesh, u, bad)])):
        with pytest.raises(ValueError, match="inver"):
            train()


@pytest.mark.parametrize("change", ["nodes", "parameters"])
def test_changes_between_evaluations(change: str) -> None:
    """The second evaluation must not use geometry or constants of the first."""
    mesh, parameters = bar_mesh(20), isotropic()
    domain = SolidDomain(mesh, NeoHookean(parameters), Tet4TotalLagrangian(NeoHookean(parameters)))
    snapshots = snapshots_of(mesh)
    domain.update_state(u=snapshots[:, 0])
    first = domain.compute_element_stresses()["Cauchy Stress"]
    ECSWTrainingMatrix.build(domain, random_basis(domain.n_dofs), snapshots)
    if change == "nodes":
        mesh.nodes = mesh.nodes * [1.3, 0.9, 1.1]
    else:
        parameters.set_from_youngs_poisson(youngs_modulus=9000.0, poissons_ratio=0.3, mass_density=1e-3)
    loop = Loop(mesh, {0: Tet4TotalLagrangian(NeoHookean(parameters))})
    check_training(domain, solid_parts(loop), snapshots)
    expected = stress_loop(loop, snapshots[:, 0])
    assert_stresses(domain.compute_element_stresses(), expected)
    assert error(first, expected["Cauchy Stress"]) > 0.01


def test_fbar_is_refused() -> None:
    mesh = bar_mesh(20)
    domain = build(mesh, Tet4Fbar, [MATERIALS["neo-hookean"]])
    for train in train_both(domain, deformation(mesh)):
        with pytest.raises(ValueError, match="Tet4Fbar"):
            train()


# =============================================================================
# 4. Stresses equal the pointwise evaluation
# =============================================================================

Stresses = dict[str, np.ndarray]


def stress_loop(loop: Loop, u: np.ndarray) -> Stresses:
    """Element by element from F at the centroid and ``Material.compute_stress``; zero where det F <= 0."""
    names = ("Von Mises Stress", "Hydrostatic Pressure", "Max Principal Stress", "Min Principal Stress")
    n = len(loop.tets)
    out = {name: np.zeros(n) for name in names} | {
        name: np.zeros((n, 6)) for name in ("Cauchy Stress", "Green-Lagrange Strain")
    }
    U = u.reshape(-1, 3)
    for e, element in loop:
        X = loop.X[loop.tets[e]]
        _, H = element.compute_volume_and_gradients(X)
        F = (X + U[loop.tets[e]]).T @ H
        if np.linalg.det(F) > 0.0:
            sigma = F @ element.material.compute_stress(F, elem_index=e) @ F.T / np.linalg.det(F)
            E = 0.5 * (F.T @ F - np.identity(3))
            principal = np.linalg.eigvalsh(sigma)
            a, b, c = principal
            values = (np.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2)), -principal.mean(), c, a)
            for name, value in zip(names, values, strict=True):
                out[name][e] = value
            out["Cauchy Stress"][e] = sigma[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
            out["Green-Lagrange Strain"][e] = [E[0, 0], E[1, 1], E[2, 2], 2 * E[0, 1], 2 * E[1, 2], 2 * E[2, 0]]
    return out


def assert_stresses(actual: Stresses, expected: Stresses, tol: float = RTOL) -> None:
    """Every element relative to its own stress tensor (all invariants have the unit of stress) or strain."""
    assert actual.keys() == expected.keys()
    size = np.linalg.norm(expected["Cauchy Stress"], axis=1)
    for name, reference in expected.items():
        assert actual[name].shape == reference.shape
        scale = np.linalg.norm(reference, axis=1) if name.startswith("Green") else size
        difference = np.abs(actual[name] - reference).reshape(len(size), -1).max(axis=1)
        assert np.all(difference <= tol * scale), f"{name}: element {np.argmax(difference - tol * scale)}"


@pytest.mark.parametrize(("element", "name"), CASES)
def test_stresses_equal_loop(element: type[Element], name: str) -> None:
    mesh = solid_mesh(element)
    domain, loop = (make(mesh, element, [LAWS[name]]) for make in (build, build_loop))
    for u in snapshots_of(mesh).T:
        domain.update_state(u=u)
        assert_stresses(domain.compute_element_stresses(), stress_loop(loop, u))


def test_stress_closed_form() -> None:
    """
    x = F X in every element. From Psi = mu/2 (J^(-2/3) I1 - 3) + K/2 (ln J)^2:
    sigma = (mu J^(-2/3) dev b + K ln J I) / J. A further rotation keeps the invariants and E.
    """
    E, nu = 3000.0, 0.45
    mu, K = E / (2.0 * (1.0 + nu)), E / (3.0 * (1.0 - 2.0 * nu))
    G = np.array([[1.2, 0.3, 0.0], [0.0, 0.8, -0.1], [0.1, 0.0, 1.15]])
    mesh = bar_mesh(20)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    results = []
    for R_ in (np.identity(3), Rotation.from_rotvec([1.0, -2.0, 0.5]).as_matrix()):
        F = R_ @ G
        J, b = np.linalg.det(F), F @ F.T
        sigma = (mu * J ** (-2 / 3) * (b - np.trace(b) / 3 * np.identity(3)) + K * np.log(J) * np.identity(3)) / J
        domain.update_state(u=(mesh.nodes @ (F - np.identity(3)).T + [3.0, -4.0, 5.0]).ravel())
        out = domain.compute_element_stresses()
        expected = np.tile(sigma[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]], (mesh.n_elements, 1))
        assert error(out["Cauchy Stress"], expected) < 1e-10
        dev = sigma - np.trace(sigma) / 3 * np.identity(3)
        assert out["Von Mises Stress"] == pytest.approx(np.sqrt(1.5 * np.sum(dev**2)), rel=1e-10)
        assert out["Hydrostatic Pressure"] == pytest.approx(-K * np.log(J) / J, rel=1e-10)
        results.append(out)
    for name in results[0].keys() - {"Cauchy Stress"}:
        assert error(results[1][name], results[0][name]) < 1e-10, name


def force_of_stresses(domain: SolidDomain) -> np.ndarray:
    """f_a = V J sigma F^(-T) H_a of the reported Cauchy stress, assembled."""
    f = np.zeros(domain.n_dofs)
    for tet, s in zip(domain.mesh.elements, domain.compute_element_stresses()["Cauchy Stress"], strict=True):
        X = domain.mesh.nodes[tet]
        V = np.linalg.det(X[1:] - X[0]) / 6.0
        H = np.linalg.inv(np.column_stack([np.ones(4), X]))[1:].T
        F = (X + domain.displacement[tet]).T @ H
        sigma = np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]])
        P = np.linalg.det(F) * sigma @ np.linalg.inv(F).T
        np.add.at(f.reshape(-1, 3), tet, V * H @ P.T)
    return f


@pytest.mark.parametrize("deviatoric", [False, True])
def test_stresses_balance_the_internal_force(monkeypatch: pytest.MonkeyPatch, deviatoric: bool) -> None:
    """Regions with and without history, over steps of different length; no evaluation changes the history."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 4)
    mesh = bar_mesh(29, "alternating")
    visco = MATERIALS["viscoelastic deviatoric" if deviatoric else "viscoelastic"]
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["hookean"], visco])
    for n, dt in enumerate((0.02, 0.5, 0.0)):
        domain.set_time_step(dt)
        domain.update_state(u=deformation(mesh, 0.02 * (n + 1)))
        f = domain.assemble_internal_force_vector().copy()
        for commit in (False, True):
            if commit:
                domain.commit_state()
            before = all_history(domain)
            assert error(force_of_stresses(domain), f) < 1e-10
            assert_same_arrays(all_history(domain), before)


# =============================================================================
# 5. Stresses: regions, history, blocks, inversion
# =============================================================================


@pytest.mark.parametrize("block", [1, 7, BLOCK])
@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4Corotational, Tet10TotalLagrangian])
@pytest.mark.parametrize("names", [("viscoelastic", "yeoh"), ("hgo", "viscoelastic deviatoric")])
def test_stresses_with_history(
    monkeypatch: pytest.MonkeyPatch, names: tuple[str, str], element: type[Element], block: int
) -> None:
    """Before and after commit, and with u changed inside a step (stress of the regular update at the new u)."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh = alternating_mesh(element)
    laws = [MATERIALS[name] for name in names]
    domain, loop = build(mesh, element, laws), build_loop(mesh, element, laws)

    def compare(u: np.ndarray) -> None:
        domain.update_state(u=u)
        before = all_history(domain)
        assert_stresses(domain.compute_element_stresses(), stress_loop(loop, u))
        assert_same_arrays(all_history(domain), before)

    for n, dt in enumerate((0.02, 0.3)):
        u = deformation(mesh, 0.02 * (n + 1))
        domain.set_time_step(dt)
        domain.update_state(u=u)
        domain.assemble_internal_force_vector()
        for material in loop.history:
            material.set_time_step(dt)
        loop.evaluate(u, energy=False)
        compare(u)
        compare(deformation(mesh, 0.05, 0.4))
        domain.update_state(u=u)
        domain.commit_state()
        for material in loop.history:
            material.commit_state()
        compare(u)


@pytest.mark.parametrize("bad", [[0], [6, 7], [10], [19], [0, 1, 2, 3, 4, 5, 6], list(range(20))])
@pytest.mark.parametrize("names", [("neo-hookean",), ("hookean", "viscoelastic deviatoric"), ("yeoh", "viscoelastic")])
def test_inverted_elements_report_zero(monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...], bad: list[int]) -> None:
    """The others keep their values and, with history, their own history: every element has another one."""
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", 7 if len(names) == 1 else 3)
    mesh = separate_elements(20, np.arange(20) % len(names))
    laws = [MATERIALS[name] for name in names]
    domain, loop = build(mesh, Tet4TotalLagrangian, laws), build_loop(mesh, Tet4TotalLagrangian, laws)
    u = deformation(mesh)
    # Two steps: in the first one the stress does not depend yet on whose history is used
    for state in (deformation(mesh, 0.03, 0.2), u):
        for owner in (domain, *loop.history):
            owner.commit_state()
            owner.set_time_step(0.1)
        domain.update_state(u=state)
        domain.assemble_internal_force_vector()
        loop.evaluate(state, energy=False)
    full = stress_loop(loop, u)
    for e in bad:
        u = invert(mesh, u, e)
    domain.update_state(u=u)
    before = all_history(domain)
    out = domain.compute_element_stresses()
    good = np.setdiff1d(np.arange(20), bad)
    for name, values in out.items():
        assert not values[bad].any()
        assert np.all(np.isfinite(values))
        if len(good):
            assert error(values[good], full[name][good]) < RTOL
    assert_stresses(out, stress_loop(loop, u))
    assert_same_arrays(all_history(domain), before)


def test_flat_element_reports_zero() -> None:
    mesh = separate_elements(5)
    domain = build(mesh, Tet4TotalLagrangian, [MATERIALS["neo-hookean"]])
    u = np.zeros((20, 3))
    u[mesh.elements[2]] = -mesh.nodes[mesh.elements[2]]  # all nodes at the origin: det F = 0 exactly
    domain.update_state(u=u.ravel())
    out = domain.compute_element_stresses()
    assert not any(values[2].any() for values in out.values())
    assert all(np.all(np.isfinite(values)) for values in out.values())


@pytest.mark.parametrize("element", [Tet4TotalLagrangian, Tet4UpdatedLagrangian, Tet10TotalLagrangian])
def test_negative_reference_volume_raises(element: type[Element]) -> None:
    mesh = solid_mesh(element)
    domain = build(mesh, element, [MATERIALS["neo-hookean"]])
    mesh.nodes = mesh.nodes * [-1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="[Nn]egative"):
        domain.compute_element_stresses()


class LoopedViscoelastic(Viscoelastic):
    """Same values; overriding the pointwise output stress must bring the loop back."""

    calls = 0

    def compute_stress(self, *args: Any, **kwargs: Any) -> np.ndarray:
        type(self).calls += 1
        return super().compute_stress(*args, **kwargs)


@pytest.mark.parametrize("block", [4, BLOCK])
def test_fbar_stresses(monkeypatch: pytest.MonkeyPatch, block: int) -> None:
    monkeypatch.setattr(solid_module, "_BLOCK_SIZE", block)
    mesh = bar_mesh(29, "alternating")
    LoopedViscoelastic.calls = 0
    domains = [
        build(mesh, Tet4Fbar, [MATERIALS["yeoh"], lambda cls=cls: cls(NeoHookean(isotropic()), PRONY)])
        for cls in (Viscoelastic, LoopedViscoelastic)
    ]
    for domain in domains:
        for amplitude in (0.03, 0.06):  # two steps, so that the elements have different histories
            domain.commit_state()
            domain.set_time_step(0.1)
            domain.update_state(u=deformation(mesh, amplitude))
            domain.assemble_internal_force_vector()
    before = all_history(domains[0])
    out, expected = (domain.compute_element_stresses() for domain in domains)
    assert_stresses(out, expected)
    assert LoopedViscoelastic.calls == 14
    assert_same_arrays(all_history(domains[0]), before)
    f = domains[0].assemble_internal_force_vector()
    assert error(force_of_stresses(domains[0]), f) < 1e-10


# =============================================================================
# 6. Material.compute_batch_output_stresses
# =============================================================================


def output_stresses(material: Material, F: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.array([material.compute_stress(f, elem_index=int(e)) for f, e in zip(F, ids, strict=True)])


def gradients(p: int) -> np.ndarray:
    return np.identity(3) + 0.15 * np.random.default_rng(p).uniform(-1.0, 1.0, (p, 3, 3))


@pytest.mark.parametrize("name", LAWS)
def test_batch_output_stresses(name: str) -> None:
    """Unordered, incomplete and repeated element ids; several points per element; no state is written."""
    ids = np.array([7, 2, 9, 0, 2])
    F = gradients(5)
    for points in (1, 4):
        material = LAWS[name]()
        if is_history(material):
            material.initialize_history(10, points)
            assert_each_close(material.compute_batch_output_stresses(F, ids), output_stresses(material, F, ids))
            material.set_time_step(0.07)
            rng = np.random.default_rng(0)
            for array in (material._Q, material._S0_prev, material._Q_trial, material._S0_trial):
                array[:] = 200.0 * rng.standard_normal(array.shape)
            before = [a.copy() for a in (material._Q, material._S0_prev, material._Q_trial, material._S0_trial)]
        F_before = F.copy()
        S = material.compute_batch_output_stresses(F, ids)
        assert_each_close(S, output_stresses(material, F, ids))
        assert np.array_equal(F, F_before)
        if is_history(material):
            after = [material._Q, material._S0_prev, material._Q_trial, material._S0_trial]
            assert_same_arrays(after, before)


@pytest.mark.parametrize("bad", [-1, 10])
def test_element_without_history_raises(bad: int) -> None:
    material = MATERIALS["viscoelastic"]()
    material.initialize_history(10)
    material.set_time_step(0.1)
    with pytest.raises(ValueError, match="history"):
        material.compute_batch_output_stresses(gradients(3), np.array([1, bad, 2]))
    assert material.get_history_variables()["S0_prev"].shape == (10, 3, 3)


@pytest.mark.parametrize("how", ["child", "grandchild", "mixin"])
@pytest.mark.parametrize("law", ["compute_stress", "compute_stress_and_tangent"])
@pytest.mark.parametrize("name", ["neo-hookean", "hookean", "viscoelastic", "viscoelastic on changed base"])
def test_changed_material_laws_reach_the_stresses(name: str, law: str, how: str) -> None:
    def change(parent: type[Material]) -> type[Material]:
        if how == "mixin":
            mixin = type("Mixin", (), scaled(parent, law))
            mixin.scaled_class = mixin
            return type("Mixed", (mixin, parent), {})
        cls = make_subclass(parent, law)
        return type("Grandchild", (cls,), {}) if how == "grandchild" else cls

    def make() -> Material:
        if name == "viscoelastic on changed base":
            return Viscoelastic(change(NeoHookean)(isotropic()), PRONY)
        if name == "viscoelastic":
            return change(Viscoelastic)(NeoHookean(isotropic()), PRONY)
        return change({"neo-hookean": NeoHookean, "hookean": Hookean}[name])(isotropic())

    mesh = bar_mesh(12)
    domain, loop = build(mesh, Tet4TotalLagrangian, [make]), build_loop(mesh, Tet4TotalLagrangian, [make])
    u = deformation(mesh)
    check_training(domain, solid_parts(loop), u[:, None])
    for owner in (domain, *loop.history):
        owner.set_time_step(0.1)
    domain.update_state(u=u)
    domain.assemble_internal_force_vector()
    loop.evaluate(u, energy=False)
    assert_stresses(domain.compute_element_stresses(), stress_loop(loop, u))


def test_user_material_with_its_own_output_stress() -> None:
    """A material that never heard of batches, with an output stress different from the one in the force."""

    class Aged(Material):
        factors = np.linspace(1.0, 2.0, 12)

        def compute_stress_and_tangent(self, deformation_gradient: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            raise AssertionError("output stresses must come from compute_stress")

        def compute_stress(self, deformation_gradient: np.ndarray, elem_index: int) -> np.ndarray:
            F = deformation_gradient
            return self.factors[elem_index] * (F.T @ F - np.identity(3))

    mesh = bar_mesh(12)
    domain, loop = build(mesh, Tet4TotalLagrangian, [Aged]), build_loop(mesh, Tet4TotalLagrangian, [Aged])
    domain.update_state(u=deformation(mesh))
    assert_stresses(domain.compute_element_stresses(), stress_loop(loop, deformation(mesh)))


# =============================================================================
# 7. Which kernels are used
# =============================================================================


@pytest.mark.parametrize("parent", [Tet4TotalLagrangian, Tet4Linear])
@pytest.mark.parametrize(
    "method", ["compute_nonlinear_force_and_tangent_stiffness", "compute_linear_stiffness_matrix", "gradients"]
)
def test_changed_elements(parent: type[Element], method: str) -> None:
    """
    Whatever single kernel a subclass changes, training and stresses follow the single kernels. The
    stiffness block is the tangent at rest, not ``compute_linear_stiffness_matrix``.
    """
    if method == "gradients":

        class Stretched(parent):  # type: ignore[misc, valid-type]
            def compute_volume_and_gradients(self, node_coords: np.ndarray) -> tuple[float, np.ndarray]:
                V, H = super().compute_volume_and_gradients(node_coords)
                return V, 1.1 * H

        cls: type[Element] = Stretched
    else:
        cls = make_subclass(parent, method)
    mesh, law = bar_mesh(15), MATERIALS["neo-hookean"]
    domain, loop = build(mesh, cls, [law]), build_loop(mesh, cls, [law])
    check_training(domain, solid_parts(loop), snapshots_of(mesh))
    u = deformation(mesh)
    domain.update_state(u=u)
    assert_stresses(domain.compute_element_stresses(), stress_loop(loop, u))


@pytest.mark.parametrize("kind", [Tet4TotalLagrangian, Tet4Linear, Shell3Corotational])
def test_no_single_kernel_is_called(monkeypatch: pytest.MonkeyPatch, kind: type[Element]) -> None:
    """A silent fallback to the loop gives right results, so only this test sees it."""
    mesh = bar_mesh(20)
    if kind is Shell3Corotational:
        surface = renumbered_surface(mesh)
        domain: Any = coupled(mesh, surface, skin(kind), [MATERIALS["viscoelastic"]])
        u = coupled_state(mesh, surface)
    else:
        domain, u = build(mesh, kind, [MATERIALS["viscoelastic"]]), deformation(mesh)

    def fail(*_: object, **__: object) -> None:
        raise AssertionError("a single-element kernel was called")

    single = "compute_nonlinear_force_and_tangent_stiffness"
    for cls in {kind, Tet4TotalLagrangian}:
        monkeypatch.setattr(next(c for c in cls.__mro__ if single in vars(c)), single, fail)
    for cls in (NeoHookean, Viscoelastic):
        monkeypatch.setattr(cls, "compute_stress_and_tangent", fail)
    monkeypatch.setattr(Viscoelastic, "compute_stress", fail)
    basis = random_basis(domain.n_dofs)
    ECSWTrainingMatrix.build(domain, basis, u, include_stiffness=True)
    if kind is not Shell3Corotational:
        ContactAwareECSWTrainingMatrix.build_joint(domain, basis, u, include_stiffness=True)
        monkeypatch.setattr(Tet4TotalLagrangian.__mro__[1], "compute_volume_and_gradients", fail)
        domain.set_time_step(0.1)
        domain.update_state(u=u)
        domain.compute_element_stresses()
