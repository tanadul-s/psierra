"""ECSW training ignores the material history, so it refuses a viscoelastic material with a time step."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv

from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import Element, Shell3Corotational, Tet4Linear, Tet4TotalLagrangian
from psierra.hyperreduction import ContactAwareECSWTrainingMatrix, ECSWTrainingMatrix
from psierra.material import Hookean, IsotropicElasticParameters, NeoHookean, Viscoelastic
from psierra.mesh import VolumetricMesh

BUILDERS = [ECSWTrainingMatrix.build, ContactAwareECSWTrainingMatrix.build_joint]


def make_domain(element: type[Element], n_elements: int) -> SolidDomain:
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])[:n_elements]
    edges = points[tets[:, 1:]] - points[tets[:, :1]]
    for e in np.flatnonzero(np.linalg.det(edges) < 0.0):
        tets[e, [2, 3]] = tets[e, [3, 2]]
    mesh = VolumetricMesh(pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points[: tets.max() + 1]))
    parameters = IsotropicElasticParameters()
    parameters.set_from_youngs_poisson(3000.0, 0.45, 1040e-6)
    material = Viscoelastic(NeoHookean(parameters), [(0.4, 0.1)])
    return SolidDomain(mesh, material, element(material))


def make_training_input(n_dofs: int) -> tuple[SimpleNamespace, np.ndarray]:
    Phi = np.linalg.qr(np.random.default_rng(0).normal(size=(n_dofs, 3)))[0]
    return SimpleNamespace(basis_matrix=Phi, n_modes=3), 1e-2 * Phi[:, :2]


# Tet4Linear used to train with the relaxed stiffness; a mesh of one element wrote the trial history.
@pytest.mark.parametrize("build", BUILDERS, ids=["ecsw", "joint"])
@pytest.mark.parametrize("n_elements", [1, 2])
@pytest.mark.parametrize("element", [Tet4Linear, Tet4TotalLagrangian])
@pytest.mark.parametrize("dt", [0.0, 0.05])
def test_time_step_is_refused_and_nothing_is_written(build, n_elements: int, element: type[Element], dt: float) -> None:
    domain = make_domain(element, n_elements)
    basis, snapshots = make_training_input(domain.n_dofs)
    build(domain, basis, snapshots, include_stiffness=True)  # allowed before a time step is set
    domain.set_time_step(dt)
    with pytest.raises(ValueError, match="already has a time step"):
        build(domain, basis, snapshots, include_stiffness=True)
    domain.commit_state()  # a written trial state would show here
    assert all(not np.any(array) for array in domain.get_history_variables().values())


def test_coupled_domain_is_refused() -> None:
    solid = make_domain(Tet4Linear, 2)
    skin = Hookean(solid.material.parameters)
    domain = CoupledSolidShellDomain(solid, ShellDomain(solid.mesh.surface, skin, Shell3Corotational(skin, 0.1)))
    basis, snapshots = make_training_input(domain.n_dofs)
    ECSWTrainingMatrix.build(domain, basis, snapshots)
    domain.set_time_step(0.05)
    with pytest.raises(ValueError, match="already has a time step"):
        ECSWTrainingMatrix.build(domain, basis, snapshots)
