"""
Element quantities projected onto the reduced basis, for the ECSW training matrices.

With the element sub-basis Phi_e = Phi[dofs_e, :] (n_e x r), column e of the training blocks is

    c_e^(k) = Phi_e^T f_e(u_e^(k))   (r,)          one block of r rows per snapshot k
    triu(Phi_e^T K_e(0) Phi_e)       (r (r+1)/2,)  optional stiffness rows

Reference: Farhat et al. (2014), IJNME 98(9), sec. 3.

Acceleration: elements with batched kernels (``has_batch_kernel``) are evaluated in blocks, the
others one by one. Phi_e is gathered per block, so the sub-bases of all elements (N_e x n_e x r
numbers) are never stored together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from psierra.domain.base import Domain
from psierra.domain.solid import _split_into_blocks
from psierra.element.base import Element, has_batch_kernel


@dataclass
class ElementGroup:
    """
    Elements that share one element object, and so one material.

    Attributes:
        element: Element object.
        columns: (p,) columns of the training matrix. Solid elements come first, then shell elements.
        node_coords: (p, k, 3) reference coordinates X [L].
        dofs: (p, n_e) global DOFs of the element, node by node.
    """

    element: Element
    columns: np.ndarray
    node_coords: np.ndarray
    dofs: np.ndarray


def list_element_groups(domain: Domain) -> list[ElementGroup]:
    """The elements of a SolidDomain, ShellDomain or CoupledSolidShellDomain, grouped by element object."""
    if hasattr(domain, "solid_domain") and hasattr(domain, "shell_domain"):
        solid, shell = domain.solid_domain, domain.shell_domain
        connectivity = shell.mesh.node_indices[shell.mesh.elements]  # node numbers of the solid mesh
        columns = solid.mesh.n_elements + np.arange(shell.mesh.n_elements)
        skin = ElementGroup(shell.element, columns, solid.mesh.nodes[connectivity], domain._shell_coupled_dofs)
        return [*list_element_groups(solid), skin]
    coords = domain.mesh.nodes[domain.mesh.elements]
    groups = getattr(domain, "_groups", None)  # one per region in a SolidDomain
    if groups is None:
        groups = [(domain.element, np.arange(domain.mesh.n_elements))]
    return [ElementGroup(element, ids, coords[ids], domain._element_dofs[ids]) for element, ids in groups]


def project_element_vectors(Phi_e: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """
    Rows c_e^(k) = Phi_e^T f_e^(k) of p elements, stacked by snapshot.

    Parameters:
    -----------
    Phi_e : np.ndarray of shape (p, n_e, r)
    vectors : np.ndarray of shape (p, n_e, m)
        Element vectors f_e of m snapshots.

    Returns:
    --------
    rows : np.ndarray of shape (m * r, p)
    """
    projected = Phi_e.transpose(0, 2, 1) @ vectors  # (p, r, m)
    return projected.transpose(2, 1, 0).reshape(-1, len(Phi_e))


def compute_projected_forces(domain: Domain, Phi: np.ndarray, snapshots: np.ndarray) -> np.ndarray:
    """
    Virtual work Phi_e^T f_e(u_e) of every element in every snapshot.

    No element index is given to the materials, because the snapshots carry no history: a
    viscoelastic material responds elastically. The callers refuse one with a time step (``check_no_time_step``).

    Parameters:
    -----------
    Phi : np.ndarray of shape (n_dofs, r)
    snapshots : np.ndarray of shape (n_dofs, m)

    Returns:
    --------
    A : np.ndarray of shape (m * r, N_e)
    """
    groups = list_element_groups(domain)
    n_modes, n_snapshots = Phi.shape[1], snapshots.shape[1]
    A = np.empty((n_snapshots * n_modes, sum(len(group.columns) for group in groups)), dtype=np.float64)
    for group in groups:
        for block in _split_into_blocks(np.arange(len(group.columns))):
            dofs = group.dofs[block]
            forces = _compute_block_forces(group.element, group.node_coords[block], snapshots[dofs])
            A[:, group.columns[block]] = project_element_vectors(Phi[dofs], forces)
    return A


def _compute_block_forces(element: Any, coords: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Internal forces (p, n_e, m) of p elements at m displacement states u (p, n_e, m)."""
    n_nodes, dofs_per_node = coords.shape[1], element.dofs_per_node
    states = np.moveaxis(u, 2, 0).reshape(u.shape[2], len(coords), n_nodes, dofs_per_node)
    forces = np.empty_like(u, dtype=np.float64)
    if has_batch_kernel(element, "compute_batch_forces"):
        reference = element.compute_batch_reference(coords)
        for k, u_k in enumerate(states):
            forces[:, :, k] = element.compute_batch_forces(reference, u_k)
    elif has_batch_kernel(element, "compute_batch_forces_and_tangents"):
        reference = element.compute_batch_reference(coords)
        for k, u_k in enumerate(states):
            forces[:, :, k] = element.compute_batch_forces_and_tangents(reference, u_k)[1]
    else:
        for k, u_k in enumerate(states):
            for e, (X, u_e) in enumerate(zip(coords, u_k, strict=True)):
                forces[e, :, k] = element.compute_nonlinear_force_and_tangent_stiffness(X, u_e)[1].ravel()
    return forces


def compute_projected_stiffness(domain: Domain, Phi: np.ndarray) -> np.ndarray:
    """
    Upper triangle of Phi_e^T K_e(0) Phi_e of every element, with the tangent at u = 0.

    Parameters:
    -----------
    Phi : np.ndarray of shape (n_dofs, r)

    Returns:
    --------
    A_stiff : np.ndarray of shape (r (r + 1) / 2, N_e)
    """
    groups = list_element_groups(domain)
    i, j = np.triu_indices(Phi.shape[1])
    A = np.empty((len(i), sum(len(group.columns) for group in groups)), dtype=np.float64)
    for group in groups:
        for block in _split_into_blocks(np.arange(len(group.columns))):
            Phi_e = Phi[group.dofs[block]]
            tangents = _compute_block_tangents_at_rest(group.element, group.node_coords[block])
            projected = Phi_e.transpose(0, 2, 1) @ (tangents @ Phi_e)
            A[:, group.columns[block]] = projected[:, i, j].T
    return A


def _compute_block_tangents_at_rest(element: Any, coords: np.ndarray) -> np.ndarray:
    """Tangents K_e(0) (p, n_e, n_e) of p elements."""
    u = np.zeros((*coords.shape[:2], element.dofs_per_node), dtype=np.float64)
    if has_batch_kernel(element, "compute_batch_forces_and_tangents"):
        return element.compute_batch_forces_and_tangents(element.compute_batch_reference(coords), u)[0]
    return np.stack(
        [element.compute_nonlinear_force_and_tangent_stiffness(X, u_e)[0] for X, u_e in zip(coords, u, strict=True)]
    )
