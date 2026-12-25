"""
Element access shared by the hyper-reduced models (ECSW and DEIM).

Both methods replace the assembly over the whole mesh by a few elements, evaluated one at a time
from their own nodal displacements u_e = Phi_e u_r. The helpers here refuse elements for which that
is not possible and evaluate one element with its own material history.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from psierra.domain.base import Domain
from psierra.element.base import Element


def check_elements_are_local(domain: Domain) -> None:
    """
    Raises ValueError if the force of an element depends on nodes outside the element.

    ``Tet4Fbar`` averages J over the elements around each node, so f_int is not a sum of
    f_e(u_e) that ECSW could weight or DEIM could sample.
    """
    element = getattr(domain, "solid_domain", domain).element_at(0)  # all regions use the same class
    if not element.is_local:
        raise ValueError(
            f"{type(element).__name__} cannot be hyper-reduced: its force also depends on the neighbouring "
            "elements, which a reduced model does not evaluate. Use Tet4TotalLagrangian or Tet10TotalLagrangian."
        )


def compute_element_force_and_tangent(
    element: Element, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Tangent (n, n) and internal force (n,) of one element, with the history of ``elem_index`` if it has one."""
    index = {"elem_index": elem_index} if getattr(element, "supports_element_indexing", False) else {}
    k_tan, f_int = element.compute_nonlinear_force_and_tangent_stiffness(node_coords, u_nodes, **index)
    return k_tan, f_int.ravel()


@contextmanager
def instantaneous_response(domain: Domain) -> Iterator[None]:
    """
    Sets the time step of the materials with history to 0 inside the block and restores it afterwards.

    With dt = 0 nothing relaxes: the stiffness has the instantaneous moduli, and the force at the
    last committed displacement is the force of the last commit.
    """
    active = [(material, material.dt) for material in domain.history_materials if material.dt]
    for material, _ in active:
        material.set_time_step(0.0)
    try:
        yield
    finally:
        for material, dt in active:
            material.set_time_step(dt)
