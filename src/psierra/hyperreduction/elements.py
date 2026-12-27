"""
Element access shared by the hyper-reduced models (ECSW and DEIM).

Both methods replace the assembly over the whole mesh by a few elements, evaluated one at a time
from their own nodal displacements u_e = Phi_e u_r. The helpers here refuse elements for which that
is not possible and evaluate one element with its own material history.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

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


def check_no_time_step(domain: Domain) -> None:
    """
    Raises ValueError if a material with history (viscoelastic) has a time step.

    The ECSW training knows displacements only. With a time step, the force would depend on the
    material history or on the relaxed moduli, and evaluating it could write the trial state.
    """
    for material in domain.history_materials:
        if material.dt is not None:
            raise ValueError(
                f"{type(material).__name__} already has a time step (dt = {material.dt:g} s), but the ECSW training "
                "ignores the material history: train on a domain with new material objects (domain.copy() keeps the time step)."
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


def compute_reference_force(model: Any, f_ext_r: np.ndarray) -> float:
    """
    Force scale of the relative residual: max(||f_ext_r||, lambda ||Phi_f^T K_fp u_p||, 1).

    The second term is the force of the prescribed displacements in the linear model
    (``model.f_r_prescribed``), so that a problem without external load has a scale too.
    """
    f_prescribed = getattr(model, "f_r_prescribed", None)
    scale = 0.0 if f_prescribed is None else abs(model.prescribed_factor) * float(np.linalg.norm(f_prescribed))
    return max(float(np.linalg.norm(f_ext_r)), scale, 1.0)
