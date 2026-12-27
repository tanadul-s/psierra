from __future__ import annotations

import numpy as np

from psierra.material.base import Material
from psierra.utility.inheritance import is_batched_method_current

# Methods behind the linear stiffness k_e
_LINEAR_STIFFNESS = (
    "compute_linear_stiffness_matrix",
    "compute_volume_and_gradients",
    "compute_linear_B_matrix",
    "compute_local_coordinate_system",
)
# Methods behind the nonlinear force and the strain energy
_NONLINEAR = (
    *_LINEAR_STIFFNESS,
    "compute_nonlinear_B_matrix",
    "compute_geometric_matrix",
    "compute_local_reference_stiffness",
)

# Batched kernel -> methods whose formula it repeats. List only methods it depends on: any other one
# that a subclass overrides would disable the kernel for no reason.
_BATCH_KERNELS: dict[str, tuple[str, ...]] = {
    "compute_batch_forces_and_tangents": ("compute_nonlinear_force_and_tangent_stiffness", *_NONLINEAR),
    "compute_batch_forces": ("compute_nonlinear_force_and_tangent_stiffness", *_NONLINEAR),
    "compute_batch_strain_energies": ("compute_strain_energy", *_NONLINEAR),
    "compute_batch_linear_stiffness_matrices": _LINEAR_STIFFNESS,
    "compute_batch_reference": ("compute_volume_and_gradients",),
    "compute_batch_mass_matrices": ("compute_mass_matrix",),
}


def has_batch_kernel(element: object, name: str) -> bool:
    """
    True if ``element`` has the batched kernel ``name`` and it matches its element kernels.

    A subclass that overrides only the element kernel (e.g. ``Tet4Fbar`` of
    ``Tet4TotalLagrangian``), or a method it calls, inherits a batched kernel of a different
    formulation; see ``is_batched_method_current``.

    Parameters:
    -----------
    element : object
        Element object.
    name : str
        One of the ``compute_batch_*`` methods, e.g. ``"compute_batch_forces"``.
    """
    return is_batched_method_current(type(element), name, _BATCH_KERNELS[name])


class Element:
    """
    Base class for all finite elements in psierra.

    Manages the association with a constitutive MaterialModel model and establishes
    the standard interface for element kinematic computations, stiffness, mass,
    and internal force assembly.

    Parameters:
    -----------
    material : MaterialModel
        The constitutive material model associated with this element.
    """

    def __init__(self, material: Material) -> None:
        self._material = material

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def material(self) -> Material:
        """The constitutive material model for this element."""
        return self._material

    @material.setter
    def material(self, mat: Material) -> None:
        self._material = mat

    @property
    def nodes_per_element(self) -> int:
        """Number of nodes that define this element (e.g. 4 for Tet4, 8 for Hex8)."""
        raise NotImplementedError("Subclasses must implement nodes_per_element.")

    @property
    def dofs_per_node(self) -> int:
        """Number of degrees of freedom per node (3 for 3D translation: ux, uy, uz)."""
        return 3

    @property
    def dofs_per_element(self) -> int:
        """Total degrees of freedom for the element (nodes_per_element * dofs_per_node)."""
        return self.nodes_per_element * self.dofs_per_node

    @property
    def is_local(self) -> bool:
        """True if the force of an element depends only on the displacement of its own nodes."""
        return True

    # =========================================================================
    # Linear FEM Interface
    # =========================================================================

    def compute_linear_stiffness_matrix(self, node_coords: np.ndarray) -> np.ndarray:
        """
        Computes the local linear element stiffness matrix k_e.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (nodes_per_element, 3)
            Reference coordinates X of the element vertices.

        Returns:
        --------
        k_e : np.ndarray of shape (dofs_per_element, dofs_per_element)
            Local stiffness matrix.
        """
        raise NotImplementedError("Subclasses must implement compute_linear_stiffness_matrix.")

    def compute_mass_matrix(self, volume: float) -> np.ndarray:
        """
        Computes the local consistent element mass matrix m_e.

        Parameters:
        -----------
        volume : float
            Element volume.

        Returns:
        --------
        m_e : np.ndarray of shape (dofs_per_element, dofs_per_element)
            Local consistent mass matrix.
        """
        raise NotImplementedError("Subclasses must implement compute_mass_matrix.")

    @property
    def n_material_points(self) -> int:
        """Points per element with their own material history: 1 for constant-strain elements."""
        return 1

    # =========================================================================
    # Nonlinear (Total Lagrangian) FEM Interface
    # =========================================================================

    def compute_nonlinear_force_and_tangent_stiffness(
        self, node_coords: np.ndarray, u_nodes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the local tangent stiffness matrix k_tan and internal force vector f_int
        for the given deformed configuration u.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (nodes_per_element, 3)
            Reference coordinates X of the element vertices.
        u_nodes : np.ndarray of shape (nodes_per_element, 3)
            Current nodal displacements u.

        Returns:
        --------
        k_tan : np.ndarray of shape (dofs_per_element, dofs_per_element)
            Tangent stiffness matrix: k_mat + k_geo.
        f_int : np.ndarray of shape (dofs_per_element,)
            Internal force vector.
        """
        raise NotImplementedError("Subclasses must implement compute_nonlinear_force_and_tangent_stiffness.")

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """
        Element strain energy Pi_e(u) [F*L] whose gradient is the element internal
        force: d Pi_e / d u = f_int (verified by finite differences in the tests).

        Elements whose internal force is not the gradient of an energy raise
        NotImplementedError; analyses then use residual-norm backtracking
        (contact contract §3.1).
        """
        raise NotImplementedError(f"{type(self).__name__} has no strain energy.")
