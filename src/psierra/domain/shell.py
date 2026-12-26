from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
import scipy.sparse as spsp

from psierra.domain.base import Domain
from psierra.domain.solid import _split_into_blocks
from psierra.element.base import Element, has_batch_kernel
from psierra.material.base import Material
from psierra.mesh.surface import SurfaceMesh
from psierra.utility.assembly import (
    assemble_sparse_matrix,
    assemble_vector,
    create_coo_sparsity_indices,
)
from psierra.utility.indexing import compute_element_dofs


class ShellDomain(Domain):
    """
    Structural Shell Domain in psierra.

    Binds a 2D surface mesh (SurfaceMesh), constitutive material model (Material),
    and a shell element formulation (Shell3 or Shell6), managing global assembly
    of 6-DOF-per-node stiffness and mass matrices.

    Degrees of Freedom per Node (6 DOFs):
      [u_x, u_y, u_z, theta_x, theta_y, theta_z]
    Total DOFs: 6 * N_nodes.

    Shell elements keep no material history, so a material with one (viscoelastic) raises ValueError.

    Acceleration: elements with batched kernels (``has_batch_kernel``) are evaluated in blocks,
    the others one by one, as in ``SolidDomain``.
    """

    def __init__(
        self,
        mesh: SurfaceMesh,
        material: Material,
        element: Element,
    ) -> None:
        if hasattr(material, "commit_state"):
            raise ValueError(
                f"Shell elements keep no material history, so {type(material).__name__} would respond "
                "elastically: give the shell an elastic material."
            )
        self.mesh = mesh
        self.material = material
        self.element = element

        # Bind material to element
        self.element.material = self.material

        self._n_dofs = self.mesh.n_nodes * self.element.dofs_per_node

        # 1. Kinematic state vectors (6 DOFs per node)
        self.u = np.zeros(self._n_dofs, dtype=np.float64)  # Displacement & Rotation
        self.v = np.zeros(self._n_dofs, dtype=np.float64)  # Velocity
        self.a = np.zeros(self._n_dofs, dtype=np.float64)  # Acceleration

        # 2. Precompute element DOF map & COO sparsity indices
        self._element_dofs = compute_element_dofs(self.mesh.elements, dofs_per_node=self.element.dofs_per_node)
        self._sparsity_rows, self._sparsity_cols = create_coo_sparsity_indices(self._element_dofs)

        # 3. Preallocated local element buffers
        n_elems = self.mesh.n_elements
        n_elem_dofs = self.element.dofs_per_element
        self._k_local_buffer = np.zeros((n_elems, n_elem_dofs, n_elem_dofs), dtype=np.float64)
        self._m_local_buffer = np.zeros((n_elems, n_elem_dofs, n_elem_dofs), dtype=np.float64)
        self._f_local_buffer = np.zeros((n_elems, n_elem_dofs), dtype=np.float64)

    # =========================================================================
    # Properties
    # =========================================================================

    def element_at(self, elem_index: int) -> Element:
        """The element object of one element of the mesh; a shell domain has one for all."""
        if not 0 <= elem_index < self.mesh.n_elements:
            raise IndexError(f"Element {elem_index} is not in the mesh ({self.mesh.n_elements} elements).")
        return self.element

    @property
    def n_dofs(self) -> int:
        """Total degrees of freedom in the shell domain (6 * N_nodes)."""
        return self._n_dofs

    @property
    def displacement(self) -> np.ndarray:
        """Nodal translational displacements (N_nodes, 3) as a zero-copy view."""
        return self.u.reshape(-1, 6)[:, :3]

    @property
    def velocity(self) -> np.ndarray:
        """Nodal translational velocities (N_nodes, 3) as a zero-copy view."""
        return self.v.reshape(-1, 6)[:, :3]

    @property
    def acceleration(self) -> np.ndarray:
        """Nodal translational accelerations (N_nodes, 3) as a zero-copy view."""
        return self.a.reshape(-1, 6)[:, :3]

    @property
    def rotation(self) -> np.ndarray:
        """Nodal rotational angles (N_nodes, 3) as a zero-copy view."""
        return self.u.reshape(-1, 6)[:, 3:]

    @property
    def current_nodes(self) -> np.ndarray:
        """Current spatial coordinates x = X + u."""
        return self.mesh.nodes + self.displacement

    # =========================================================================
    # State Management
    # =========================================================================

    def update_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
    ) -> None:
        """Updates kinematic state vectors."""
        if u is not None:
            self.u[:] = u
        if v is not None:
            self.v[:] = v
        if a is not None:
            self.a[:] = a

    # =========================================================================
    # Matrix Assemblies
    # =========================================================================

    def _compute_element_stiffness(self, coords: np.ndarray) -> None:
        """Fills the stiffness buffer with the linear stiffness of all elements, coordinates (n_elements, k, 3)."""
        if has_batch_kernel(self.element, "compute_batch_linear_stiffness_matrices"):
            for block in _split_into_blocks(np.arange(len(coords))):
                reference = self.element.compute_batch_reference(coords[block])
                self._k_local_buffer[block] = self.element.compute_batch_linear_stiffness_matrices(reference)
            return
        for e, X in enumerate(coords):
            self._k_local_buffer[e] = self.element.compute_linear_stiffness_matrix(X)

    def _compute_element_forces(self, coords: np.ndarray, u: np.ndarray, tangents: bool) -> None:
        """
        Fills the element force buffer, and the stiffness buffer with the tangents if ``tangents``.

        Used for this domain and for the shell part of ``CoupledSolidShellDomain``, which have
        different DOF numbering, so the element values are passed in.

        Parameters:
        -----------
        coords : np.ndarray of shape (n_elements, k, 3)
            Reference coordinates of the k nodes of each element.
        u : np.ndarray of shape (n_elements, k, 6)
            Displacements and rotations of the same nodes.
        tangents : bool
        """
        if has_batch_kernel(self.element, "compute_batch_forces_and_tangents"):
            for block in _split_into_blocks(np.arange(len(coords))):
                reference = self.element.compute_batch_reference(coords[block])
                K, self._f_local_buffer[block] = self.element.compute_batch_forces_and_tangents(reference, u[block])
                if tangents:
                    self._k_local_buffer[block] = K
            return
        for e, (X, u_e) in enumerate(zip(coords, u, strict=True)):
            K, self._f_local_buffer[e] = self.element.compute_nonlinear_force_and_tangent_stiffness(X, u_e)
            if tangents:
                self._k_local_buffer[e] = K

    def _get_element_displacements(self) -> np.ndarray:
        """Displacements and rotations of the element nodes, shape (n_elements, k, 6)."""
        return self.u[self._element_dofs].reshape(self.mesh.n_elements, -1, self.element.dofs_per_node)

    def assemble_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles and returns the global sparse shell stiffness matrix K.
        """
        self._compute_element_stiffness(self.mesh.nodes[self.mesh.elements])

        return assemble_sparse_matrix(
            element_matrices=self._k_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self._n_dofs,
        )

    def assemble_mass_matrix(self) -> spsp.csr_matrix:
        """
        Assembles and returns the global sparse shell consistent mass matrix M.
        """
        n_elems = self.mesh.n_elements
        nodes = self.mesh.nodes
        elements = self.mesh.elements

        for e in range(n_elems):
            elem_nodes = elements[e]
            coords = nodes[elem_nodes]
            self._m_local_buffer[e] = self.element.compute_mass_matrix(node_coords=coords)

        return assemble_sparse_matrix(
            element_matrices=self._m_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self._n_dofs,
        )

    def assemble_internal_force_vector(self) -> np.ndarray:
        """
        Assembles the global internal nodal force vector f_int(u) from current element states.

        Returns:
        --------
        f_int : np.ndarray of shape (n_dofs,)
        """
        self._compute_element_forces(
            self.mesh.nodes[self.mesh.elements], self._get_element_displacements(), tangents=False
        )
        return assemble_vector(
            element_vectors=self._f_local_buffer,
            element_dofs=self._element_dofs,
            total_dofs=self._n_dofs,
        )

    def compute_strain_energy(self) -> float:
        """Strain energy sum_e Pi_e(u_e) [F*L]; NotImplementedError for elements without one."""
        nodes = self.mesh.nodes
        elements = self.mesh.elements
        u_reshaped = self.u.reshape(-1, self.element.dofs_per_node)
        return float(
            sum(
                self.element.compute_strain_energy(nodes[elements[e]], u_reshaped[elements[e]])
                for e in range(self.mesh.n_elements)
            )
        )

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles the global tangent stiffness matrix K_tan(u) for nonlinear solvers.

        Returns:
        --------
        K_tan : spsp.csr_matrix of shape (n_dofs, n_dofs)
        """
        self._compute_element_forces(
            self.mesh.nodes[self.mesh.elements], self._get_element_displacements(), tangents=True
        )
        return assemble_sparse_matrix(
            element_matrices=self._k_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self._n_dofs,
        )

    # =========================================================================
    # Visualization & Export
    # =========================================================================

    def to_pyvista(
        self,
        factor: float = 0.0,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        include_cell_data: dict[str, np.ndarray] | None = None,
    ) -> pv.UnstructuredGrid:
        """
        Creates a PyVista UnstructuredGrid representing the shell.

        Parameters:
        -----------
        factor : float, default=0.0
            Displacement magnification factor for coordinate warping.
            When 0.0 (default), exports the initial reference mesh geometry, allowing
            users to apply 'Warp By Vector' in ParaView to inspect both initial and
            deformed states interactively.
        include_stresses : bool, default=False
            Accepted as in ``SolidDomain.to_pyvista``, but adds nothing: there is no shell stress output.
        smooth_to_nodes : bool, default=False
            If True, interpolates cell data to point data.
        include_cell_data : dict[str, np.ndarray], optional
            Extra element-wise arrays.
        """
        deformed_poly = self.mesh.polydata.copy(deep=True)
        if factor != 0.0:
            deformed_poly.points = self.mesh.nodes + factor * self.displacement
        deformed_poly.point_data["Displacement"] = self.displacement
        deformed_poly.point_data["Rotation"] = self.rotation
        if np.any(self.v != 0.0) or np.any(self.a != 0.0):
            deformed_poly.point_data["Velocity"] = self.velocity
            deformed_poly.point_data["Acceleration"] = self.acceleration
        for name, array in (include_cell_data or {}).items():
            deformed_poly.cell_data[name] = array
        if smooth_to_nodes:
            deformed_poly = deformed_poly.cell_data_to_point_data()
        deformed_poly.set_active_scalars("Displacement")

        if isinstance(deformed_poly, pv.PolyData):
            return deformed_poly.cast_to_unstructured_grid()
        return deformed_poly

    def save_state(self, filepath: Path, factor: float = 0.0, **kwargs) -> None:
        """
        Exports the shell state to disk as a VTK UnstructuredGrid (.vtu).
        By default (factor=0.0), exports the initial reference geometry with attached
        displacement and rotation vectors for interactive ParaView warping.
        """
        filepath = Path(filepath)
        if filepath.suffix != ".vtu":
            filepath = filepath.with_suffix(".vtu")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        grid = self.to_pyvista(factor=factor)
        grid.save(str(filepath))
