from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
import scipy.sparse as spsp

from psierra.domain.base import Domain
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.exchange.writer import SimulationWriter
from psierra.material.base import Material
from psierra.mesh.volumetric import VolumetricMesh
from psierra.utility.assembly import (
    assemble_sparse_matrix,
    create_coo_sparsity_indices,
)
from psierra.utility.export import missing_values


class CoupledSolidShellDomain(Domain):
    """
    Coupled Solid-Shell Continuum Domain in psierra.

    Monolithically couples a 3D solid continuum body (SolidDomain) with a 2D
    structural shell layer (ShellDomain) adhering to its outer boundary skin.

    Kinematic Coupling:
      - 3D Solid Nodes: 3 translational DOFs [u_x, u_y, u_z] per node (0 ... 3*N_solid - 1).
      - Boundary Shell Nodes: Share the 3 translational DOFs of the solid core, and add
        3 rotational DOFs [theta_x, theta_y, theta_z] per surface node
        (3*N_solid ... 3*N_solid + 3*N_surf - 1).

    Total Coupled DOFs = 3 * N_solid_nodes + 3 * N_shell_nodes.

    This formulation guarantees exact C^0 displacement continuity across the
    solid-shell interface without penalty multipliers, master-slave constraints,
    or interfacial slip.
    """

    def __init__(
        self,
        solid_domain: SolidDomain,
        shell_domain: ShellDomain,
    ) -> None:
        self.solid_domain = solid_domain
        self.shell_domain = shell_domain

        if self.shell_domain.mesh.node_indices is None:
            raise ValueError(
                "ShellDomain surface mesh must have 'node_indices' mapping surface nodes "
                "to parent VolumetricMesh nodes (e.g. from vmesh.surface)."
            )

        self._n_solid_nodes = self.solid_domain.mesh.n_nodes
        self._n_surf_nodes = self.shell_domain.mesh.n_nodes
        self._n_solid_dofs = 3 * self._n_solid_nodes
        self._n_shell_rot_dofs = 3 * self._n_surf_nodes
        self._n_dofs = self._n_solid_dofs + self._n_shell_rot_dofs

        # 1. Unified Kinematic State Vectors
        self.u = np.zeros(self._n_dofs, dtype=np.float64)
        self.v = np.zeros(self._n_dofs, dtype=np.float64)
        self.a = np.zeros(self._n_dofs, dtype=np.float64)

        # 2. Precompute Coupled DOF Map for Shell Elements
        # Each shell node has 6 DOFs in the unified system:
        # [3*gk, 3*gk+1, 3*gk+2] (translational, shared with solid)
        # [3*N_solid + 3*sk, 3*N_solid + 3*sk+1, 3*N_solid + 3*sk+2] (rotational)
        n_shell_elems = self.shell_domain.mesh.n_elements
        nodes_per_shell = self.shell_domain.element.nodes_per_element
        dofs_per_shell_elem = self.shell_domain.element.dofs_per_element

        self._shell_coupled_dofs = np.zeros((n_shell_elems, dofs_per_shell_elem), dtype=np.int64)
        node_indices = self.shell_domain.mesh.node_indices

        for e in range(n_shell_elems):
            s_conn = self.shell_domain.mesh.elements[e]
            g_conn = node_indices[s_conn]
            for k in range(nodes_per_shell):
                sk = s_conn[k]
                gk = g_conn[k]
                # Translational DOFs
                self._shell_coupled_dofs[e, k * 6 : k * 6 + 3] = [
                    3 * gk,
                    3 * gk + 1,
                    3 * gk + 2,
                ]
                # Rotational DOFs
                self._shell_coupled_dofs[e, k * 6 + 3 : k * 6 + 6] = [
                    self._n_solid_dofs + 3 * sk,
                    self._n_solid_dofs + 3 * sk + 1,
                    self._n_solid_dofs + 3 * sk + 2,
                ]

        self._shell_sparsity_rows, self._shell_sparsity_cols = create_coo_sparsity_indices(self._shell_coupled_dofs)

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def mesh(self) -> VolumetricMesh:
        """Access underlying VolumetricMesh of the solid core."""
        return self.solid_domain.mesh

    @property
    def n_dofs(self) -> int:
        """Total degrees of freedom in the coupled solid-shell system."""
        return self._n_dofs

    @property
    def displacement(self) -> np.ndarray:
        """Nodal translational displacements (N_solid_nodes, 3)."""
        return self.solid_domain.displacement

    @property
    def velocity(self) -> np.ndarray:
        """Nodal translational velocities (N_solid_nodes, 3)."""
        return self.solid_domain.velocity

    @property
    def acceleration(self) -> np.ndarray:
        """Nodal translational accelerations (N_solid_nodes, 3)."""
        return self.solid_domain.acceleration

    @property
    def current_nodes(self) -> np.ndarray:
        """Current spatial coordinates of solid continuum nodes."""
        return self.solid_domain.current_nodes

    @property
    def current_surface_nodes(self) -> np.ndarray:
        """Current spatial coordinates of boundary surface nodes."""
        return self.solid_domain.current_surface_nodes

    # =========================================================================
    # State Management
    # =========================================================================

    def update_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
    ) -> None:
        """Updates kinematic state across both solid and shell domains."""
        if u is not None:
            self.u[:] = u
            u_solid = self.u[: self._n_solid_dofs]
            self.solid_domain.update_state(u=u_solid)

            # Map to shell domain state
            u_shell = np.zeros(self.shell_domain.n_dofs, dtype=np.float64)
            node_indices = self.shell_domain.mesh.node_indices
            for sk, gk in enumerate(node_indices):
                u_shell[sk * 6 : sk * 6 + 3] = u_solid[gk * 3 : gk * 3 + 3]
                u_shell[sk * 6 + 3 : sk * 6 + 6] = self.u[self._n_solid_dofs + 3 * sk : self._n_solid_dofs + 3 * sk + 3]
            self.shell_domain.update_state(u=u_shell)

        if v is not None:
            self.v[:] = v
            self.solid_domain.update_state(v=self.v[: self._n_solid_dofs])

        if a is not None:
            self.a[:] = a
            self.solid_domain.update_state(a=self.a[: self._n_solid_dofs])

    def reset_state(self) -> None:
        """Resets displacement, velocity, acceleration and the material history to zero."""
        zeros = np.zeros(self._n_dofs, dtype=np.float64)
        self.update_state(u=zeros, v=zeros, a=zeros)
        self.solid_domain.reset_state()

    # The history belongs to the solid; shell elements have none (see ShellDomain).

    @property
    def history_materials(self) -> list[Material]:
        """The materials of the solid that keep a history (e.g. viscoelastic)."""
        return self.solid_domain.history_materials

    def set_time_step(self, dt: float) -> None:
        """Sets the active time increment for the materials of the solid."""
        self.solid_domain.set_time_step(dt)

    def commit_state(self) -> None:
        """Commits the material history of the solid at the converged state."""
        self.solid_domain.commit_state()

    def revert_state(self) -> None:
        """Returns the material history of the solid to the last committed state."""
        self.solid_domain.revert_state()

    def get_history_variables(self) -> dict[str, np.ndarray]:
        """Returns the history variables of the solid (``SolidDomain.get_history_variables``)."""
        return self.solid_domain.get_history_variables()

    def set_history_variables(self, vars: dict[str, np.ndarray]) -> None:
        """Restores the history variables of the solid (``SolidDomain.set_history_variables``)."""
        self.solid_domain.set_history_variables(vars)

    # =========================================================================
    # Matrix Assemblies
    # =========================================================================

    def _expand_solid_matrix(self, K_solid: spsp.csr_matrix) -> spsp.csr_matrix:
        """Pads a solid matrix (3 N_solid square) with zero rotational rows and columns to the coupled size.

        The solid DOFs come first in the coupled numbering, so only the shape changes.
        """
        K = K_solid.copy()
        K.resize((self._n_dofs, self._n_dofs))
        return K

    def assemble_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles and returns the unified monolithic sparse stiffness matrix K.
        Combines 3D solid continuum elements and 2D surface shell elements.

        The solid block is ``SolidDomain.assemble_stiffness_matrix``, so it includes
        couplings between elements (the nodal J_bar of Tet4Fbar).
        """
        # 1. Solid stiffness
        K_solid = self._expand_solid_matrix(self.solid_domain.assemble_stiffness_matrix())
        solid_nodes = self.solid_domain.mesh.nodes

        # 2. Shell stiffness
        n_shell_elems = self.shell_domain.mesh.n_elements
        node_indices = self.shell_domain.mesh.node_indices
        shell_elems = self.shell_domain.mesh.elements

        for e in range(n_shell_elems):
            coords = solid_nodes[node_indices[shell_elems[e]]]
            self.shell_domain._k_local_buffer[e] = self.shell_domain.element.compute_linear_stiffness_matrix(coords)

        K_shell = assemble_sparse_matrix(
            self.shell_domain._k_local_buffer,
            rows=self._shell_sparsity_rows,
            cols=self._shell_sparsity_cols,
            total_dofs=self._n_dofs,
        )

        return K_solid + K_shell

    def assemble_mass_matrix(self) -> spsp.csr_matrix:
        """
        Assembles and returns the unified monolithic sparse consistent mass matrix M.
        """
        # 1. Solid mass, with the density of each region
        M_solid = self._expand_solid_matrix(self.solid_domain.assemble_mass_matrix())

        # 2. Shell mass
        n_shell_elems = self.shell_domain.mesh.n_elements
        node_indices = self.shell_domain.mesh.node_indices
        shell_elems = self.shell_domain.mesh.elements
        solid_nodes = self.solid_domain.mesh.nodes

        for e in range(n_shell_elems):
            coords = solid_nodes[node_indices[shell_elems[e]]]
            self.shell_domain._m_local_buffer[e] = self.shell_domain.element.compute_mass_matrix(node_coords=coords)

        M_shell = assemble_sparse_matrix(
            self.shell_domain._m_local_buffer,
            rows=self._shell_sparsity_rows,
            cols=self._shell_sparsity_cols,
            total_dofs=self._n_dofs,
        )

        return M_solid + M_shell

    def assemble_internal_force_vector(self) -> np.ndarray:
        """
        Assembles the monolithic internal force vector f_int(u) combining
        solid continuum and boundary shell skin elements.
        """
        f_int = np.zeros(self._n_dofs, dtype=np.float64)

        # 1. Solid internal force vector
        f_solid = self.solid_domain.assemble_internal_force_vector()
        f_int[: self._n_solid_dofs] += f_solid

        # 2. Shell internal forces mapped to coupled DOFs
        n_shell_elems = self.shell_domain.mesh.n_elements
        node_indices = self.shell_domain.mesh.node_indices
        shell_elems = self.shell_domain.mesh.elements
        solid_nodes = self.solid_domain.mesh.nodes

        for e in range(n_shell_elems):
            s_conn = shell_elems[e]
            g_conn = node_indices[s_conn]
            coords = solid_nodes[g_conn]

            # Collect element kinematic state (translations + rotations)
            u_elem = np.zeros((len(s_conn), 6), dtype=np.float64)
            for k in range(len(s_conn)):
                sk = s_conn[k]
                gk = g_conn[k]
                u_elem[k, :3] = self.u[3 * gk : 3 * gk + 3]
                u_elem[k, 3:] = self.u[self._n_solid_dofs + 3 * sk : self._n_solid_dofs + 3 * sk + 3]

            _, f_int_elem = self.shell_domain.element.compute_nonlinear_force_and_tangent_stiffness(coords, u_elem)
            dofs = self._shell_coupled_dofs[e]
            f_int[dofs] += f_int_elem

        return f_int

    def compute_strain_energy(self) -> float:
        """Strain energy of the solid plus the shell skin on the coupled DOFs [F*L]."""
        energy = self.solid_domain.compute_strain_energy()
        node_indices = self.shell_domain.mesh.node_indices
        solid_nodes = self.solid_domain.mesh.nodes
        for e, s_conn in enumerate(self.shell_domain.mesh.elements):
            g_conn = node_indices[s_conn]
            u_elem = self.u[self._shell_coupled_dofs[e]].reshape(len(s_conn), 6)
            energy += self.shell_domain.element.compute_strain_energy(solid_nodes[g_conn], u_elem)
        return float(energy)

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles the monolithic tangent stiffness matrix K_tan(u) combining
        solid continuum and boundary shell skin elements.

        The solid block is ``SolidDomain.assemble_tangent_stiffness_matrix``: the
        tangent of the same solid force that ``assemble_internal_force_vector`` uses,
        including the J_bar coupling of Tet4Fbar and the material history index.
        """
        # 1. Solid tangent stiffness
        K_solid = self._expand_solid_matrix(self.solid_domain.assemble_tangent_stiffness_matrix())
        solid_nodes = self.solid_domain.mesh.nodes

        # 2. Shell tangent stiffness
        n_shell_elems = self.shell_domain.mesh.n_elements
        node_indices = self.shell_domain.mesh.node_indices
        shell_elems = self.shell_domain.mesh.elements

        for e in range(n_shell_elems):
            s_conn = shell_elems[e]
            g_conn = node_indices[s_conn]
            coords = solid_nodes[g_conn]

            u_elem = np.zeros((len(s_conn), 6), dtype=np.float64)
            for k in range(len(s_conn)):
                sk = s_conn[k]
                gk = g_conn[k]
                u_elem[k, :3] = self.u[3 * gk : 3 * gk + 3]
                u_elem[k, 3:] = self.u[self._n_solid_dofs + 3 * sk : self._n_solid_dofs + 3 * sk + 3]

            k_tan_elem, _ = self.shell_domain.element.compute_nonlinear_force_and_tangent_stiffness(coords, u_elem)
            self.shell_domain._k_local_buffer[e] = k_tan_elem

        K_shell = assemble_sparse_matrix(
            self.shell_domain._k_local_buffer,
            rows=self._shell_sparsity_rows,
            cols=self._shell_sparsity_cols,
            total_dofs=self._n_dofs,
        )

        return K_solid + K_shell

    # =========================================================================
    # Visualization & Export
    # =========================================================================

    def to_pyvista_solid(
        self,
        factor: float = 0.0,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        include_cell_data: dict[str, np.ndarray] | None = None,
    ) -> pv.UnstructuredGrid:
        """
        Exports the solid continuum mesh of the coupled domain.
        """
        return self.solid_domain.to_pyvista(
            factor=factor,
            include_stresses=include_stresses,
            smooth_to_nodes=smooth_to_nodes,
            include_cell_data=include_cell_data,
        )

    def to_pyvista_shell(self, factor: float = 0.0) -> pv.UnstructuredGrid:
        """
        Exports the shell skin mesh of the coupled domain.
        """
        return self.shell_domain.to_pyvista(factor=factor)

    def to_pyvista(
        self,
        factor: float = 0.0,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        include_cell_data: dict[str, np.ndarray] | None = None,
    ) -> pv.UnstructuredGrid:
        """
        Exports a unified, multi-domain PyVista UnstructuredGrid representing both
        solid continuum elements (Domain ID=0) and shell skin elements (Domain ID=1).

        This allows users in ParaView to inspect either or both domains via the
        Threshold filter ('Domain ID' or 'Domain Name'), eliminating the need to save
        solid and shell meshes to separate files.

        Parameters:
        -----------
        factor : float, default=0.0
            Displacement magnification factor for coordinate warping.
            0.0 exports reference geometry with displacement vectors attached for
            interactive ParaView 'Warp By Vector'.
        include_stresses : bool, default=False
            If True, evaluates and attaches stresses.
        smooth_to_nodes : bool, default=False
            If True, projects cell stresses to nodal averages.
        include_cell_data : dict[str, np.ndarray] | None, default=None
            Additional cell-wise attributes of the solid elements to attach.

        The cell arrays of the solid (stresses, "Region", ``include_cell_data``) have no value on
        the shell elements, which get NaN, or -1 in integer arrays. Use 'Domain ID' to tell
        the two apart, not the value -1.
        """
        grid_solid = self.solid_domain.to_pyvista(
            factor=factor,
            include_stresses=include_stresses,
            smooth_to_nodes=smooth_to_nodes,
            include_cell_data=include_cell_data,
        )

        n_solid_cells = grid_solid.n_cells
        n_shell_cells = self.shell_domain.mesh.n_elements
        node_indices = self.shell_domain.mesh.node_indices
        nodes_per_shell = self.shell_domain.element.nodes_per_element

        shell_cell_type = pv.CellType.TRIANGLE if nodes_per_shell == 3 else pv.CellType.QUADRATIC_TRIANGLE
        shell_elems_global = node_indices[self.shell_domain.mesh.elements]

        shell_cells = np.column_stack(
            [
                np.full(n_shell_cells, nodes_per_shell, dtype=np.int64),
                shell_elems_global,
            ]
        ).ravel()

        combined_cells = np.concatenate([grid_solid.cells, shell_cells])
        combined_types = np.concatenate(
            [
                grid_solid.celltypes,
                np.full(n_shell_cells, shell_cell_type, dtype=np.uint8),
            ]
        )

        unified_grid = pv.UnstructuredGrid(combined_cells, combined_types, grid_solid.points)

        # Solid cell data; no value on the shell cells
        for name, array in grid_solid.cell_data.items():
            values = np.asarray(array)
            unified_grid.cell_data[name] = np.concatenate([values, missing_values(values, n_shell_cells)])

        # Label domains for ParaView thresholding
        domain_id = np.concatenate(
            [
                np.zeros(n_solid_cells, dtype=np.int32),
                np.ones(n_shell_cells, dtype=np.int32),
            ]
        )
        unified_grid.cell_data["Domain ID"] = domain_id
        unified_grid.cell_data["Domain Name"] = np.array(["Solid"] * n_solid_cells + ["Shell"] * n_shell_cells)

        # Attach all point data from solid domain (Displacement vectors, etc.)
        for name, array in grid_solid.point_data.items():
            unified_grid.point_data[name] = array

        # Attach rotation vectors to point data (surface nodes have rotations, interior nodes zero)
        rotations = np.zeros((self._n_solid_nodes, 3), dtype=np.float64)
        for sk, gk in enumerate(node_indices):
            rotations[gk] = self.u[self._n_solid_dofs + 3 * sk : self._n_solid_dofs + 3 * sk + 3]
        unified_grid.point_data["Rotation"] = rotations
        unified_grid.set_active_scalars("Displacement")

        return unified_grid

    def save_solid_state(self, filepath: Path, **kwargs) -> None:
        """
        Exports the solid continuum state to disk as a VTU unstructured mesh (.vtu).
        """
        filepath = Path(filepath)
        if filepath.suffix != ".vtu":
            filepath = filepath.with_suffix(".vtu")
        self.solid_domain.save_state(filepath, **kwargs)

    def save_shell_state(self, filepath: Path, **kwargs) -> None:
        """
        Exports the shell skin state to disk as a VTU unstructured mesh (.vtu).
        """
        filepath = Path(filepath)
        if filepath.suffix != ".vtu":
            filepath = filepath.with_suffix(".vtu")
        self.shell_domain.save_state(filepath, **kwargs)

    def save_pvd(
        self,
        filepath: Path,
        timestep: float | None = None,
        factor: float = 0.0,
        **kwargs,
    ) -> None:
        """
        Exports both solid continuum and shell skin as .vtu files and creates
        a master ParaView Data (.pvd) collection linking them together.
        """
        filepath = Path(filepath)
        if filepath.suffix != ".pvd":
            filepath = filepath.with_suffix(".pvd")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        stem = filepath.stem
        solid_file = filepath.parent / f"{stem}_solid.vtu"
        shell_file = filepath.parent / f"{stem}_shell.vtu"

        self.save_solid_state(solid_file, factor=factor, **kwargs)
        self.save_shell_state(shell_file, factor=factor, **kwargs)

        with SimulationWriter(filepath, format="pvd") as writer:
            writer.add_dataset(filename=solid_file.name, timestep=timestep, part=0, group="solid")
            writer.add_dataset(filename=shell_file.name, timestep=timestep, part=1, group="shell")
            writer.write()

    def save_state(self, filepath: Path, factor: float = 0.0, **kwargs) -> None:
        """
        Exports coupled domain state.

        - If filepath ends in '.vtu' (default):
          Exports a single unified VTU mesh containing both solid and shell elements,
          labeled with 'Domain ID' (0=Solid, 1=Shell) and 'Domain Name' ('Solid', 'Shell')
          so users in ParaView can easily threshold and inspect each domain within one file.
        - If filepath ends in '.pvd':
          Exports separate solid and shell VTUs plus a master ParaView .pvd collection.
        """
        filepath = Path(filepath)
        if filepath.suffix == ".pvd":
            self.save_pvd(filepath, factor=factor, **kwargs)
        else:
            if filepath.suffix != ".vtu":
                filepath = filepath.with_suffix(".vtu")
            filepath.parent.mkdir(parents=True, exist_ok=True)
            grid = self.to_pyvista(factor=factor, **kwargs)
            grid.save(str(filepath))
