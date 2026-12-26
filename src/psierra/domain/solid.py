from __future__ import annotations

import copy
import functools
import operator
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import pyvista as pv
import scipy.sparse as spsp

from psierra.domain.base import Domain, check_history_names
from psierra.element.base import Element, has_batch_kernel
from psierra.material.base import Material
from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh
from psierra.utility.assembly import (
    assemble_sparse_matrix,
    assemble_vector,
    create_coo_sparsity_indices,
)
from psierra.utility.indexing import compute_element_dofs

# Elements evaluated together. The temporary arrays of one block stay in the CPU cache: tangents of
# 90 586 Tet4 took 151 ms with 1024 elements per block and 240 ms with all elements at once.
_BLOCK_SIZE = 1024


def _split_into_blocks(ids: np.ndarray) -> Iterator[np.ndarray]:
    """Element ids in consecutive blocks of at most ``_BLOCK_SIZE``."""
    for start in range(0, len(ids), _BLOCK_SIZE):
        yield ids[start : start + _BLOCK_SIZE]


class SolidDomain(Domain):
    """
    Continuum Solid Body in psierra.

    Binds reference geometry (VolumetricMesh), constitutive law (Material),
    element formulation (Element), and kinematic state (Displacement, Velocity, Acceleration).
    Precomputes sparsity indices and manages assembly of global K, M, and F_int.

    Acceleration: elements with batched kernels (``has_batch_kernel``) are evaluated in blocks,
    the others one by one. Reference volumes and gradients are recomputed in every evaluation,
    so replacing ``mesh.nodes`` needs no further action.

    Several materials: the body is the union of disjoint regions r with energy Psi_r and
    density rho_r, given by the tags ``mesh.regions``, and every quantity is a sum over regions:

        Pi_int(u) = sum_r sum_{e in r} V_e Psi_r(F_e),
        f_int = sum_r f_r,   K = sum_r K_r,   M = sum_r M_r(rho_r)

    Regions share the nodes of their interface, so u is continuous there, and equilibrium makes
    the traction continuous in the weak sense. Strain and the other stress components jump:
    do not average cell fields across the interface (``smooth_to_nodes`` does).
    Reference: Bathe, Finite Element Procedures, ch. 4.

    Parameters:
    -----------
    mesh : VolumetricMesh
    material : Material, or Mapping[int, Material]
        One material for the whole mesh (also if the mesh has several regions), or one per region
        tag. Two tags may share a material object.
    element : Element, or Mapping[int, Element]
        One element object, which is bound to ``material``; or one per region tag, each created
        with the material of its region. All regions use the same element class. ``Tet4Fbar``
        averages J inside each region only.

    Example (brain = 0, tumor = 1):
        SolidDomain(mesh, material={0: brain, 1: tumor},
                    element={0: Tet4TotalLagrangian(brain), 1: Tet4TotalLagrangian(tumor)})
    """

    def __init__(
        self,
        mesh: VolumetricMesh,
        material: Material | Mapping[int, Material],
        element: Element | Mapping[int, Element],
    ) -> None:
        self.mesh = mesh
        regions = mesh.regions

        # Groups (element object, ids of its elements); the element object holds the material
        self._materials: dict[int, Material]
        self._groups: list[tuple[Element, np.ndarray]]
        if isinstance(material, Mapping) or isinstance(element, Mapping):
            self._materials, elements = self._check_regions(regions, material, element)
            self._groups = [(elements[tag], np.flatnonzero(regions == tag)) for tag in self._materials]
        else:
            element.material = material
            self._materials = {int(tag): material for tag in np.unique(regions)}
            self._groups = [(element, np.arange(mesh.n_elements))]
        self._group_index = np.empty(mesh.n_elements, dtype=np.int64)  # group of each element
        for g, (_, ids) in enumerate(self._groups):
            self._group_index[ids] = g

        # Material objects to update, each once, with the prefix of its checkpoint keys
        distinct = {id(mat): (tag, mat) for tag, mat in reversed(self._materials.items())}  # lowest tag wins
        self._history_owners: list[tuple[str, Material]] = [
            ("" if len(distinct) == 1 else f"region{tag}_", mat)
            for tag, mat in sorted(distinct.values(), key=operator.itemgetter(0))
        ]

        # Initialize material internal history variables (viscoelasticity), indexed by global element
        for _, mat in self._history_owners:
            if hasattr(mat, "initialize_history"):
                mat.initialize_history(self.mesh.n_elements, self._groups[0][0].n_material_points)

        # 1. State vectors stored as pure 1D NumPy arrays (Solver-ready)
        self.u = np.zeros(self.mesh.n_dofs, dtype=np.float64)  # Displacement
        self.v = np.zeros(self.mesh.n_dofs, dtype=np.float64)  # Velocity
        self.a = np.zeros(self.mesh.n_dofs, dtype=np.float64)  # Acceleration

        # 2. Precompute Global DOF indices and COO Sparsity Pattern
        self._element_dofs = compute_element_dofs(self.mesh.elements, dofs_per_node=self.dofs_per_node)
        self._sparsity_rows, self._sparsity_cols = create_coo_sparsity_indices(self._element_dofs)

        # 3. Preallocated local element buffers for zero-allocation assembly
        n_elems = self.mesh.n_elements
        n_elem_dofs = self._groups[0][0].dofs_per_element
        self._k_local_buffer = np.zeros((n_elems, n_elem_dofs, n_elem_dofs), dtype=np.float64)
        self._m_local_buffer = np.zeros((n_elems, n_elem_dofs, n_elem_dofs), dtype=np.float64)
        self._f_local_buffer = np.zeros((n_elems, n_elem_dofs), dtype=np.float64)

    @staticmethod
    def _check_regions(
        regions: np.ndarray,
        material: Material | Mapping[int, Material],
        element: Element | Mapping[int, Element],
    ) -> tuple[dict[int, Material], dict[int, Element]]:
        """Checks one material and one element object per region tag; returns both by ascending tag."""
        if not (isinstance(material, Mapping) and isinstance(element, Mapping)):
            raise ValueError("Give both material and element as {region tag: object}, or neither.")
        for name, mapping in (("material", material), ("element", element)):
            if not mapping:
                raise ValueError(f"The {name} mapping is empty.")
            bad = [tag for tag in mapping if isinstance(tag, bool) or not isinstance(tag, (int, np.integer))]
            if bad:
                raise ValueError(f"Region tags must be integers, got {bad} in the {name} mapping.")
        if set(material) != set(element):
            raise ValueError(f"Region tags differ: material has {sorted(material)}, element has {sorted(element)}.")

        tags, counts = np.unique(regions, return_counts=True)
        missing = {int(tag): int(n) for tag, n in zip(tags, counts, strict=True) if tag not in material}
        if missing:
            listed = ", ".join(f"{tag} ({n} elements)" for tag, n in missing.items())
            raise ValueError(f"No material for region {listed}.")
        unused = sorted(set(material) - set(tags.tolist()))
        if unused:
            raise ValueError(
                f"The mesh has no region {unused}, only {tags.tolist()}. "
                "Embedded parts are tagged by GmshMesher(embedded_regions=True)."
            )

        materials = {int(tag): material[tag] for tag in sorted(material)}
        elements = {int(tag): element[tag] for tag in sorted(element)}
        for tag, elem in elements.items():
            if elem.material is not materials[tag]:
                raise ValueError(
                    f"Region {tag}: element[{tag}] was created with another material than material[{tag}]."
                )
        formulations = {(type(elem).__name__, elem.n_material_points) for elem in elements.values()}
        if len(formulations) > 1:
            raise ValueError(f"All regions must use the same element class and quadrature, got {sorted(formulations)}.")
        if len({id(elem) for elem in elements.values()}) < len(elements):
            raise ValueError("Two regions share one element object: create one per region (materials may be shared).")
        return materials, elements

    # =========================================================================
    # Regions, Materials & Elements
    # =========================================================================

    @property
    def materials(self) -> dict[int, Material]:
        """Region tag -> material. With a single material, every tag of the mesh maps to it."""
        return dict(self._materials)

    @property
    def material(self) -> Material:
        """The material of a domain built with one; ValueError if it was built with several regions."""
        return self._get_single_group("material").material

    @property
    def element(self) -> Element:
        """The element object of a domain built with one; ValueError if it was built with several regions."""
        return self._get_single_group("element")

    def _get_single_group(self, name: str) -> Element:
        if len(self._groups) > 1:
            raise ValueError(
                f"This domain has regions {list(self._materials)}, so 'domain.{name}' is not defined: "
                "use 'materials' (by region tag) or 'element_at(e)' (by element index)."
            )
        return self._groups[0][0]

    def element_at(self, elem_index: int) -> Element:
        """The element object, with its material, of one element of the mesh."""
        if not 0 <= elem_index < self.mesh.n_elements:
            raise IndexError(f"Element {elem_index} is not in the mesh ({self.mesh.n_elements} elements).")
        return self._groups[self._group_index[elem_index]][0]

    @property
    def dofs_per_node(self) -> int:
        """Degrees of freedom per node (3 translations)."""
        return self._groups[0][0].dofs_per_node

    def copy(self) -> SolidDomain:
        """
        An independent domain at rest: copies of the mesh, of every material and of every element.

        A material that several regions share is copied once and stays shared. The copied
        materials keep their time step but start without history.
        """
        materials = copy.deepcopy(self._materials)  # one call, so that shared objects stay shared
        if len(self._groups) == 1:
            return SolidDomain(self.mesh.copy(), next(iter(materials.values())), copy.copy(self._groups[0][0]))
        elements: dict[int, Element] = {}
        for tag, (element, _) in zip(materials, self._groups, strict=True):
            elements[tag] = copy.copy(element)
            elements[tag].material = materials[tag]
        return SolidDomain(self.mesh.copy(), materials, elements)

    # =========================================================================
    # Kinematic Properties (Zero-Copy Views)
    # =========================================================================

    @property
    def n_dofs(self) -> int:
        """Total degrees of freedom in the domain (3 * N_nodes)."""
        return self.mesh.n_dofs

    @property
    def displacement(self) -> np.ndarray:
        """Nodal displacement reshaped to (N_nodes, 3) as a zero-copy view."""
        return self.u.reshape(-1, 3)

    @property
    def velocity(self) -> np.ndarray:
        """Nodal velocity reshaped to (N_nodes, 3) as a zero-copy view."""
        return self.v.reshape(-1, 3)

    @property
    def acceleration(self) -> np.ndarray:
        """Nodal acceleration reshaped to (N_nodes, 3) as a zero-copy view."""
        return self.a.reshape(-1, 3)

    @property
    def current_nodes(self) -> np.ndarray:
        """Current spatial coordinates x = X + u."""
        return self.mesh.nodes + self.displacement

    @property
    def current_surface_nodes(self) -> np.ndarray:
        """Current spatial coordinates of boundary surface nodes (for contact)."""
        return self.current_nodes[self.mesh.surface.node_indices]

    @property
    def current_surface(self) -> SurfaceMesh:
        """
        Returns a SurfaceMesh deformed to current spatial coordinates
        with updated surface normals for contact detection.
        """
        deformed_polydata = self.mesh.surface.polydata.copy(deep=True)
        deformed_polydata.points = self.current_surface_nodes
        return SurfaceMesh(deformed_polydata, node_indices=self.mesh.surface.node_indices)

    # =========================================================================
    # State Updates
    # =========================================================================

    def update_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
    ) -> None:
        """Updates kinematic state vectors (u, v, a) in-place."""
        if u is not None:
            self.u[:] = u
        if v is not None:
            self.v[:] = v
        if a is not None:
            self.a[:] = a

    def reset_state(self) -> None:
        """Resets displacement, velocity, and acceleration to zero."""
        self.u.fill(0.0)
        self.v.fill(0.0)
        self.a.fill(0.0)
        for _, mat in self._history_owners:
            if hasattr(mat, "reset_state"):
                mat.reset_state()

    @property
    def history_materials(self) -> list[Material]:
        """The material objects that keep a history (e.g. viscoelastic), each once."""
        return [mat for _, mat in self._history_owners if hasattr(mat, "commit_state")]

    def set_time_step(self, dt: float) -> None:
        """Sets the active time increment for rate- and history-dependent materials."""
        for _, mat in self._history_owners:
            if hasattr(mat, "set_time_step"):
                mat.set_time_step(dt)

    def commit_state(self) -> None:
        """Commits the converged equilibrium state for history-dependent materials."""
        for _, mat in self._history_owners:
            if hasattr(mat, "commit_state"):
                mat.commit_state()

    def revert_state(self) -> None:
        """Reverts trial state for history-dependent materials upon solver cutback."""
        for _, mat in self._history_owners:
            if hasattr(mat, "revert_state"):
                mat.revert_state()

    def get_history_variables(self) -> dict[str, np.ndarray]:
        """
        Returns material history variables for simulation checkpointing.

        One material object: its own names (``Q``, ``S0_prev``). Several: with the prefix
        ``region<tag>_``; a material shared by some of the regions is stored once, under
        its lowest tag. Arrays always cover all elements of the mesh.
        """
        return {
            prefix + name: array
            for prefix, mat in self._history_owners
            if hasattr(mat, "get_history_variables")
            for name, array in mat.get_history_variables().items()
        }

    def set_history_variables(self, vars: dict[str, np.ndarray]) -> None:
        """
        Restores material history variables from a checkpoint.

        ``vars`` must have exactly the names of ``get_history_variables`` (none for elastic
        materials) and arrays of the same shape, otherwise ValueError: the checkpoint is from
        other materials or regions. The committed history is then the one from before the call.
        """
        check_history_names(vars, self.get_history_variables())
        owners = [(prefix, mat) for prefix, mat in self._history_owners if hasattr(mat, "set_history_variables")]
        previous = [mat.get_history_variables() for _, mat in owners]
        try:
            for prefix, mat in owners:
                mat.set_history_variables({k[len(prefix) :]: v for k, v in vars.items() if k.startswith(prefix)})
        except ValueError:
            for (_, mat), history in zip(owners, previous, strict=True):
                mat.set_history_variables(history)
            raise

    # =========================================================================
    # Global Matrix & Vector Assembly
    # =========================================================================

    def assemble_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles the linear global stiffness matrix K from reference geometry.

        Returns:
        --------
        K : spsp.csr_matrix of shape (n_dofs, n_dofs)
        """
        if hasattr(self._groups[0][0], "assemble_stiffness_matrix"):
            return functools.reduce(
                operator.add, (element.assemble_stiffness_matrix(self.mesh, ids) for element, ids in self._groups)
            )

        nodes = self.mesh.nodes
        elements = self.mesh.elements
        for element, ids in self._groups:
            if has_batch_kernel(element, "compute_batch_linear_stiffness_matrices"):
                for block in _split_into_blocks(ids):
                    reference = element.compute_batch_reference(nodes[elements[block]])
                    self._k_local_buffer[block] = element.compute_batch_linear_stiffness_matrices(reference)
                continue
            supports_elem_index = getattr(element, "supports_element_indexing", False)
            for e in ids.tolist():
                index = {"elem_index": e} if supports_elem_index else {}
                self._k_local_buffer[e] = element.compute_linear_stiffness_matrix(nodes[elements[e]], **index)

        return assemble_sparse_matrix(
            element_matrices=self._k_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self.mesh.n_dofs,
        )

    def assemble_mass_matrix(self) -> spsp.csr_matrix:
        """
        Assembles the global consistent mass matrix M from reference geometry.

        Returns:
        --------
        M : spsp.csr_matrix of shape (n_dofs, n_dofs)
        """
        elem_volumes = self.mesh.volumes
        for element, ids in self._groups:
            if has_batch_kernel(element, "compute_batch_mass_matrices"):
                for block in _split_into_blocks(ids):
                    self._m_local_buffer[block] = element.compute_batch_mass_matrices(elem_volumes[block])
                continue
            for e in ids.tolist():
                self._m_local_buffer[e] = element.compute_mass_matrix(elem_volumes[e])

        return assemble_sparse_matrix(
            element_matrices=self._m_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self.mesh.n_dofs,
        )

    def _compute_element_forces(self, tangents: bool) -> None:
        """Fills the element force buffer at the current displacement, and the tangent buffer if ``tangents``."""
        nodes = self.mesh.nodes
        elements = self.mesh.elements
        disp = self.displacement
        kernel = "compute_batch_forces_and_tangents" if tangents else "compute_batch_forces"
        for element, ids in self._groups:
            if has_batch_kernel(element, kernel):
                for block in _split_into_blocks(ids):
                    reference = element.compute_batch_reference(nodes[elements[block]])
                    u = disp[elements[block]]
                    if tangents:
                        self._k_local_buffer[block], self._f_local_buffer[block] = (
                            element.compute_batch_forces_and_tangents(reference, u, block)
                        )
                    else:
                        self._f_local_buffer[block] = element.compute_batch_forces(reference, u, block)
                continue
            supports_elem_index = getattr(element, "supports_element_indexing", False)
            for e in ids.tolist():
                index = {"elem_index": e} if supports_elem_index else {}
                self._k_local_buffer[e], self._f_local_buffer[e] = (
                    element.compute_nonlinear_force_and_tangent_stiffness(
                        nodes[elements[e]], disp[elements[e]], **index
                    )
                )

    def assemble_internal_force_vector(self) -> np.ndarray:
        """
        Assembles the nonlinear internal force vector f_int(u) using Total Lagrangian formulation.

        Returns:
        --------
        f_int : np.ndarray of shape (n_dofs,)
        """
        if hasattr(self._groups[0][0], "assemble_internal_force_vector"):
            return functools.reduce(
                operator.add,
                (
                    element.assemble_internal_force_vector(self.mesh, self.displacement, ids)
                    for element, ids in self._groups
                ),
            )

        self._compute_element_forces(tangents=False)
        return assemble_vector(
            element_vectors=self._f_local_buffer,
            element_dofs=self._element_dofs,
            total_dofs=self.mesh.n_dofs,
        )

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles the Total Lagrangian tangent stiffness matrix K_tan(u) = K_mat + K_geo.

        Returns:
        --------
        K_tan : spsp.csr_matrix of shape (n_dofs, n_dofs)
        """
        if hasattr(self._groups[0][0], "assemble_tangent_stiffness_matrix"):
            return functools.reduce(
                operator.add,
                (
                    element.assemble_tangent_stiffness_matrix(self.mesh, self.displacement, ids)
                    for element, ids in self._groups
                ),
            )

        self._compute_element_forces(tangents=True)
        return assemble_sparse_matrix(
            element_matrices=self._k_local_buffer,
            rows=self._sparsity_rows,
            cols=self._sparsity_cols,
            total_dofs=self.mesh.n_dofs,
        )

    # =========================================================================
    # Energy & Stresses
    # =========================================================================

    def compute_kinetic_energy(self) -> float:
        """Computes kinetic energy: E_k = 0.5 * v^T M v."""
        M = self.assemble_mass_matrix()
        return 0.5 * float(self.v @ (M @ self.v))

    def compute_strain_energy(self) -> float:
        """
        Strain energy Pi_int(u) = sum_e Pi_e(u_e) [F*L], with grad Pi_int = f_int.

        Linear elements give (1/2) u^T K u; Total/Updated Lagrangian elements
        integrate Psi(F) over the reference volume. Elements whose energy couples
        neighbouring elements (Tet4Fbar) provide ``assemble_strain_energy``.
        Raises NotImplementedError for materials without an energy (e.g. viscoelastic).
        """
        if hasattr(self._groups[0][0], "assemble_strain_energy"):
            return sum(
                element.assemble_strain_energy(self.mesh, self.displacement, ids) for element, ids in self._groups
            )
        nodes = self.mesh.nodes
        elements = self.mesh.elements
        disp = self.displacement
        energy = 0.0
        for element, ids in self._groups:
            if has_batch_kernel(element, "compute_batch_strain_energies"):
                for block in _split_into_blocks(ids):
                    reference = element.compute_batch_reference(nodes[elements[block]])
                    energy += element.compute_batch_strain_energies(reference, disp[elements[block]]).sum()
                continue
            for e in ids.tolist():
                energy += element.compute_strain_energy(nodes[elements[e]], disp[elements[e]], elem_index=e)
        return float(energy)

    # =========================================================================
    # Stress & Strain Post-Processing
    # =========================================================================

    def compute_element_stresses(self) -> dict[str, np.ndarray]:
        """
        Computes element-wise Cauchy stresses, Von Mises stress, hydrostatic pressure,
        principal stresses, and Green-Lagrange strains for the current deformed state.

        Uses the history of each element and leaves it unchanged (``Material.compute_stress``),
        so it can be called before or after ``commit_state``. In a new time step, evaluate
        the internal force first (see ``Viscoelastic.compute_stress``). F is taken at the
        element centroid. Tet4Fbar provides ``compute_cauchy_stresses`` instead, because
        its stress depends on neighbouring elements; the reported strain is that of F.

        Returns:
        --------
        stresses : dict containing:
            - 'Von Mises Stress': (n_elements,) array in MPa/Pa
            - 'Hydrostatic Pressure': (n_elements,) array
            - 'Max Principal Stress': (n_elements,) array
            - 'Min Principal Stress': (n_elements,) array
            - 'Cauchy Stress': (n_elements, 6) array in Voigt order (xx, yy, zz, xy, yz, zx)
            - 'Green-Lagrange Strain': (n_elements, 6) array in Voigt order
        """
        n_elems = self.mesh.n_elements
        nodes = self.mesh.nodes
        elements = self.mesh.elements
        disp = self.displacement

        von_mises = np.zeros(n_elems, dtype=np.float64)
        pressure = np.zeros(n_elems, dtype=np.float64)
        max_principal = np.zeros(n_elems, dtype=np.float64)
        min_principal = np.zeros(n_elems, dtype=np.float64)
        cauchy_voigt = np.zeros((n_elems, 6), dtype=np.float64)
        gl_strain_voigt = np.zeros((n_elems, 6), dtype=np.float64)

        element_stresses = None
        if hasattr(self._groups[0][0], "compute_cauchy_stresses"):
            element_stresses = np.empty((n_elems, 3, 3), dtype=np.float64)
            for element, ids in self._groups:
                element_stresses[ids] = element.compute_cauchy_stresses(self.mesh, disp, ids)

        for e in range(n_elems):
            element = self._groups[self._group_index[e]][0]
            elem_nodes = elements[e]
            X_elem = nodes[elem_nodes]
            u_elem = disp[elem_nodes]
            x_elem = X_elem + u_elem

            # 1. Deformation gradient F
            _, H = element.compute_volume_and_gradients(X_elem)
            F = x_elem.T @ H
            J = float(np.linalg.det(F))
            if J <= 0.0:
                continue

            # 2. Green-Lagrange Strain E = 0.5 * (F^T F - I)
            C_tensor = F.T @ F
            E_tensor = 0.5 * (C_tensor - np.identity(3, dtype=np.float64))
            gl_strain_voigt[e] = [
                E_tensor[0, 0],
                E_tensor[1, 1],
                E_tensor[2, 2],
                2.0 * E_tensor[0, 1],
                2.0 * E_tensor[1, 2],
                2.0 * E_tensor[2, 0],
            ]

            # 3. 2nd Piola-Kirchhoff Stress S and Cauchy Stress sigma = (1/J) * F @ S @ F.T
            if element_stresses is not None:
                sigma = element_stresses[e]
            else:
                S = element.material.compute_stress(F, elem_index=e)
                sigma = (1.0 / J) * (F @ S @ F.T)
            cauchy_voigt[e] = [
                sigma[0, 0],
                sigma[1, 1],
                sigma[2, 2],
                sigma[0, 1],
                sigma[1, 2],
                sigma[2, 0],
            ]

            # 4. Hydrostatic Pressure p = -1/3 * tr(sigma)
            p = -(1.0 / 3.0) * float(np.trace(sigma))
            pressure[e] = p

            # 5. Von Mises Stress = sqrt(1.5 * dev(sigma) : dev(sigma))
            dev_s = sigma + p * np.identity(3, dtype=np.float64)
            von_mises[e] = np.sqrt(1.5 * np.tensordot(dev_s, dev_s))

            # 6. Principal Stresses (Eigenvalues of Cauchy tensor)
            eigvals = np.linalg.eigvalsh(sigma)
            min_principal[e] = eigvals[0]
            max_principal[e] = eigvals[2]

        return {
            "Von Mises Stress": von_mises,
            "Hydrostatic Pressure": pressure,
            "Max Principal Stress": max_principal,
            "Min Principal Stress": min_principal,
            "Cauchy Stress": cauchy_voigt,
            "Green-Lagrange Strain": gl_strain_voigt,
        }

    # =========================================================================
    # Visualization & ParaView Export (Updated with include_stresses)
    # =========================================================================

    def to_pyvista(
        self,
        factor: float = 0.0,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        include_cell_data: dict[str, np.ndarray] | None = None,
    ) -> pv.UnstructuredGrid:
        """
        Creates a PyVista UnstructuredGrid for rendering or ParaView export.

        Parameters:
        -----------
        factor : float, default=0.0
            Displacement magnification factor for coordinate warping.
            When 0.0 (default), exports the initial reference mesh geometry, allowing
            users to apply 'Warp By Vector' in ParaView to inspect both initial and
            deformed states interactively.
        include_stresses : bool, default=False
            If True, automatically evaluates and attaches VonMises, Pressure, and Principal stresses.
        smooth_to_nodes : bool, default=False
            If True, interpolates cell stresses to point data for smooth gradient contours in ParaView.
            This also averages across material interfaces, where stresses jump.
        include_cell_data : dict[str, np.ndarray], optional
            Extra custom element-wise arrays.
        """
        grid = self.mesh.ugrid.copy(deep=True)

        if factor != 0.0:
            grid.points = self.mesh.nodes + factor * self.displacement

        grid.point_data["Displacement"] = self.displacement
        if np.any(self.v != 0.0) or np.any(self.a != 0.0):
            grid.point_data["Velocity"] = self.v.reshape(-1, 3)
            grid.point_data["Acceleration"] = self.a.reshape(-1, 3)
        grid.set_active_scalars("Displacement")

        # Attach computed stresses
        if include_stresses:
            stress_dict = self.compute_element_stresses()
            for name, array in stress_dict.items():
                grid.cell_data[name] = array

        # Attach custom cell data
        if include_cell_data:
            for name, array in include_cell_data.items():
                grid.cell_data[name] = array

        # Smooth cell data to nodal point data for beautiful rainbow contours
        if smooth_to_nodes:
            grid = grid.cell_data_to_point_data()
            if "Region" in self.mesh.cell_data:  # a tag, not a field to average
                del grid.point_data["Region"]
                grid.cell_data["Region"] = self.mesh.cell_data["Region"]

        return grid

    def save_state(
        self,
        filepath: Path,
        factor: float = 0.0,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        cell_data: dict[str, np.ndarray] | None = None,
    ) -> None:
        """
        Exports the state with optional stresses to a .vtu file.
        By default (factor=0.0), exports the initial reference geometry with attached
        displacement vectors, enabling ParaView 'Warp By Vector' to display both initial
        and deformed states.
        """
        if not isinstance(filepath, Path):
            filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        grid = self.to_pyvista(
            factor=factor,
            include_stresses=include_stresses,
            smooth_to_nodes=smooth_to_nodes,
            include_cell_data=cell_data,
        )
        grid.save(str(filepath))

    def __repr__(self) -> str:
        max_disp = np.linalg.norm(self.displacement, axis=1).max() if self.u.any() else 0.0
        if len(self._groups) == 1:
            shared = f" (shared by regions {list(self._materials)})" if len(self._materials) > 1 else ""
            material = f"\n  Material         : {self.material.__class__.__name__}{shared}"
        else:
            volumes = self.mesh.volumes
            material = "".join(
                f"\n  Region {tag:<10}: {element.material.__class__.__name__}, "
                f"{len(ids)} elements, volume {volumes[ids].sum():.4e}"
                for tag, (element, ids) in zip(self._materials, self._groups, strict=True)
            )
        return (
            f"SolidDomain"
            f"\n  Mesh             : {self.mesh.n_nodes} nodes, {self.mesh.n_elements} elements"
            f"{material}"
            f"\n  Element          : {self._groups[0][0].__class__.__name__}"
            f"\n  Max Displacement : {max_disp:.4e} unit"
        )
