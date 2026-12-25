"""
Multi-Body System Container for Project Sierra.
==============================================
Acts as the top-level assembly layer (analogous to *ASSEMBLY / *INSTANCE in Abaqus),
combining multiple constituent domains (single or coupled) into a unified system
with global DOF indexing, block sparse assembly, and state propagation.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
import scipy.sparse as spsp

from psierra.domain.base import Domain, check_history_names
from psierra.exchange.writer import SimulationWriter
from psierra.material.base import Material
from psierra.utility.export import fill_missing_arrays


class MultiBodySystem(Domain):
    """
    Multi-Body Assembly Container for Project Sierra.

    Aggregates multiple physical domains (e.g. deformable bodies, shell structures,
    coupled multiphysics bodies) into a single unified global equation system.

    Implements the Domain composite interface:
    - Global state vector management (concatenated DOFs across bodies).
    - Block-diagonal mass matrix: M = diag(M_1, M_2, ...).
    - Block-diagonal tangent stiffness matrix: K_tan = diag(K_1, K_2, ...).
    - Concatenated internal force vector: F_int = [F_int,1; F_int,2; ...].
    - Contact potentials registered with system.add_contact(SurfaceContact | ObstacleContact).
    - Material history (viscoelastic bodies): time step, commit, revert, reset and checkpoint
      variables of every body. The history is stored in the material object, so two bodies
      cannot share a material that has one.
    - Transparent solver compatibility with NonlinearStaticAnalysis and NonlinearDynamicAnalysis.
    """

    def __init__(
        self,
        bodies: dict[str, Domain] | Sequence[Domain] | None = None,
        names: Sequence[str] | None = None,
        contacts: Sequence[Any] | None = None,
        **named_bodies: Domain,
    ) -> None:
        """
        Parameters:
        -----------
        bodies : dict[str, Domain] or Sequence[Domain], optional
            Collection of physical continuum domains, either as a dictionary mapping
            {name: domain} or as an ordered sequence of domains.
        names : Sequence[str], optional
            Descriptive names for each body (when bodies is a sequence).
        contacts : Sequence[SurfaceContact | ObstacleContact], optional
            Contact potentials on the system's global numbering (see ``add_contact``).
        named_bodies : Domain
            Additional body domains passed as keyword arguments:
            MultiBodySystem(Beam=beam, Floor=floor).
        """
        if isinstance(bodies, dict):
            self._names = list(bodies.keys())
            self._bodies = list(bodies.values())
        elif bodies is None and named_bodies:
            self._names = list(named_bodies.keys())
            self._bodies = list(named_bodies.values())
        elif isinstance(bodies, (list, tuple)):
            self._bodies = list(bodies)
            if names is not None:
                if len(names) != len(self._bodies):
                    raise ValueError(
                        f"Number of names ({len(names)}) must match number of bodies ({len(self._bodies)})."
                    )
                self._names = list(names)
            else:
                self._names = [f"Body_{i}" for i in range(len(self._bodies))]
        else:
            raise ValueError("MultiBodySystem requires a dictionary of {name: domain} or a list of domains.")

        if not self._bodies:
            raise ValueError("MultiBodySystem requires at least one body domain.")

        owners: dict[int, str] = {}  # material with history -> body
        for name, body in zip(self._names, self._bodies, strict=True):
            for mat in body.history_materials:
                if id(mat) in owners:
                    raise ValueError(
                        f"Bodies '{owners[id(mat)]}' and '{name}' share one {type(mat).__name__} object, which "
                        "stores the history of a single body: create one material per body."
                    )
                owners[id(mat)] = name

        self._n_bodies = len(self._bodies)
        self._contacts: list[Any] = list(contacts) if contacts is not None else []
        self._combined_mesh: Any | None = None

        # Precompute DOF offsets and slices
        self._dof_offsets = np.zeros(self._n_bodies + 1, dtype=np.int64)
        for i, body in enumerate(self._bodies):
            self._dof_offsets[i + 1] = self._dof_offsets[i] + body.n_dofs

        self._n_dofs = int(self._dof_offsets[-1])

        # Global Kinematic State Vectors
        self.u = np.zeros(self._n_dofs, dtype=np.float64)
        self.v = np.zeros(self._n_dofs, dtype=np.float64)
        self.a = np.zeros(self._n_dofs, dtype=np.float64)

        # Sync initial state from bodies if present
        for i, body in enumerate(self._bodies):
            sl = self.get_body_dof_slice(i)
            if hasattr(body, "u"):
                self.u[sl] = body.u
            if hasattr(body, "v"):
                self.v[sl] = body.v
            if hasattr(body, "a"):
                self.a[sl] = body.a

    # =========================================================================
    # Properties & Indexing
    # =========================================================================

    @property
    def n_bodies(self) -> int:
        """Number of physical bodies in the system."""
        return self._n_bodies

    @property
    def bodies(self) -> list[Domain]:
        """List of constituent domain objects."""
        return self._bodies

    @property
    def names(self) -> list[str]:
        """Names of the constituent bodies."""
        return self._names

    @property
    def n_dofs(self) -> int:
        """Total degrees of freedom in the multi-body system."""
        return self._n_dofs

    @property
    def contacts(self) -> list[Any]:
        """List of active contact constraints defined on the multi-body system."""
        return self._contacts

    @property
    def mesh(self) -> Any:
        """
        Unified reference volumetric mesh combining all constituent bodies in the system.
        Enables seamless XDMF/HDF5 and PVD/VTU state persistence across solvers.
        """
        if self._combined_mesh is None:
            from psierra.mesh.volumetric import VolumetricMesh

            pv_grid = self.to_pyvista(factor=0.0)
            self._combined_mesh = VolumetricMesh(pv_grid)
        return self._combined_mesh

    @property
    def n_nodes(self) -> int:
        """Total number of nodes across all constituent bodies."""
        return sum(body.mesh.n_nodes for body in self._bodies if hasattr(body, "mesh"))

    @property
    def nodes(self) -> np.ndarray:
        """Reference undeformed coordinates of all nodes across all bodies (stacked)."""
        return np.vstack([b.mesh.nodes for b in self._bodies if hasattr(b, "mesh")])

    def invalidate_mesh(self) -> None:
        """Invalidate the cached combined volumetric mesh."""
        self._combined_mesh = None

    def __getitem__(self, key: str | int) -> Domain:
        """Retrieves a constituent body domain by name or integer index."""
        if isinstance(key, str):
            if key not in self._names:
                raise KeyError(f"Body '{key}' not found in MultiBodySystem. Available: {self._names}")
            idx = self._names.index(key)
            return self._bodies[idx]
        elif isinstance(key, int):
            return self._bodies[key]
        raise TypeError(f"Key must be str or int, got {type(key)}")

    def __contains__(self, key: str | Domain) -> bool:
        """Checks if a body name or domain belongs to the system."""
        return key in self._names or key in self._bodies

    def keys(self) -> list[str]:
        """Returns the list of constituent body names."""
        return list(self._names)

    def values(self) -> list[Domain]:
        """Returns the list of constituent body domains."""
        return list(self._bodies)

    def items(self) -> list[tuple[str, Domain]]:
        """Returns (name, domain) pairs of constituent bodies."""
        return list(zip(self._names, self._bodies))

    def get_body_index(self, body: str | int | Domain) -> int:
        """Resolves body identifier (name, index, or domain instance) to integer index."""
        if isinstance(body, int):
            if body < 0 or body >= self._n_bodies:
                raise IndexError(f"Body index {body} out of range [0, {self._n_bodies}).")
            return body
        if isinstance(body, str):
            if body not in self._names:
                raise KeyError(f"Body '{body}' not found. Available bodies: {self._names}")
            return self._names.index(body)
        if body in self._bodies:
            return self._bodies.index(body)
        raise ValueError(f"Body {body} is not a member of this MultiBodySystem.")

    def get_body_dof_slice(self, body: str | int | Domain) -> slice:
        """Returns the global DOF slice for specified body (by name, index, or domain)."""
        idx = self.get_body_index(body)
        start = int(self._dof_offsets[idx])
        stop = int(self._dof_offsets[idx + 1])
        return slice(start, stop)

    def get_body_displacement(self, body: str | int | Domain) -> np.ndarray:
        """Extracts displacement array for specified body."""
        idx = self.get_body_index(body)
        sl = self.get_body_dof_slice(idx)
        u_body = self.u[sl]
        b = self._bodies[idx]
        if hasattr(b, "displacement"):
            return b.displacement
        return u_body.reshape(-1, 3)

    def add_contact(self, contact: Any) -> None:
        """Register a contact potential (``SurfaceContact`` or ``ObstacleContact``).

        The contact must already be built on this system's global numbering:
        its ``ContactSurface`` objects carry the body's DOF and node offsets
        (``ContactSurface.from_domain(body, body_index=i,
        dof_offset=self.get_body_dof_slice(i).start, node_offset=...)``).
        Analyses use ``system.contacts`` when no ``contact`` argument is given.

        Raises:
            ValueError: if the contact's ``n_dofs`` differs from the system's.
        """
        n = getattr(contact, "n_dofs", None)
        if n is not None and int(n) != self._n_dofs:
            raise ValueError(f"Contact n_dofs = {n} does not match the system ({self._n_dofs})")
        self._contacts.append(contact)

    @property
    def current_nodes(self) -> np.ndarray:
        """Current spatial coordinates of all nodes across all bodies (stacked)."""
        return np.vstack([b.current_nodes for b in self._bodies])

    @property
    def displacement(self) -> np.ndarray:
        """Concatenated translational displacement vectors across all constituent bodies (N_total_nodes, 3)."""
        disps = []
        for i, body in enumerate(self._bodies):
            if hasattr(body, "displacement"):
                disps.append(body.displacement)
            else:
                sl = self.get_body_dof_slice(i)
                disps.append(self.u[sl].reshape(-1, 3))
        return np.vstack(disps) if disps else np.empty((0, 3), dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        """Nodal translational velocities of all bodies, stacked (N_total_nodes, 3)."""
        return np.vstack([body.velocity for body in self._bodies])

    @property
    def acceleration(self) -> np.ndarray:
        """Nodal translational accelerations of all bodies, stacked (N_total_nodes, 3)."""
        return np.vstack([body.acceleration for body in self._bodies])

    # =========================================================================
    # Kinematic State Updates
    # =========================================================================

    def update_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
    ) -> None:
        """
        Updates global kinematic state vectors and dispatches respective slices
        to each constituent body domain.
        """
        if u is not None:
            self.u[:] = u
        if v is not None:
            self.v[:] = v
        if a is not None:
            self.a[:] = a

        for i, body in enumerate(self._bodies):
            sl = self.get_body_dof_slice(i)
            body_u = self.u[sl] if u is not None else None
            body_v = self.v[sl] if v is not None else None
            body_a = self.a[sl] if a is not None else None
            body.update_state(u=body_u, v=body_v, a=body_a)

    def reset_state(self) -> None:
        """Resets displacement, velocity, acceleration and the material history of every body to zero."""
        zeros = np.zeros(self._n_dofs, dtype=np.float64)
        self.update_state(u=zeros, v=zeros, a=zeros)
        for body in self._history_bodies.values():
            body.reset_state()

    # =========================================================================
    # Material History
    # =========================================================================

    @property
    def _history_bodies(self) -> dict[str, Domain]:
        """Prefix of the checkpoint names -> body, for the bodies with a material history."""
        return {f"body{i}_": body for i, body in enumerate(self._bodies) if body.has_material_history}

    @property
    def history_materials(self) -> list[Material]:
        """The materials of all bodies that keep a history (e.g. viscoelastic)."""
        return [mat for body in self._bodies for mat in body.history_materials]

    def set_time_step(self, dt: float) -> None:
        """Sets the active time increment for the materials of every body."""
        for body in self._history_bodies.values():
            body.set_time_step(dt)

    def commit_state(self) -> None:
        """Commits the material history of every body at the converged state."""
        for body in self._history_bodies.values():
            body.commit_state()

    def revert_state(self) -> None:
        """Returns the material history of every body to the last committed state."""
        for body in self._history_bodies.values():
            body.revert_state()

    def get_history_variables(self) -> dict[str, np.ndarray]:
        """History variables of every body, with the prefix ``body<index>_`` (e.g. ``body0_Q``)."""
        return {
            prefix + name: array
            for prefix, body in self._history_bodies.items()
            for name, array in body.get_history_variables().items()
        }

    def set_history_variables(self, vars: dict[str, np.ndarray]) -> None:
        """
        Restores the history variables of every body from a checkpoint.

        Raises ValueError if the names differ from ``get_history_variables`` or an array has
        another shape; the committed history of every body is then the one from before the call.
        """
        bodies = self._history_bodies
        previous = {prefix: body.get_history_variables() for prefix, body in bodies.items()}
        check_history_names(vars, (prefix + name for prefix, names in previous.items() for name in names))
        try:
            for prefix, body in bodies.items():
                body.set_history_variables({k[len(prefix) :]: v for k, v in vars.items() if k.startswith(prefix)})
        except ValueError:
            for prefix, body in bodies.items():
                body.set_history_variables(previous[prefix])
            raise

    # =========================================================================
    # Global Matrix & Force Assembly
    # =========================================================================

    def assemble_mass_matrix(self) -> spsp.csr_matrix:
        """
        Assembles block-diagonal global consistent mass matrix:
        M = diag(M_0, M_1, ..., M_{N-1}).
        """
        mass_blocks = [body.assemble_mass_matrix() for body in self._bodies]
        return spsp.block_diag(mass_blocks, format="csr")

    def assemble_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles block-diagonal global small-strain stiffness matrix:
        K = diag(K_0, K_1, ..., K_{N-1}).
        """
        stiff_blocks = [body.assemble_stiffness_matrix() for body in self._bodies]
        return spsp.block_diag(stiff_blocks, format="csr")

    def assemble_tangent_stiffness_matrix(self) -> spsp.csr_matrix:
        """
        Assembles block-diagonal global nonlinear tangent stiffness matrix:
        K_tan = diag(K_tan,0, K_tan,1, ..., K_tan,N-1).
        """
        k_blocks = []
        for body in self._bodies:
            if hasattr(body, "assemble_tangent_stiffness_matrix"):
                k_blocks.append(body.assemble_tangent_stiffness_matrix())
            else:
                k_blocks.append(body.assemble_stiffness_matrix())
        return spsp.block_diag(k_blocks, format="csr")

    def assemble_internal_force_vector(self) -> np.ndarray:
        """
        Assembles global internal force vector:
        F_int = [F_int,0; F_int,1; ...; F_int,N-1].
        """
        f_int = np.zeros(self._n_dofs, dtype=np.float64)
        for i, body in enumerate(self._bodies):
            sl = self.get_body_dof_slice(i)
            if hasattr(body, "assemble_internal_force_vector"):
                f_int[sl] = body.assemble_internal_force_vector()
            else:
                f_int[sl] = body.assemble_stiffness_matrix() @ body.u
        return f_int

    def compute_strain_energy(self) -> float:
        """Sum of the bodies' strain energies [F*L] (NotImplementedError if any body has none)."""
        return float(sum(body.compute_strain_energy() for body in self._bodies))

    # =========================================================================
    # Visualization & Export
    # =========================================================================

    def to_pyvista(
        self,
        factor: float = 0.0,
        include_cell_data: dict[str, np.ndarray] | None = None,
        **kwargs,
    ) -> pv.UnstructuredGrid:
        """
        Combines all constituent bodies into a unified PyVista UnstructuredGrid.
        Attaches 'Body ID' and sets active scalars to 'Displacement'.

        Nodes and elements are stacked in the order of the bodies, as in ``nodes`` and
        ``displacement``. Bodies that touch keep their own nodes, with their own displacement.

        If any body moves, all get 'Velocity' and 'Acceleration' (zero for a body at rest).
        Other arrays that a body does not have (stresses and 'Rotation' depend on the kind of
        body) are NaN there, or -1 for integers such as 'Region'.

        Parameters:
        -----------
        factor : float, default=0.0
            Displacement magnification factor for coordinate warping.
        include_cell_data : dict[str, np.ndarray], optional
            Extra element-wise arrays over the elements of all bodies, stacked.
        kwargs :
            Passed to ``to_pyvista`` of every body (``include_stresses``, ``smooth_to_nodes``).
        """
        grids: list[pv.UnstructuredGrid] = []
        moving = bool(np.any(self.v != 0.0) or np.any(self.a != 0.0))

        for i, body in enumerate(self._bodies):
            if hasattr(body, "to_pyvista"):
                g = body.to_pyvista(factor=factor, **kwargs)
                if isinstance(g, pv.PolyData):
                    g = g.cast_to_unstructured_grid()
            elif hasattr(body, "mesh") and hasattr(body.mesh, "ugrid"):
                g = body.mesh.ugrid.copy(deep=True)
                if factor != 0.0 and hasattr(body, "displacement"):
                    g.points = body.mesh.nodes + factor * body.displacement
            else:
                continue

            if moving:
                g.point_data["Velocity"] = body.velocity
                g.point_data["Acceleration"] = body.acceleration

            # Tag cells with Body ID
            g.cell_data["Body ID"] = np.full(g.n_cells, i, dtype=np.int32)
            grids.append(g)

        if not grids:
            raise RuntimeError("None of the constituent bodies support PyVista export.")

        merged = grids[0]
        if len(grids) > 1:
            fill_missing_arrays(grids)
            merged = merged.merge(grids[1:], merge_points=False)
        for name, array in (include_cell_data or {}).items():
            merged.cell_data[name] = array

        if "Displacement" in merged.point_data:
            merged.set_active_scalars("Displacement")

        return merged

    def save_state(
        self,
        filepath: Path,
        factor: float = 0.0,
        **kwargs,
    ) -> None:
        """
        Exports the multi-body system state to disk.
        If filepath ends in '.vtu', exports a single combined mesh with 'Body ID'.
        If filepath ends in '.pvd', exports individual bodies and writes a master PVD.
        """
        filepath = Path(filepath)
        if filepath.suffix != ".vtu" and filepath.suffix != ".pvd":
            filepath = filepath.with_suffix(".vtu")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if filepath.suffix == ".pvd":
            self.save_pvd(filepath, factor=factor, **kwargs)
        else:
            grid = self.to_pyvista(factor=factor, **kwargs)
            grid.save(str(filepath))

    def save_pvd(
        self,
        filepath: Path,
        timestep: float = 0.0,
        factor: float = 0.0,
        **kwargs,
    ) -> None:
        """
        Exports each body to its own .vtu file and produces a master ParaView .pvd collection.
        """
        filepath = Path(filepath)
        if filepath.suffix != ".pvd":
            filepath = filepath.with_suffix(".pvd")
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with SimulationWriter(filepath, format="pvd") as writer:
            stem = filepath.stem

            for i, body in enumerate(self._bodies):
                body_vtu = filepath.parent / f"{stem}_{self._names[i]}.vtu"
                if hasattr(body, "save_state"):
                    body.save_state(body_vtu, factor=factor, **kwargs)
                else:
                    grid = self.to_pyvista(factor=factor, **kwargs)
                    grid.save(str(body_vtu))

                writer.add_dataset(
                    filename=body_vtu.name,
                    timestep=timestep,
                    part=i,
                    group=self._names[i],
                )
            writer.write()
