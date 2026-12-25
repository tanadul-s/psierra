"""
DEIM Hyper-Reduced Mechanical Model.

Online evaluation of the DEIM-projected internal forces and tangent stiffness:
    f_r_int(u_r) = E_DEIM * f_sample(u_r),   E_DEIM = Phi^T Psi_f (P^T Psi_f)^(-1)
    K_r_t(u_r)   = E_DEIM * (P^T K_t Phi)
The force basis Psi_f and interpolation indices P come from ``psierra.hyperreduction.deim``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as spla

from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.element.base import Element
from psierra.hyperreduction.deim import DEIMForceBasis, greedy_deim, q_deim
from psierra.hyperreduction.elements import (
    check_elements_are_local,
    compute_element_force_and_tangent,
    instantaneous_response,
)
from psierra.reduction.basis import PODBasis, SurfacePODBasis


@dataclass
class _CachedElementDEIM:
    """Internal cache entry for an element contributing to the DEIM sampled DOFs."""

    elem_idx: int
    nodes: np.ndarray
    coords: np.ndarray
    Phi_e: np.ndarray  # (n_elem_dofs, r)
    elem_form: Element
    u_p: np.ndarray  # (n_elem_dofs,) prescribed displacements, 0 at free DOFs
    dofs_per_node: int = 3
    is_shell: bool = False
    # Scatter mapping from elemental DOFs to sampled DOFs (0..m_p - 1)
    local_dof_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))
    sample_indices: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))


class HyperReducedDEIMModel:
    """
    Hyper-reduced nonlinear continuum model using the Discrete Empirical Interpolation Method (DEIM).

    Evaluates the projected nonlinear equations of motion in generalized coordinates u_r in R^r:
        M_r * a_r + C_r * v_r + f_r_int(u_r) = f_r(t)

    Mathematical Formulation:
    -------------------------
    Nonlinear internal force approximation:
        f_int(u) approx Psi_f * (P^T * Psi_f)^(-1) * f_sample(u)
    where:
        f_sample(u) = P^T * f_int(u) in R^m_p  (only evaluated at interpolation DOFs P)

    Projecting onto the displacement POD modal basis Phi_f:
        f_r_int(u_r) = Phi_f^T * f_int(Phi_f * u_r)
                     approx E_DEIM * f_sample(Phi_f * u_r)
    where the online projection operator:
        E_DEIM = Phi_f^T * Psi_f * (P^T * Psi_f)^(-1) in R^(r x m_p)
    is computed ONCE offline.

    Non-zero Dirichlet values u_p move the elements directly: u = Phi_f u_r on the free DOFs and
    lambda u_p on the prescribed ones, with lambda = ``prescribed_factor`` (1 unless a solver ramps it).
    Like the material history, it belongs to the run of one solver at a time.
    They need force snapshots taken with the same boundary motion.

    Key Features:
    -------------
    - Pre-caches only the sparse subset of mesh elements connected to interpolation DOFs.
    - Zero full-mesh iterations during online simulation: O(|E_sample|) << O(N_e).
    - Supports both Greedy DEIM and Q-DEIM interpolation.
    - Evaluates reduced tangent stiffness K_r_t(u_r) in microseconds with optional symmetrization.
    - Materials with history (viscoelastic): the sampled elements keep the history of their own points.
    """

    def __init__(
        self,
        domain: Domain,
        basis: PODBasis,
        deim_basis: DEIMForceBasis,
        dirichlet: DirichletManager | Sequence[DirichletConstraint] | None = None,
        damping: RayleighDamping | None = None,
        f_ext_base: np.ndarray | None = None,
        surface_nodes: np.ndarray | None = None,
        symmetrize_stiffness: bool = True,
    ) -> None:
        """
        Parameters:
        -----------
        domain : Domain
            Physical domain (SolidDomain, also with several regions, ShellDomain or CoupledSolidShellDomain).
            Every element keeps the material of its region. ``Tet4Fbar`` raises ValueError.
        basis : PODBasis
            Retained displacement modal basis Phi in R^(n_dofs x r).
        deim_basis : DEIMForceBasis
            DEIM force basis Psi_f and interpolation row indices P.
        dirichlet : DirichletManager or Sequence[DirichletConstraint], optional
            Boundary constraint manager.
        damping : RayleighDamping, optional
            Rayleigh damping model.
        f_ext_base : np.ndarray of shape (n_dofs,), optional
            Constant base external force vector (e.g. gravitational body load).
        surface_nodes : np.ndarray, optional
            Outer boundary surface nodes for instantaneous visualization.
        symmetrize_stiffness : bool, default=True
            Enforces floating-point symmetry on reduced tangent stiffness K_r_t = 0.5 * (K + K^T).
        """
        check_elements_are_local(domain)
        self.domain = domain
        self.basis = basis
        self.deim_basis = deim_basis
        self.r = basis.n_modes
        self.symmetrize_stiffness = bool(symmetrize_stiffness)

        # 1. Boundary Condition Partitioning
        if dirichlet is not None:
            if isinstance(dirichlet, list):
                self.dirichlet = DirichletManager(domain.n_dofs)
                for c in dirichlet:
                    self.dirichlet.add_constraint(c)
            else:
                self.dirichlet = dirichlet
            self.free_dofs = self.dirichlet.free_dofs
            self.prescribed_dofs = self.dirichlet.prescribed_dofs
            self.prescribed_values = self.dirichlet.prescribed_values
        else:
            self.dirichlet = None
            self.free_dofs = np.arange(domain.n_dofs, dtype=np.int64)
            self.prescribed_dofs = np.array([], dtype=np.int64)
            self.prescribed_values = np.array([], dtype=np.float64)

        # 2. Modal basis on the free DOFs. Prescribed DOFs take lambda u_p and no modal part, so their rows are 0
        self.Phi_f = basis.basis_matrix[self.free_dofs, :]  # (n_free, r)
        self._Phi = np.array(basis.basis_matrix, dtype=np.float64)  # (n_dofs, r)
        self._Phi[self.prescribed_dofs, :] = 0.0
        self._u_p = np.zeros(domain.n_dofs, dtype=np.float64)
        self._u_p[self.prescribed_dofs] = self.prescribed_values
        self.prescribed_factor = 1.0  # lambda, set by the solvers that ramp or schedule u_p

        # 3. Project Consistent Mass Matrix: M_r = Phi_f^T * M_ff * Phi_f
        M_global = domain.assemble_mass_matrix()
        M_ff = M_global[self.free_dofs, :][:, self.free_dofs]
        self.M_r = (self.Phi_f.T @ (M_ff @ self.Phi_f)).astype(np.float64)
        self.M_r = 0.5 * (self.M_r + self.M_r.T)

        # 4. Rayleigh Damping Matrix: C_r = alpha * M_r + beta * K_r_0
        self.damping = damping if damping is not None else RayleighDamping(0.0, 0.0)
        with instantaneous_response(domain):  # as NonlinearDynamicAnalysis, also after a run with dt > 0
            K_lin_global = domain.assemble_stiffness_matrix()
        K_lin_ff = K_lin_global[self.free_dofs, :][:, self.free_dofs]
        self.K_r_0 = (self.Phi_f.T @ (K_lin_ff @ self.Phi_f)).astype(np.float64)
        self.K_r_0 = 0.5 * (self.K_r_0 + self.K_r_0.T)
        self.C_r = self.damping.alpha * self.M_r + self.damping.beta * self.K_r_0
        self.C_r = 0.5 * (self.C_r + self.C_r.T)

        # 5. Base External Load: f_r_base = Phi_f^T * f_ext_f
        if f_ext_base is not None:
            f_ext_arr = np.asarray(f_ext_base, dtype=np.float64).ravel()
            self.f_r_base = (self.Phi_f.T @ f_ext_arr[self.free_dofs]).astype(np.float64)
        else:
            self.f_r_base = np.zeros(self.r, dtype=np.float64)
        # The prescribed displacements act through the elements; their linear force only scales the residual
        self.f_r_prescribed = -self.Phi_f.T @ (K_lin_global @ self._u_p)[self.free_dofs]

        # 6. Adapt DEIM basis to free DOFs and compute E_DEIM
        if deim_basis.basis.shape[0] == len(self.free_dofs):
            # Already strictly free DOFs
            self.Psi_f = deim_basis.basis.copy()
            wp_free = deim_basis.interpolation_indices.copy()
            self.sampled_free_dofs = wp_free
            self.sampled_global_dofs = self.free_dofs[wp_free]
        elif deim_basis.basis.shape[0] == domain.n_dofs:
            # Full domain DOFs
            self.Psi_f = deim_basis.basis[self.free_dofs, :].copy()
            # Map indices into free DOFs if possible, or re-select on free DOFs
            raw_wp = deim_basis.interpolation_indices
            in_free = np.isin(raw_wp, self.free_dofs)
            if np.all(in_free):
                sorter = np.argsort(self.free_dofs)
                wp_free = sorter[np.searchsorted(self.free_dofs, raw_wp, sorter=sorter)]
                self.sampled_free_dofs = wp_free
                self.sampled_global_dofs = raw_wp
            else:
                # Re-select interpolation points on free basis
                if deim_basis.method == "qdeim":
                    wp_free = q_deim(self.Psi_f, m_select=deim_basis.n_sampled)
                else:
                    wp_free = greedy_deim(self.Psi_f, m_select=deim_basis.n_sampled)
                self.sampled_free_dofs = wp_free
                self.sampled_global_dofs = self.free_dofs[wp_free]
        else:
            raise ValueError(
                f"DEIM basis row count ({deim_basis.basis.shape[0]}) matches neither domain DOFs "
                f"({domain.n_dofs}) nor free DOFs ({len(self.free_dofs)})."
            )

        self.m_p = len(self.sampled_free_dofs)
        self.m_f = self.Psi_f.shape[1]

        if self.m_f < self.r:
            import warnings

            warnings.warn(
                f"DEIM force basis mode count ({self.m_f}) is less than displacement modal "
                f"dimension ({self.r}). To prevent a rank-deficient reduced tangent stiffness "
                f"matrix during Newton iterations, retain at least m_f >= r force modes.",
                UserWarning,
                stacklevel=2,
            )

        # Interpolation submatrix P^T * Psi_f in R^(m_p x m_f)
        P_Psi = self.Psi_f[self.sampled_free_dofs, :]
        self.P_Psi_cond = float(np.linalg.cond(P_Psi))

        # Online projection matrix: E_DEIM = Phi_f^T * Psi_f * (P^T * Psi_f)^(-1) in R^(r x m_p)
        try:
            inv_P_Psi = spla.pinv(P_Psi)
        except Exception:
            inv_P_Psi = spla.lstsq(P_Psi, np.eye(self.m_p))[0]

        self.E_DEIM = (self.Phi_f.T @ (self.Psi_f @ inv_P_Psi)).astype(np.float64)

        # 7. Identify sampled mesh elements and build fast scatter cache
        self._cached_elements: list[_CachedElementDEIM] = []
        self._build_mesh_cache()

        # 8. Surface sub-basis for rendering
        if surface_nodes is not None:
            self.surface_basis: SurfacePODBasis | None = basis.extract_surface_basis(
                surface_nodes, is_node_indices=True
            )
        elif hasattr(domain, "mesh") and hasattr(domain.mesh, "surface"):
            try:
                surf_node_idx = domain.mesh.surface.node_indices
                if surf_node_idx is not None:
                    self.surface_basis = basis.extract_surface_basis(surf_node_idx, is_node_indices=True)
                else:
                    self.surface_basis = None
            except Exception:
                self.surface_basis = None
        else:
            self.surface_basis = None
        if self.surface_basis is not None:
            rows = self.surface_basis.surface_dofs
            self.surface_basis = SurfacePODBasis(surface_dofs=rows, basis=self._Phi[rows, :])

    def _build_mesh_cache(self) -> None:
        """Identifies elements touching sampled DOFs and precomputes scatter indices."""
        is_coupled = hasattr(self.domain, "solid_domain") and hasattr(self.domain, "shell_domain")
        Phi_full = self._Phi

        # Fast lookup mapping: global DOF -> sample index (0..m_p - 1)
        dof_to_sample: dict[int, int] = {int(gdof): idx for idx, gdof in enumerate(self.sampled_global_dofs)}
        sampled_nodes_set: set[int] = set()

        if is_coupled:
            solid_mesh = self.domain.solid_domain.mesh
            solid_elems = solid_mesh.elements
            solid_nodes = solid_mesh.nodes
            n_solid_elems = solid_mesh.n_elements

            shell_mesh = self.domain.shell_domain.mesh
            shell_elems = shell_mesh.elements
            shell_coupled_dofs = self.domain._shell_coupled_dofs
            shell_node_indices = shell_mesh.node_indices

            for gdof in self.sampled_global_dofs:
                sampled_nodes_set.add(int(gdof // 3))

            # Inspect solid elements
            for e in range(n_solid_elems):
                enodes = solid_elems[e]
                if not any(int(nid) in sampled_nodes_set for nid in enodes):
                    continue

                coords = solid_nodes[enodes]
                edofs = np.concatenate([np.arange(3 * nid, 3 * nid + 3) for nid in enodes])
                Phi_e = Phi_full[edofs, :]

                # Identify which local DOFs hit sampled DOFs
                local_indices = []
                sample_indices = []
                for loc_idx, gdof in enumerate(edofs):
                    if gdof in dof_to_sample:
                        local_indices.append(loc_idx)
                        sample_indices.append(dof_to_sample[gdof])

                if sample_indices:
                    self._cached_elements.append(
                        _CachedElementDEIM(
                            elem_idx=e,
                            nodes=enodes,
                            coords=coords,
                            Phi_e=Phi_e,
                            elem_form=self.domain.solid_domain.element_at(e),
                            u_p=self._u_p[edofs],
                            dofs_per_node=3,
                            is_shell=False,
                            local_dof_indices=np.array(local_indices, dtype=np.int64),
                            sample_indices=np.array(sample_indices, dtype=np.int64),
                        )
                    )

            # Inspect shell elements
            for s_idx in range(len(shell_elems)):
                s_conn = shell_elems[s_idx]
                g_conn = shell_node_indices[s_conn]
                edofs = shell_coupled_dofs[s_idx]
                coords = solid_nodes[g_conn]
                Phi_e = Phi_full[edofs, :]

                local_indices = []
                sample_indices = []
                for loc_idx, gdof in enumerate(edofs):
                    if gdof in dof_to_sample:
                        local_indices.append(loc_idx)
                        sample_indices.append(dof_to_sample[gdof])

                if sample_indices:
                    self._cached_elements.append(
                        _CachedElementDEIM(
                            elem_idx=n_solid_elems + s_idx,
                            nodes=g_conn,
                            coords=coords,
                            Phi_e=Phi_e,
                            elem_form=self.domain.shell_domain.element_at(s_idx),
                            u_p=self._u_p[edofs],
                            dofs_per_node=6,
                            is_shell=True,
                            local_dof_indices=np.array(local_indices, dtype=np.int64),
                            sample_indices=np.array(sample_indices, dtype=np.int64),
                        )
                    )
        else:
            mesh = self.domain.mesh
            dofs_per_node = self.domain.element_at(0).dofs_per_node
            elements = mesh.elements
            nodes = mesh.nodes

            for gdof in self.sampled_global_dofs:
                sampled_nodes_set.add(int(gdof // dofs_per_node))

            for e in range(mesh.n_elements):
                elem_nodes = elements[e]
                if not any(int(nid) in sampled_nodes_set for nid in elem_nodes):
                    continue

                coords = nodes[elem_nodes]
                edofs = np.concatenate(
                    [
                        np.arange(
                            dofs_per_node * nid,
                            dofs_per_node * nid + dofs_per_node,
                        )
                        for nid in elem_nodes
                    ]
                )
                Phi_e = Phi_full[edofs, :]

                local_indices = []
                sample_indices = []
                for loc_idx, gdof in enumerate(edofs):
                    if gdof in dof_to_sample:
                        local_indices.append(loc_idx)
                        sample_indices.append(dof_to_sample[gdof])

                if sample_indices:
                    self._cached_elements.append(
                        _CachedElementDEIM(
                            elem_idx=e,
                            nodes=elem_nodes,
                            coords=coords,
                            Phi_e=Phi_e,
                            elem_form=self.domain.element_at(e),
                            u_p=self._u_p[edofs],
                            dofs_per_node=dofs_per_node,
                            is_shell=False,
                            local_dof_indices=np.array(local_indices, dtype=np.int64),
                            sample_indices=np.array(sample_indices, dtype=np.int64),
                        )
                    )

    @property
    def n_modes(self) -> int:
        """Reduced modal dimension r."""
        return self.r

    @property
    def n_sampled_dofs(self) -> int:
        """Number of selected interpolation DOFs m_p."""
        return self.m_p

    @property
    def n_sampled_elements(self) -> int:
        """Number of elements retained in the DEIM cubature sub-mesh."""
        return len(self._cached_elements)

    @property
    def total_elements(self) -> int:
        """Total number of elements in the full physical mesh."""
        if hasattr(self.domain, "solid_domain") and hasattr(self.domain, "shell_domain"):
            return self.domain.solid_domain.mesh.n_elements + self.domain.shell_domain.mesh.n_elements
        return self.domain.mesh.n_elements

    @property
    def compression_ratio(self) -> float:
        """Ratio of retained elements to total mesh elements."""
        return float(self.n_sampled_elements / max(self.total_elements, 1))

    @property
    def speedup_factor(self) -> float:
        """Theoretical speedup based on element evaluation count."""
        return float(self.total_elements / max(self.n_sampled_elements, 1))

    def compute_forces_and_stiffness(self, u_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates the hyper-reduced nonlinear internal force vector and tangent
        stiffness matrix using DEIM:

            f_r_int(u_r) = E_DEIM * f_sample(Phi * u_r + lambda * u_p)
            K_r_t(u_r)   = E_DEIM * (P^T * K_t * Phi)

        u_p are the prescribed displacements and lambda = ``prescribed_factor``; Phi is zero at
        prescribed DOFs.

        Parameters:
        -----------
        u_r : np.ndarray of shape (r,)
            Current displacement in generalized coordinates.

        Returns:
        --------
        f_r_int : np.ndarray of shape (r,)
        K_r_t : np.ndarray of shape (r, r)
        """
        u_r_vec = np.asarray(u_r, dtype=np.float64).ravel()
        if u_r_vec.size != self.r:
            raise ValueError(f"u_r size ({u_r_vec.size}) must match reduced dimension ({self.r}).")

        f_sample = np.zeros(self.m_p, dtype=np.float64)
        K_sample_Phi = np.zeros((self.m_p, self.r), dtype=np.float64)

        for entry in self._cached_elements:
            Phi_e = entry.Phi_e  # (n_elem_dofs, r)
            coords = entry.coords
            dpn = entry.dofs_per_node

            # Local element displacement: u_elem = Phi_e * u_r + lambda * u_p,e
            u_elem_flat = Phi_e @ u_r_vec + self.prescribed_factor * entry.u_p
            u_elem_nodes = u_elem_flat.reshape(-1, dpn)

            # Compute elemental nonlinear tangent stiffness and internal force
            k_tan_e, f_int_e = compute_element_force_and_tangent(entry.elem_form, coords, u_elem_nodes, entry.elem_idx)

            loc_idx = entry.local_dof_indices
            samp_idx = entry.sample_indices

            f_sample[samp_idx] += f_int_e[loc_idx]
            K_sample_Phi[samp_idx, :] += k_tan_e[loc_idx, :] @ Phi_e

        # Multiply by precomputed online DEIM operator E_DEIM in R^(r x m_p)
        f_r_int = self.E_DEIM @ f_sample
        K_r_t = self.E_DEIM @ K_sample_Phi

        if self.symmetrize_stiffness:
            K_r_t = 0.5 * (K_r_t + K_r_t.T)

        return f_r_int, K_r_t

    def compute_residual(self, u_r: np.ndarray, f_ext_r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates the reduced static equilibrium residual vector and tangent stiffness:
            r_r(u_r) = f_r_int(u_r) - f_ext_r
        """
        f_target = np.asarray(f_ext_r, dtype=np.float64).ravel() if f_ext_r is not None else self.f_r_base
        f_r_int, K_r_t = self.compute_forces_and_stiffness(u_r)
        residual = f_r_int - f_target
        return residual, K_r_t

    def reconstruct_displacement(self, u_r: np.ndarray) -> np.ndarray:
        """Reconstructs the full-order 3D volumetric displacement field u in R^n_dofs."""
        u_r_vec = np.asarray(u_r, dtype=np.float64).ravel()
        u_full = np.zeros(self.domain.n_dofs, dtype=np.float64)

        if len(self.prescribed_dofs) > 0:
            u_full[self.prescribed_dofs] = self.prescribed_factor * self.prescribed_values

        u_full[self.free_dofs] = self.Phi_f @ u_r_vec
        return u_full

    def reconstruct_surface_displacement(self, u_r: np.ndarray) -> np.ndarray:
        """Reconstructs 3D boundary surface displacement vectors in microseconds."""
        if self.surface_basis is None:
            raise RuntimeError("Surface basis is not initialized. Provide surface_nodes at construction.")
        displacement = self.surface_basis.reconstruct_surface_displacement(u_r)
        u_p = self._u_p[self.surface_basis.surface_dofs]
        if u_p.any():
            displacement += self.prescribed_factor * u_p.reshape(-1, 3)
        return displacement

    def project_load(self, f_ext: np.ndarray) -> np.ndarray:
        """Projects a full-order external load vector onto the reduced subspace."""
        f_arr = np.asarray(f_ext, dtype=np.float64).ravel()
        return self.Phi_f.T @ f_arr[self.free_dofs]

    @property
    def has_material_history(self) -> bool:
        """Whether the internal force depends on the material history, not only on u_r."""
        return self.domain.has_material_history

    def set_time_step(self, dt: float) -> None:
        """Sets active time increment for rate-dependent materials."""
        if hasattr(self.domain, "set_time_step"):
            self.domain.set_time_step(dt)

    def commit_state(self) -> None:
        """Commits converged equilibrium state for history-dependent materials."""
        if hasattr(self.domain, "commit_state"):
            self.domain.commit_state()

    def revert_state(self) -> None:
        """Reverts trial state buffers for history-dependent materials upon cutback."""
        if hasattr(self.domain, "revert_state"):
            self.domain.revert_state()

    def reset_state(self) -> None:
        """Resets all internal history variables in the physical domain."""
        if hasattr(self.domain, "reset_state"):
            self.domain.reset_state()
