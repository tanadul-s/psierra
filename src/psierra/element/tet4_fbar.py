from __future__ import annotations

import numpy as np
import scipy.sparse as spsp

from psierra.element.tet4_total_lagrangian import Tet4TotalLagrangian
from psierra.material.base import Material
from psierra.mesh.volumetric import VolumetricMesh
from psierra.utility.assembly import (
    assemble_sparse_matrix,
    assemble_vector,
    create_coo_sparsity_indices,
)
from psierra.utility.indexing import compute_element_dofs

# Voigt index of the symmetric pair (I, J): order xx, yy, zz, xy, yz, zx.
_VOIGT = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])


class Tet4Fbar(Tet4TotalLagrangian):
    """
    Total Lagrangian 4-Node Tetrahedron with nodally averaged F-bar (volumetric locking alleviation).

    Kinematics (Bonet & Burton 1998 nodal averaging, de Souza Neto et al. 1996 F-bar):
        F_e      = I + u_e^T H_e                         (constant per element)
        J_node_a = sum_{e in E_a} (V_e / 4) J_e / v0_a,   v0_a = sum_{e in E_a} V_e / 4
        J_bar_e  = (1/4) sum_{a in e} J_node_a            (J_bar = M J, M sparse n_e x n_e)
        F_bar_e  = r_e F_e,   r_e = (J_bar_e / J_e)^(1/3)

    With several regions the domain gives each region its own element object and calls the
    domain-level methods with ``element_ids``, the elements of that region. E_a then holds
    only those elements: J may jump at a material interface, so it is averaged separately on
    each side, and J_bar never couples two regions. Below, "all elements" means this subset.

    Potential (hyperelastic materials):
        Pi_int(u) = sum_e V_e Psi(F_bar_e(F_e, J_bar_e))

    The internal force and tangent are the exact gradient and Hessian of Pi_int,
    including the coupling through J_bar (each J_bar_e depends on the elements
    around the nodes of e). With psi_e(F, J_bar) = V_e Psi(r F):
        f_int = sum_e D_e^T psi_F,e + L^T M^T psi_Jbar           (L: rows dJ_e/du)
        K     = sum_e D_e^T (psi_FF,e + mu_e d2J_e/dF2) D_e
                + P Y + (P Y)^T + Y^T diag(psi_JbarJbar) Y,        Y = M L,  mu = M^T psi_Jbar
    where D_e maps u_e to dF_e and column e of P is D_e^T psi_FJbar,e.
    Materials without an energy (e.g. viscoelastic) still get a consistent force
    and tangent from the same chain rule applied to their stress P_bar(F_bar);
    only ``assemble_strain_energy`` raises.

    Derivatives of psi(F, J_bar) = V Psi(phi), phi = r F (z = (F, J_bar), 10 variables):
        grad r   = (-(r/3) F^{-T}, r/(3 J_bar))
        hess r   = r (grad s grad s^T + hess s),  s = ln r,
                   hess_FF s[iJ,kL] = (1/3) F^{-1}_Jk F^{-1}_Li,  hess_JbarJbar s = -1/(3 J_bar^2)
        Dphi     = [r I_9, 0] + vec(F) grad r^T
        grad psi = V Dphi^T vec(P_bar)
        hess psi = V [Dphi^T A_bar Dphi + (P_bar : F) hess r + p grad r^T + grad r p^T],  p = (vec P_bar, 0)
    with P_bar = F_bar S and A_bar[iJ,kL] = delta_ik S_JL + F_bar_iI C_IJKL F_bar_kK.

    Numerical notes: element kinematics are vectorized with einsum; the nonlocal
    J_bar coupling is assembled with sparse products (M, L, Y are scipy CSR), so
    the tangent couples each element with the 2-ring of its nodes; the material
    is evaluated in a Python loop over elements.

    References: de Souza Neto, Peric, Dutko & Owen (1996), Design of simple low
    order finite elements for large strain analysis of nearly incompressible
    solids, IJSS 33; Bonet & Burton (1998), A simple average nodal pressure
    tetrahedral element for incompressible and nearly incompressible dynamic
    explicit applications, CNME 14; Bonet & Wood, Nonlinear Continuum Mechanics
    for FEA, ch. 8 (mean dilatation). See docs/04 (F-bar section).
    """

    supports_element_indexing = True

    def __init__(self, material: Material) -> None:
        super().__init__(material)
        self._mesh: VolumetricMesh | None = None
        self._nodes: np.ndarray | None = None  # node coordinates the cache was built from
        self._ids: np.ndarray | None = None  # elements the cache covers (n_e,), global indices
        self._H_list: np.ndarray | None = None
        self._V_list: np.ndarray | None = None
        self._el_dofs: np.ndarray | None = None
        self._rows: np.ndarray | None = None
        self._cols: np.ndarray | None = None
        self._M: spsp.csr_matrix | None = None
        self._domain_J_bar: np.ndarray | None = None  # (n_elements of the mesh,), NaN outside _ids

    # =========================================================================
    # Geometry & Topology Cache
    # =========================================================================

    @property
    def is_local(self) -> bool:
        """False: J_bar couples each element to the elements around its nodes."""
        return False

    def _setup_cache(self, mesh: VolumetricMesh, element_ids: np.ndarray | None = None) -> np.ndarray:
        """
        Reference gradients H_e, volumes V_e, element DOFs and the averaging operator M.

        All arrays have one row per entry of ``element_ids`` (default: every element of the
        mesh), which is returned as an array. Rebuilt when the mesh object, its node
        coordinates or the element ids change; the coordinates are compared by value,
        because ``mesh.nodes`` can be replaced on the same mesh object.
        """
        nodes = mesh.nodes  # a copy, so later changes to the mesh do not reach it
        ids = np.arange(mesh.n_elements) if element_ids is None else np.array(element_ids, dtype=np.int64)
        if self._mesh is mesh and np.array_equal(self._ids, ids) and np.array_equal(self._nodes, nodes):
            return ids
        n_e, n_n = len(ids), mesh.n_nodes
        elements = mesh.elements[ids]
        H_list = np.zeros((n_e, 4, 3), dtype=np.float64)
        V_list = np.zeros(n_e, dtype=np.float64)
        for e in range(n_e):
            V_list[e], H_list[e] = self.compute_volume_and_gradients(nodes[elements[e]])
        self._H_list, self._V_list = H_list, V_list

        el_dofs = compute_element_dofs(elements, 3)
        self._el_dofs = el_dofs
        self._rows, self._cols = create_coo_sparsity_indices(el_dofs)

        # J_node = W J (W[a, e] = V_e / (4 v0_a)),  J_bar = C J_node (C[e, a] = 1/4)
        e_idx = np.repeat(np.arange(n_e), 4)
        a_idx = elements.ravel()
        v0 = np.bincount(a_idx, weights=np.repeat(0.25 * V_list, 4), minlength=n_n)
        W = spsp.csr_matrix((0.25 * V_list[e_idx] / v0[a_idx], (a_idx, e_idx)), shape=(n_n, n_e))
        C = spsp.csr_matrix((np.full(4 * n_e, 0.25), (e_idx, a_idx)), shape=(n_e, n_n))
        self._M = (C @ W).tocsr()
        self._domain_J_bar = None  # belonged to the old geometry
        self._mesh, self._nodes, self._ids = mesh, nodes, ids  # last, so a failed rebuild is not taken as valid
        return ids

    def _get_bulk_modulus(self) -> float:
        """Bulk modulus kappa from the material parameters or the small-strain C."""
        params = getattr(self._material, "_parameters", None)
        if params is not None and hasattr(params, "bulk_modulus"):
            return float(params.bulk_modulus)
        C_small = self._material.compute_constitutive_matrix()
        return float(np.sum(C_small[:3, :3])) / 9.0

    # =========================================================================
    # Pointwise kernel: psi(F, J_bar) = V Psi((J_bar / J)^(1/3) F)
    # =========================================================================

    def _material_response(
        self, F_bar: np.ndarray, elem_index: int | None, at_rest: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        P_bar (3x3) and A_bar = dP_bar/dF_bar (9x9, rows iJ, cols kL) at F_bar.

        ``at_rest``: stress-free state without history (F_bar = I). A material with history
        is then not evaluated, which would use and change its history; its small-strain
        matrix gives the tangent.
        """
        has_history = getattr(self._material, "supports_element_indexing", False)
        if at_rest and has_history:
            C6, S = self._material.compute_constitutive_matrix(), np.zeros((3, 3))
        elif elem_index is not None and has_history:
            C6, S = self._material.compute_stress_and_tangent(F_bar, elem_index=elem_index)
        else:
            C6, S = self._material.compute_stress_and_tangent(F_bar)
        C4 = C6[_VOIGT[:, :, None, None], _VOIGT[None, None, :, :]]  # C_IJKL
        I3 = np.eye(3)
        A = np.einsum("ik,JL->iJkL", I3, S) + np.einsum("iI,IJKL,kK->iJkL", F_bar, C4, F_bar)
        return F_bar @ S, A.reshape(9, 9)

    def _compute_point_derivatives(
        self, F: np.ndarray, J_bar: float, V: float, elem_index: int | None, at_rest: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Gradient (10,) and Hessian (10, 10) of psi(z), z = (vec F, J_bar), plus F_bar.

        vec F is row-major (index 3 i + J for F_iJ).
        """
        J = float(np.linalg.det(F))
        Finv = np.linalg.inv(F)
        r = (J_bar / J) ** (1.0 / 3.0)
        F_bar = r * F
        P_bar, A_bar = self._material_response(F_bar, elem_index, at_rest)

        grad_s = np.concatenate([-(1.0 / 3.0) * Finv.T.ravel(), [1.0 / (3.0 * J_bar)]])
        hess_s = np.zeros((10, 10))
        hess_s[:9, :9] = (1.0 / 3.0) * np.einsum("Jk,Li->iJkL", Finv, Finv).reshape(9, 9)
        hess_s[9, 9] = -1.0 / (3.0 * J_bar**2)
        grad_r = r * grad_s
        hess_r = r * (np.outer(grad_s, grad_s) + hess_s)

        Dphi = np.outer(F.ravel(), grad_r)
        Dphi[:, :9] += r * np.eye(9)
        p = np.concatenate([P_bar.ravel(), [0.0]])
        grad = V * (Dphi.T @ P_bar.ravel())
        hess = V * (
            Dphi.T @ A_bar @ Dphi + float(np.sum(P_bar * F)) * hess_r + np.outer(p, grad_r) + np.outer(grad_r, p)
        )
        return grad, 0.5 * (hess + hess.T), F_bar

    @staticmethod
    def _dF_to_du(H: np.ndarray, v9: np.ndarray) -> np.ndarray:
        """D^T v: element vector f_(a,i) = sum_J v_iJ H_aJ (12,)."""
        return (H @ v9.reshape(3, 3).T).ravel()

    @staticmethod
    def _dF_to_du_matrix(H: np.ndarray, A9: np.ndarray) -> np.ndarray:
        """D^T A D: k[(a,i),(b,k)] = sum_{J,L} H_aJ A_iJkL H_bL (12, 12)."""
        return np.einsum("aJ,iJkL,bL->aibk", H, A9.reshape(3, 3, 3, 3), H).reshape(12, 12)

    # =========================================================================
    # Single-Element Interface (J_bar frozen)
    # =========================================================================

    def compute_linear_stiffness_matrix(self, node_coords: np.ndarray, elem_index: int | None = None) -> np.ndarray:
        """Element small-strain stiffness k_e = B^T C B V (12x12) (J_bar frozen at J = 1)."""
        V, H = self.compute_volume_and_gradients(node_coords)
        BL = self.compute_linear_B_matrix(H)
        C = self._material.compute_constitutive_matrix()
        return (BL.T @ C @ BL) * V

    def _resolve_J_bar(self, J: float, elem_index: int | None, J_bar: float | None) -> float:
        if J_bar is not None:
            return float(J_bar)
        if elem_index is not None and self._domain_J_bar is not None:
            J_bar = float(self._domain_J_bar[elem_index])
            if np.isnan(J_bar):
                raise ValueError(f"Element {elem_index} is not in the region of this element object.")
            return J_bar
        return J

    def compute_nonlinear_force_and_tangent_stiffness(
        self,
        node_coords: np.ndarray,
        u_nodes: np.ndarray,
        elem_index: int | None = None,
        J_bar: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Element force and tangent (12x12, 12).

        With ``J_bar`` given, or with ``elem_index`` after a domain evaluation (cached
        J_bar), these are the partial derivatives of psi_e = V_e Psi(F_bar_e) with
        respect to u_e at constant J_bar; the domain-level methods add the J_bar
        coupling. Without either, the element stands alone: its nodal patch is the
        element itself, so J_bar = J follows u, F_bar = F and the result is the
        Total Lagrangian force and tangent.

        Returns:
        --------
        k_tan : np.ndarray of shape (12, 12)
        f_int : np.ndarray of shape (12,)
        """
        V, H = self.compute_volume_and_gradients(node_coords)
        F = np.eye(3) + u_nodes.T @ H  # from u (not x = X + u): exact under translation
        J = float(np.linalg.det(F))
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")
        if J_bar is None and (elem_index is None or self._domain_J_bar is None):
            P, A = self._material_response(F, elem_index)  # standalone: F_bar = F
            return self._dF_to_du_matrix(H, A) * V, self._dF_to_du(H, P.ravel()) * V
        Jb = self._resolve_J_bar(J, elem_index, J_bar)
        grad, hess, _ = self._compute_point_derivatives(F, Jb, V, elem_index)
        return self._dF_to_du_matrix(H, hess[:9, :9]), self._dF_to_du(H, grad[:9])

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """psi_e = V_e Psi(F_bar_e), J_bar chosen as in ``compute_nonlinear_force_and_tangent_stiffness``.

        The domain energy (with J_bar from the current state) is ``assemble_strain_energy``.
        """
        V, H = self.compute_volume_and_gradients(node_coords)
        F = np.eye(3) + u_nodes.T @ H
        J = float(np.linalg.det(F))
        if J <= 0.0:
            raise ValueError(f"Element inversion detected: det(F) = {J:.4e} <= 0.")
        r = (self._resolve_J_bar(J, elem_index, None) / J) ** (1.0 / 3.0)
        return self._material.compute_strain_energy(r * F) * V

    # =========================================================================
    # Domain-Level Assembly
    # =========================================================================

    def _compute_kinematics(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Global element ids (n_e,), F_e (n_e, 3, 3), J_e (n_e,), J_bar_e (n_e,) at the given displacement."""
        ids = self._setup_cache(mesh, element_ids)
        assert self._H_list is not None and self._M is not None
        disp = np.asarray(displacement, dtype=np.float64).reshape(-1, 3)
        u_e = disp[mesh.elements[ids]]  # (n_e, 4, 3)
        F = np.eye(3) + np.einsum("eai,eaJ->eiJ", u_e, self._H_list)
        J = np.linalg.det(F)
        bad = np.flatnonzero(J <= 0.0)
        if bad.size:
            e = int(bad[0])
            raise ValueError(f"Element inversion detected at element {ids[e]}: det(F) = {J[e]:.4e} <= 0.")
        J_bar = self._M @ J
        self._domain_J_bar = np.full(mesh.n_elements, np.nan)
        self._domain_J_bar[ids] = J_bar
        return ids, F, J, J_bar

    def assemble_strain_energy(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None = None
    ) -> float:
        """Pi_int(u) = sum_e V_e Psi(F_bar_e) [F*L]; raises NotImplementedError without Psi."""
        _, F, J, J_bar = self._compute_kinematics(mesh, displacement, element_ids)
        assert self._V_list is not None
        r = (J_bar / J) ** (1.0 / 3.0)
        return float(sum(self._material.compute_strain_energy(r[e] * F[e]) * self._V_list[e] for e in range(len(J))))

    def _compute_all_point_derivatives(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None, at_rest: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ids, F, J, J_bar = self._compute_kinematics(mesh, displacement, element_ids)
        assert self._V_list is not None
        n_e = len(ids)
        grads = np.zeros((n_e, 10))
        hesses = np.zeros((n_e, 10, 10))
        for e in range(n_e):
            grads[e], hesses[e], _ = self._compute_point_derivatives(
                F[e], J_bar[e], self._V_list[e], int(ids[e]), at_rest
            )
        return F, J, grads, hesses

    def _compute_dJ_du(self, F: np.ndarray, J: np.ndarray) -> np.ndarray:
        """dJ_e/du_e (n_e, 12): J F^{-T} contracted with H."""
        assert self._H_list is not None
        dJ_dF = J[:, None, None] * np.transpose(np.linalg.inv(F), (0, 2, 1))  # (n_e, 3, 3) iJ
        return np.einsum("eiJ,eaJ->eai", dJ_dF, self._H_list).reshape(-1, 12)

    def assemble_internal_force_vector(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """
        f_int = dPi_int/du (n_dofs,):  sum_e D_e^T psi_F,e + mu_e dJ_e/du_e,  mu = M^T psi_Jbar.
        """
        F, J, grads, _ = self._compute_all_point_derivatives(mesh, displacement, element_ids)
        assert self._H_list is not None and self._M is not None and self._el_dofs is not None
        mu = self._M.T @ grads[:, 9]
        f_local = np.einsum("eaJ,eiJ->eai", self._H_list, grads[:, :9].reshape(-1, 3, 3)).reshape(-1, 12)
        f_local += mu[:, None] * self._compute_dJ_du(F, J)
        return assemble_vector(f_local, self._el_dofs, mesh.n_dofs)

    def compute_cauchy_stresses(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Cauchy stress (n_e, 3, 3) that does the work of the internal force; changes no material state.

        With tau_bar = F_bar S(F_bar) F_bar^T (Kirchhoff stress at F_bar):
            sigma_e = dev(tau_bar_e) / J_e + p_e I,
            p_e     = (1/V_e) sum_f M_fe psi_Jbar,f,   psi_Jbar,f = V_f tr(tau_bar_f) / (3 J_bar_f),
        so that f_int,e = V_e J_e sigma_e F_e^{-T} H_e^T. The pressure is averaged over the
        nodal patches, as J is: it is the projected pressure of a mean-dilatation element
        (Bonet & Wood, ch. 8), not the pressure of the material law at F_bar. Both agree
        when the deformation is homogeneous. Raises ValueError for inverted elements.
        """
        ids, F, J, J_bar = self._compute_kinematics(mesh, displacement, element_ids)
        assert self._V_list is not None and self._M is not None
        F_bar = np.cbrt(J_bar / J)[:, None, None] * F
        S = np.stack([self._material.compute_stress(F_bar[k], elem_index=int(e)) for k, e in enumerate(ids)])
        tau_bar = F_bar @ S @ F_bar.transpose(0, 2, 1)
        mean = np.trace(tau_bar, axis1=1, axis2=2) / 3.0
        p = (self._M.T @ (self._V_list * mean / J_bar)) / self._V_list
        I3 = np.eye(3)
        return (tau_bar - mean[:, None, None] * I3) / J[:, None, None] + p[:, None, None] * I3

    def assemble_tangent_stiffness_matrix(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None = None
    ) -> spsp.csr_matrix:
        """
        K = d2 Pi_int / du2 (n_dofs, n_dofs), symmetric; see the class docstring.
        """
        return self._assemble_tangent(mesh, displacement, element_ids)

    def _assemble_tangent(
        self, mesh: VolumetricMesh, displacement: np.ndarray, element_ids: np.ndarray | None, at_rest: bool = False
    ) -> spsp.csr_matrix:
        F, J, grads, hesses = self._compute_all_point_derivatives(mesh, displacement, element_ids, at_rest)
        assert self._H_list is not None and self._M is not None and self._el_dofs is not None
        n_e, n_dofs = len(J), mesh.n_dofs
        mu = self._M.T @ grads[:, 9]
        Finv = np.linalg.inv(F)

        # Element-local part: D^T (psi_FF + mu d2J/dF2) D
        d2J = J[:, None, None, None, None] * (
            np.einsum("eJi,eLk->eiJkL", Finv, Finv) - np.einsum("eJk,eLi->eiJkL", Finv, Finv)
        )
        A_loc = hesses[:, :9, :9] + mu[:, None, None] * d2J.reshape(n_e, 9, 9)
        k_local = np.einsum("eaJ,eiJkL,ebL->eaibk", self._H_list, A_loc.reshape(n_e, 3, 3, 3, 3), self._H_list)
        K = assemble_sparse_matrix(
            element_matrices=k_local.reshape(n_e, 12, 12),
            rows=self._rows,
            cols=self._cols,
            total_dofs=n_dofs,
        )

        # J_bar coupling: Y = M L (row e = dJ_bar_e/du), P[:, e] = D_e^T psi_FJbar,e
        rows_e = np.repeat(np.arange(n_e), 12)
        L = spsp.csr_matrix((self._compute_dJ_du(F, J).ravel(), (rows_e, self._el_dofs.ravel())), shape=(n_e, n_dofs))
        Y = (self._M @ L).tocsr()
        p_local = np.einsum("eaJ,eiJ->eai", self._H_list, hesses[:, :9, 9].reshape(-1, 3, 3)).reshape(-1)
        P = spsp.csr_matrix((p_local, (self._el_dofs.ravel(), rows_e)), shape=(n_dofs, n_e))
        PY = P @ Y
        K = K + PY + PY.T + Y.T @ spsp.diags(hesses[:, 9, 9]) @ Y
        return K.tocsr()

    def assemble_stiffness_matrix(self, mesh: VolumetricMesh, element_ids: np.ndarray | None = None) -> spsp.csr_matrix:
        """Small-strain stiffness: the tangent at u = 0 (includes the J_bar coupling), independent of any history."""
        return self._assemble_tangent(mesh, np.zeros((mesh.n_nodes, 3)), element_ids, at_rest=True)
