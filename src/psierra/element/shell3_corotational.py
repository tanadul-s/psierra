from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from psierra.element.shell3_base import Shell3Base
from psierra.material.base import Material


@dataclass
class Shell3BatchReference:
    """Reference data of p shell elements for ``compute_batch_forces_and_tangents``.

    Attributes:
        node_coords: (p, 3, 3) reference coordinates X [L].
        frames: (p, 3, 3) reference frames Lambda_0.
        local_coords: (p, 3, 3) X_i in the element frame, Lambda_0 X_i [L].
        K_loc: (p, 18, 18) local stiffness K_0,loc.
        stiffness_key: (E, nu, thickness, drilling factor) used for K_loc.
    """

    node_coords: np.ndarray
    frames: np.ndarray
    local_coords: np.ndarray
    K_loc: np.ndarray
    stiffness_key: tuple[float, float, float, float]


class Shell3Corotational(Shell3Base):
    """
    Corotational 3-Node Flat Triangular Shell Element (DKT Bending + CST Membrane + Drilling).

    Decomposes element motion into finite rigid-body motion (translation + finite 3D rotation)
    and a purely deformational displacement field in the local corotating element frame.
    This formulation filters out large rigid-body rotations, eliminating geometric distortion
    and parasitic stress stiffening while retaining the linear DKT/CST formulation locally.

    Kinematics:
      - Initial reference vertices: X_1, X_2, X_3 in R^3
      - Initial reference frame   : Lambda_0 = [e1_0, e2_0, e3_0]^T in SO(3)
      - Current deformed vertices : x_i = X_i + u_i
      - Current deformed frame    : Lambda_def = [e1_def, e2_def, e3_def]^T in SO(3)
      - Element rigid rotation    : R = Lambda_def^T @ Lambda_0 in SO(3)
      - Local deformational disp  : u_l,i = Lambda_def @ (x_i - x_1) - Lambda_0 @ (X_i - X_1)
      - Local deformational rot   : theta_l,i = rotvec(Lambda_0 @ (R^T @ R_i) @ Lambda_0^T)
      - Local internal forces     : f_l = K_0,loc @ d_l
      - Global internal forces    : f_int = T_def^T @ f_l
      - Warped tangent stiffness  : K_tan = T_def^T @ K_0,loc @ T_def = R_blk @ K_0 @ R_blk^T

    Properties:
      - Exactly zero internal forces under arbitrary 3D rigid translations and rotations.
      - Exactly 6 zero eigenvalues corresponding to the 6 rigid-body modes of a 3D shell.
      - Unconditionally symmetric and positive semi-definite tangent stiffness matrix K_tan.
      - Fully compatible with NonlinearStaticAnalysis and NonlinearDynamicAnalysis.
    """

    def __init__(
        self,
        material: Material,
        thickness: float,
        drilling_factor: float = 1e-3,
    ) -> None:
        super().__init__(
            material=material,
            thickness=thickness,
            drilling_factor=drilling_factor,
        )

    # =========================================================================
    # Corotational Frame & Kinematic State Decomposition
    # =========================================================================

    def compute_local_reference_stiffness(self, node_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the 18x18 local stiffness matrix K_0,loc and the reference transformation T_0.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (3, 3)
            Reference Cartesian coordinates of the 3 vertices.

        Returns:
        --------
        K_loc : np.ndarray of shape (18, 18)
            Reference stiffness matrix in the element local coordinate system.
        Lambda_0 : np.ndarray of shape (3, 3)
            Reference orthonormal coordinate transformation matrix.
        """
        Lambda_0, _, _ = self.compute_local_coordinate_system(node_coords)
        K_0 = self.compute_linear_stiffness_matrix(node_coords)

        T_blk0 = np.zeros((6, 6), dtype=np.float64)
        T_blk0[:3, :3] = Lambda_0
        T_blk0[3:, 3:] = Lambda_0

        T_0 = np.zeros((18, 18), dtype=np.float64)
        for i in range(3):
            T_0[6 * i : 6 * (i + 1), 6 * i : 6 * (i + 1)] = T_blk0

        K_loc = T_0 @ K_0 @ T_0.T
        return 0.5 * (K_loc + K_loc.T), Lambda_0

    def extract_element_rotation(
        self,
        node_coords: np.ndarray,
        u_nodes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extracts the element rigid-body rotation matrix R in SO(3), reference frame Lambda_0,
        and deformed frame Lambda_def.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (3, 3)
            Reference Cartesian coordinates X.
        u_nodes : np.ndarray of shape (3, 6) or (18,)
            Current nodal displacements and rotations [u_x, u_y, u_z, th_x, th_y, th_z].

        Returns:
        --------
        R : np.ndarray of shape (3, 3)
            Rigid-body rotation matrix in SO(3).
        Lambda_0 : np.ndarray of shape (3, 3)
            Reference transformation matrix.
        Lambda_def : np.ndarray of shape (3, 3)
            Deformed transformation matrix.
        """
        u_mat = np.asarray(u_nodes, dtype=np.float64).reshape(3, 6)
        x = node_coords + u_mat[:, :3]

        Lambda_0, _, _ = self.compute_local_coordinate_system(node_coords)
        Lambda_def, _, _ = self.compute_local_coordinate_system(x)

        # Rigid rotation R maps reference basis vectors E_0 to deformed basis vectors E_def
        # E_0 = Lambda_0.T, E_def = Lambda_def.T => R = E_def @ E_0.T = Lambda_def.T @ Lambda_0
        R = Lambda_def.T @ Lambda_0
        return R, Lambda_0, Lambda_def

    # =========================================================================
    # Nonlinear Force & Tangent Stiffness Assembly
    # =========================================================================

    def compute_nonlinear_force_and_tangent_stiffness(
        self,
        node_coords: np.ndarray,
        u_nodes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the Corotational tangent stiffness matrix K_tan (18x18)
        and internal force vector f_int (18,) for the current deformed shell state.

        Parameters:
        -----------
        node_coords : np.ndarray of shape (3, 3)
            Reference coordinates X of the 3 element vertices.
        u_nodes : np.ndarray of shape (3, 6) or (18,)
            Current nodal displacements and rotations [u_x, u_y, u_z, th_x, th_y, th_z].

        Returns:
        --------
        K_tan : np.ndarray of shape (18, 18)
            Warped corotational tangent stiffness matrix in global coordinates.
        f_int : np.ndarray of shape (18,)
            Internal nodal force vector in global coordinates.
        """
        u_mat = np.asarray(u_nodes, dtype=np.float64).reshape(3, 6)
        u_trans = u_mat[:, :3]
        u_rot = u_mat[:, 3:]

        # 1. Reference & Deformed Local Coordinates
        K_loc, Lambda_0 = self.compute_local_reference_stiffness(node_coords)

        x = node_coords + u_trans
        Lambda_def, _, _ = self.compute_local_coordinate_system(x)

        # Rigid rotation of the element frame
        R = Lambda_def.T @ Lambda_0

        # Local positions in respective element frames
        u_l = (x @ Lambda_def.T) - (node_coords @ Lambda_0.T)

        # 3. Local Deformational Rotations
        # Extracts the relative nodal rotation with respect to the corotated frame
        th_l = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            th_vec = u_rot[i]
            norm_th = np.linalg.norm(th_vec)
            if norm_th < 1e-12:
                R_i = np.eye(3, dtype=np.float64)
            else:
                R_i = Rotation.from_rotvec(th_vec).as_matrix()

            # Relative rotation in global frame: R_rel = R.T @ R_i
            # Expressed in element local frame: R_loc = Lambda_0 @ R_rel @ Lambda_0.T
            R_rel_loc = Lambda_0 @ (R.T @ R_i) @ Lambda_0.T
            th_l[i] = Rotation.from_matrix(R_rel_loc).as_rotvec()

        # 4. Assemble 18-element Local Deformational Vector d_l
        d_l = np.zeros(18, dtype=np.float64)
        for i in range(3):
            d_l[6 * i : 6 * i + 3] = u_l[i]
            d_l[6 * i + 3 : 6 * i + 6] = th_l[i]

        # 5. Local Internal Forces
        f_l = K_loc @ d_l

        # 6. Global Transformation
        T_blk_def = np.zeros((6, 6), dtype=np.float64)
        T_blk_def[:3, :3] = Lambda_def
        T_blk_def[3:, 3:] = Lambda_def

        T_def = np.zeros((18, 18), dtype=np.float64)
        for i in range(3):
            T_def[6 * i : 6 * (i + 1), 6 * i : 6 * (i + 1)] = T_blk_def

        f_int = T_def.T @ f_l
        K_tan = T_def.T @ K_loc @ T_def
        K_tan = 0.5 * (K_tan + K_tan.T)

        return K_tan, f_int

    # =========================================================================
    # Batched Evaluation (p elements at once)
    # =========================================================================

    @staticmethod
    def _compute_batch_frames(node_coords: np.ndarray) -> np.ndarray:
        """Element frames (p, 3, 3) with rows [e1, e2, e3]; see ``compute_local_coordinate_system``."""
        v12 = node_coords[:, 1] - node_coords[:, 0]
        normal = np.cross(v12, node_coords[:, 2] - node_coords[:, 0])
        normal_len = np.linalg.norm(normal, axis=1, keepdims=True)
        if np.any(normal_len <= 1e-15):
            raise ValueError("Collinear or degenerate triangle vertices detected (zero surface area).")
        e3 = normal / normal_len
        e1 = v12 / np.linalg.norm(v12, axis=1, keepdims=True)
        return np.stack([e1, np.cross(e3, e1), e3], axis=1)

    def _get_stiffness_key(self) -> tuple[float, float, float, float]:
        params = self._material.parameters
        return params.youngs_modulus, params.poissons_ratio, self._thickness, self._drilling_factor

    def compute_batch_reference(self, node_coords: np.ndarray) -> Shell3BatchReference:
        """Reference data of p elements with coordinates (p, 3, 3), computed once before the online evaluations."""
        X = np.array(node_coords, dtype=np.float64)
        frames = self._compute_batch_frames(X)
        return Shell3BatchReference(
            node_coords=X,
            frames=frames,
            local_coords=X @ frames.transpose(0, 2, 1),
            K_loc=np.stack([self.compute_local_reference_stiffness(X_e)[0] for X_e in X]),
            stiffness_key=self._get_stiffness_key(),
        )

    def compute_batch_forces_and_tangents(
        self, reference: Shell3BatchReference, u_nodes: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Batched ``compute_nonlinear_force_and_tangent_stiffness`` for p elements.

        Acceleration: K_0,loc depends only on the reference geometry, the elastic
        constants and the thickness, so it is taken from ``reference`` (recomputed
        when those constants have changed); frames, rotations and products are
        evaluated for all elements at once.

        Parameters:
        -----------
        reference : Shell3BatchReference
            From ``compute_batch_reference``.
        u_nodes : np.ndarray of shape (p, 3, 6)
            Nodal displacements and rotations.
        elem_indices : np.ndarray, optional
            Accepted for the common batch interface and ignored (no history variables).

        Returns:
        --------
        K_tan : np.ndarray of shape (p, 18, 18)
        f_int : np.ndarray of shape (p, 18)
        """
        key = self._get_stiffness_key()
        if key != reference.stiffness_key:
            reference.K_loc = np.stack([self.compute_local_reference_stiffness(X)[0] for X in reference.node_coords])
            reference.stiffness_key = key

        u = np.asarray(u_nodes, dtype=np.float64).reshape(-1, 3, 6)
        p = len(u)
        x = reference.node_coords + u[:, :, :3]
        L_def = self._compute_batch_frames(x)

        # Local deformational displacements and rotations. With R = Lambda_def^T Lambda_0:
        # Lambda_0 (R^T R_i) Lambda_0^T = Lambda_def R_i Lambda_0^T.
        R_i = Rotation.from_rotvec(u[:, :, 3:].reshape(-1, 3)).as_matrix().reshape(p, 3, 3, 3)
        R_loc = L_def[:, None] @ R_i @ reference.frames.transpose(0, 2, 1)[:, None]
        d_l = np.empty((p, 3, 6), dtype=np.float64)
        d_l[:, :, :3] = x @ L_def.transpose(0, 2, 1) - reference.local_coords
        d_l[:, :, 3:] = Rotation.from_matrix(R_loc.reshape(-1, 3, 3)).as_rotvec().reshape(p, 3, 3)

        # f_int = T_def^T K_loc d_l and K_tan = T_def^T K_loc T_def, T_def = diag(Lambda_def, ...)
        f_l = reference.K_loc @ d_l.reshape(p, 18, 1)
        f_int = (f_l.reshape(p, 6, 3) @ L_def).reshape(p, 18)
        T = np.zeros((p, 18, 18), dtype=np.float64)
        for k in range(0, 18, 3):
            T[:, k : k + 3, k : k + 3] = L_def
        K_tan = T.transpose(0, 2, 1) @ reference.K_loc @ T
        return 0.5 * (K_tan + K_tan.transpose(0, 2, 1)), f_int

    def compute_strain_energy(
        self, node_coords: np.ndarray, u_nodes: np.ndarray, elem_index: int | None = None
    ) -> float:
        """
        Not available: f_int = T_def^T K_loc d_l omits the variation of the
        edge-based element frame and treats the rotation vectors additively, so it
        is not the gradient of (1/2) d_l^T K_loc d_l (finite differences: 0.3 %,
        1.6 %, 12 % relative mismatch at displacement amplitudes 1e-3, 1e-2, 1e-1).
        """
        raise NotImplementedError("Shell3Corotational internal force is not the gradient of an energy.")
