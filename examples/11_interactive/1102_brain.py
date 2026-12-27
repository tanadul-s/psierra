"""
Simulation 1304: Real-Time Interactive ECSW Hyper-Reduced Neurosurgical Brain Shift
via Dynamic Relaxation (DR) with Solid-Shell Meninges & Dual Contact Mechanics.
================================================================================
Demonstrates cutting-edge intraoperative neurosurgical static equilibrium simulation:
1. Finite-Strain Solid-Shell Coupled Biomechanics (CoupledSolidShellDomain):
   - 3D Brain Parenchyma: 90,586 Tet4 elements with Neo-Hookean hyperelasticity (E = 2.5 kPa).
   - 2D Meninges Membrane: 12,284 Shell3 co-rotational elements (E = 0.50 MPa = 500 kPa, h = 0.15 mm)
     modeling compliant pia-arachnoid membrane tension across the cortical boundary.
   - Monolithic C^0 kinematic coupling across 73,623 global degrees of freedom.
2. Gravitational Brain Sagging, CSF Buoyancy & Hydrostatic Intracranial Pressure:
   - Anatomical cranial base clamping at the brainstem / foramen magnum (Y < -20 mm).
   - Dynamic CSF BuoyancyLoad (Archimedean 96.2% relief in intact state) and loss of buoyancy upon dural opening.
   - Hydrostatic pressure load across the cortical boundary.
   - Interactive key [B] cycling CSF Drainage: Drained (100% Sag) -> Partial (50%) -> Intact (Float).
3. Dual Obstacle Penalty Contact (contract §1.4 and §3.5):
   - Obstacle 1: rigid skull ``MeshObstacle`` from the bone tetrahedra of skull.vtk; the inner bone
     surface is offset 2.2 mm because the segmented brain and skull overlap by up to 2 mm, and the
     bone is backed on the outside so the brain cannot pass through (see ``prepare_skull_obstacle``).
   - Obstacle 2: ball-tip indenter ``SphereObstacle`` (R = 10 mm) on the frontal cortex.
   - Each obstacle is a full-order penalty ``ObstacleContact`` projected on the reduced basis by
     ``ReducedObstacleContact`` (no multipliers; default parameters except ``--skull-stiffness``).
   - Interactive toggles: [V] for skull contact, [P] for indenter probe contact.
4. Hyper-Reduced Explicit Dynamic Relaxation (HyperReducedDynamicRelaxationSolver):
   - Solves static equilibrium R_r(u_r) = f_r_ext + f_r_c(u_r) - f_r_int(u_r) = 0 on R^r.
   - Explicit fictitious dynamics with kinetic energy peak damping (v_r <- 0 when dEk/dt < 0);
     the fictitious mass bounds the contact stiffness with ``ReducedObstacleContact.compute_stiffness_bound``.
   - Training (contract §3.5): linear solves for head poses (gravity + CSF) and Hertz pressure patches
     of probe size (``HertzPatchLoad``, a = 6 and 8 mm) at 120 frontal positions; no point forces.
   - ``--verify``: contract Phase 5 gate (probe indentation at 3 untrained positions vs nonlinear
     full order, shared cache with 0906) and a single-node mode check.
   - Timing: about 24 ms per relaxation iteration (14 ms with OPENBLAS_NUM_THREADS=1). A load step
     takes 5-50 iterations, so updates are not real time yet.
5. Dual-Mode Execution & Clean GUI:
   - Interactive 3D PyVista visualization with independent non-overlapping HUD, scalar bar, axes, and instructions.
   - [T] toggles between Instant Static Solve (relax) and Animated Pseudo-Time Relaxation (step).
   - [M] toggles damping mechanism: Kinetic Peak Reset vs Viscous Damping.
   - Automated non-GUI headless benchmark (--headless) streaming time-series frames to XDMF / H5.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path

import numpy as np
import pyvista as pv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.traceback import install
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from psierra.analysis import NonlinearStaticAnalysis
from psierra.boundary import (
    DirichletConstraint,
    DirichletManager,
    DOFConstraint,
    GravityLoad,
    HertzPatchLoad,
)
from psierra.contact import ContactSurface, MeshObstacle, ObstacleContact, SphereObstacle
from psierra.damping import RayleighDamping
from psierra.domain import CoupledSolidShellDomain, ShellDomain, SolidDomain
from psierra.element import Shell3Corotational, Tet4TotalLagrangian
from psierra.exchange import SimulationWriter
from psierra.hyperreduction.contact import ReducedObstacleContact
from psierra.hyperreduction.dynamic_relaxation import HyperReducedDynamicRelaxationSolver
from psierra.hyperreduction.ecsw import (
    ECSWOptimizer,
    ECSWTrainingMatrix,
    ReducedIntegrationDomain,
)
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.hyperreduction.static import HyperReducedStaticSolver
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.reduction import PODBasis
from psierra.solver import DirectSolver

install(show_locals=False)
console = Console()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulation 1304: Real-Time Interactive ECSW Hyper-Reduced Neurosurgical Brain Shift via Dynamic Relaxation (DR)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run in automated non-GUI headless validation mode (auto-selected if DISPLAY is absent)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Total online simulation time steps in headless mode (default: 50)",
    )
    parser.add_argument(
        "--damping-type",
        type=str,
        choices=["kinetic", "viscous"],
        default="kinetic",
        help="Dynamic Relaxation damping mechanism: 'kinetic' (default) or 'viscous'",
    )
    parser.add_argument(
        "--dr-tol",
        type=float,
        default=1e-3,
        help="Relative residual convergence tolerance for Dynamic Relaxation (default: 1e-3)",
    )
    parser.add_argument(
        "--dr-max-steps",
        type=int,
        default=50,
        help="Maximum pseudo-time relaxation steps per static solve (default: 50)",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=1.1,
        help="Gerschgorin mass scaling stability factor for explicit integration (default: 1.1)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["relax", "step"],
        default="relax",
        help="Default interactive DR mode: 'relax' (instant static solve) or 'step' (animated relaxation path)",
    )
    parser.add_argument(
        "--skull-stiffness",
        type=float,
        default=10.0,
        help="Skull contact stiffness as a multiple of E_brain / h (default: 10; 1 is faster but the brain sinks "
        "3-4 mm into the bone in lateral poses)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run the contract Phase 5 gate (3 untrained probe positions vs full order; full-order runs shared with 0906)",
    )
    parser.add_argument(
        "--probe-depth", type=float, default=3.0, help="Probe indentation depth for the gate [mm] (default: 3)"
    )
    parser.add_argument(
        "--patch-count", type=int, default=120, help="Training probe patches on the frontal cortex (default: 120)"
    )
    parser.add_argument(
        "--pod-energy",
        type=float,
        default=0.99999,
        help="POD energy threshold on normalized snapshots, capped by --max-modes (default: 0.99999)",
    )
    parser.add_argument(
        "--ecsw-snapshots",
        type=int,
        default=30,
        help="Snapshots used for ECSW training (head poses + spread patches; default: 30)",
    )
    parser.add_argument(
        "--ecsw-tol",
        type=float,
        default=0.02,
        help="ECSW NNLS relative tolerance with equal weight per snapshot (default: 0.02, worst gate error 6.5 %%; "
        "0.03 gives 8 %%, 0.05 gives 12 %%, 0.01 gives 5 %% with a third more elements)",
    )
    parser.add_argument("--max-modes", type=int, default=100, help="Maximum POD modes (default: 100)")
    parser.add_argument(
        "--brain-youngs",
        type=float,
        default=2.5,
        help="Brain parenchyma Young's modulus in kPa (default: 2.5 kPa)",
    )
    parser.add_argument(
        "--shell-youngs",
        type=float,
        default=0.5,
        help="Meninges pia-arachnoid shell Young's modulus in MPa (default: 0.50 MPa = 500 kPa)",
    )
    parser.add_argument(
        "--shell-thickness",
        type=float,
        default=0.15,
        help="Meninges shell thickness in mm (default: 0.15 mm)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/mrbraintumor1/mor/1102_brain_contact",
        help="Directory containing pre-computed brain shift snapshots and ECSW cubature archives",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        default=False,
        help="Compute the snapshots and the ECSW cubature again even if --cache-dir has them "
        "(with --verify also the full-order gate results)",
    )
    parser.add_argument(
        "--format",
        choices=["xdmf", "pvd"],
        default="xdmf",
        help="Export visualization format for headless mode (default: xdmf)",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=5,
        help="Timestep interval between exported visual frames (default: 5)",
    )
    return parser.parse_args()


class HeadOrientationManager:
    """Manages 3D head orientation and calculates local gravity in RAS coordinates."""

    SURGICAL_PRESETS = {
        "supine": (0.0, 0.0, 0.0, "Supine (Face Up, Standard Navigation)"),
        "prone": (180.0, 0.0, 0.0, "Prone (Face Down, Suboccipital Approach)"),
        "right_lateral": (0.0, -90.0, 0.0, "Right Lateral (Left Craniotomy Down)"),
        "left_lateral": (0.0, 90.0, 0.0, "Left Lateral (Right Craniotomy Down)"),
        "pterional_30": (-15.0, 30.0, 0.0, "30° Pterional / Frontotemporal Tilt"),
        "upright": (-90.0, 0.0, 0.0, "Sitting / Upright Posture"),
    }

    def __init__(self, pitch: float = 0.0, roll: float = 0.0, yaw: float = 0.0) -> None:
        self.pitch = pitch
        self.roll = roll
        self.yaw = yaw
        self.g_world = np.array([0.0, -9810.0, 0.0], dtype=np.float64)

    @property
    def rotation_matrix(self) -> np.ndarray:
        """Returns 3x3 orthogonal rotation matrix R_head mapping local RAS -> world frame.

        Conventions (xzy Euler sequence):
          - pitch (X axis): Sagittal flexion / extension (nodding up/down)
          - roll  (Z axis): Coronal lateral tilt (rolling ear-to-shoulder / lateral decubitus)
          - yaw   (Y axis): Axial rotation (turning head left/right while supine)
        """
        r = Rotation.from_euler("xzy", [self.pitch, self.roll, self.yaw], degrees=True)
        return r.as_matrix()

    @property
    def local_gravity(self) -> np.ndarray:
        """Returns gravity vector in local head RAS coordinate system: g_local = R_head^T * g_world."""
        return self.rotation_matrix.T @ self.g_world

    def set_preset(self, name: str) -> str:
        if name in self.SURGICAL_PRESETS:
            p, r, y, desc = self.SURGICAL_PRESETS[name]
            self.pitch, self.roll, self.yaw = p, r, y
            return desc
        return ""

    def adjust(self, dp: float = 0.0, dr: float = 0.0, dy: float = 0.0) -> None:
        self.pitch = (self.pitch + dp) % 360.0
        self.roll = (self.roll + dr) % 360.0
        self.yaw = (self.yaw + dy) % 360.0


class CSFStateManager:
    """Manages CSF drainage and Archimedean buoyancy relief."""

    MODES = [
        (
            "Drained (100% Sag)",
            0.0,
            "Complete CSF drainage upon craniotomy (Full in-air gravity sag)",
        ),
        (
            "Partial (50% Sag)",
            0.5,
            "Partial CSF drainage (Moderate buoyancy relief)",
        ),
        (
            "Intact (Neutral Float)",
            1.0,
            "Intact cranial CSF (96.2% Archimedean buoyancy relief)",
        ),
    ]

    def __init__(self, mode_idx: int = 0) -> None:
        self.mode_idx = mode_idx

    @property
    def mode_name(self) -> str:
        return self.MODES[self.mode_idx][0]

    @property
    def buoyancy_factor(self) -> float:
        return self.MODES[self.mode_idx][1]

    @property
    def description(self) -> str:
        return self.MODES[self.mode_idx][2]

    def cycle(self) -> str:
        self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
        return self.mode_name


def _resolve_asset_path(rel_path: str) -> Path:
    p = Path(rel_path)
    if not p.exists():
        p = Path("psierra") / rel_path
    if not p.exists():
        raise FileNotFoundError(f"Required asset not found: {rel_path}")
    return p


class ThreadSafeNavigatorState:
    """Thread-safe synchronization container between PyVista GUI and Physics Worker."""

    def __init__(
        self,
        orientation: HeadOrientationManager,
        csf_state: CSFStateManager,
        probe_center: np.ndarray,
        initial_u_r: np.ndarray,
        n_surf_nodes: int,
        n_lesion_nodes: int,
        damping_type: str = "kinetic",
        dr_mode: str = "relax",
    ) -> None:
        self._lock = threading.Lock()

        # Shared input parameters (GUI -> Physics)
        self.pitch: float = float(orientation.pitch)
        self.roll: float = float(orientation.roll)
        self.yaw: float = float(orientation.yaw)
        self.csf_mode_idx: int = int(csf_state.mode_idx)
        self.probe_center: np.ndarray = np.array(probe_center, dtype=np.float64)
        self.skull_contact_enabled: bool = True
        self.probe_contact_enabled: bool = True
        self.dr_damping: str = damping_type
        self.dr_mode: str = dr_mode
        self.substeps: int = 2

        # Control flags
        self.exit_requested: bool = False
        self.reset_requested: bool = False
        self.condition_changed: bool = True

        # Shared output telemetry (Physics -> GUI)
        self.u_r: np.ndarray = np.array(initial_u_r, dtype=np.float64)
        self.u_surf: np.ndarray = np.zeros((n_surf_nodes, 3), dtype=np.float64)
        self.u_lesion: np.ndarray = np.zeros((n_lesion_nodes, 3), dtype=np.float64)
        self.max_sag: float = 0.0
        self.lesion_drift: float = 0.0
        self.relative_residual: float = 1.0
        self.kinetic_peaks: int = 0
        self.num_active_contacts: int = 0
        self.max_penetration: float = 0.0
        self.max_contact_force: float = 0.0
        self.total_force_norm: float = 0.0
        self.physics_hz: float = 0.0
        self.effective_step_ms: float = 0.0
        self.is_converged: bool = False

    def request_exit(self) -> None:
        with self._lock:
            self.exit_requested = True

    def is_exit_requested(self) -> bool:
        with self._lock:
            return self.exit_requested

    def request_reset(self) -> None:
        with self._lock:
            self.reset_requested = True
            self.condition_changed = True

    def set_orientation(self, pitch: float, roll: float, yaw: float) -> None:
        with self._lock:
            self.pitch = float(pitch)
            self.roll = float(roll)
            self.yaw = float(yaw)
            self.condition_changed = True

    def set_probe_center(self, center: np.ndarray) -> None:
        with self._lock:
            self.probe_center[:] = center
            self.condition_changed = True

    def set_csf_mode(self, mode_idx: int) -> None:
        with self._lock:
            self.csf_mode_idx = int(mode_idx)
            self.condition_changed = True

    def toggle_skull_contact(self) -> bool:
        with self._lock:
            self.skull_contact_enabled = not self.skull_contact_enabled
            self.condition_changed = True
            return self.skull_contact_enabled

    def toggle_probe_contact(self) -> bool:
        with self._lock:
            self.probe_contact_enabled = not self.probe_contact_enabled
            self.condition_changed = True
            return self.probe_contact_enabled

    def toggle_damping(self) -> str:
        with self._lock:
            self.dr_damping = "viscous" if self.dr_damping == "kinetic" else "kinetic"
            self.condition_changed = True
            return self.dr_damping

    def toggle_dr_mode(self) -> str:
        with self._lock:
            self.dr_mode = "step" if self.dr_mode == "relax" else "relax"
            return self.dr_mode

    def get_inputs_for_physics(self) -> dict:
        with self._lock:
            inputs = {
                "pitch": self.pitch,
                "roll": self.roll,
                "yaw": self.yaw,
                "csf_mode_idx": self.csf_mode_idx,
                "probe_center": self.probe_center.copy(),
                "skull_contact_enabled": self.skull_contact_enabled,
                "probe_contact_enabled": self.probe_contact_enabled,
                "dr_damping": self.dr_damping,
                "dr_mode": self.dr_mode,
                "substeps": self.substeps,
                "reset_requested": self.reset_requested,
                "condition_changed": self.condition_changed,
            }
            self.reset_requested = False
            self.condition_changed = False
            return inputs

    def publish_physics_telemetry(
        self,
        u_r: np.ndarray,
        u_surf: np.ndarray,
        u_lesion: np.ndarray,
        max_sag: float,
        lesion_drift: float,
        relative_residual: float,
        kinetic_peaks: int,
        num_active: int,
        max_pen: float,
        max_fc: float,
        tot_fc: float,
        physics_hz: float,
        step_ms: float,
        is_converged: bool,
    ) -> None:
        with self._lock:
            self.u_r[:] = u_r
            self.u_surf[:] = u_surf
            self.u_lesion[:] = u_lesion
            self.max_sag = float(max_sag)
            self.lesion_drift = float(lesion_drift)
            self.relative_residual = float(relative_residual)
            self.kinetic_peaks = int(kinetic_peaks)
            self.num_active_contacts = int(num_active)
            self.max_penetration = float(max_pen)
            self.max_contact_force = float(max_fc)
            self.total_force_norm = float(tot_fc)
            self.physics_hz = float(physics_hz)
            self.effective_step_ms = float(step_ms)
            self.is_converged = bool(is_converged)

    def get_render_snapshot(self) -> dict:
        with self._lock:
            return {
                "u_surf": self.u_surf.copy(),
                "u_lesion": self.u_lesion.copy(),
                "max_sag": self.max_sag,
                "lesion_drift": self.lesion_drift,
                "relative_residual": self.relative_residual,
                "kinetic_peaks": self.kinetic_peaks,
                "num_active_contacts": self.num_active_contacts,
                "max_penetration": self.max_penetration,
                "max_contact_force": self.max_contact_force,
                "total_force_norm": self.total_force_norm,
                "physics_hz": self.physics_hz,
                "effective_step_ms": self.effective_step_ms,
                "is_converged": self.is_converged,
                "dr_mode": self.dr_mode,
                "dr_damping": self.dr_damping,
                "skull_contact_enabled": self.skull_contact_enabled,
                "probe_contact_enabled": self.probe_contact_enabled,
            }


# ------------------------------------------------------------------------------
# Contact helpers (skull data preparation, probe training patches, probe gate)
# ------------------------------------------------------------------------------
SKULL_INNER_OFFSET = 2.2  # [mm] see prepare_skull_obstacle
SKULL_BACKING = 30.0  # [mm] bone added behind the inner wall for contact only, see prepare_skull_obstacle
PROBE_RADIUS = 10.0  # [mm] ball-tip indenter radius
PROBE_REGION = dict(x=(-25.0, 25.0), z=(-25.0, 15.0), y_min=60.0, normal_y=0.5)  # frontal cortex the probe can reach


def prepare_skull_obstacle(
    skull_path: Path, brain_surface_points: np.ndarray, brain_centroid: np.ndarray
) -> tuple[MeshObstacle, pv.PolyData]:
    """Rigid skull ``MeshObstacle`` from the bone tetrahedra of ``skull.vtk``.

    Data preparation (stated here because it changes the geometry):
    - ``skull.vtk`` holds bone tetrahedra plus loose triangles; only the boundary
      of the tetrahedra is a closed, consistently oriented surface (the full
      surface is non-manifold and is rejected by ``MeshObstacle``).
    - The segmented brain and skull overlap: 330 brain surface vertices start
      0.1–2.0 mm inside the bone (confirmed by VTK ``select_enclosed_points``).
      With penalty contact this would pre-load the brain at rest. The inner
      bone surface (vertices within 8 mm of the brain whose outward bone normal
      points to the brain centroid) is therefore moved 2.2 mm into the bone.
      Afterwards no brain vertex is inside (min φ = 0.2 mm) and no moved vertex
      leaves the original bone.
    - The bone is only about 7 mm thick, and contact pushes a vertex towards the
      nearest bone surface. A vertex pressed deeper than half the thickness would
      be pushed out through the skull, so the obstacle's outer wall is moved
      ``SKULL_BACKING`` away from the brain centroid. The inner wall is unchanged.
      The returned ``PolyData`` (drawn on screen) keeps the real outer wall.
    """
    raw = pv.read(skull_path)
    bone = raw.extract_cells(np.flatnonzero(raw.celltypes == pv.CellType.TETRA))
    surf = bone.extract_surface(algorithm=None).clean().triangulate()
    V = np.asarray(surf.points, dtype=np.float64)
    F = surf.faces.reshape(-1, 4)[:, 1:]
    normals = surf.compute_normals(
        point_normals=True, cell_normals=False, consistent_normals=True, auto_orient_normals=True, split_vertices=False
    ).point_data["Normals"]
    d_brain, _ = cKDTree(brain_surface_points).query(V)
    inner = (d_brain < 8.0) & (np.einsum("ij,ij->i", normals, brain_centroid - V) > 0.0)
    V[inner] -= SKULL_INNER_OFFSET * normals[inner]
    poly = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
    outward = (V - brain_centroid) / np.linalg.norm(V - brain_centroid, axis=1, keepdims=True)
    # The inner wall faces the brain (cos near -1) and the outer wall faces away (near +1), with few vertices between.
    outer = np.einsum("ij,ij->i", normals, outward) > -0.2
    V_backed = V + SKULL_BACKING * outer[:, None] * outward
    return MeshObstacle(V_backed, F), poly


def surface_vertex_normals(surface: ContactSurface) -> np.ndarray:
    """Area-weighted outward unit normals at the contact surface vertices (n_v, 3)."""
    X = surface.reference_positions
    f = surface.faces
    an = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]])
    n = np.zeros_like(X)
    for k in range(3):
        np.add.at(n, f[:, k], an)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def probe_region_vertices(surface: ContactSurface, normals: np.ndarray) -> np.ndarray:
    """Surface vertices of the frontal cortex the probe can reach (facing +y)."""
    X = surface.reference_positions
    r = PROBE_REGION
    return np.flatnonzero(
        (X[:, 0] > r["x"][0])
        & (X[:, 0] < r["x"][1])
        & (X[:, 2] > r["z"][0])
        & (X[:, 2] < r["z"][1])
        & (X[:, 1] > r["y_min"])
        & (normals[:, 1] > r["normal_y"])
    )


def farthest_point_sample(points: np.ndarray, k: int) -> np.ndarray:
    """Indices of k well-spread points (greedy farthest-point sampling, deterministic start)."""
    chosen = [int(np.argmax(points[:, 1]))]
    d = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(1, min(k, len(points))):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return np.array(chosen)


def untrained_probe_vertices(X: np.ndarray, region: np.ndarray, centers: np.ndarray, n: int = 3) -> np.ndarray:
    """n region vertices far from every training patch centre (and from each other)."""
    d = cKDTree(X[centers]).query(X[region])[0]
    pool = region[d >= 0.5 * d.max()]  # at least half the largest gap to the nearest training centre
    pick = farthest_point_sample(X[pool], n)
    return pool[pick]


def run_probe_gate(
    console: Console,
    coupled_domain: CoupledSolidShellDomain,
    dirichlet: DirichletManager,
    surface: ContactSurface,
    normals: np.ndarray,
    gate_vertices: np.ndarray,
    hyper_model: HyperReducedECSWModel,
    cache_path: Path,
    depth: float,
) -> bool:
    """Contract Phase 5 gate: probe indentation at untrained positions, reduced vs full order.

    Both models: no gravity, no skull, probe pushed along −n by depth/3, 2depth/3,
    depth, same penalty ``ObstacleContact``. Full-order results are cached
    after every position (about 15 min each on mrbraintumor1, est. 45–90 min on
    ctbrain1), so a stopped run resumes. The probe is displacement driven,
    so u does not depend on the stress unit and F scales with E: the cache
    stores u and F / E_brain, keyed by the positions, depths, E_shell / E_brain
    and both Poisson ratios, so it does not depend on the stress unit.
    """
    probe = SphereObstacle([0.0, 0.0, 0.0], PROBE_RADIUS)
    contact = ObstacleContact(
        surface,
        [probe],
        youngs_modulus=surface_modulus(coupled_domain),
        n_dofs=coupled_domain.n_dofs,
        potential="penalty",
    )
    X = surface.reference_positions
    depths = [depth * (k + 1) / 3 for k in range(3)]
    n_solid = 3 * coupled_domain.solid_domain.mesh.n_nodes

    def center(v: int, d: float) -> np.ndarray:
        return X[v] + normals[v] * (PROBE_RADIUS - d)

    E_brain = surface_modulus(coupled_domain)
    shell_p = coupled_domain.shell_domain.material.parameters
    solid_p = coupled_domain.solid_domain.material.parameters
    key = np.concatenate(
        [
            gate_vertices.astype(float),
            depths,
            [shell_p.youngs_modulus / E_brain, solid_p.poissons_ratio, shell_p.poissons_ratio],
        ]
    )
    cached = dict(np.load(cache_path)) if cache_path.exists() else {}
    if not np.array_equal(cached.get("key"), key):
        cached = {"key": key}  # different positions, depths or material ratios: start over
    missing = [i for i in range(len(gate_vertices)) if f"u{i}" not in cached]
    if not missing:
        console.print(f"  • Full-order gate results loaded from [cyan]{cache_path}[/cyan]")
    else:
        if len(missing) < len(gate_vertices):
            console.print(
                f"  • Resuming full-order gate: {len(gate_vertices) - len(missing)} of {len(gate_vertices)} "
                f"positions loaded from [cyan]{cache_path}[/cyan]"
            )
        analysis = NonlinearStaticAnalysis(coupled_domain)
        zero = np.zeros(coupled_domain.n_dofs)
        for i in missing:
            v = gate_vertices[i]
            coupled_domain.update_state(u=zero, v=zero, a=zero)
            t0 = time.perf_counter()
            for d in depths:
                probe.set_pose(center(v, d))
                res = analysis.solve(
                    dirichlet, contact=[contact], n_steps=1, nr_iterations=40, verbose=False, save_history=False
                )
                if not res.converged:
                    console.print(
                        f"  [bold red]✗ Full-order probe solve failed at vertex {v}, depth {d}: {res.failure_reason}[/bold red]"
                    )
                    return False
            xc = coupled_domain.current_nodes
            contact.update_candidates(xc)
            cached[f"u{i}"] = coupled_domain.u[:n_solid].copy()
            cached[f"f{i}"] = -contact.compute_gradient(xc)[:n_solid] / E_brain  # F / E
            # Saved after every position, so a stopped run resumes with the remaining ones.
            np.savez(cache_path, **cached)
            console.print(
                f"  • Full-order probe {i + 1}/{len(gate_vertices)} solved in {time.perf_counter() - t0:.0f} s "
                f"(saved to {cache_path})"
            )
        coupled_domain.update_state(u=zero, v=zero, a=zero)

    reduced = ReducedObstacleContact(hyper_model, contact)
    solver = HyperReducedStaticSolver(hyper_model, max_iter=40, tol=1e-6, contact=reduced)
    table = Table(
        title="Probe gate: untrained positions, reduced vs full order (no gravity, no skull)", border_style="cyan"
    )
    for col in (
        "Probe vertex (x, y, z) [mm]",
        "Peak |u| full [mm]",
        "Peak |u| reduced",
        "Error",
        "|F| full (model force unit)",
        "|F| reduced",
        "Error",
    ):
        table.add_column(col.replace("[", "\\["), justify="right")
    ok = True
    for i, v in enumerate(gate_vertices):
        solver.u_r[:] = 0.0
        for d in depths:
            probe.set_pose(center(v, d))
            solver.solve(f_ext_r=np.zeros(hyper_model.r), n_increments=1)
        u_red = hyper_model.reconstruct_displacement(solver.u_r)[:n_solid]
        F_red = float(np.linalg.norm(reduced.compute_surface_forces(solver.u_r).sum(axis=0)))
        u_full, f_full = cached[f"u{i}"], cached[f"f{i}"] * E_brain
        F_full = float(np.linalg.norm(f_full.reshape(-1, 3).sum(axis=0)))
        pu = float(np.linalg.norm(u_full.reshape(-1, 3), axis=1).max())
        pr = float(np.linalg.norm(u_red.reshape(-1, 3), axis=1).max())
        e_u, e_f = pr / pu - 1.0, F_red / F_full - 1.0
        ok &= abs(e_u) <= 0.10 and abs(e_f) <= 0.10
        table.add_row(
            f"({X[v, 0]:.1f}, {X[v, 1]:.1f}, {X[v, 2]:.1f})",
            f"{pu:.4g}",
            f"{pr:.4g}",
            f"{100 * e_u:+.2f} %",
            f"{F_full:.4g}",
            f"{F_red:.4g}",
            f"{100 * e_f:+.2f} %",
        )
    console.print(table)
    console.print(
        "  • Gate (|error| ≤ 10 % in peak displacement and force): "
        + ("[bold green]pass[/bold green]" if ok else "[bold red]FAIL[/bold red]")
    )
    return ok


def surface_modulus(coupled_domain: CoupledSolidShellDomain) -> float:
    """E_ref of the contact surface: the brain parenchyma (the solid the probe touches)."""
    return float(coupled_domain.solid_domain.material.parameters.youngs_modulus)


def check_mode_spikes(console: Console, basis: PODBasis, surface: ContactSurface) -> bool:
    """Contract Phase 5 mode check: no mode whose surface peak / p99 > 5 is a single-node spike."""
    nb = [set() for _ in range(surface.n_vertices)]
    for f in surface.faces:
        for a in f:
            nb[a].update(int(b) for b in f if b != a)
    Phi = basis.basis_matrix
    worst, spikes = (0.0, 0.0, -1), []
    for i in range(basis.n_modes):
        amp = np.linalg.norm(Phi[surface.vertex_dofs.ravel(), i].reshape(-1, 3), axis=1)
        k = int(np.argmax(amp))
        ratio = float(amp[k] / max(np.percentile(amp, 99), 1e-300))
        spike = float(amp[k] / max(amp[list(nb[k])].max(), 1e-300))
        worst = max(worst, (ratio, spike, i))
        if ratio > 5.0 and spike > 2.0:
            spikes.append(i)
    console.print(
        f"  • Mode check: largest peak / p99 = {worst[0]:.2f} (mode {worst[2]}, peak / max neighbour {worst[1]:.2f}); "
        f"single-node spikes: {spikes or 'none'} → " + ("[green]pass[/green]" if not spikes else "[red]FAIL[/red]")
    )
    return not spikes


def physics_worker_loop(
    state: ThreadSafeNavigatorState,
    solver: HyperReducedDynamicRelaxationSolver,
    hyper_model: HyperReducedECSWModel,
    reduced_skull: ReducedObstacleContact,
    reduced_probe: ReducedObstacleContact,
    probe_obstacle: SphereObstacle,
    lesion_basis: PODBasis,
    m_r_x: np.ndarray,
    m_r_y: np.ndarray,
    m_r_z: np.ndarray,
    dr_tol: float,
    dr_max_steps: int,
) -> None:
    """Dedicated background physics thread executing asynchronous Dynamic Relaxation."""
    last_probe_pos = np.zeros(3, dtype=np.float64)
    last_skull_on = True
    last_probe_on = True
    last_damping = solver.damping_type

    hz_timer = time.perf_counter()
    steps_count = 0
    physics_hz = 0.0
    step_duration_acc = 0.0
    csf_modes = CSFStateManager.MODES

    while not state.is_exit_requested():
        inputs = state.get_inputs_for_physics()

        # 1. Reset handling
        if inputs["reset_requested"]:
            solver.reset_state()
            hyper_model.f_r_base.fill(0.0)

        # 2. Obstacles and Contact sync
        if inputs["skull_contact_enabled"] != last_skull_on or inputs["probe_contact_enabled"] != last_probe_on:
            solver.contacts = [
                c
                for c, on in (
                    (reduced_skull, inputs["skull_contact_enabled"]),
                    (reduced_probe, inputs["probe_contact_enabled"]),
                )
                if on
            ]
            last_skull_on = inputs["skull_contact_enabled"]
            last_probe_on = inputs["probe_contact_enabled"]

        # 3. Probe position sync
        if np.linalg.norm(inputs["probe_center"] - last_probe_pos) > 1e-4:
            probe_obstacle.set_pose(inputs["probe_center"])
            last_probe_pos[:] = inputs["probe_center"]

        # 4. Damping mechanism sync
        if inputs["dr_damping"] != last_damping:
            solver.damping_type = inputs["dr_damping"]
            last_damping = inputs["dr_damping"]

        # 5. External force projection (Gravity + CSF Archimedean Buoyancy)
        r_head = Rotation.from_euler("xzy", [inputs["pitch"], inputs["roll"], inputs["yaw"]], degrees=True)
        g_world = np.array([0.0, -9810.0, 0.0], dtype=np.float64)
        g_loc = r_head.as_matrix().T @ g_world

        _, buoy_factor, _ = csf_modes[inputs["csf_mode_idx"] % len(csf_modes)]
        b_ratio = buoy_factor * (1000e-6 / 1040e-6)  # ρ_CSF / ρ_brain
        f_r_grav = (1.0 - b_ratio) * (g_loc[0] * m_r_x + g_loc[1] * m_r_y + g_loc[2] * m_r_z)
        hyper_model.f_r_base[:] = f_r_grav

        # 6. Advance Dynamic Relaxation Steps
        t_start = time.perf_counter()
        n_executed = 0

        if inputs["dr_mode"] == "relax":
            if inputs["condition_changed"] or not solver.converged:
                # Execute in responsive batches (10 steps per slice)
                batch_steps = 10
                for _ in range(batch_steps):
                    solver.step(hyper_model.f_r_base)
                    n_executed += 1
                    if solver.converged and solver.steps_completed >= 5:
                        break
            else:
                # Settled at static equilibrium: sleep briefly to yield CPU
                time.sleep(0.005)
        else:
            # Animated pseudo-time relaxation path
            for _ in range(inputs["substeps"]):
                solver.step(hyper_model.f_r_base)
                n_executed += 1
            time.sleep(0.002)

        t_step_batch = time.perf_counter() - t_start
        if n_executed > 0:
            step_duration_acc += t_step_batch / n_executed
            steps_count += n_executed

        # 7. Update physics step rate (Hz)
        now = time.perf_counter()
        if now - hz_timer >= 0.5:
            physics_hz = steps_count / max(now - hz_timer, 1e-6)
            avg_step_ms = (step_duration_acc / max(steps_count, 1)) * 1000.0
            steps_count = 0
            step_duration_acc = 0.0
            hz_timer = now
        else:
            avg_step_ms = (step_duration_acc / max(steps_count, 1)) * 1000.0 if steps_count > 0 else 0.0

        # 8. Reconstruct displacements & publish telemetry
        u_r = solver.u_r.copy()
        u_surf = hyper_model.reconstruct_surface_displacement(u_r)
        u_lesion = lesion_basis.reconstruct_surface_displacement(u_r)
        u_norms = np.linalg.norm(u_surf, axis=1)
        max_sag = float(np.max(u_norms)) if len(u_norms) > 0 else 0.0
        lesion_drift = float(np.linalg.norm(np.mean(u_lesion, axis=0))) if len(u_lesion) > 0 else 0.0

        diags = [c.compute_diagnostics(u_r) for c in solver.contacts]
        st = solver.get_stats()

        state.publish_physics_telemetry(
            u_r=u_r,
            u_surf=u_surf,
            u_lesion=u_lesion,
            max_sag=max_sag,
            lesion_drift=lesion_drift,
            relative_residual=st.relative_residual,
            kinetic_peaks=st.kinetic_peaks,
            num_active=sum(d.n_active for d in diags),
            max_pen=max([d.max_penetration for d in diags], default=0.0),
            max_fc=max([d.total_normal_force for d in diags], default=0.0),
            tot_fc=sum(d.total_normal_force for d in diags),
            physics_hz=physics_hz,
            step_ms=avg_step_ms,
            is_converged=solver.converged,
        )


def main() -> None:
    args = parse_arguments()
    is_headless = args.headless or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))

    console.print(
        Panel.fit(
            "[bold cyan]Simulation 1304: Real-Time Interactive ECSW Hyper-Reduced Brain Shift[/bold cyan]\n"
            "[white]Dynamic Relaxation (DR) Explicit Static Equilibrium • Coupled Solid-Shell Meninges • Dual Contact[/white]\n"
            f"[dim]Mode: {'Headless Automated Benchmark' if is_headless else 'Interactive 3D PyVista'} • "
            f"Damping: {args.damping_type.upper()} • Tol: {args.dr_tol:.1e}[/dim]",
            border_style="cyan",
        )
    )

    orientation = HeadOrientationManager()
    csf_state = CSFStateManager(mode_idx=0)  # Default: Drained upon craniotomy

    # --------------------------------------------------------------------------
    # [1/6] Loading Anatomical Meshes (Brain, Skull, Lesion)
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][1/6] Loading Anatomical Meshes...[/bold yellow]")
    brain_mesh_path = _resolve_asset_path("data/mrbraintumor1/mesh/brain.vtk")
    skull_mesh_path = _resolve_asset_path("data/mrbraintumor1/mesh/skull.vtk")
    lesion_mesh_path = _resolve_asset_path("data/mrbraintumor1/mesh/lesion.vtk")

    mesh = VolumetricMesh(brain_mesh_path)
    surf_nodes = mesh.surface.node_indices
    console.print(
        f"  • Volumetric Brain Core : [green]{mesh.n_nodes:,}[/green] nodes | "
        f"[green]{mesh.n_elements:,}[/green] Tet4 elements"
    )
    console.print(
        f"  • Meninges Shell Skin   : [green]{len(surf_nodes):,}[/green] surface nodes | "
        f"[green]{mesh.surface.n_elements:,}[/green] Shell3 facets"
    )

    # Match lesion target nodes
    import pyvista as pv
    from scipy.spatial import cKDTree

    lesion_pv = pv.read(lesion_mesh_path)
    brain_tree = cKDTree(mesh.nodes)
    _, lesion_point_to_brain = brain_tree.query(lesion_pv.points)
    lesion_node_indices = np.unique(lesion_point_to_brain)
    lesion_center_ref = mesh.nodes[lesion_node_indices].mean(axis=0)

    console.print(
        f"  • Lesion Target Center  : ({lesion_center_ref[0]:.1f}, {lesion_center_ref[1]:.1f}, {lesion_center_ref[2]:.1f}) mm "
        f"([green]{len(lesion_node_indices)}[/green] matched nodes)"
    )

    # --------------------------------------------------------------------------
    # [2/6] Configuring Coupled Solid-Shell Biomechanical Domain
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][2/6] Configuring Solid-Shell Biomechanics (Tet4 + Shell3)...[/bold yellow]")
    # Units mm–g–s (project convention): stress in Pa = g/(mm·s²), density in g/mm³, force in µN.
    # Brain: E = 2.5 kPa = 2500 Pa, rho = 1040 kg/m^3 = 1040e-6 g/mm³
    p_solid = IsotropicElasticParameters()
    p_solid.set_from_youngs_poisson(
        youngs_modulus=args.brain_youngs * 1000.0,
        poissons_ratio=0.45,
        mass_density=1040e-6,
    )
    mat_solid = NeoHookean(p_solid)
    elem_solid = Tet4TotalLagrangian(mat_solid)
    solid_domain = SolidDomain(mesh, mat_solid, elem_solid)

    # Meninges: E = 0.50 MPa = 5e5 Pa (compliant pia-arachnoid membrane), nu = 0.45, h = 0.15 mm
    p_shell = IsotropicElasticParameters()
    p_shell.set_from_youngs_poisson(
        youngs_modulus=args.shell_youngs * 1.0e6,
        poissons_ratio=0.45,
        mass_density=1100e-6,
    )
    mat_shell = NeoHookean(p_shell)
    elem_shell = Shell3Corotational(mat_shell, thickness=args.shell_thickness)
    shell_domain = ShellDomain(mesh.surface, mat_shell, elem_shell)

    coupled_domain = CoupledSolidShellDomain(solid_domain, shell_domain)
    console.print(
        f"  • Monolithic Coupled DOFs: [bold green]{coupled_domain.n_dofs:,}[/bold green] "
        f"({3 * mesh.n_nodes:,} solid translations + {3 * len(surf_nodes):,} shell rotations)"
    )

    # --------------------------------------------------------------------------
    # [3/6] Boundary Conditions & Cranial Base Clamping
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][3/6] Applying Cranial Base Anchors (Foramen Magnum)...[/bold yellow]")
    clamped_solid_nodes = np.where(mesh.nodes[:, 1] < -20.0)[0]
    dirichlet = DirichletManager(coupled_domain.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(clamped_solid_nodes, components=(0, 1, 2), value=0.0))

    # Clamp rotational DOFs for surface nodes at cranial base
    clamped_set = set(clamped_solid_nodes)
    clamped_rot_dofs = []
    for sk, gk in enumerate(surf_nodes):
        if gk in clamped_set:
            rot_dof_start = 3 * mesh.n_nodes + 3 * sk
            clamped_rot_dofs.extend([rot_dof_start, rot_dof_start + 1, rot_dof_start + 2])

    if clamped_rot_dofs:
        dirichlet.add_constraint(DOFConstraint(clamped_rot_dofs, values=0.0))

    free_dofs = dirichlet.free_dofs
    console.print(
        f"  • Skull Base Clamped    : [green]{len(clamped_solid_nodes):,}[/green] solid nodes, "
        f"[green]{len(clamped_rot_dofs) // 3:,}[/green] shell nodes fixed at Y < -20 mm"
    )
    console.print(
        f"  • Active Free DOFs       : [bold green]{len(free_dofs):,}[/bold green] / {coupled_domain.n_dofs:,}"
    )

    M_global = coupled_domain.assemble_mass_matrix()
    damping = RayleighDamping(alpha=0.5, beta=0.001)

    initial_g = orientation.local_gravity
    f_grav_initial = GravityLoad(acceleration=tuple(initial_g)).compute_force_vector(M_global)
    total_weight = abs(float(f_grav_initial[1::3].sum())) * 1e-6  # µN → N
    console.print(f"  • Full Gravitational Weight: [green]{total_weight:.2f} N[/green]")

    def compute_net_external_load(g_local: np.ndarray, csf: CSFStateManager) -> np.ndarray:
        """Assembles net load combining Gravity + Archimedean Buoyancy."""
        f_g = GravityLoad(acceleration=tuple(g_local)).compute_force_vector(M_global)
        b_ratio = csf.buoyancy_factor * (1000e-6 / 1040e-6)  # ρ_CSF / ρ_brain
        return (1.0 - b_ratio) * f_g

    f_ext_initial = compute_net_external_load(initial_g, csf_state)

    # --------------------------------------------------------------------------
    # [4/6] Offline Snapshots & ECSW Reduced Integration Domain (.npz Caching)
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][4/6] Managing Offline Snapshots & ECSW Cubature Archive...[/bold yellow]")
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        if Path("data").exists():
            cache_dir = Path(args.cache_dir)
        else:
            cache_dir = Path("psierra") / args.cache_dir

    snapshots_path = cache_dir / "snapshots.npz"
    ecsw_path = cache_dir / "ecsw_rid.npz"

    contact_surface = ContactSurface.from_domain(solid_domain)
    X_s = contact_surface.reference_positions
    vertex_normals = surface_vertex_normals(contact_surface)
    region = probe_region_vertices(contact_surface, vertex_normals)
    # Gate positions are fixed (independent of the training density, so cached full-order runs stay
    # valid): the 3 mid-gap vertices of a 40-patch reference layout. Training patches keep ≥ 4 mm away.
    gate_vertices = untrained_probe_vertices(X_s, region, region[farthest_point_sample(X_s[region], 40)])
    trainable = region[cKDTree(X_s[gate_vertices]).query(X_s[region])[0] >= 4.0]
    patch_centers = trainable[farthest_point_sample(X_s[trainable], args.patch_count)]
    console.print(
        f"  • Probe region: {len(region)} frontal surface vertices; {len(patch_centers)} training patches; "
        f"gate vertices {gate_vertices.tolist()}"
    )

    if not args.force_recompute and snapshots_path.exists() and ecsw_path.exists():
        console.print(f"  • Loading precomputed archives from [cyan]{snapshots_path.parent}[/cyan]...")
        t0_load = time.perf_counter()
        snap_data = np.load(snapshots_path)
        basis = PODBasis(
            basis=snap_data["basis"],
            singular_values=snap_data["singular_values"],
            cumulative_energy=float(snap_data["cumulative_energy"]),
            total_energy=float(snap_data["total_energy"]),
        )
        rid = ReducedIntegrationDomain.load(ecsw_path)
        console.print(
            f"  • Loaded [green]r = {basis.n_modes}[/green] modes and "
            f"[green]{rid.n_selected}[/green] / {rid.n_total_elements:,} cubature elements in {(time.perf_counter() - t0_load) * 1000:.1f} ms"
        )
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        console.print(
            "  • No precomputed archive used. Harvesting high-fidelity snapshots across symmetric pose set..."
        )
        t0_snap = time.perf_counter()
        K_global = coupled_domain.assemble_stiffness_matrix()
        K_ff = K_global[free_dofs, :][:, free_dofs].tocsc()
        console.print("    [dim]Factorizing K_ff (done once)...[/dim]")
        factorization = DirectSolver().factorize(K_ff)

        # Symmetric, comprehensive operative head orientations across all 3 anatomical planes (pitch, roll, yaw)
        head_poses = [
            # 1. Primary Sagittal Poses (Pitch: flexion / extension)
            (0.0, 0.0, 0.0),  # Neutral Supine (Face Up)
            (180.0, 0.0, 0.0),  # Prone (Face Down)
            (-45.0, 0.0, 0.0),  # Upright / Sitting 45°
            (45.0, 0.0, 0.0),  # Trendelenburg (Head Down) 45°
            (-90.0, 0.0, 0.0),  # Full Upright Sitting 90°
            # 2. Coronal Lateral Poses (Roll: bilateral lateral decubitus pairs)
            (0.0, -45.0, 0.0),  # Right Lateral 45°
            (0.0, 45.0, 0.0),  # Left Lateral 45°
            (0.0, -90.0, 0.0),  # Full Right Lateral 90°
            (0.0, 90.0, 0.0),  # Full Left Lateral 90°
            # 3. Pterional / Frontotemporal Approaches (Symmetric Bilateral Pairs)
            (-15.0, -30.0, 0.0),  # Right Pterional 30°
            (-15.0, 30.0, 0.0),  # Left Pterional 30°
            (-30.0, -45.0, 0.0),  # Deep Right Pterional 45°
            (-30.0, 45.0, 0.0),  # Deep Left Pterional 45°
            # 4. Retrosigmoid / Suboccipital Poses (Symmetric Bilateral Pairs)
            (165.0, -30.0, 0.0),  # Right Retrosigmoid
            (165.0, 30.0, 0.0),  # Left Retrosigmoid
            # 5. Axial Yaw Turns while Supine (Symmetric Bilateral Pairs)
            (0.0, 0.0, -30.0),  # Axial Turn Right 30°
            (0.0, 0.0, 30.0),  # Axial Turn Left 30°
            (0.0, 0.0, -60.0),  # Axial Turn Right 60°
            (0.0, 0.0, 60.0),  # Axial Turn Left 60°
        ]

        X = mesh.nodes
        elems = mesh.elements
        E1 = X[elems[:, 1]] - X[elems[:, 0]]
        E2 = X[elems[:, 2]] - X[elems[:, 0]]
        E3 = X[elems[:, 3]] - X[elems[:, 0]]
        V_ref = np.sum(np.cross(E1, E2) * E3, axis=1)

        def compute_min_J(u_solid: np.ndarray) -> float:
            x_k = X + u_solid
            e1 = x_k[elems[:, 1]] - x_k[elems[:, 0]]
            e2 = x_k[elems[:, 2]] - x_k[elems[:, 0]]
            e3 = x_k[elems[:, 3]] - x_k[elems[:, 0]]
            return float(np.min(np.sum(np.cross(e1, e2) * e3, axis=1) / V_ref))

        def safe_scale_u(u_vec: np.ndarray, target_J: float = 0.25) -> np.ndarray:
            u_solid = u_vec[: 3 * mesh.n_nodes].reshape(-1, 3)
            min_J = compute_min_J(u_solid)
            if min_J >= target_J:
                return u_vec
            s_low, s_high = 0.0, 1.0
            for _ in range(12):
                s_mid = 0.5 * (s_low + s_high)
                if compute_min_J(s_mid * u_solid) >= target_J:
                    s_low = s_mid
                else:
                    s_high = s_mid
            return s_low * u_vec

        snapshots_list = []
        for p, r_ang, y_ang in head_poses:
            r_mat = Rotation.from_euler("xzy", [p, r_ang, y_ang], degrees=True).as_matrix()
            g_vec = r_mat.T @ orientation.g_world
            f_load = compute_net_external_load(g_vec, csf_state)
            u_f = factorization.solve(f_load[free_dofs])
            u_full = np.zeros(coupled_domain.n_dofs, dtype=np.float64)
            u_full[free_dofs] = u_f
            snapshots_list.append(safe_scale_u(u_full))

        # Physical probe training (contract §3.5): Hertz pressure patches of probe size
        # (a = 6 and 8 mm) at well-spread frontal positions, one linear solve each with the
        # same factorization. No single-node point forces (4 mm patches gave spike modes, see 0906).
        for v in patch_centers:
            for a in (6.0, 8.0):
                # F = 0.3 E a² (Hertz-like for R = 10 mm; unit-consistent: 2.7e4 µN at E = 2500 Pa, a = 6 mm)
                load = HertzPatchLoad(
                    contact_surface,
                    X_s[v],
                    -vertex_normals[v],
                    radius=a,
                    total_force=0.3 * surface_modulus(coupled_domain) * a**2,
                )
                u_full = np.zeros(coupled_domain.n_dofs, dtype=np.float64)
                u_full[free_dofs] = factorization.solve(load.compute_force_vector(coupled_domain.n_dofs)[free_dofs])
                snapshots_list.append(safe_scale_u(u_full))

        snap_mat = np.column_stack(snapshots_list)
        console.print(
            f"    [dim]Harvested {snap_mat.shape[1]} symmetric snapshots in {time.perf_counter() - t0_snap:.1f} s[/dim]"
        )
        # POD on unit-norm snapshots (gravity poses and probe patches differ in magnitude).
        snap_mat = snap_mat / np.maximum(np.linalg.norm(snap_mat, axis=0, keepdims=True), 1e-300)
        u_svd, s_svd, _ = np.linalg.svd(snap_mat, full_matrices=False)
        energy_sq = s_svd**2
        tot_energy = float(energy_sq.sum())
        cum_energy = np.cumsum(energy_sq) / max(tot_energy, 1e-14)
        r_cutoff = int(np.searchsorted(cum_energy, args.pod_energy) + 1)
        r_cutoff = min(max(r_cutoff, 6), args.max_modes)
        Phi = u_svd[:, :r_cutoff]
        s_cut = s_svd[:r_cutoff]

        basis = PODBasis(
            basis=Phi,
            singular_values=s_cut,
            cumulative_energy=float(cum_energy[r_cutoff - 1]),
            total_energy=tot_energy,
        )
        console.print(
            f"  • Retained Modal Basis: [bold green]r = {basis.n_modes}[/bold green] modes "
            f"({100 * basis.cumulative_energy:.3f}% of normalized snapshot energy)"
        )

        console.print("  • Assembling ECSW virtual work training matrix across solid and shell elements...")
        t0_ecsw = time.perf_counter()
        # ECSW on a representative subset: all head poses plus evenly spread patch snapshots. The
        # dense training matrix has (snapshots × r) rows and one column per element (102k solid +
        # shell elements), so all ~250 snapshots at r = 100 would not fit in memory.
        n_pose = len(head_poses)
        n_patch_train = max(1, args.ecsw_snapshots - n_pose)
        patch_ids = n_pose + np.linspace(0, len(snapshots_list) - n_pose - 1, n_patch_train).round().astype(int)
        ecsw_snapshots = [snapshots_list[i] for i in range(n_pose)] + [snapshots_list[i] for i in np.unique(patch_ids)]
        # Equal weight per snapshot: otherwise the head poses, with much larger forces, dominate the total error
        # and the probe patches are reproduced poorly (up to 8-10 % error each).
        A, b = ECSWTrainingMatrix.build(
            coupled_domain, basis, ecsw_snapshots, include_stiffness=False, normalize_snapshots=True
        )
        # No element cap (the old caps of 25/30 elements were set for a 29-mode basis).
        optimizer = ECSWOptimizer(tolerance=args.ecsw_tol)
        rid = optimizer.optimize(A, b)
        console.print(
            f"  • ECSW Optimization: [bold green]{rid.n_selected}[/bold green] / {rid.n_total_elements:,} elements "
            f"({rid.element_reduction_pct:.2f}% reduction) in {time.perf_counter() - t0_ecsw:.1f} s"
        )

        np.savez_compressed(
            snapshots_path,
            basis=basis.basis,
            singular_values=basis.singular_values,
            cumulative_energy=basis.cumulative_energy,
            total_energy=basis.total_energy,
        )
        rid.save(ecsw_path)
        console.print(f"  • Successfully persisted caches to [cyan]{cache_dir}[/cyan]")

    # --------------------------------------------------------------------------
    # [5/6] Dual Multi-Obstacle Contact Mechanics (Inner Skull + Indenter)
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][5/6] Initializing Dual Contact Mechanics (Skull + Probe)...[/bold yellow]")
    hyper_model = HyperReducedECSWModel(
        domain=coupled_domain,
        basis=basis,
        rid=rid,
        dirichlet=dirichlet,
        damping=damping,
        f_ext_base=f_ext_initial,
        surface_nodes=surf_nodes,
    )

    lesion_basis = basis.extract_surface_basis(lesion_point_to_brain, is_node_indices=True)

    # Obstacle 1: rigid skull (see prepare_skull_obstacle for the data preparation)
    skull_obstacle, skull_poly = prepare_skull_obstacle(skull_mesh_path, X_s, mesh.nodes.mean(axis=0))

    # Obstacle 2: ball-tip indenter, starting 2 mm above the frontal cortex
    tip_vertex = region[int(np.argmax(X_s[region, 1]))]
    probe_radius = PROBE_RADIUS
    shaft_radius = 2.5
    shaft_length = 50.0
    probe_home = X_s[tip_vertex] + vertex_normals[tip_vertex] * (probe_radius + 2.0)
    probe_center = probe_home.copy()
    probe_obstacle = SphereObstacle([0.0, 0.0, 0.0], probe_radius)
    probe_obstacle.set_pose(probe_center)

    # Penalty contact (contract §1.4, §3.5): one full-order ObstacleContact per obstacle,
    # projected on the reduced basis by ReducedObstacleContact. Default parameters, except a stiffer
    # skull: at the default (1) the brain's weight presses it 3-4 mm into the bone in lateral poses.
    E_brain = surface_modulus(coupled_domain)
    skull_contact = ObstacleContact(
        contact_surface,
        [skull_obstacle],
        youngs_modulus=E_brain,
        n_dofs=coupled_domain.n_dofs,
        potential="penalty",
        stiffness_ratio=args.skull_stiffness,
    )
    probe_contact = ObstacleContact(
        contact_surface, [probe_obstacle], youngs_modulus=E_brain, n_dofs=coupled_domain.n_dofs, potential="penalty"
    )
    reduced_skull = ReducedObstacleContact(hyper_model, skull_contact)
    reduced_probe = ReducedObstacleContact(hyper_model, probe_contact)
    contacts = [reduced_skull, reduced_probe]

    console.print(
        f"  • Obstacle 1 (Skull)    : [cyan]MeshObstacle[/cyan] ({skull_poly.n_points:,} vertices, {skull_poly.n_cells:,} facets, "
        f"inner surface offset {SKULL_INNER_OFFSET} mm)"
    )
    console.print(
        f"  • Obstacle 2 (Probe)    : [cyan]SphereObstacle[/cyan] (R = {probe_radius:.1f} mm, start 2 mm above the cortex)"
    )
    console.print(
        f"  • Contact Scheme        : [bold green]PENALTY[/bold green] (k_n = {skull_contact.stiffness:.4g}, κ̂ E / h̄)"
    )
    check_mode_spikes(console, basis, contact_surface)

    if args.verify:
        console.print("\n[bold yellow][Gate] Probe indentation at untrained positions[/bold yellow]")
        gate_path = cache_dir.parent / "fom_probe_gate.npz"
        if args.force_recompute:
            gate_path.unlink(missing_ok=True)
        run_probe_gate(
            console,
            coupled_domain,
            dirichlet,
            contact_surface,
            vertex_normals,
            gate_vertices,
            hyper_model,
            gate_path,
            args.probe_depth,
        )  # shared with 0906
        return

    # --------------------------------------------------------------------------
    # [6/6] Hyper-Reduced Explicit Dynamic Relaxation Solver
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow][6/6] Instantiating Hyper-Reduced Dynamic Relaxation (DR) Solver...[/bold yellow]")
    solver = HyperReducedDynamicRelaxationSolver(
        model=hyper_model,
        contact=contacts,
        dt=1.0,
        damping_type=args.damping_type,
        safety_factor=args.safety_factor,
        tol=args.dr_tol,
        max_steps=args.dr_max_steps,
        min_steps=5,
    )

    console.print(
        f"  • DR Damping Mechanism  : [bold green]{args.damping_type.upper()}[/bold green] "
        f"({'Kinetic Peak Energy Reset' if args.damping_type == 'kinetic' else 'Adaptive Viscous'})"
    )
    console.print(f"  • Convergence Tolerance : [bold green]tol = {args.dr_tol:.1e}[/bold green]")
    console.print(f"  • Gerschgorin Scaling   : [bold green]safety = {args.safety_factor:.2f}[/bold green]")

    # Precompute fast reduced external force projection operators
    e_x = np.zeros(coupled_domain.n_dofs, dtype=np.float64)
    e_x[0::3] = 1.0
    e_y = np.zeros(coupled_domain.n_dofs, dtype=np.float64)
    e_y[1::3] = 1.0
    e_z = np.zeros(coupled_domain.n_dofs, dtype=np.float64)
    e_z[2::3] = 1.0

    m_r_x = basis.basis_matrix.T @ (M_global @ e_x)
    m_r_y = basis.basis_matrix.T @ (M_global @ e_y)
    m_r_z = basis.basis_matrix.T @ (M_global @ e_z)

    initial_brain_points = mesh.nodes.copy()
    initial_lesion_points = mesh.nodes[lesion_node_indices].copy()
    initial_skull_points = skull_poly.points.copy()

    def evaluate_shift_metrics() -> tuple[np.ndarray, float, float, int, np.ndarray]:
        u_surf_vec = hyper_model.reconstruct_surface_displacement(solver.u_r)
        u_lesion_vec = lesion_basis.reconstruct_surface_displacement(solver.u_r)

        cortex_norms = np.linalg.norm(u_surf_vec, axis=1)
        max_cortex_sag = float(np.max(cortex_norms))
        max_idx = int(np.argmax(cortex_norms))
        max_cortex_vec = u_surf_vec[max_idx]

        lesion_drift_vec = u_lesion_vec.mean(axis=0)
        lesion_drift_mag = float(np.linalg.norm(lesion_drift_vec))
        return (
            lesion_drift_vec,
            lesion_drift_mag,
            max_cortex_sag,
            surf_nodes[max_idx],
            max_cortex_vec,
        )

    # --------------------------------------------------------------------------
    # Headless Automated Benchmark Execution
    # --------------------------------------------------------------------------
    if is_headless:
        out_path = Path("results/13_hyperreduction/1304_hyperreduced_brain_shift_dynamic_relaxation")
        out_path.mkdir(parents=True, exist_ok=True)
        out_file = out_path / (
            "brain_shift_dynamic_relaxation.xdmf" if args.format == "xdmf" else "brain_shift_dynamic_relaxation.pvd"
        )

        writer = SimulationWriter(
            output_path=out_file,
            mesh=mesh,
            format=args.format,
        )

        # Initial frame t = 0.0
        writer.add_timestep(
            time=0.0,
            displacement=np.zeros((mesh.n_nodes, 3), dtype=np.float64),
            point_data={"ContactForce": np.zeros((mesh.n_nodes, 3), dtype=np.float64)},
            step_index=0,
        )

        step_times = []
        converged_history = []
        dr_iterations_history = []
        skull_force_history = []
        probe_force_history = []
        symmetry_errors = []

        console.print(f"  • Advancing [green]{args.steps}[/green] static equilibrium steps via Dynamic Relaxation...")

        for step_idx in range(1, args.steps + 1):
            t_curr = step_idx * 0.05

            # Indenter probe: at step 15 it is placed 2 mm above the *sagged* cortex (gravity moves the
            # cortex several mm away from the undeformed home position, out of the probe's reach), then
            # advances 0.25 mm per step along the inward normal in steps 16-35 (5 mm travel, 3 mm indentation).
            if step_idx == 15:
                tip = reduced_probe.reconstruct_surface_positions(solver.u_r)[tip_vertex]
                probe_center = tip + vertex_normals[tip_vertex] * (probe_radius + 2.0)
                probe_obstacle.set_pose(probe_center)
            elif 15 < step_idx <= 35:
                probe_center -= 0.25 * vertex_normals[tip_vertex]
                probe_obstacle.set_pose(probe_center)

            g_loc = orientation.local_gravity
            f_net = compute_net_external_load(g_loc, csf_state)
            hyper_model.f_r_base = hyper_model.project_load(f_net)

            t_start = time.perf_counter()
            u_r_step = solver.relax(
                hyper_model.f_r_base,
                tol=args.dr_tol,
                max_steps=args.dr_max_steps,
                min_steps=5,
            )
            t_end = time.perf_counter()
            step_times.append(t_end - t_start)
            dr_iterations_history.append(solver.last_relax_steps)
            converged_history.append(bool(solver.converged))

            skull_force_history.append(reduced_skull.compute_diagnostics(u_r_step).total_normal_force)
            probe_force_history.append(reduced_probe.compute_diagnostics(u_r_step).total_normal_force)

            # Tangent symmetry check at the relaxed state
            _, K_r_t = hyper_model.compute_forces_and_stiffness(u_r_step)
            K_r = K_r_t + sum(c.compute_reduced_forces_and_stiffness(u_r_step)[1] for c in contacts)
            symm_err = float(np.linalg.norm(K_r - K_r.T, ord="fro"))
            symmetry_errors.append(symm_err)

            # Stream visualization frame (XDMF / H5)
            if step_idx % args.save_interval == 0:
                u_full_coupled = hyper_model.reconstruct_displacement(u_r_step)
                u_brain_3d = u_full_coupled[: 3 * mesh.n_nodes].reshape(-1, 3)

                f_contact_nodes = np.zeros((mesh.n_nodes, 3), dtype=np.float64)
                for c in contacts:
                    f_contact_nodes[contact_surface.vertex_nodes] += c.compute_surface_forces(u_r_step)

                writer.add_timestep(
                    time=t_curr,
                    displacement=u_brain_3d,
                    point_data={"ContactForce": f_contact_nodes},
                    step_index=step_idx,
                )

        writer.close()
        l_vec, l_mag, max_sag, _, _ = evaluate_shift_metrics()
        avg_step_ms = (sum(step_times) / len(step_times)) * 1000.0 if step_times else 0.0
        eff_hz = 1000.0 / avg_step_ms if avg_step_ms > 0.0 else 0.0

        summary_table = Table(
            title="Simulation 1304: Hyper-Reduced Brain Shift with Solid-Shell Meninges & Dynamic Relaxation",
            border_style="green",
        )
        summary_table.add_column("Indicator / Metric", style="bold cyan")
        summary_table.add_column("Result Value", style="bold white")

        summary_table.add_row(
            "Equilibrium Solver",
            f"[bold green]Dynamic Relaxation ({args.damping_type.upper()})[/bold green]",
        )
        summary_table.add_row(
            "Status",
            f"{sum(converged_history)} / {args.steps} load/probe steps relaxed to tol = {args.dr_tol:.0e}",
        )
        summary_table.add_row(
            "DR Iterations per Step",
            f"mean {np.mean(dr_iterations_history):.1f}, max {max(dr_iterations_history)} (cap {args.dr_max_steps})",
        )
        summary_table.add_row("Volumetric Core", f"{mesh.n_elements:,} Tet4 elements")
        summary_table.add_row("Boundary Skin", f"{mesh.surface.n_elements:,} Shell3 elements")
        summary_table.add_row("Coupled DOFs", f"{coupled_domain.n_dofs:,} global DOFs")
        summary_table.add_row(
            "Hyper-Reduced RID",
            f"[bold green]{rid.n_selected} elements[/bold green] ({rid.element_reduction_pct:.2f}% reduction)",
        )
        summary_table.add_row("Retained Modal Basis", f"r = {basis.n_modes} POD modes")
        summary_table.add_row(
            "Average Solve Time",
            f"[bold green]{avg_step_ms:.2f} ms[/bold green] ({avg_step_ms * 1000.0:.1f} µs)",
        )
        summary_table.add_row(
            "Effective Rate",
            f"[bold green]{eff_hz:,.1f} Hz[/bold green] (Zero Matrix Inversions)",
        )
        summary_table.add_row(
            "Tangent Stiffness Symmetry Error",
            f"{max(symmetry_errors):.2e} (‖K_r − K_rᵀ‖_F, symmetry only)",
        )
        summary_table.add_row("Max Cortex Displacement", f"{max_sag:.2f} mm")
        summary_table.add_row("Lesion Target Drift", f"{l_mag:.2f} mm")
        summary_table.add_row("Max Skull Normal Force", f"{max(skull_force_history):.4g} µN")
        probe_steps = sum(f > 0.0 for f in probe_force_history)
        summary_table.add_row(
            "Max Probe Normal Force",
            f"{max(probe_force_history):.4g} µN (in contact in {probe_steps} / {args.steps} steps)",
        )
        summary_table.add_row("Exported Time-Series", ", ".join(f.name for f in writer.exported_files))

        console.print()
        console.print(summary_table)
        console.print(
            f"\n[bold green]✓ Visualization files successfully saved to:[/bold green] [white]{out_path}[/white]"
        )
        for f in writer.exported_files:
            console.print(f"  • [cyan]{f.name}[/cyan] ({f.stat().st_size:,} bytes)")
        return

    # --------------------------------------------------------------------------
    # Interactive 3D PyVista Simulation
    # --------------------------------------------------------------------------
    console.print("\n[bold yellow]Launching Interactive 3D Dynamic Relaxation Neurosurgical Navigator...[/bold yellow]")
    plotter = pv.Plotter(
        title="Project Sierra - Simulation 1304: Hyper-Reduced Brain Shift with Meninges & Dynamic Relaxation"
    )
    plotter.set_background("#0f172a", top="#1e293b")

    navigator_state = ThreadSafeNavigatorState(
        orientation=orientation,
        csf_state=csf_state,
        probe_center=probe_center,
        initial_u_r=solver.u_r,
        n_surf_nodes=mesh.surface.n_nodes,
        n_lesion_nodes=len(lesion_node_indices),
        damping_type=args.damping_type,
        dr_mode=args.mode,
    )

    def key_quit() -> None:
        navigator_state.request_exit()
        if not getattr(plotter, "_closed", False):
            plotter.close()

    # 1. Deformable Brain Surface Actor with Colorbar on the Right
    brain_grid = mesh.surface.polydata.copy()
    brain_grid.point_data["Displacement"] = np.zeros(mesh.surface.n_nodes, dtype=np.float64)

    cortex_actor = plotter.add_mesh(
        brain_grid,
        scalars="Displacement",
        cmap="turbo",
        clim=[0.0, 12.0],
        smooth_shading=True,
        show_edges=False,
        specular=0.4,
        specular_power=20.0,
        ambient=0.25,
        diffuse=0.8,
        scalar_bar_args={
            "title": "Brain Shift (mm)",
            "vertical": True,
            "title_font_size": 11,
            "label_font_size": 9,
            "color": "white",
            "position_x": 0.88,
            "position_y": 0.28,
            "width": 0.05,
            "height": 0.45,
        },
    )

    # 2. Crimson Tumor Target
    lesion_grid = lesion_pv.copy()
    lesion_actor = plotter.add_mesh(
        lesion_grid,
        color="#ff1744",
        opacity=1.0,
        smooth_shading=True,
        show_edges=True,
        edge_color="#d50000",
        specular=0.8,
        ambient=0.3,
        diffuse=0.9,
    )

    # 3. Ghost Undeformed Brain Outline
    ghost_grid = mesh.surface.polydata.copy()
    ghost_actor = plotter.add_mesh(
        ghost_grid,
        color="#607d8b",
        style="wireframe",
        opacity=0.20,
        line_width=1.0,
    )

    # 4. Semi-Transparent Cranial Skull Vault
    skull_mesh = skull_poly.copy()
    skull_actor = plotter.add_mesh(
        skull_mesh,
        color="#e0e0e0",
        opacity=0.10,
        smooth_shading=True,
        show_edges=False,
        specular=0.3,
        ambient=0.2,
        diffuse=0.7,
    )

    # 5. Surgical Indenter Tool
    def build_probe_geometry(center_coords: np.ndarray, R_matrix: np.ndarray) -> pv.PolyData:
        sphere = pv.Sphere(radius=probe_radius, center=center_coords)
        shaft_dir = np.array([0.0, 1.0, 0.0]) @ R_matrix.T
        shaft_center = center_coords + shaft_dir * (probe_radius + shaft_length / 2.0)
        shaft = pv.Cylinder(
            center=shaft_center,
            direction=shaft_dir,
            radius=shaft_radius,
            height=shaft_length,
        )
        return sphere.merge(shaft)

    probe_mesh = build_probe_geometry(probe_center, orientation.rotation_matrix)
    probe_actor = plotter.add_mesh(
        probe_mesh,
        color="#cfd8dc",
        opacity=0.95,
        smooth_shading=True,
        specular=0.95,
        ambient=0.3,
        diffuse=0.8,
    )

    # HUD Overlay (Upper Left)
    hud_actor = plotter.add_text(
        "Initializing Dynamic Relaxation Navigator...",
        position="upper_left",
        font_size=9,
        color="#eceff1",
        font="courier",
    )

    # Orientation Axes (Bottom Right, non-overlapping)
    plotter.add_axes(
        xlabel="R (+X)",
        ylabel="A (+Y)",
        zlabel="S (+Z)",
        line_width=3,
        viewport=(0.80, 0.0, 1.0, 0.22),
    )

    # Instructions Text (Lower Left)
    instructions_text = (
        "Surgical Presets:\n"
        "  [1] Supine    [2] Prone\n"
        "  [3] R Lateral [4] L Lateral\n"
        "  [5] Pterional [6] Upright\n\n"
        "Head Reorientation:\n"
        "  [W/S] Pitch ±5°\n"
        "  [A/D] Roll  ±5°\n"
        "  [Q/E] Yaw   ±5°\n\n"
        "Surgical Indenter Tool:\n"
        "  [I/K] Advance / Retract (±Y)\n"
        "  [J/L] Lateral ±2 mm (±X)\n"
        "  [U/O] Axial   ±2 mm (±Z)\n\n"
        "Fluid & Contact Mechanics:\n"
        "  [B]   CSF Buoyancy / Drainage\n"
        "  [V]   Toggle Skull Contact\n"
        "  [P]   Toggle Indenter Contact\n\n"
        "Dynamic Relaxation Controls:\n"
        "  [T]   Toggle DR Mode (Instant/Animated)\n"
        "  [M]   Toggle Damping (Kinetic/Viscous)\n"
        "  [X]   Cycle Skull Opacity\n"
        "  [R]   Reset Pose & Probe\n"
        "  [Esc] Exit Simulator"
    )
    plotter.add_text(
        instructions_text,
        position="lower_left",
        font_size=8.5,
        color="#b0bec5",
        font="courier",
    )

    plotter.camera_position = [(30.0, 320.0, 80.0), (0.0, -10.0, 0.0), (0.0, 0.0, 1.0)]

    skull_opacities = [0.10, 0.25, 0.0, 0.04]
    skull_op_idx = 0

    def cycle_skull_opacity() -> None:
        nonlocal skull_op_idx
        skull_op_idx = (skull_op_idx + 1) % len(skull_opacities)
        skull_actor.GetProperty().SetOpacity(skull_opacities[skull_op_idx])

    def toggle_skull_contact() -> None:
        enabled = navigator_state.toggle_skull_contact()
        skull_actor.GetProperty().SetColor((0.88, 0.88, 0.88) if enabled else (0.94, 0.55, 0.55))
        console.print(
            f"[bold cyan]Skull Contact Toggled:[/bold cyan] [bold white]{'ON' if enabled else 'OFF'}[/bold white]"
        )

    def toggle_probe_contact() -> None:
        enabled = navigator_state.toggle_probe_contact()
        if enabled:
            probe_actor.GetProperty().SetColor(0.81, 0.85, 0.86)
            probe_actor.GetProperty().SetOpacity(0.95)
        else:
            probe_actor.GetProperty().SetColor(0.47, 0.56, 0.61)
            probe_actor.GetProperty().SetOpacity(0.30)
        console.print(
            f"[bold cyan]Indenter Contact Toggled:[/bold cyan] [bold white]{'ON' if enabled else 'OFF'}[/bold white]"
        )

    def cycle_csf_state() -> None:
        csf_state.cycle()
        navigator_state.set_csf_mode(csf_state.mode_idx)
        console.print(
            f"[bold green]CSF Buoyancy / Drainage State:[/bold green] [bold white]{csf_state.mode_name}[/bold white]"
        )

    def toggle_dr_mode() -> None:
        new_mode = navigator_state.toggle_dr_mode()
        console.print(
            f"[bold magenta]DR Mode Toggled:[/bold magenta] "
            f"[bold white]{'Instant Static Solve' if new_mode == 'relax' else 'Animated Pseudo-Time Relaxation'}[/bold white]"
        )

    def toggle_dr_damping() -> None:
        new_damp = navigator_state.toggle_damping()
        console.print(
            f"[bold magenta]DR Damping Mechanism Toggled:[/bold magenta] [bold white]{new_damp.upper()}[/bold white]"
        )

    def move_probe(dx: float, dy: float, dz: float) -> None:
        probe_center[0] += dx
        probe_center[1] += dy
        probe_center[2] += dz
        navigator_state.set_probe_center(probe_center)
        R = orientation.rotation_matrix
        probe_actor.GetMapper().SetInputData(build_probe_geometry(probe_center @ R.T, R))

    def set_pose_preset(preset_key: str) -> None:
        if getattr(plotter, "render_window", None) is not None:
            plotter.render_window.SetStereoRender(False)
        desc = orientation.set_preset(preset_key)
        navigator_state.set_orientation(orientation.pitch, orientation.roll, orientation.yaw)
        R = orientation.rotation_matrix
        probe_actor.GetMapper().SetInputData(build_probe_geometry(probe_center @ R.T, R))
        console.print(f"[cyan]Head Orientation Preset:[/cyan] [bold white]{desc}[/bold white]")

    def adjust_pose(dp: float = 0.0, dr: float = 0.0, dy: float = 0.0) -> None:
        orientation.adjust(dp=dp, dr=dr, dy=dy)
        navigator_state.set_orientation(orientation.pitch, orientation.roll, orientation.yaw)
        R = orientation.rotation_matrix
        probe_actor.GetMapper().SetInputData(build_probe_geometry(probe_center @ R.T, R))

    def reset_simulation() -> None:
        orientation.set_preset("supine")
        csf_state.mode_idx = 0
        probe_center[:] = probe_home
        navigator_state.set_orientation(orientation.pitch, orientation.roll, orientation.yaw)
        navigator_state.set_csf_mode(csf_state.mode_idx)
        navigator_state.set_probe_center(probe_center)
        navigator_state.request_reset()

        skull_actor.GetProperty().SetColor(0.88, 0.88, 0.88)
        probe_actor.GetProperty().SetColor(0.81, 0.85, 0.86)
        probe_actor.GetProperty().SetOpacity(0.95)
        R = orientation.rotation_matrix
        probe_actor.GetMapper().SetInputData(build_probe_geometry(probe_center @ R.T, R))
        console.print("[yellow]Simulation, head posture, contacts, and surgical probe reset to baseline.[/yellow]")

    # Clear PyVista's default key callbacks
    if hasattr(plotter, "iren") and plotter.iren is not None:
        plotter.iren.clear_key_event_callbacks()

    # Hotkey registrations
    plotter.add_key_event("x", cycle_skull_opacity)
    plotter.add_key_event("X", cycle_skull_opacity)
    plotter.add_key_event("v", toggle_skull_contact)
    plotter.add_key_event("V", toggle_skull_contact)
    plotter.add_key_event("p", toggle_probe_contact)
    plotter.add_key_event("P", toggle_probe_contact)
    plotter.add_key_event("b", cycle_csf_state)
    plotter.add_key_event("B", cycle_csf_state)
    plotter.add_key_event("t", toggle_dr_mode)
    plotter.add_key_event("T", toggle_dr_mode)
    plotter.add_key_event("m", toggle_dr_damping)
    plotter.add_key_event("M", toggle_dr_damping)
    plotter.add_key_event("r", reset_simulation)
    plotter.add_key_event("R", reset_simulation)
    plotter.add_key_event("Escape", key_quit)

    # Indenter movement
    plotter.add_key_event("i", lambda: move_probe(0.0, -2.0, 0.0))
    plotter.add_key_event("I", lambda: move_probe(0.0, -2.0, 0.0))
    plotter.add_key_event("k", lambda: move_probe(0.0, 2.0, 0.0))
    plotter.add_key_event("K", lambda: move_probe(0.0, 2.0, 0.0))
    plotter.add_key_event("j", lambda: move_probe(-2.0, 0.0, 0.0))
    plotter.add_key_event("J", lambda: move_probe(-2.0, 0.0, 0.0))
    plotter.add_key_event("l", lambda: move_probe(2.0, 0.0, 0.0))
    plotter.add_key_event("L", lambda: move_probe(2.0, 0.0, 0.0))
    plotter.add_key_event("u", lambda: move_probe(0.0, 0.0, 2.0))
    plotter.add_key_event("U", lambda: move_probe(0.0, 0.0, 2.0))
    plotter.add_key_event("o", lambda: move_probe(0.0, 0.0, -2.0))
    plotter.add_key_event("O", lambda: move_probe(0.0, 0.0, -2.0))

    # Head reorientation
    plotter.add_key_event("w", lambda: adjust_pose(dp=5.0))
    plotter.add_key_event("W", lambda: adjust_pose(dp=5.0))
    plotter.add_key_event("s", lambda: adjust_pose(dp=-5.0))
    plotter.add_key_event("S", lambda: adjust_pose(dp=-5.0))
    plotter.add_key_event("a", lambda: adjust_pose(dr=-5.0))
    plotter.add_key_event("A", lambda: adjust_pose(dr=-5.0))
    plotter.add_key_event("d", lambda: adjust_pose(dr=5.0))
    plotter.add_key_event("D", lambda: adjust_pose(dr=5.0))
    plotter.add_key_event("q", lambda: adjust_pose(dy=-5.0))
    plotter.add_key_event("Q", lambda: adjust_pose(dy=-5.0))
    plotter.add_key_event("e", lambda: adjust_pose(dy=5.0))
    plotter.add_key_event("E", lambda: adjust_pose(dy=5.0))

    # Preset surgical postures
    plotter.add_key_event("1", lambda: set_pose_preset("supine"))
    plotter.add_key_event("2", lambda: set_pose_preset("prone"))
    plotter.add_key_event("3", lambda: set_pose_preset("right_lateral"))
    plotter.add_key_event("4", lambda: set_pose_preset("left_lateral"))
    plotter.add_key_event("5", lambda: set_pose_preset("pterional_30"))
    plotter.add_key_event("6", lambda: set_pose_preset("upright"))

    # Remove VTK default CharEvent observers that hijack numeric keys like '3' for stereo 3D
    if hasattr(plotter, "iren") and plotter.iren is not None:
        plotter.iren.interactor.RemoveObservers("CharEvent")
        if plotter.iren.get_interactor_style() is not None:
            plotter.iren.get_interactor_style().RemoveObservers("CharEvent")

    plotter.show(interactive_update=True)

    if getattr(plotter, "render_window", None) is not None:
        plotter.render_window.SetStereoRender(False)
    if hasattr(plotter, "iren") and plotter.iren is not None:
        plotter.iren.interactor.RemoveObservers("CharEvent")
        if plotter.iren.get_interactor_style() is not None:
            plotter.iren.get_interactor_style().RemoveObservers("CharEvent")

    # Start the decoupled background Physics Worker Thread
    worker_thread = threading.Thread(
        target=physics_worker_loop,
        kwargs={
            "state": navigator_state,
            "solver": solver,
            "hyper_model": hyper_model,
            "reduced_skull": reduced_skull,
            "reduced_probe": reduced_probe,
            "probe_obstacle": probe_obstacle,
            "lesion_basis": lesion_basis,
            "m_r_x": m_r_x,
            "m_r_y": m_r_y,
            "m_r_z": m_r_z,
            "dr_tol": args.dr_tol,
            "dr_max_steps": args.dr_max_steps,
        },
        daemon=True,
    )
    worker_thread.start()

    fps_timer = time.perf_counter()
    fps_frames = 0
    current_fps = 0.0

    try:
        while not getattr(plotter, "_closed", False) and not navigator_state.is_exit_requested():
            now = time.perf_counter()
            fps_frames += 1
            if now - fps_timer >= 0.5:
                current_fps = fps_frames / max(now - fps_timer, 1e-6)
                fps_timer = now
                fps_frames = 0

            # 1. Thread-safe snapshot fetch from background physics worker
            snap = navigator_state.get_render_snapshot()

            # 2. Instantaneous boundary deformation & head rotation
            u_surf = snap["u_surf"]
            R = orientation.rotation_matrix

            # Rotate deformed brain
            brain_grid.points = (initial_brain_points[surf_nodes] + u_surf) @ R.T
            u_norms = np.linalg.norm(u_surf, axis=1)
            brain_grid.point_data["Displacement"] = u_norms

            # Synchronously rotate cranial skull vault
            skull_mesh.points = initial_skull_points @ R.T

            # Synchronously rotate ghost undeformed reference
            ghost_grid.points = initial_brain_points[surf_nodes] @ R.T

            # Deform and rotate lesion
            u_lesion = snap["u_lesion"]
            lesion_grid.points = (initial_lesion_points + u_lesion) @ R.T

            # Telemetry HUD
            skull_status = "ON " if snap["skull_contact_enabled"] else "OFF"
            probe_status = "ON " if snap["probe_contact_enabled"] else "OFF"
            mode_display = "INSTANT STATIC" if snap["dr_mode"] == "relax" else "ANIMATED PATH"

            physics_status = (
                f"CONVERGED (Idle, {snap['physics_hz']:3.0f} Hz)"
                if snap["is_converged"]
                else f"{snap['physics_hz']:5.0f} Hz ({snap['effective_step_ms'] * 1000.0:.0f} µs/step)"
            )

            hud_lines = [
                "Simulation 1304: Solid-Shell Brain Shift via Dynamic Relaxation",
                f"  DR Method [M]        : {snap['dr_damping'].upper()} ({mode_display} [T])",
                "  Contact              : PENALTY",
                f"  Skull Contact [V]    : {skull_status}",
                f"  Indenter Contact [P] : {probe_status}",
                f"  Active Contacts      : {snap['num_active_contacts']} surface vertices",
                f"  Max Penetration      : {snap['max_penetration']:5.3f} mm",
                f"  Max Normal Force     : {snap['max_contact_force']:8.1f} µN (one obstacle)",
                f"  Total Normal Force   : {snap['total_force_norm']:8.1f} µN",
                "",
                "CSF Fluid Mechanics & Archimedean Buoyancy",
                f"  CSF State [B]        : {csf_state.mode_name}",
                f"  Buoyant Relief       : {csf_state.buoyancy_factor * 96.15:5.1f}% gravity offset",
                f"  Effective Gravity    : {(1.0 - csf_state.buoyancy_factor * (1.00 / 1.04)) * 100.0:5.1f}% dry weight",
                "",
                "Dynamic Relaxation Convergence & Performance",
                f"  Equilibrium Res      : {snap['relative_residual']:9.2e} (tol = {args.dr_tol:.1e})",
                f"  Kinetic Peaks        : {snap['kinetic_peaks']:4d} resets",
                f"  Physics Rate         : {physics_status}",
                f"  Render Rate          : {current_fps:4.1f} FPS (Decoupled GUI Thread)",
                "",
                "Surgical Shifts & Diagnostics",
                f"  Max Cortex Sag       : {snap['max_sag']:5.2f} mm",
                f"  Lesion Drift         : {snap['lesion_drift']:5.2f} mm",
                f"  Probe Center         : [{probe_center[0]:+5.1f}, {probe_center[1]:+5.1f}, {probe_center[2]:+5.1f}] mm",
                f"  Head Pose (P/R/Y)    : [{orientation.pitch:+5.1f}°, {orientation.roll:+5.1f}°, {orientation.yaw:+5.1f}°]",
            ]
            hud_actor.set_text(2, "\n".join(hud_lines))

            plotter.update()
            time.sleep(0.008)

    except KeyboardInterrupt:
        pass
    finally:
        navigator_state.request_exit()
        worker_thread.join(timeout=1.0)
        if not getattr(plotter, "_closed", False):
            plotter.close()


if __name__ == "__main__":
    main()
