"""
Hyper-Reduced Dynamic Solver.

HyperReducedDynamicSolver: dense r x r Generalized-alpha dynamic solver with
predictor-corrector iterations in generalized coordinates u_r in R^r.
HyperReducedSolverStats: performance and energy telemetry (also used by the quasi-static solver).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg as spla

from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.hyperreduction.elements import compute_reference_force, instantaneous_response


@dataclass
class HyperReducedSolverStats:
    """Execution performance and energy tracking statistics for online hyper-reduced simulations."""

    sim_time: float = 0.0
    wall_time: float = 0.0
    steps_completed: int = 0
    average_step_ms: float = 0.0
    effective_hz: float = 0.0
    total_nr_iterations: int = 0
    average_nr_iterations: float = 0.0
    unconverged_steps: int = 0  # dynamic solver: steps accepted without reaching nr_tol
    kinetic_energy: float = 0.0
    strain_energy: float = 0.0
    total_energy: float = 0.0


def compute_current_internal_force(model: HyperReducedECSWModel | Any, u_r: np.ndarray) -> np.ndarray:
    """
    Reduced internal force f_r_int (r,) at the last accepted u_r; changes no material history.

    A plain evaluation after ``commit_state`` would relax a viscoelastic material by one more time step.
    """
    if not model.has_material_history:
        return model.compute_forces_and_stiffness(u_r)[0]
    with instantaneous_response(model.domain):
        f_int, _ = model.compute_forces_and_stiffness(u_r)
    model.revert_state()
    return f_int


class HyperReducedDynamicSolver:
    """
    Online hyper-reduced nonlinear dynamic solver using Generalized-alpha
    implicit time integration on reduced models.

    Governing Formulation:
    -----------------------
    M_r * a_r(t) + C_r * v_r(t) + f_r_int(u_r(t)) = f_r_ext(t)

    At each time step, solves the nonlinear dynamic residual using 1-4 Newton-Raphson
    iterations on the dense r x r system:
        K_eff_r * delta_u_r = R_dyn

    Where:
        K_eff_r = (1 - alpha_m) * a0 * M_r + (1 - alpha_f) * a1 * C_r + (1 - alpha_f) * K_r_t(u_r_mid)
        R_dyn   = f_r_ext - M_r * a_r_mid - C_r * v_r_mid - f_r_int(u_r_mid)

    Prescribed displacements are constant and act in full from the start, as in ``NonlinearDynamicAnalysis``.

    Materials with history (viscoelastic), as in ``NonlinearDynamicAnalysis``: the balance holds at
    t_n + (1 - alpha_f) dt, so f_r_int(u_r_mid) advances the history by (1 - alpha_f) dt from the state
    committed at t_n. After the iterations the force is evaluated once more at u_{n+1} with the full dt
    and the history is committed there. A new solver starts at u_r = 0 and commits the history there: it
    keeps earlier branch stresses, but a run cannot be continued by setting ``u_r`` on a new solver.
    ``reset_state`` clears the history.

    A step that does not reach ``nr_tol`` within ``nr_max_iter`` iterations is still accepted, so that an
    interactive run keeps going, but it is not in equilibrium: ``last_converged`` is False and
    ``unconverged_steps`` (also in ``get_stats``) counts it. The residual is checked before each correction
    only, so a step whose last allowed correction would have reached the tolerance counts as unconverged.
    """

    def __init__(
        self,
        model: HyperReducedECSWModel | Any,
        dt: float = 0.005,
        spectral_radius: float = 0.8,
        nr_max_iter: int = 10,
        nr_tol: float = 1e-4,
        contact: Any = None,
    ) -> None:
        """
        Parameters:
        -----------
        model : HyperReducedECSWModel or HyperReducedDEIMModel or Any
            Hyper-reduced continuum model.
        dt : float, default=0.005
            Physical time step increment in seconds (e.g. 0.005 s = 200 Hz).
        spectral_radius : float, default=0.8
            High-frequency spectral radius rho_inf in [0.0, 1.0] for Generalized-alpha damping.
        nr_max_iter : int, default=10
            Maximum Newton-Raphson iterations per time step.
        nr_tol : float, default=1e-4
            Relative dynamic residual tolerance ||R_dyn|| / max(||f_ext||, prescribed force, 1), see ``compute_reference_force``.
        contact : ReducedObstacleContact or Sequence, optional
            Active contact operators enforcing non-penetration constraints.
        """
        if dt <= 0.0:
            raise ValueError(f"Time step dt must be positive, got {dt}")
        if not (0.0 <= spectral_radius <= 1.0):
            raise ValueError(f"spectral_radius must be in [0.0, 1.0], got {spectral_radius}")

        self.model = model
        self.dt = float(dt)
        self.spectral_radius = float(spectral_radius)
        self.nr_max_iter = max(1, int(nr_max_iter))
        self.nr_tol = float(nr_tol)
        self.r = model.n_modes
        self._has_history = model.has_material_history

        if contact is None:
            self.contacts = []
        elif isinstance(contact, (list, tuple)):
            self.contacts = list(contact)
        else:
            self.contacts = [contact]

        # Generalized-alpha algorithmic parameters (Chung & Hulbert, 1993)
        rho = self.spectral_radius
        self.alpha_m = (2.0 * rho - 1.0) / (rho + 1.0)
        self.alpha_f = rho / (rho + 1.0)
        self.gamma = 0.5 - self.alpha_m + self.alpha_f
        self.beta = 0.25 * (1.0 - self.alpha_m + self.alpha_f) ** 2

        # Newmark / Generalized-alpha integration constants
        self.a0 = 1.0 / (self.beta * self.dt**2)
        self.a1 = self.gamma / (self.beta * self.dt)
        self.a2 = 1.0 / (self.beta * self.dt)
        self.a3 = 1.0 / (2.0 * self.beta) - 1.0
        self.a4 = self.gamma / self.beta - 1.0
        self.a5 = self.dt * 0.5 * (self.gamma / self.beta - 2.0)

        # Reduced kinematic state buffers
        self.u_r = np.zeros(self.r, dtype=np.float64)
        self.v_r = np.zeros(self.r, dtype=np.float64)
        self.a_r = np.zeros(self.r, dtype=np.float64)

        # Interactive perturbation force vector
        self._f_perturbation_r = np.zeros(self.r, dtype=np.float64)

        # Compute initial dynamic acceleration equilibrium
        self._init_equilibrium_acceleration()

        # Telemetry & performance tracking
        self.last_converged = True
        self.last_rel_res = 0.0
        self.unconverged_steps = 0
        self.sim_time = 0.0
        self.wall_time = 0.0
        self.steps_completed = 0
        self._total_step_time = 0.0
        self._total_nr_iterations = 0

    def _init_equilibrium_acceleration(self) -> None:
        """
        Solves initial acceleration satisfying dynamic equilibrium at t=0, with the prescribed displacements in full.

        A strain that is not in the material history yet acts instantaneously (dt = 0).
        """
        self.model.prescribed_factor = 1.0  # an earlier run on this model may have left another factor
        f_total = self.model.f_r_base + self._f_perturbation_r
        if self._has_history:
            self.model.set_time_step(0.0)
        f_int_0, _ = self.model.compute_forces_and_stiffness(self.u_r)
        if self._has_history:
            self.model.commit_state()
        res = f_total - self.model.C_r @ self.v_r - f_int_0
        try:
            self.a_r = spla.solve(self.model.M_r, res, assume_a="pos")
        except Exception:
            self.a_r = spla.solve(self.model.M_r, res)

    def reset_state(self) -> None:
        """Resets kinematic state, material history and timers."""
        self.u_r.fill(0.0)
        self.v_r.fill(0.0)
        self._f_perturbation_r.fill(0.0)
        if self._has_history:
            self.model.reset_state()
        self._init_equilibrium_acceleration()
        self.last_converged = True
        self.last_rel_res = 0.0
        self.unconverged_steps = 0
        self.sim_time = 0.0
        self.wall_time = 0.0
        self.steps_completed = 0
        self._total_step_time = 0.0
        self._total_nr_iterations = 0

    def set_perturbation(self, f_perturbation_r: np.ndarray) -> None:
        """Applies an active interactive perturbation force vector in reduced coordinates."""
        f_arr = np.asarray(f_perturbation_r, dtype=np.float64).ravel()
        if f_arr.size != self.r:
            raise ValueError(f"Perturbation size {f_arr.size} must match mode count {self.r}.")
        self._f_perturbation_r[:] = f_arr

    def clear_perturbation(self) -> None:
        """Clears interactive perturbations."""
        self._f_perturbation_r.fill(0.0)

    def step(self, f_ext_r: np.ndarray | None = None) -> np.ndarray:
        """
        Advances the hyper-reduced dynamic system by one time step dt using
        nonlinear Generalized-alpha predictor-corrector iterations.

        Parameters:
        -----------
        f_ext_r : np.ndarray of shape (r,), optional
            External load in reduced coordinates. If None, uses model.f_r_base + perturbation.

        Returns:
        --------
        u_r : np.ndarray of shape (r,)
            Updated reduced displacement coordinates.
        """
        t_start = time.perf_counter()

        if f_ext_r is not None:
            f_total = np.asarray(f_ext_r, dtype=np.float64).ravel()
        else:
            f_total = self.model.f_r_base + self._f_perturbation_r

        f_ref_norm = compute_reference_force(self.model, f_total)

        # 1. Newmark Predictor: estimate u_{n+1}^{(0)}, a_{n+1}^{(0)}, v_{n+1}^{(0)}
        u_next = self.u_r.copy()
        a_next = -self.a2 * self.v_r - self.a3 * self.a_r
        v_next = self.v_r + self.dt * ((1.0 - self.gamma) * self.a_r + self.gamma * a_next)

        # Constant linear parts of K_eff_r
        K_eff_const = (1.0 - self.alpha_m) * self.a0 * self.model.M_r + (1.0 - self.alpha_f) * self.a1 * self.model.C_r

        # 2. Newton-Raphson Corrector Iterations
        if self._has_history:
            # The history relaxes over (1 - alpha_f) dt up to the midpoint of the balance
            self.model.set_time_step((1.0 - self.alpha_f) * self.dt)
        nr_iters = 0
        converged = False
        for it in range(self.nr_max_iter):
            nr_iters += 1
            # Midpoint kinematic evaluations
            u_mid = (1.0 - self.alpha_f) * u_next + self.alpha_f * self.u_r
            v_mid = (1.0 - self.alpha_f) * v_next + self.alpha_f * self.v_r
            a_mid = (1.0 - self.alpha_m) * a_next + self.alpha_m * self.a_r

            # Evaluate hyper-reduced nonlinear internal force and tangent stiffness
            f_int_mid, K_t_mid = self.model.compute_forces_and_stiffness(u_mid)

            # Evaluate active contact force and tangent stiffness contributions
            f_c_mid = np.zeros(self.r, dtype=np.float64)
            K_c_mid = np.zeros((self.r, self.r), dtype=np.float64)
            for c in self.contacts:
                fc, kc = c.compute_reduced_forces_and_stiffness(u_mid, v_mid, a1=self.a1)
                f_c_mid += fc
                K_c_mid += kc

            # Dynamic residual vector:
            # R_dyn = f_ext + f_c - M_r * a_mid - C_r * v_mid - f_int_mid
            R_dyn = f_total + f_c_mid - self.model.M_r @ a_mid - self.model.C_r @ v_mid - f_int_mid
            res_norm = float(np.linalg.norm(R_dyn))

            self.last_rel_res = res_norm / f_ref_norm
            if self.last_rel_res <= self.nr_tol:
                converged = True
                break

            # Effective dynamic stiffness:
            # K_eff = K_eff_const + (1 - alpha_f) * (K_t_mid + K_c_mid)
            K_eff = K_eff_const + (1.0 - self.alpha_f) * (K_t_mid + K_c_mid)

            # Solve for displacement increment: K_eff * delta_u = R_dyn
            try:
                delta_u = spla.solve(K_eff, R_dyn, assume_a="sym")
            except Exception:
                delta_u = spla.solve(K_eff, R_dyn)

            # Corrector update
            u_next += delta_u
            a_next = self.a0 * (u_next - self.u_r) - self.a2 * self.v_r - self.a3 * self.a_r
            v_next = self.v_r + self.dt * ((1.0 - self.gamma) * self.a_r + self.gamma * a_next)

        # 3. Commit state updates; the material history at t_{n+1} needs the full dt and u_{n+1}
        if self._has_history:
            self.model.set_time_step(self.dt)
            self.model.compute_forces_and_stiffness(u_next)
            self.model.commit_state()
        self.u_r[:] = u_next
        self.v_r[:] = v_next
        self.a_r[:] = a_next

        t_elapsed = time.perf_counter() - t_start
        self._total_step_time += t_elapsed
        self.sim_time += self.dt
        self.wall_time += t_elapsed
        self.steps_completed += 1
        self._total_nr_iterations += nr_iters
        self.last_converged = converged
        self.unconverged_steps += not converged

        return self.u_r

    def reconstruct_displacement(self) -> np.ndarray:
        """Reconstructs full volumetric 3D displacement u in R^n_dofs."""
        return self.model.reconstruct_displacement(self.u_r)

    def reconstruct_surface_displacement(self) -> np.ndarray:
        """Reconstructs 3D boundary surface mesh displacement (N_surf, 3)."""
        return self.model.reconstruct_surface_displacement(self.u_r)

    def compute_kinetic_energy(self) -> float:
        """Computes instantaneous reduced kinetic energy: 0.5 * v_r^T * M_r * v_r."""
        return float(0.5 * self.v_r.T @ (self.model.M_r @ self.v_r))

    def compute_strain_energy(self) -> float:
        """
        0.5 * u_r^T * f_r_int(u_r): the strain energy of a linear elastic model, an estimate for others.

        The work of the reactions at moved boundaries (u_p != 0) is NOT included: the reduced models do
        not compute the reactions.
        """
        f_int = compute_current_internal_force(self.model, self.u_r)
        return float(0.5 * self.u_r.T @ f_int)

    def compute_total_energy(self) -> float:
        """Computes total mechanical energy: E_k + E_s."""
        return self.compute_kinetic_energy() + self.compute_strain_energy()

    def get_stats(self) -> HyperReducedSolverStats:
        """Returns comprehensive real-time execution statistics."""
        avg_ms = (self._total_step_time / self.steps_completed) * 1000.0 if self.steps_completed > 0 else 0.0
        eff_hz = 1000.0 / avg_ms if avg_ms > 0.0 else 0.0
        avg_nr = self._total_nr_iterations / self.steps_completed if self.steps_completed > 0 else 0.0

        return HyperReducedSolverStats(
            sim_time=self.sim_time,
            wall_time=self.wall_time,
            steps_completed=self.steps_completed,
            average_step_ms=avg_ms,
            effective_hz=eff_hz,
            total_nr_iterations=self._total_nr_iterations,
            average_nr_iterations=avg_nr,
            unconverged_steps=self.unconverged_steps,
            kinetic_energy=self.compute_kinetic_energy(),
            strain_energy=self.compute_strain_energy(),
            total_energy=self.compute_total_energy(),
        )
