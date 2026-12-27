from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from psierra.analysis.base import Analysis
from psierra.boundary.dirichlet import DirichletBoundaryCondition, DirichletManager
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.solver.sparse_linear_solver import DirectSolver


@dataclass
class SimulationStats:
    """Execution performance and energy tracking statistics for online dynamic simulation."""

    sim_time: float = 0.0
    wall_time: float = 0.0
    steps_completed: int = 0
    average_step_ms: float = 0.0
    speed_ratio: float = 0.0
    effective_hz: float = 0.0
    kinetic_energy: float = 0.0
    strain_energy: float = 0.0
    total_energy: float = 0.0
    recovered_steps: int = 0  # steps solved again with full Newton and smaller internal steps
    rejected_steps: int = 0  # steps given up: also the smallest internal step did not converge


class InteractiveDynamicSimulation(Analysis):
    """
    High-performance real-time dynamic simulation pipeline using Generalized-alpha
    implicit time integration that reuses a single factorization.

    Features:
    ---------
    - Factorizes the effective dynamic stiffness K_eff once at setup; a linear step is one back-substitution (rates: docs/06 §6.1).
    - Unconditionally stable Generalized-alpha scheme with controllable high-frequency dissipation via spectral_radius in [0, 1].
    - Interactive force perturbations: instantaneous point forces, moving surgical instruments, and harmonic excitations.
    - Decoupled real-time time stepper: physics time step dt is decoupled from rendering frame rate.
    - Live 3D visualization support: in-place PyVista/VTK vertex array mutation (polydata.points = sim.deformed_nodes) for non-blocking 60+ FPS rendering.
    - Comprehensive performance profiling: tracks wall-clock speed ratio (Sim Time / Real Time), average ms per step, and instantaneous energies.

    - Step recovery (nonlinear mode): a step whose Newton correction would invert an element or make the balance
      of forces worse is solved again with the full Newton method in 4 to 64 internal steps. This is slower than real time.

    Parameters:
    -----------
    domain : Domain
        Physical domain (SolidDomain, ShellDomain, CoupledSolidShellDomain).
    damping : RayleighDamping, optional
        Rayleigh mass/stiffness proportional damping C = alpha * M + beta * K.
    dirichlet : DirichletManager or list of DirichletBoundaryCondition, optional
        Prescribed essential displacement boundary conditions, constant in time. Non-zero
        values act in full from t = 0; if they invert an element in the nonlinear mode,
        the constructor raises ValueError.
    dt : float, default=0.005
        Fixed physics simulation time increment in seconds (e.g., 0.005s = 200 Hz).
    spectral_radius : float, default=0.8
        High-frequency spectral radius rho_inf in [0.0, 1.0] for Generalized-alpha damping.
    f_ext_base : np.ndarray of shape (n_dofs,), optional
        Base external load vector (e.g. constant gravitational body force).
    """

    def __init__(
        self,
        domain: Domain,
        damping: RayleighDamping | None = None,
        dirichlet: DirichletManager | Sequence[DirichletBoundaryCondition] | None = None,
        dt: float = 0.005,
        spectral_radius: float = 0.8,
        f_ext_base: np.ndarray | None = None,
        nonlinear: bool = False,
        nr_max_iter: int = 1,
        nr_tol: float = 1e-3,
        modified_newton: bool = True,
    ) -> None:
        super().__init__()
        self.domain = domain
        self.nonlinear = bool(nonlinear)
        self.nr_max_iter = max(1, int(nr_max_iter))
        self.nr_tol = float(nr_tol)
        self.modified_newton = bool(modified_newton)

        if dt <= 0.0:
            raise ValueError(f"Time step dt must be positive, got {dt}")
        self.dt = float(dt)

        if not (0.0 <= spectral_radius <= 1.0):
            raise ValueError(f"spectral_radius must be in [0.0, 1.0], got {spectral_radius}")
        self.spectral_radius = float(spectral_radius)

        # Generalized-alpha algorithmic parameters
        rho = self.spectral_radius
        self.alpha_m = float((2.0 * rho - 1.0) / (rho + 1.0))
        self.alpha_f = float(rho / (rho + 1.0))
        self.gamma = float(0.5 - self.alpha_m + self.alpha_f)
        self.beta = float(0.25 * (1.0 - self.alpha_m + self.alpha_f) ** 2)

        # Integration constants
        self._a0, self._a1, self._a2, self._a3, self._a4, self._a5 = self._compute_newmark_constants(self.dt)

        # Physical damping
        self.damping = damping if damping is not None else RayleighDamping(alpha=0.0, beta=0.0)

        # Dirichlet Boundary Management
        if dirichlet is None:
            self.dirichlet_manager = DirichletManager(self.domain.n_dofs)
        elif isinstance(dirichlet, DirichletManager):
            self.dirichlet_manager = dirichlet
        else:
            self.dirichlet_manager = DirichletManager(self.domain.n_dofs)
            for c in dirichlet:
                self.dirichlet_manager.add_constraint(c)

        self.free_dofs = self.dirichlet_manager.free_dofs
        self.p_dofs = self.dirichlet_manager.prescribed_dofs
        self.u_p = self.dirichlet_manager.prescribed_values

        if len(self.free_dofs) == 0:
            raise ValueError("All degrees of freedom are constrained. Nothing to solve.")

        # Assemble Mass, Stiffness, and Damping matrices
        self._has_history = self.domain.has_material_history
        if self._has_history and not self.nonlinear:
            raise ValueError("The linear mode has no material history: use nonlinear=True for viscoelastic materials.")
        self.M = self.domain.assemble_mass_matrix()
        if self._has_history:
            self.domain.set_time_step(0.0)  # Rayleigh damping uses the instantaneous stiffness
        self.K = self.domain.assemble_stiffness_matrix()
        self.C = self.damping.assemble_damping_matrix(self.M, self.K)
        if self._has_history:
            self.domain.set_time_step(self.dt)
            self.K = self.domain.assemble_stiffness_matrix()  # for the Newton matrix K_eff

        # Partition matrices to free degrees of freedom
        self.M_ff = self.M[self.free_dofs, :][:, self.free_dofs].tocsr()
        self.K_ff = self.K[self.free_dofs, :][:, self.free_dofs].tocsr()
        self.C_ff = self.C[self.free_dofs, :][:, self.free_dofs].tocsr()

        # Magnitudes for the roundoff floor of the Newton residual (nonlinear mode)
        self._K_abs = abs(self.K[self.free_dofs, :])
        self._M_abs, self._C_abs = abs(self.M_ff), abs(self.C_ff)
        self._x_max = float(np.max(np.abs(self.domain.current_nodes), initial=0.0))

        # Build effective dynamic matrix K_eff
        # K_eff = (1 - alpha_f) * K_ff + (1 - alpha_m) * a0 * M_ff + (1 - alpha_f) * a1 * C_ff
        self.K_eff = (
            (1.0 - self.alpha_f) * self.K_ff
            + (1.0 - self.alpha_m) * self._a0 * self.M_ff
            + (1.0 - self.alpha_f) * self._a1 * self.C_ff
        ).tocsc()

        # Force of the prescribed displacements on the free DOFs (linear mode)
        self._f_prescribed = self.K[self.free_dofs, :][:, self.p_dofs] @ self.u_p

        # Factorize K_eff once; each step is then a back-substitution
        self._linear_solver = DirectSolver()
        self._factorization = self._linear_solver.factorize(self.K_eff)

        # External loads
        self.f_ext_base = (
            np.asarray(f_ext_base, dtype=np.float64).copy()
            if f_ext_base is not None
            else np.zeros(self.domain.n_dofs, dtype=np.float64)
        )
        self.f_ext_dynamic = np.zeros(self.domain.n_dofs, dtype=np.float64)

        # Harmonic excitation parameters
        self._harmonic_sources: list[dict] = []

        # Kinematic state buffers (free DOFs)
        self.u_f = self.domain.u[self.free_dofs].copy()
        self.v_f = self.domain.v[self.free_dofs].copy()

        # Full global state buffers
        self.u_full = np.zeros(self.domain.n_dofs, dtype=np.float64)
        self.v_full = np.zeros(self.domain.n_dofs, dtype=np.float64)
        self.a_full = np.zeros(self.domain.n_dofs, dtype=np.float64)

        if len(self.p_dofs) > 0:
            self.u_full[self.p_dofs] = self.u_p
        self.u_full[self.free_dofs] = self.u_f
        self.v_full[self.free_dofs] = self.v_f
        self._start()

        # Simulation clock and performance telemetry
        self.current_time: float = 0.0
        self.step_count: int = 0
        self.recovered_steps: int = 0
        self.rejected_steps: int = 0
        self.total_wall_time: float = 0.0
        self._real_time_accumulator: float = 0.0

    def _compute_newmark_constants(self, dt: float) -> tuple[float, float, float, float, float, float]:
        """Newmark constants (a_0, ..., a_5) of a step dt, with a = a_0 du - a_2 v - a_3 a_n, v = a_1 du - a_4 v - a_5 a_n."""
        beta, gamma = self.beta, self.gamma
        return (
            1.0 / (beta * dt**2),
            gamma / (beta * dt),
            1.0 / (beta * dt),
            1.0 / (2.0 * beta) - 1.0,
            gamma / beta - 1.0,
            dt * 0.5 * (gamma / beta - 2.0),
        )

    def _start(self) -> None:
        """
        Sets the domain to the initial state (prescribed values included) and the initial acceleration.

        Material history is committed at u_0: a strain present at the start acts
        instantaneously (dt = 0), so the first step relaxes it from its full elastic stress.
        """
        self.domain.update_state(u=self.u_full, v=self.v_full, a=self.a_full)
        if self._has_history:
            self.domain.set_time_step(0.0)
            self.domain.assemble_internal_force_vector()
            self.domain.commit_state()
            self.domain.set_time_step(self.dt)
        self._update_acceleration()

    def _update_acceleration(self) -> None:
        """
        Sets the acceleration of the current state from the balance of forces

            M_ff a = f_ext,f - C_ff v - f_int,f(u),    f_int = K u in the linear mode,

        and stores the load it belongs to.
        """
        if not self.nonlinear:
            f_int = self.K @ self.u_full
        elif self._has_history:
            self.domain.set_time_step(0.0)  # the stress now, not relaxed by another step
            f_int = self.domain.assemble_internal_force_vector()
            self.domain.revert_state()
            self.domain.set_time_step(self.dt)
        else:
            f_int = self.domain.assemble_internal_force_vector()
        self._acceleration_load = self.f_ext_base + self.f_ext_dynamic
        r = (self._acceleration_load - f_int)[self.free_dofs] - self.C_ff @ self.v_f
        # factorize, not solve: it avoids PARDISO for small models, whose threads would
        # stay busy for a while afterwards and slow the following steps down
        self.a_f = self._linear_solver.factorize(self.M_ff).solve(r)
        self.a_full[self.free_dofs] = self.a_f
        self.domain.update_state(a=self.a_full)

    def _update_harmonic_forces(self) -> None:
        """Sets the excited DOFs to A sin(2 pi f t + phi) at the current time."""
        for src in self._harmonic_sources:
            angle = 2.0 * np.pi * src["freq_hz"] * self.current_time + src["phase"]
            self.f_ext_dynamic[src["dofs"]] = src["amplitude"] * np.sin(angle)

    def step(self) -> None:
        """
        Advances the physical simulation by one fixed time increment (dt) using
        the pre-factorized Generalized-alpha effective dynamic solver.

        In the nonlinear mode a step whose correction would invert an element or make
        the balance of forces worse is handled by ``_recover_step``; if that fails too, by ``_reject_step``.
        A load that is not finite raises ``numpy.linalg.LinAlgError`` and leaves the state unchanged.
        """
        t0 = time.perf_counter()

        self._update_harmonic_forces()
        if not np.all(np.isfinite(self.f_ext_base + self.f_ext_dynamic)):
            raise np.linalg.LinAlgError("The external load contains NaN or infinite values; the step was not started.")
        if self.step_count == 0 and not np.array_equal(self.f_ext_base + self.f_ext_dynamic, self._acceleration_load):
            # A load set after the start acts from t = 0, like one given to the constructor
            self._update_acceleration()

        # Total external load on free DOFs
        f_ext_f = (self.f_ext_base + self.f_ext_dynamic)[self.free_dofs]

        if not self.nonlinear:
            self._accept_step(self._solve_linear_step(f_ext_f), self.dt)
        else:
            u_next = self._solve_nonlinear_step(f_ext_f)
            if u_next is not None:
                self._accept_step(u_next, self.dt)
            else:
                remaining = self._recover_step(f_ext_f)
                if remaining > 0.0:
                    self._reject_step(remaining)
                else:
                    self.recovered_steps += 1

        # Increment simulation time and telemetry
        self.current_time += self.dt
        self.step_count += 1
        self.total_wall_time += time.perf_counter() - t0

    def _solve_linear_step(self, f_ext_f: np.ndarray) -> np.ndarray:
        """End displacement of a linear step: K_eff u_{n+1} = f_eff, by back-substitution with the factorized K_eff."""
        # Constant supports: their elastic coupling is the load -K_fp u_p
        f_eff = (
            f_ext_f
            - self._f_prescribed
            - self.alpha_f * (self.K_ff @ self.u_f)
            + self.M_ff
            @ (
                (1.0 - self.alpha_m) * (self._a0 * self.u_f + self._a2 * self.v_f + self._a3 * self.a_f)
                - self.alpha_m * self.a_f
            )
            + self.C_ff
            @ (
                (1.0 - self.alpha_f) * (self._a1 * self.u_f + self._a4 * self.v_f + self._a5 * self.a_f)
                - self.alpha_f * self.v_f
            )
        )
        return self._factorization.solve(f_eff)

    def _compute_residual(
        self, u_next: np.ndarray, f_ext_f: np.ndarray, constants: tuple[float, float, float, float, float, float]
    ) -> tuple[np.ndarray, float]:
        """
        Residual of the generalized-alpha balance for the end displacement u_next, and its force scale.

            R = f_ext,f - M_ff a_mid - C_ff v_mid - f_int,f(u_mid)

        Leaves the domain at the midpoint. Raises ValueError if an element is inverted there.
        """
        a0, a1, a2, a3, a4, a5 = constants
        a_next = a0 * (u_next - self.u_f) - a2 * self.v_f - a3 * self.a_f
        v_next = a1 * (u_next - self.u_f) - a4 * self.v_f - a5 * self.a_f
        u_mid_f = (1.0 - self.alpha_f) * u_next + self.alpha_f * self.u_f
        v_mid_f = (1.0 - self.alpha_f) * v_next + self.alpha_f * self.v_f
        a_mid_f = (1.0 - self.alpha_m) * a_next + self.alpha_m * self.a_f

        self.u_full[self.free_dofs] = u_mid_f
        self.v_full[self.free_dofs] = v_mid_f
        self.a_full[self.free_dofs] = a_mid_f
        self.domain.update_state(u=self.u_full, v=self.v_full, a=self.a_full)
        f_int_f = self.domain.assemble_internal_force_vector()[self.free_dofs]
        self._f_int_mid = f_int_f
        f_inertia, f_damping = self.M_ff @ a_mid_f, self.C_ff @ v_mid_f
        residual = f_ext_f - f_inertia - f_damping - f_int_f
        return residual, self._compute_force_scale(f_ext_f, f_int_f, f_inertia, f_damping)

    def _solve_tangent(
        self, residual: np.ndarray, constants: tuple[float, float, float, float, float, float]
    ) -> np.ndarray:
        """Newton correction with the tangent stiffness of the current domain state (the midpoint)."""
        K_tan = self.domain.assemble_tangent_stiffness_matrix()
        K_eff = (
            (1.0 - self.alpha_f) * K_tan[self.free_dofs, :][:, self.free_dofs]
            + (1.0 - self.alpha_m) * constants[0] * self.M_ff
            + (1.0 - self.alpha_f) * constants[1] * self.C_ff
        ).tocsc()
        return self._linear_solver.solve(K_eff, residual)

    def _is_converged_at_roundoff(
        self,
        residual: np.ndarray,
        du: np.ndarray,
        u_next: np.ndarray,
        constants: tuple[float, float, float, float, float, float],
    ) -> bool:
        """True if the residual is roundoff and the remaining correction du is negligible."""
        roundoff = self._compute_dynamic_roundoff(
            self._K_abs,
            self._M_abs,
            self._C_abs,
            self.u_full,
            self._x_max,
            self.u_f,
            self.v_f,
            self.a_f,
            constants,
        )
        step_motion = float(np.max(np.abs(u_next - self.u_f), initial=0.0))
        return float(np.linalg.norm(residual)) <= roundoff and self._is_negligible_motion(
            du, self._x_max, self.nr_tol * step_motion
        )

    def _compute_end_force(self, u_next: np.ndarray) -> np.ndarray | None:
        """Internal force on the free DOFs at the end displacement u_next; None if an element is inverted there."""
        self.u_full[self.free_dofs] = u_next
        self.domain.update_state(u=self.u_full)
        try:
            return self.domain.assemble_internal_force_vector()[self.free_dofs]
        except ValueError:
            return None

    def _solve_nonlinear_step(self, f_ext_f: np.ndarray) -> np.ndarray | None:
        """
        End displacement after at most ``nr_max_iter`` Newton corrections; None if the step needs recovery.

        With few iterations (real-time use) a residual may remain. The step needs
        recovery if a correction cannot be solved or inverts an element, or if the residual after the last
        correction is larger than at the start of the step (the correction made the
        balance worse than no motion at all). That last residual is estimated without
        another assembly, with f_int(u_mid) ~ (1 - alpha_f) f_int(u_{n+1}) + alpha_f f_int(u_n)
        from the forces already computed. A material with history relaxes over
        (1 - alpha_f) dt up to the midpoint of the balance.
        """
        constants = (self._a0, self._a1, self._a2, self._a3, self._a4, self._a5)
        if self._has_history:
            self.domain.set_time_step((1.0 - self.alpha_f) * self.dt)
        u_next = self.u_f.copy()
        residual_start: np.ndarray | None = None
        for _ in range(self.nr_max_iter):
            try:
                residual, force_scale = self._compute_residual(u_next, f_ext_f, constants)
            except ValueError:
                return None
            if residual_start is None:
                residual_start = residual
                f_int_start = self._f_int_mid  # u_mid = u_n in the first iteration
            if np.linalg.norm(residual) <= self.nr_tol * force_scale:
                return u_next
            try:
                if self.modified_newton:
                    du = self._factorization.solve(residual)
                else:
                    du = self._solve_tangent(residual, constants)
            except np.linalg.LinAlgError:
                return None
            if self._is_converged_at_roundoff(residual, du, u_next, constants):
                return u_next
            u_next = u_next + du
            f_int_end = self._compute_end_force(u_next)
            if f_int_end is None:
                return None
        # R is linear in u_{n+1} apart from f_int
        motion = u_next - self.u_f
        inertia = (1.0 - self.alpha_m) * constants[0] * (self.M_ff @ motion)
        damping = (1.0 - self.alpha_f) * constants[1] * (self.C_ff @ motion)
        residual_end = residual_start - inertia - damping - (1.0 - self.alpha_f) * (f_int_end - f_int_start)
        return u_next if np.linalg.norm(residual_end) <= np.linalg.norm(residual_start) else None

    def _solve_recovery_step(self, f_ext_f: np.ndarray, dt: float, max_iterations: int = 15) -> np.ndarray | None:
        """
        End displacement of an internal step dt by the full Newton method; None if it does not converge.

        A correction is halved until no element is inverted and ||R|| <= (1 - 1e-4 alpha) ||R_old||,
        as in ``NonlinearDynamicAnalysis``, so the residual never grows.
        """
        constants = self._compute_newmark_constants(dt)
        if self._has_history:
            self.domain.set_time_step((1.0 - self.alpha_f) * dt)
        u_next = self.u_f.copy()
        try:
            residual, force_scale = self._compute_residual(u_next, f_ext_f, constants)
            for _ in range(max_iterations):
                norm = float(np.linalg.norm(residual))
                if norm <= self.nr_tol * force_scale:
                    return u_next
                du = self._solve_tangent(residual, constants)
                if not np.all(np.isfinite(du)):
                    return None
                if self._is_converged_at_roundoff(residual, du, u_next, constants):
                    return u_next
                for alpha in 0.5 ** np.arange(16):
                    trial = u_next + alpha * du
                    if self._compute_end_force(trial) is None:
                        continue
                    try:
                        residual, force_scale = self._compute_residual(trial, f_ext_f, constants)
                    except ValueError:
                        continue
                    if np.linalg.norm(residual) <= (1.0 - 1e-4 * alpha) * norm:
                        u_next = trial
                        break
                else:
                    return None
        except (ValueError, RuntimeError):
            return None
        return None

    def _recover_step(self, f_ext_f: np.ndarray, max_halvings: int = 6) -> float:
        """
        Solves the step again with the full Newton method, in internal steps dt/4, dt/8, ..., dt/2^max_halvings.

        It starts with dt/4 because dt does not resolve the motion of such a step: the
        balance at dt can have a solution with a large overshoot. The internal step is
        halved whenever it does not converge. The external load
        is that of the step. Returns the time that could not be solved (0: recovered);
        the state is then the last converged one inside the step.
        """
        units = remaining = 2**max_halvings  # integer time units, so that the internal steps add up to dt
        size = units // 4
        while remaining > 0:
            h = size / units * self.dt
            u_next = self._solve_recovery_step(f_ext_f, h)
            if u_next is not None:
                self._accept_step(u_next, h)
                remaining -= size
            elif size > 1:
                size //= 2
            else:
                break
        return remaining / units * self.dt

    def _reject_step(self, remaining: float) -> None:
        """
        Gives a step up: keeps the displacement for the ``remaining`` time and halves the velocity.

        The motion is then not solved. ``rejected_steps`` counts these steps and the
        first one of a run warns.
        """
        if self.rejected_steps == 0:
            warnings.warn(
                f"Step {self.step_count + 1} rejected (t = {self.current_time + self.dt:.4g} s): it cannot be "
                "solved, also with smaller internal steps, so the displacement is kept. The motion is no longer "
                "reliable; reduce dt or the load. Shown once per run, see rejected_steps.",
                RuntimeWarning,
                stacklevel=3,
            )
        self.rejected_steps += 1
        self.v_f = 0.5 * self.v_f
        self._set_state(remaining)
        self._update_acceleration()

    def _accept_step(self, u_next: np.ndarray, dt: float) -> None:
        """Moves the state to the end of a step dt with the Newmark relations and commits the material history."""
        a0, a1, a2, a3, a4, a5 = self._compute_newmark_constants(dt)
        a_next = a0 * (u_next - self.u_f) - a2 * self.v_f - a3 * self.a_f
        v_next = a1 * (u_next - self.u_f) - a4 * self.v_f - a5 * self.a_f
        self.u_f, self.v_f, self.a_f = u_next, v_next, a_next
        self._set_state(dt)

    def _set_state(self, dt: float) -> None:
        """Writes u_f, v_f, a_f to the domain and commits the material history over the elapsed time dt."""
        self.u_full[self.free_dofs] = self.u_f
        self.v_full[self.free_dofs] = self.v_f
        self.a_full[self.free_dofs] = self.a_f
        self.domain.update_state(u=self.u_full, v=self.v_full, a=self.a_full)
        if self._has_history:
            self.domain.set_time_step(dt)
            try:
                self.domain.assemble_internal_force_vector()
            except ValueError:
                self.domain.revert_state()  # inverted element: keep the last history
        if hasattr(self.domain, "commit_state"):
            self.domain.commit_state()
        if self._has_history:
            self.domain.set_time_step(self.dt)

    def advance_time(self, duration: float) -> int:
        """
        Advances the simulation forward by a given time duration in seconds.

        Parameters:
        -----------
        duration : float
            Total physical duration to advance in seconds.

        Returns:
        --------
        substeps : int
            Number of physics time steps executed.
        """
        if duration <= 0.0:
            return 0
        n_substeps = max(1, int(round(duration / self.dt)))
        for _ in range(n_substeps):
            self.step()
        return n_substeps

    def advance_wall_clock(self, elapsed_real_time: float, max_substeps: int = 50) -> int:
        """
        Synchronizes physics simulation time with elapsed real-world wall-clock time.
        Accumulates elapsed real time and executes as many dt sub-steps as required.

        Parameters:
        -----------
        elapsed_real_time : float
            Elapsed real-world time in seconds since the last frame/call.
        max_substeps : int, default=50
            Maximum sub-steps allowed per call to prevent lag spikes ("spiral of death").

        Returns:
        --------
        substeps_taken : int
            Number of physics sub-steps executed in this synchronization update.
        """
        self._real_time_accumulator += elapsed_real_time
        substeps_taken = 0

        while self._real_time_accumulator >= self.dt and substeps_taken < max_substeps:
            self.step()
            self._real_time_accumulator -= self.dt
            substeps_taken += 1

        # Prevent runaway accumulation if lagging severely
        if self._real_time_accumulator > 2.0 * self.dt:
            self._real_time_accumulator = 0.0

        return substeps_taken

    def apply_perturbation_force(self, node_index: int, force_vector: Sequence[float]) -> None:
        """
        Applies a localized external point force perturbation vector [Fx, Fy, Fz]
        at a specific node.

        Parameters:
        -----------
        node_index : int
            Target node index in the mesh.
        force_vector : sequence of 3 floats
            External force components [Fx, Fy, Fz] in Newtons.
        """
        dofs = np.array([node_index * 3, node_index * 3 + 1, node_index * 3 + 2])
        self.f_ext_dynamic[dofs] += np.asarray(force_vector, dtype=np.float64)

    def apply_perturbation_forces(self, node_indices: Sequence[int], forces: np.ndarray) -> None:
        """
        Applies multiple external point force perturbations simultaneously.

        Parameters:
        -----------
        node_indices : sequence of int
            Target node indices.
        forces : np.ndarray of shape (N, 3)
            Force vectors [Fx, Fy, Fz] for each node.
        """
        forces_arr = np.asarray(forces, dtype=np.float64)
        for idx, node in enumerate(node_indices):
            dofs = np.array([node * 3, node * 3 + 1, node * 3 + 2])
            self.f_ext_dynamic[dofs] += forces_arr[idx]

    def clear_perturbation_forces(self) -> None:
        """Clears all interactive dynamic perturbation forces, resetting them to zero."""
        self.f_ext_dynamic.fill(0.0)

    def set_base_external_force(self, f_ext: np.ndarray) -> None:
        """Updates the permanent base external load vector (e.g., changing gravity or static loads)."""
        self.f_ext_base = np.asarray(f_ext, dtype=np.float64).copy()

    def add_harmonic_excitation(
        self,
        node_index: int,
        component: int,
        amplitude: float,
        frequency_hz: float,
        phase: float = 0.0,
    ) -> None:
        """
        Adds a continuous sinusoidal harmonic force excitation F(t) = A * sin(2*pi*f*t + phi)
        to a specific degree of freedom.

        Parameters:
        -----------
        node_index : int
            Node index where the excitation is applied.
        component : int
            DOF direction (0=X, 1=Y, 2=Z).
        amplitude : float
            Force amplitude in Newtons.
        frequency_hz : float
            Oscillation frequency in Hertz.
        phase : float, default=0.0
            Phase angle in radians.
        """
        dof = node_index * 3 + component
        self._harmonic_sources.append(
            {
                "dofs": dof,
                "amplitude": float(amplitude),
                "freq_hz": float(frequency_hz),
                "phase": float(phase),
            }
        )

    def clear_harmonic_excitations(self) -> None:
        """Removes all continuous harmonic excitation sources."""
        self._harmonic_sources.clear()

    def find_closest_node(self, point: Sequence[float], deformed: bool = True) -> int:
        """
        Finds the mesh node index closest to the given 3D coordinates.

        Parameters:
        -----------
        point : sequence of 3 floats
            3D Cartesian coordinates [x, y, z].
        deformed : bool, default=True
            If True, searches current deformed spatial coordinates; if False, searches reference coordinates.

        Returns:
        --------
        node_index : int
            Index of the closest node.
        """
        pts = self.deformed_nodes if deformed else self.domain.mesh.nodes
        p = np.asarray(point, dtype=np.float64)
        dist_sq = np.sum((pts - p) ** 2, axis=1)
        return int(np.argmin(dist_sq))

    def update_pyvista_grid(
        self,
        grid: Any,
        plotter: Any | None = None,
        field: str = "Displacement",
        auto_clim: bool = True,
        symmetric_clim: bool = True,
        min_clim: float = 0.5,
    ) -> None:
        """
        Updates an existing PyVista UnstructuredGrid in-place with current deformed coordinates
        and displacement vectors for zero-overhead real-time rendering.
        """
        u = self.displacement
        grid.points = self.deformed_nodes
        grid.point_data["Displacement"] = u

        # Update synthetic component arrays if PyVista created them (e.g. from component=1)
        for comp_idx in range(3):
            comp_key = f"Displacement-{comp_idx}"
            if comp_key in grid.point_data:
                grid.point_data[comp_key] = u[:, comp_idx]

        # Trigger VTK pipeline modification notifications
        point_data = grid.GetPointData()
        if point_data is not None:
            active_scalars = point_data.GetScalars()
            if active_scalars is not None:
                active_scalars.Modified()
            point_data.Modified()

        # Update scalar bar range dynamically if plotter is provided
        if plotter is not None and auto_clim and field in grid.point_data:
            vals = grid.point_data[field]
            if symmetric_clim:
                max_abs = max(float(min_clim), float(np.max(np.abs(vals))))
                clim = [-max_abs, max_abs]
            else:
                val_min = float(np.min(vals))
                val_max = float(np.max(vals))
                if abs(val_max - val_min) < 1e-4:
                    val_min -= 0.5
                    val_max += 0.5
                clim = [val_min, val_max]
            try:
                plotter.update_scalar_bar_range(clim)
            except Exception:
                pass

    @property
    def deformed_nodes(self) -> np.ndarray:
        """Returns the current deformed 3D spatial node coordinates (X + u) of shape (N, 3)."""
        return self.domain.mesh.nodes + self.displacement

    @property
    def displacement(self) -> np.ndarray:
        """Returns the current displacement array of shape (N, 3) in millimeters."""
        return self.u_full.reshape(-1, 3)

    @property
    def velocity(self) -> np.ndarray:
        """Returns the current velocity array of shape (N, 3) in mm/s."""
        return self.v_full.reshape(-1, 3)

    @property
    def acceleration(self) -> np.ndarray:
        """Returns the current acceleration array of shape (N, 3) in mm/s²."""
        return self.a_full.reshape(-1, 3)

    @property
    def kinetic_energy(self) -> float:
        """Returns the instantaneous physical kinetic energy: E_k = 0.5 * v^T * M * v (nJ in mm-g-s units)."""
        return 0.5 * float(self.v_f @ (self.M_ff @ self.v_f))

    @property
    def strain_energy(self) -> float:
        """
        Returns the strain energy of the current state (nJ in mm-g-s units), prescribed displacements included.

        Linear mode: 1/2 u^T K u. Nonlinear mode: ``Domain.compute_strain_energy``;
        without a stored energy function (viscoelastic materials, ``Shell3Corotational``)
        1/2 u^T f_int, which is the energy only for a linear response. 0 for an inverted element.
        """
        if not self.nonlinear:
            return 0.5 * float(self.u_full @ (self.K @ self.u_full))
        try:
            return float(self.domain.compute_strain_energy())
        except NotImplementedError:
            pass
        except ValueError:
            return 0.0
        try:
            if self._has_history:
                self.domain.set_time_step(0.0)  # the stress now, not relaxed by another step
            return 0.5 * float(self.u_full @ self.domain.assemble_internal_force_vector())
        except ValueError:
            return 0.0
        finally:
            if self._has_history:
                self.domain.revert_state()  # reading the energy must not change the trial history
                self.domain.set_time_step(self.dt)

    @property
    def total_energy(self) -> float:
        """Returns the total mechanical energy: E_total = E_k + U (nJ in mm-g-s units)."""
        return self.kinetic_energy + self.strain_energy

    def reset(self) -> None:
        """Resets the simulation to rest at t = 0: u = 0 on the free DOFs, u_p on the prescribed ones, v = 0, a = a0."""
        self.u_f.fill(0.0)
        self.v_f.fill(0.0)

        self.u_full.fill(0.0)
        self.v_full.fill(0.0)
        self.a_full.fill(0.0)

        if len(self.p_dofs) > 0:
            self.u_full[self.p_dofs] = self.u_p
        self.u_full[self.free_dofs] = self.u_f
        self.v_full[self.free_dofs] = self.v_f

        if self._has_history:
            self.domain.reset_state()
        self.current_time = 0.0
        self._update_harmonic_forces()  # the last force of the previous run must not enter a_0
        self._start()
        self.step_count = 0
        self.recovered_steps = 0
        self.rejected_steps = 0
        self.total_wall_time = 0.0
        self._real_time_accumulator = 0.0

    def get_performance_stats(self) -> SimulationStats:
        """
        Calculates and returns performance metrics, speed ratios, and energy levels.
        """
        wall_time = self.total_wall_time
        steps = max(1, self.step_count)
        avg_ms = (wall_time / steps) * 1000.0 if wall_time > 0 else 0.0
        eff_hz = steps / wall_time if wall_time > 0 else 0.0
        speed_ratio = self.current_time / wall_time if wall_time > 0 else 0.0

        return SimulationStats(
            sim_time=self.current_time,
            wall_time=wall_time,
            steps_completed=self.step_count,
            average_step_ms=avg_ms,
            speed_ratio=speed_ratio,
            effective_hz=eff_hz,
            kinetic_energy=self.kinetic_energy,
            strain_energy=self.strain_energy,
            total_energy=self.total_energy,
            recovered_steps=self.recovered_steps,
            rejected_steps=self.rejected_steps,
        )

    def solve(
        self,
        duration: float = 1.0,
        f_ext: np.ndarray | None = None,
    ) -> SimulationStats:
        """
        Executes the dynamic simulation for a prescribed time duration (Analysis interface).

        Parameters:
        -----------
        duration : float, default=1.0
            Total simulation time in seconds to advance.
        f_ext : np.ndarray of shape (n_dofs,), optional
            Optional base external load vector to apply during the run.

        Returns:
        --------
        stats : SimulationStats
            Execution telemetry, speed ratio, and energy metrics.
        """
        if f_ext is not None:
            self.set_base_external_force(f_ext)
        self.advance_time(duration)
        return self.get_performance_stats()
