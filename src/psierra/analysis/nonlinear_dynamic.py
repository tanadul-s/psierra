from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as spsp
from rich import print

from psierra.analysis.adaptive_time_step import AdaptiveTimeStepController
from psierra.analysis.base import Analysis
from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.boundary.dirichlet import DirichletConstraint, DirichletManager
from psierra.damping.rayleigh import RayleighDamping
from psierra.domain.base import Domain
from psierra.exchange.writer import SimulationWriter
from psierra.solver.base import SparseLinearSolver
from psierra.solver.sparse_linear_solver import DirectSolver


@dataclass
class NonlinearDynamicResult:
    """Container for nonlinear dynamic time-history results."""

    time: np.ndarray  # Time points array (n_steps + 1,)
    converged: bool  # True if all time steps converged
    steps_completed: int  # Number of successfully converged steps
    iteration_history: list[int] = field(default_factory=list)  # NR iterations per step
    time_series_files: list[Path] = field(default_factory=list)  # Exported .vtu file paths
    steady_state_converged: bool = False  # True if early equilibrium stopping occurred
    steady_state_step: int | None = None  # Step index where steady state was reached
    friction_lag_history: list[int] = field(default_factory=list)  # lagging solves per step (contact)
    cutbacks_history: list[int] = field(default_factory=list)  # Number of cutbacks per step
    time_step_history: list[float] = field(default_factory=list)  # Time step dt per step


class NonlinearDynamicAnalysis(Analysis):
    """
    Implicit Nonlinear Dynamic Solver using the Generalized-alpha method (Chung & Hulbert, 1993)
    coupled with inner Newton-Raphson iterations and backtracking line search.
    Solves M * a + C * v + F_int(u) = F_ext(t) for finite deformations with controllable numerical damping.

    The Generalized-alpha scheme unifies Newmark-beta, HHT-alpha, and Bossak-alpha.
    It is second-order accurate O(dt^2) for smooth dynamics and unconditionally
    stable for linear systems, controlled by rho_infinity in [0.0, 1.0].

    Without contact: Newton trials use residual Armijo backtracking,
    ||R(alpha)|| <= (1 - 1e-4 alpha) ||R(0)||, at most 16 trials, alpha halved on
    rejection (residual growth is never accepted). Internal force, inertia and
    damping use the generalized midpoint; both the midpoint and the physical
    endpoint must admit constitutive evaluation.

    With contact (``psierra.contact.model`` potentials): each step minimizes the
    backward Euler incremental potential with ``IncrementalPotentialSolver``
    (contract §3.2–§3.3: candidate update over the step, CCD step bound, Armijo
    on the potential, friction lagging). Backward Euler never adds energy but is
    dissipative; see ``solve(contact=...)``.

    Materials with history (viscoelastic), without contact: the midpoint lies at
    t_n + (1 - alpha_f) dt, so its internal force advances the material history by
    (1 - alpha_f) dt from the state committed at t_n. After convergence the force is
    evaluated once more at u_{n+1} with the full dt, and that history is committed.
    The stress reported at t_{n+1} is then second-order accurate, like u. A strain
    present at the start acts instantaneously, and Rayleigh damping uses the
    instantaneous stiffness. With contact
    the balance is at t_{n+1} (backward Euler) and the Newton state is committed directly.

    Failure restores the last accepted (u, v, a); only accepted endpoints are exported.
    Displacements have length units, velocities length/time, accelerations
    length/time^2, and residuals force units. Sparse effective tangents combine
    the material/contact tangent with constant reduced mass and damping.
    See docs/06_solvers_and_analysis_pipelines.md; Bathe, Finite Element
    Procedures, chs. 6 and 9; Chung & Hulbert (1993).
    """

    def __init__(
        self,
        domain: Domain,
        damping: RayleighDamping | None = None,
        linear_solver: SparseLinearSolver | None = None,
        spectral_radius: float = 0.8,
    ) -> None:
        """
        Parameters:
        -----------
        domain : Domain
            Physical continuum or coupled body.
        damping : RayleighDamping, optional
            Rayleigh damping model (defaults to undamped C = 0).
        linear_solver : SparseLinearSolver, optional
            Direct or iterative sparse solver for K_eff * du = r_eff (defaults to DirectSolver).
        spectral_radius : float, default=0.8
            High-frequency spectral radius rho_infinity in [0.0, 1.0] controlling algorithmic damping.
            - rho_inf = 1.0: Undamped Newmark-beta / Midpoint Rule (alpha_m = 0.5, alpha_f = 0.5,
              gamma = 0.5, beta = 0.25). No algorithmic high-frequency damping.
              Conserves mechanical energy for undamped linear oscillations;
              nonlinear hyperelastic energy conservation is not guaranteed.
            - rho_inf = 0.8: (Default & Recommended) Optimal high-frequency dissipation for general
              structural dynamics. Selectively suppresses spurious high-frequency spatial mesh noise
              (omega_h ~ c / h_elem) while preserving physical low-frequency structural modes.
            - rho_inf = 0.5: Moderate high-frequency dissipation (equivalent to HHT-alpha with
              alpha_f = 1/3, alpha_m = 0). Ideal for stiff structures with rapid transient shocks.
            - rho_inf = 0.0: Asymptotic annihilation / maximal dissipation (alpha_m = -1.0, alpha_f = 0.0,
              gamma = 1.5, beta = 1.0). Spectral amplification approaches zero in the high-frequency limit.
              Provides strong damping of high-frequency oscillations.
        """
        if not (0.0 <= spectral_radius <= 1.0):
            raise ValueError(f"spectral_radius must be in [0.0, 1.0], got {spectral_radius}")

        self.domain = domain
        self.damping = damping if damping is not None else RayleighDamping(0.0, 0.0)
        self.linear_solver = linear_solver if linear_solver is not None else DirectSolver()
        self.spectral_radius = float(spectral_radius)

        # Generalized-alpha algorithmic constants (Chung & Hulbert, 1993)
        rho = self.spectral_radius
        self.alpha_m = (2.0 * rho - 1.0) / (rho + 1.0)
        self.alpha_f = rho / (rho + 1.0)
        self.gamma = 0.5 - self.alpha_m + self.alpha_f
        self.beta = 0.25 * (1.0 - self.alpha_m + self.alpha_f) ** 2

    def solve(
        self,
        dirichlet: DirichletManager | list[DirichletConstraint],
        f_ext: np.ndarray,
        dt: float,
        n_steps: int,
        contact: object | Sequence[object] | None = None,
        nr_iterations: int = 15,
        nr_tol: float = 1e-4,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        save_directory: Path | str | None = None,
        output_name: str = "result",
        format: str = "xdmf",
        save_interval: int = 1,
        factor: float = 0.0,
        steady_state_tol: float | None = None,
        kinetic_energy_tol: float | None = None,
        consecutive_hold_steps: int = 3,
        verbose: bool = True,
        writer: SimulationWriter | None = None,
        initial_step: int = 0,
        initial_time: float = 0.0,
        *,
        adaptive: bool = False,
        time_step_controller: AdaptiveTimeStepController | None = None,
        total_time: float | None = None,
        nr_displacement_tol: float = 1e-6,
        friction_lag_tol: float = 1e-3,
        friction_lag_iterations: int = 5,
    ) -> NonlinearDynamicResult:
        """
        Executes the nonlinear dynamic time-stepping integration.

        Parameters:
        -----------
        dirichlet : DirichletManager or list of DirichletConstraint
            Essential boundary conditions.
        f_ext : np.ndarray of shape (n_dofs,)
            Total external load vector (gravity body forces, boundary loads).
        dt : float
            Time increment in seconds (or initial time step when adaptive=True).
        n_steps : int
            Number of time steps (determines nominal total duration n_steps * dt if total_time is None).
        contact : ContactPotential or Sequence, optional
            ``SurfaceContact`` / ``ObstacleContact`` objects (default: ``domain.contacts`` if present).
            With contact each step minimizes the backward Euler incremental
            potential (contract §3.3; as in IPC): unconditionally stable and never
            adds energy, but numerically dissipative (impacts lose energy; the
            loss shrinks with dt). ``spectral_radius`` is not used then.
            Newmark β = 1/4 was rejected because it gains energy at stiff
            impacts (trapezoidal-rule instability; 14-970 % drift measured in a
            drop test). Energy-consistent schemes (Laursen-Love velocity update,
            discrete-gradient barrier) are open research. Without contact the
            generalized-α scheme is used.
        nr_iterations : int, default=15
            Maximum Newton-Raphson iterations per time step.
        nr_tol : float, default=1e-4
            Relative dynamic residual tolerance ||R_eff|| / F_ref for Newton-Raphson equilibrium.
            Without contact F_ref = ||F_ext,f||, or without external load the largest of
            ||F_int,f||, ||M a|| and ||C v|| on the free DOFs. A residual at roundoff level
            (``Analysis._compute_dynamic_roundoff``) also counts as converged if the remaining
            correction is below nr_tol times the motion of the step, or not resolvable. With contact see ``newton.py``, step 5.
        include_stresses : bool, default=False
            If True, calculates von Mises & principal stresses at each saved step.
        smooth_to_nodes : bool, default=False
            If True, smooths element stresses to mesh nodes.
        save_directory : Path or str, optional
            Directory to stream Paraview (.vtu) snapshots and master .pvd collection.
        output_name : str, default="result"
            Master filename prefix for exported .pvd collection (result.pvd).
        save_interval : int, default=1
            Number of steps between saved step_*.vtu frame files.
        steady_state_tol : float, optional
            Relative static residual tolerance ||F_ext + F_contact - F_int||
            on free DOFs, normalized by ||F_ext,f||, or without external load by the
            largest ||F_int,f|| or ||F_contact,f|| reached so far (``Analysis._compute_static_imbalance``). Contact is evaluated without velocity damping.
            When specified, stops the dynamic solver early once equilibrium is reached.
            If None (default), steady-state checking is ignored.
        kinetic_energy_tol : float, optional
            Relative kinetic energy decay ratio E_k / max(E_k). If provided with
            steady_state_tol, both criteria must be satisfied simultaneously.
        consecutive_hold_steps : int, default=3
            Number of consecutive steps that steady-state criteria must hold before stopping.
        verbose : bool, default=True
            Print time step progress and Newton-Raphson residual history.
        adaptive : bool, default=False, keyword-only
            Enable Pillar 1 temporal regularization: automatic time substepping and cutback
            upon line search stalls, contact non-convergence, or divergence.
        time_step_controller : AdaptiveTimeStepController, optional, keyword-only
            Custom adaptive time step controller instance. If provided, adaptive is set to True.
        total_time : float, optional, keyword-only
            Total simulation time horizon in seconds. If None, defaults to n_steps * dt.
        nr_displacement_tol : float, default=1e-6, keyword-only
            Contact only: also ||du||_inf <= tol * h̄ (h̄: contact mean edge length).
        friction_lag_tol, friction_lag_iterations : keyword-only
            Friction lagging loop per step (contract §1.6).

        Returns:
        --------
        result : NonlinearDynamicResult
        """
        self._validate_dynamic_controls(
            dt,
            n_steps,
            save_interval,
            steady_state_tol,
            kinetic_energy_tol,
            consecutive_hold_steps,
        )
        self._validate_count("nr_iterations", nr_iterations)
        self._validate_scalar("nr_displacement_tol", nr_displacement_tol)
        self._validate_scalar("friction_lag_tol", friction_lag_tol)
        self._validate_count("friction_lag_iterations", friction_lag_iterations)
        self._validate_scalar("nr_tol", nr_tol)
        f_ext = np.asarray(f_ext, dtype=np.float64)
        if f_ext.shape != (self.domain.n_dofs,) or not np.all(np.isfinite(f_ext)):
            raise ValueError("f_ext must be a finite vector of shape (n_dofs,)")

        # Ensure DirichletManager
        if isinstance(dirichlet, list):
            manager = DirichletManager(self.domain.n_dofs)
            for c in dirichlet:
                manager.add_constraint(c)
        else:
            manager = dirichlet

        free_dofs = manager.free_dofs
        p_dofs = manager.prescribed_dofs
        u_p = manager.prescribed_values

        if len(free_dofs) == 0:
            raise ValueError("All degrees of freedom are constrained. Nothing to solve.")

        save_dir = Path(save_directory) if save_directory is not None else None
        created_internal_writer = False
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            if writer is None:
                target_filename = (
                    output_name
                    if Path(output_name).suffix in (".pvd", ".xdmf", ".h5", ".vtu")
                    else f"{output_name}.{format}"
                )
                writer = SimulationWriter(
                    output_path=save_dir / target_filename,
                    mesh=getattr(self.domain, "mesh", None),
                    format=format,  # type: ignore[arg-type]
                    store_checkpoints=False,
                )
                created_internal_writer = True

        hold_counter = 0
        steady_state_converged = False
        steady_state_step: int | None = None
        max_kinetic_energy = 0.0

        if contact is None:
            contact_list = list(getattr(self.domain, "contacts", []))
        elif isinstance(contact, Sequence):
            contact_list = list(contact)
        else:
            contact_list = [contact]
        newton = IncrementalPotentialSolver(
            self.linear_solver,
            NewtonSettings(
                max_iterations=nr_iterations,
                residual_tolerance=nr_tol,
                displacement_tolerance=nr_displacement_tol,
            ),
        )
        # With contact the steps are backward Euler (contract §3.3, decision D2 revised
        # 2026-11-29); the generalized-alpha constants below are then only used for
        # the initial acceleration, which backward Euler does not need.
        gamma, beta, alpha_m, alpha_f = self.gamma, self.beta, self.alpha_m, self.alpha_f

        # 1. Integration constants (generalized-alpha, or Newmark with contact)
        a0 = 1.0 / (beta * dt**2)
        a1 = gamma / (beta * dt)
        a2 = 1.0 / (beta * dt)
        a3 = 1.0 / (2.0 * beta) - 1.0
        a4 = gamma / beta - 1.0
        a5 = dt * 0.5 * (gamma / beta - 2.0)

        # Apply constant supports before any state-dependent force evaluation.
        # Preserve free initial displacement/velocity; supports have v_p=a_p=0.
        u_full = self.domain.u.copy()
        v_full = self.domain.v.copy()
        a_full = self.domain.a.copy()
        u_full[p_dofs] = u_p
        v_full[p_dofs] = 0.0
        a_full[p_dofs] = 0.0
        self.domain.update_state(u=u_full, v=v_full, a=a_full)

        # 2. Assemble Constant Mass Matrix M and Initial Damping Matrix C
        M = self.domain.assemble_mass_matrix()
        has_history = self.domain.has_material_history
        if has_history:
            # dt = 0: K0 (Rayleigh damping) and the initial force use the instantaneous moduli
            self.domain.set_time_step(0.0)
        K0 = self.domain.assemble_stiffness_matrix()
        C = self.damping.assemble_damping_matrix(M, K0)

        # Partition mass and damping to free DOFs
        M_ff = M[free_dofs, :][:, free_dofs]
        C_ff = C[free_dofs, :][:, free_dofs]
        f_ext_f = f_ext[free_dofs]

        # Magnitudes for the roundoff floor of the residual (generalized-alpha steps)
        K_abs, M_abs, C_abs = abs(K0[free_dofs, :]), abs(M_ff), abs(C_ff)
        x_max = float(np.max(np.abs(self.domain.current_nodes), initial=0.0))

        # 3. Initialize Kinematic Vectors on Free DOFs
        u_f = self.domain.u[free_dofs].copy()
        v_f = self.domain.v[free_dofs].copy()

        # Initial acceleration: M_ff * a0_f = F_ext_f + F_c0 - C_ff * v_f - F_int_0
        f_int0 = self.domain.assemble_internal_force_vector()
        if has_history:
            # A strain not yet in the history acts at once at the start time (no change on a restart)
            self.domain.commit_state()
            self.domain.set_time_step(dt)
        f_c0 = -self._contact_gradient(contact_list)
        # Largest static force so far: scale of the steady-state test without external load
        peak_static_force = max(float(np.linalg.norm(f_int0[free_dofs])), float(np.linalg.norm(f_c0[free_dofs])))
        # If resuming from checkpoint (initial_step > 0) with active acceleration,
        # preserve it; otherwise evaluate initial acceleration from dynamic equilibrium:
        if initial_step > 0 and np.any(self.domain.a[free_dofs] != 0.0):
            a_f = self.domain.a[free_dofs].copy()
        else:
            r0 = f_ext_f + f_c0[free_dofs] - C_ff @ v_f - f_int0[free_dofs]
            a_f = self.linear_solver.solve(M_ff.tocsc(), r0)
            a_full[free_dofs] = a_f
            self.domain.update_state(u=u_full, v=v_full, a=a_full)

        # 4. Prepare Time Loop Tracking
        if n_steps == 0:
            if writer is not None and initial_step == 0:
                writer.add_timestep(
                    time=initial_time,
                    domain=self.domain,
                    velocity=self.domain.v,
                    acceleration=self.domain.a,
                    step_index=0,
                )
            if writer is not None:
                if created_internal_writer:
                    writer.close()
                elif hasattr(writer, "write"):
                    writer.write()
                exported_files = getattr(writer, "exported_files", [])
            else:
                exported_files = []
            return NonlinearDynamicResult(
                time=np.array([initial_time]),
                converged=True,
                steps_completed=0,
                iteration_history=[],
                friction_lag_history=[],
                time_series_files=exported_files,
                cutbacks_history=[],
                time_step_history=[],
            )

        if time_step_controller is not None:
            controller = time_step_controller
            is_adaptive = True
        elif adaptive:
            controller = AdaptiveTimeStepController(
                dt_min=dt * 1e-4,
                dt_max=dt,
            )
            is_adaptive = True
        else:
            controller = None
            is_adaptive = False

        if controller is not None:
            controller.initialize(dt)

        t_end = initial_time + (total_time if total_time is not None else n_steps * dt)

        def compute_integration_constants(h: float) -> tuple[float, float, float, float, float, float]:
            _a0 = 1.0 / (beta * h**2)
            _a1 = gamma / (beta * h)
            _a2 = 1.0 / (beta * h)
            _a3 = 1.0 / (2.0 * beta) - 1.0
            _a4 = gamma / beta - 1.0
            _a5 = h * 0.5 * (gamma / beta - 2.0)
            return _a0, _a1, _a2, _a3, _a4, _a5

        time_points: list[float] = [initial_time]
        exported_files: list[Path] = []
        iteration_history: list[int] = []
        friction_lag_history: list[int] = []
        cutbacks_history: list[int] = []
        time_step_history: list[float] = []

        # Save Initial Step 0
        if writer is not None and initial_step == 0:
            writer.add_timestep(
                time=initial_time,
                domain=self.domain,
                velocity=self.domain.v,
                acceleration=self.domain.a,
                step_index=0,
            )

        if verbose:
            mode_desc = "Adaptive Substepping" if is_adaptive else "Fixed Increments"
            print(
                f"[bold cyan]Nonlinear Dynamic Analysis ("
                f"{'backward Euler incremental potential with contact' if contact_list else 'Implicit Generalized-alpha'}"
                f" — {mode_desc})[/bold cyan]"
            )
            print(
                f"Total DOFs: {self.domain.n_dofs} | Free DOFs: {len(free_dofs)} | "
                f"Steps: {n_steps} (T_end = {t_end:.4e} s) | dt = {dt:.4e} s | "
                f"rho_inf = {self.spectral_radius:.2f} | Newton Tol = {nr_tol:.1e}\n"
            )

        if hasattr(self.domain, "set_time_step"):
            self.domain.set_time_step(dt)

        # 5. Dynamic Time Stepping Loop
        t_current = initial_time
        step_idx = initial_step
        step = 0
        current_dt = dt
        max_allowed_steps = controller.max_total_steps if (is_adaptive and controller is not None) else n_steps

        while True:
            if is_adaptive:
                if t_current >= t_end - 1e-12 or step >= max_allowed_steps:
                    break
            else:
                if step >= n_steps:
                    break

            step += 1
            step_idx += 1

            if is_adaptive and controller is not None:
                current_dt = min(controller.current_dt, t_end - t_current)
            else:
                current_dt = dt

            accepted_u = self.domain.u.copy()
            accepted_v = self.domain.v.copy()
            accepted_a = self.domain.a.copy()
            lag_count = 0
            f_int_end: np.ndarray | None = None  # internal force at t_{n+1}, where already known

            # Substep trial loop (handles cutbacks if step fails)
            step_converged = False
            total_iterations = 0

            while True:
                a0, a1, a2, a3, a4, a5 = compute_integration_constants(current_dt)
                if hasattr(self.domain, "set_time_step"):
                    # Time from t_n to the instant of the balance: t_{n+1} with contact, else the midpoint
                    self.domain.set_time_step(current_dt if contact_list else (1.0 - alpha_f) * current_dt)

                u_f_i = u_f.copy()
                step_converged = False
                total_iterations = 0
                trial_aborted = False

                if contact_list:
                    for c in contact_list:
                        if hasattr(c, "set_time_step"):
                            c.set_time_step(current_dt)  # friction ε_u = ε_v Δt
                    # Backward Euler incremental potential (contract §3.3):
                    #   Π_n(u) = 1/(2 dt²) (u − ũ)ᵀ M (u − ũ) + 1/(2 dt) (u − u_n)ᵀ C (u − u_n)
                    #            + Π_int(u) − f_extᵀ u + Σ E_c(x(u)),   ũ = u_n + dt v_n,
                    # whose stationarity is M a_{n+1} + C v_{n+1} + f_int = f_ext + f_c with
                    # v_{n+1} = (u − u_n)/dt, a_{n+1} = (v_{n+1} − v_n)/dt.
                    u_n = accepted_u
                    u_tilde = u_n + current_dt * accepted_v
                    A = (M / current_dt**2 + C / current_dt).tocsr()
                    offset = (M @ u_tilde) / current_dt**2 + (C @ u_n) / current_dt
                    potential = IncrementalPotential(
                        self.domain,
                        contact_list,
                        linear_term=f_ext + offset,
                        quadratic_term=A,
                        reference_force=float(np.linalg.norm(f_ext)),
                        inertia_offset=offset,
                    )
                    newton_result = newton.solve_lagged(
                        potential,
                        accepted_u,
                        free_dofs,
                        p_dofs,
                        np.asarray(u_p, dtype=np.float64),
                        u_start=accepted_u,
                        lag_tolerance=friction_lag_tol,
                        max_lag_iterations=friction_lag_iterations,
                        verbose=verbose and not is_adaptive and n_steps <= 20,
                    )
                    f_int_end = newton_result.internal_force
                    total_iterations = newton_result.iterations
                    lag_count = newton_result.friction_lag_iterations
                    if newton_result.converged:
                        u_f_i = newton_result.u[free_dofs].copy()
                        step_converged = True
                    else:
                        if verbose:
                            print(f"  [bold red]Step {step:4d}: {newton_result.reason}.[/bold red]")
                        trial_aborted = True
                        if newton_result.reason.startswith("evaluation failed") and not (
                            is_adaptive and controller is not None and controller.can_cutback()
                        ):
                            self._restore_state(accepted_u, accepted_v, accepted_a, current_dt)
                            if writer is not None:
                                writer.close()
                            raise ValueError(f"Step {step}: {newton_result.reason}")
                else:
                    for iteration in range(1, nr_iterations + 1):
                        # Kinematic accelerations and velocities at t_{n+1} from Newmark relations
                        a_f_i = a0 * (u_f_i - u_f) - a2 * v_f - a3 * a_f
                        v_f_i = a1 * (u_f_i - u_f) - a4 * v_f - a5 * a_f

                        # Generalized midpoint kinematics for dynamic balance
                        u_mid_f = (1.0 - alpha_f) * u_f_i + alpha_f * u_f
                        v_mid_f = (1.0 - alpha_f) * v_f_i + alpha_f * v_f
                        a_mid_f = (1.0 - alpha_m) * a_f_i + alpha_m * a_f

                        u_full[free_dofs] = u_mid_f
                        v_full[free_dofs] = v_mid_f
                        a_full[free_dofs] = a_mid_f
                        self.domain.update_state(u=u_full, v=v_full, a=a_full)

                        try:
                            f_int = self.domain.assemble_internal_force_vector()
                        except (ValueError, FloatingPointError):
                            if is_adaptive and controller is not None and controller.can_cutback():
                                trial_aborted = True
                                break
                            self._restore_state(accepted_u, accepted_v, accepted_a, current_dt)
                            if writer is not None:
                                writer.close()
                            raise

                        # Dynamic out-of-balance residual: R = F_ext - M*a_mid - C*v_mid - F_int
                        f_inertia, f_damping = M_ff @ a_mid_f, C_ff @ v_mid_f
                        r_eff = f_ext_f - f_inertia - f_damping - f_int[free_dofs]
                        res_norm = float(np.linalg.norm(r_eff))
                        if not np.isfinite(res_norm):
                            trial_aborted = True
                            break
                        force_scale = self._compute_force_scale(f_ext_f, f_int[free_dofs], f_inertia, f_damping)
                        roundoff = self._compute_dynamic_roundoff(
                            K_abs, M_abs, C_abs, u_full, x_max, u_f, v_f, a_f, (a0, a1, a2, a3, a4, a5)
                        )
                        if res_norm <= nr_tol * force_scale:
                            step_converged = True
                            break

                        try:
                            K_tan = self.domain.assemble_tangent_stiffness_matrix()
                        except (ValueError, FloatingPointError):
                            if is_adaptive and controller is not None and controller.can_cutback():
                                trial_aborted = True
                                break
                            self._restore_state(accepted_u, accepted_v, accepted_a, current_dt)
                            if writer is not None:
                                writer.close()
                            raise

                        K_eff = (
                            (1.0 - alpha_f) * K_tan[free_dofs, :][:, free_dofs]
                            + (1.0 - alpha_m) * a0 * M_ff
                            + (1.0 - alpha_f) * a1 * C_ff
                        ).tocsc()
                        try:
                            du_f = self.linear_solver.solve(K_eff, r_eff)
                        except (RuntimeError, np.linalg.LinAlgError):
                            trial_aborted = True
                            break
                        if not np.all(np.isfinite(du_f)):
                            trial_aborted = True
                            break
                        step_motion = float(np.max(np.abs(u_f_i - u_f), initial=0.0))
                        if res_norm <= roundoff and self._is_negligible_motion(du_f, x_max, nr_tol * step_motion):
                            step_converged = True
                            break

                        alpha = self._residual_backtracking(
                            u_f_i,
                            du_f,
                            res_norm,
                            u_f,
                            v_f,
                            a_f,
                            u_full,
                            v_full,
                            a_full,
                            free_dofs,
                            f_ext_f,
                            M_ff,
                            C_ff,
                            (a0, a1, a2, a3, a4, a5),
                            alpha_m,
                            alpha_f,
                        )
                        if alpha is None:
                            if verbose:
                                print(f"  [bold red]Step {step:4d}: residual line search failed.[/bold red]")
                            trial_aborted = True
                            break
                        u_f_i = u_f_i + alpha * du_f
                    total_iterations = iteration - 1

                if step_converged:
                    break

                # Step failed: check if cutback is allowed
                if is_adaptive and controller is not None and controller.can_cutback():
                    self._restore_state(accepted_u, accepted_v, accepted_a, current_dt)

                    old_dt = current_dt
                    current_dt = controller.cutback()
                    current_dt = min(current_dt, t_end - t_current)
                    if verbose:
                        print(
                            f"  [yellow]⚠ Step {step} cutback {controller.cutback_count}/{controller.max_cutbacks}: "
                            f"reducing dt from {old_dt:.4e} s to {current_dt:.4e} s[/yellow]"
                        )
                    continue
                else:
                    break

            if not step_converged:
                self._restore_state(accepted_u, accepted_v, accepted_a, current_dt)
                if created_internal_writer and writer is not None:
                    writer.close()
                elif writer is not None and hasattr(writer, "write"):
                    writer.write()
                if verbose:
                    print(f"[bold red]✗ Step {step} (t={t_current + current_dt:.4f}s) failed to converge.[/bold red]")
                return NonlinearDynamicResult(
                    time=np.array(time_points),
                    converged=False,
                    steps_completed=len(time_points) - 1,
                    iteration_history=iteration_history,
                    friction_lag_history=friction_lag_history,
                    time_series_files=getattr(writer, "exported_files", []) if writer is not None else [],
                    steady_state_converged=False,
                    steady_state_step=None,
                    cutbacks_history=cutbacks_history,
                    time_step_history=time_step_history,
                )

            # Accept converged step: advance to physical endpoint state at t_{n+1}
            if contact_list:
                # backward Euler kinematics
                v_f_next = (u_f_i - u_f) / current_dt
                a_f_next = (v_f_next - v_f) / current_dt
            else:
                a_f_next = a0 * (u_f_i - u_f) - a2 * v_f - a3 * a_f
                v_f_next = a1 * (u_f_i - u_f) - a4 * v_f - a5 * a_f
            a_f = a_f_next
            v_f = v_f_next
            u_f = u_f_i

            u_full[free_dofs] = u_f
            v_full[free_dofs] = v_f
            a_full[free_dofs] = a_f
            self.domain.update_state(u=u_full, v=v_full, a=a_full)

            # Accept converged step: commit the material history at t_{n+1}
            if has_history and not contact_list:
                self.domain.set_time_step(current_dt)
                f_int_end = self.domain.assemble_internal_force_vector()
            if hasattr(self.domain, "commit_state"):
                self.domain.commit_state()

            t_current += current_dt
            time_points.append(t_current)
            iteration_history.append(total_iterations)
            friction_lag_history.append(lag_count)
            cutbacks_history.append(controller.cutback_count if controller is not None else 0)
            time_step_history.append(current_dt)

            if controller is not None:
                controller.record_success(iterations=total_iterations)
                controller.reset_step()

            # Save frame
            saved_current_step = False
            should_save = False
            if is_adaptive:
                should_save = step % save_interval == 0 or t_current >= t_end - 1e-12
            else:
                should_save = step % save_interval == 0 or step == n_steps

            if writer is not None and should_save:
                writer.add_timestep(
                    time=t_current,
                    domain=self.domain,
                    velocity=self.domain.v,
                    acceleration=self.domain.a,
                    step_index=step_idx,
                )
                saved_current_step = True

            if verbose:
                max_d = np.linalg.norm(self.domain.displacement, axis=1).max()
                if is_adaptive:
                    print(
                        f"  Step {step:5d} (t = {t_current:.4f} s / {t_end:.4f} s) | "
                        f"dt = {current_dt:.3e} s | Iter = {iteration_history[-1]:2d} | "
                        f"Max Disp = {max_d:.3f} mm"
                    )
                elif step % max(1, n_steps // 10) == 0 or step == n_steps:
                    print(
                        f"  Step {step:5d}/{n_steps} (t = {t_current:.4f} s) | "
                        f"Iter = {iteration_history[-1]:2d} | Max Disp = {max_d:.3f} mm"
                    )

            # Steady-state equilibrium check (dynamic relaxation / steady state)
            if steady_state_tol is not None:
                # With history, a new evaluation after the commit would start another step
                f_int_static = f_int_end if f_int_end is not None else self.domain.assemble_internal_force_vector()
                f_contact_static = -self._contact_gradient(contact_list)
                r_static = f_ext_f + f_contact_static[free_dofs] - f_int_static[free_dofs]
                peak_static_force = max(
                    peak_static_force,
                    float(np.linalg.norm(f_int_static[free_dofs])),
                    float(np.linalg.norm(f_contact_static[free_dofs])),
                )
                rel_res_static = self._compute_static_imbalance(
                    float(np.linalg.norm(r_static)),
                    float(np.linalg.norm(f_ext_f)),
                    peak_static_force,
                    self._compute_static_roundoff(K_abs, u_full, x_max),
                    v_f * current_dt,
                    x_max,
                )

                ke_current = 0.5 * float(v_f @ (M_ff @ v_f))
                max_kinetic_energy = max(max_kinetic_energy, ke_current)

                is_equilibrated = rel_res_static <= steady_state_tol
                if kinetic_energy_tol is not None:
                    rel_ke = ke_current / max_kinetic_energy if max_kinetic_energy > 1e-14 else 0.0
                    is_equilibrated = is_equilibrated and (rel_ke <= kinetic_energy_tol)

                if is_equilibrated:
                    hold_counter += 1
                else:
                    hold_counter = 0

                if hold_counter >= consecutive_hold_steps:
                    steady_state_converged = True
                    steady_state_step = step

                    # Ensure the final snapshot is saved upon reaching steady state
                    if writer is not None and not saved_current_step:
                        writer.add_timestep(
                            time=t_current,
                            domain=self.domain,
                            velocity=self.domain.v,
                            acceleration=self.domain.a,
                            step_index=step_idx,
                        )

                    if verbose:
                        print(
                            f"\n[bold green]✓ Steady-state static equilibrium reached at step {step} "
                            f"(t = {t_current:.4f} s, Static RelRes = {rel_res_static:.2e})![/bold green]"
                        )
                    break

        # Finalize writer output
        if writer is not None:
            if created_internal_writer:
                writer.close()
            elif hasattr(writer, "write"):
                writer.write()
            exported_files = getattr(writer, "exported_files", [])

        steps_done = steady_state_step if steady_state_converged else (step if is_adaptive else n_steps)
        time_out = np.array(time_points[: steps_done + 1]) if not is_adaptive else np.array(time_points)

        if verbose and not steady_state_converged:
            print(
                f"[bold green]✓ Nonlinear Dynamic Analysis completed successfully ({steps_done} steps).[/bold green]\n"
            )

        return NonlinearDynamicResult(
            time=time_out,
            converged=True,
            steps_completed=steps_done,
            iteration_history=iteration_history,
            friction_lag_history=friction_lag_history,
            time_series_files=exported_files,
            steady_state_converged=steady_state_converged,
            steady_state_step=steady_state_step,
            cutbacks_history=cutbacks_history,
            time_step_history=time_step_history,
        )

    def _contact_gradient(self, contacts: list[object]) -> np.ndarray:
        """Σ_c ∇E_c at the current domain state (candidates rebuilt statically)."""
        g = np.zeros(self.domain.n_dofs, dtype=np.float64)
        if not contacts:
            return g
        x = np.asarray(self.domain.current_nodes, dtype=np.float64)
        for c in contacts:
            c.update_candidates(x)
            g += c.compute_gradient(x)
        return g

    def _restore_state(self, u: np.ndarray, v: np.ndarray, a: np.ndarray, dt: float) -> None:
        """Returns the domain to the last accepted state: u, v, a, the committed history and the step dt."""
        self.domain.update_state(u=u, v=v, a=a)
        if hasattr(self.domain, "revert_state"):
            self.domain.revert_state()
        if hasattr(self.domain, "set_time_step"):
            self.domain.set_time_step(dt)

    def _residual_backtracking(
        self,
        u_f_i: np.ndarray,
        du_f: np.ndarray,
        res_norm: float,
        u_f: np.ndarray,
        v_f: np.ndarray,
        a_f: np.ndarray,
        u_full: np.ndarray,
        v_full: np.ndarray,
        a_full: np.ndarray,
        free_dofs: np.ndarray,
        f_ext_f: np.ndarray,
        M_ff: spsp.spmatrix,
        C_ff: spsp.spmatrix,
        constants: tuple[float, float, float, float, float, float],
        alpha_m: float,
        alpha_f: float,
        armijo: float = 1e-4,
        max_trials: int = 16,
    ) -> float | None:
        """Residual backtracking for the generalized-α step (no contact).

        Accepts the first α ∈ {1, ½, ¼, ...} with ‖R(α)‖ ≤ (1 − c₁ α) ‖R(0)‖
        (c₁ = 10⁻⁴); trial states that cannot be evaluated (element inversion,
        inadmissible material state) count as rejections. Residual growth is
        never accepted. Both the endpoint and the midpoint state must be
        admissible. The domain is left at the midpoint of the accepted trial.
        """
        a0, a1, a2, a3, a4, a5 = constants
        alpha = 1.0
        for _ in range(max_trials):
            u_cand = u_f_i + alpha * du_f
            a_cand = a0 * (u_cand - u_f) - a2 * v_f - a3 * a_f
            v_cand = a1 * (u_cand - u_f) - a4 * v_f - a5 * a_f
            try:
                endpoint = u_full.copy()
                endpoint[free_dofs] = u_cand
                self.domain.update_state(u=endpoint)
                self.domain.assemble_internal_force_vector()
                u_full[free_dofs] = (1.0 - alpha_f) * u_cand + alpha_f * u_f
                v_full[free_dofs] = (1.0 - alpha_f) * v_cand + alpha_f * v_f
                a_full[free_dofs] = (1.0 - alpha_m) * a_cand + alpha_m * a_f
                self.domain.update_state(u=u_full, v=v_full, a=a_full)
                f_int = self.domain.assemble_internal_force_vector()
                r = f_ext_f - M_ff @ a_full[free_dofs] - C_ff @ v_full[free_dofs] - f_int[free_dofs]
                norm = float(np.linalg.norm(r))
                if np.isfinite(norm) and norm <= (1.0 - armijo * alpha) * res_norm:
                    return alpha
            except (ValueError, FloatingPointError):
                pass
            alpha *= 0.5
        return None
