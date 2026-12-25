from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rich import print

from psierra.analysis.base import Analysis
from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.boundary import (
    DirichletBoundaryCondition,
    DirichletManager,
)
from psierra.domain.base import Domain
from psierra.exchange.writer import SimulationWriter
from psierra.solver.sparse_linear_solver import DirectSolver, SparseLinearSolver


@dataclass
class QuasiStaticResult:
    """Container for nonlinear quasi-static simulation results."""

    displacement: np.ndarray  # Final displacement vector (n_dofs,)
    reactions: np.ndarray  # Support reaction forces (n_dofs,)
    converged: bool  # Whether the solve succeeded
    steps_completed: int  # Number of successful time steps
    time_history: list[float] = field(default_factory=list)  # Physical time history
    displacement_history: list[np.ndarray] = field(default_factory=list)  # Displacements per step
    iteration_history: list[int] = field(default_factory=list)  # Iterations per step
    time_series_files: list[Path] = field(default_factory=list)  # Exported files
    saved_file: Path | None = None  # Saved master visualization file (e.g. result.xdmf)
    failure_reason: str = ""  # Why the last failed step stopped ('' when converged)
    wall_time: float = 0.0


class QuasiStaticAnalysis(Analysis):
    """
    Nonlinear Quasi-Static Analysis Solver with Physical Time Marching and Rate-Dependent Continua.

    Solves the incremental mechanical equilibrium equations over physical time t in [0, T]
    without inertia:
        R(u_{n+1}) = f_ext(t_{n+1}) + f_contact(u_{n+1}) - f_int(u_{n+1}, Q_{n+1}(dt)) = 0

    Governing Principles:
    ---------------------
    - Physical Time Evolution: Steps through physical time increments dt = t_{n+1} - t_n,
      enabling time-dependent viscoelastic relaxation, creep, and rate-dependent dissipation.
    - Transactional Material History: Calls domain.set_time_step(dt), domain.commit_state()
      upon convergence, and domain.revert_state() upon cutback or Newton rejection.
    - Adaptive Time Stepping: Optional automatic cutback (dt <- dt * gamma_cut) if Newton-Raphson
      stalls or diverges, restoring the accepted history state and resuming smoothly.
    - Contact Mechanics: optional contact potentials (``SurfaceContact`` /
      ``ObstacleContact``); each step minimizes Π = Π_int − f_extᵀu + Σ E_c with
      ``IncrementalPotentialSolver`` (energy line search, CCD-limited step).
    - Visualization: Directly streams time snapshots to SimulationWriter (XDMF/PVD) with
      exact physical timestamps.
    """

    def __init__(
        self,
        domain: Domain,
        linear_solver: SparseLinearSolver | None = None,
    ) -> None:
        self.domain = domain
        self.linear_solver = linear_solver if linear_solver is not None else DirectSolver()

    def solve(
        self,
        dirichlet: (
            DirichletManager
            | list[DirichletBoundaryCondition]
            | Callable[[int, float, float], DirichletManager | list[DirichletBoundaryCondition]]
        ),
        f_ext: np.ndarray | Callable[[float], np.ndarray] | None = None,
        total_time: float = 1.0,
        dt: float = 0.05,
        time_steps: np.ndarray | Sequence[float] | None = None,
        load_schedule: Callable[[float], float] | None = None,
        contact: object | Sequence[object] | None = None,
        nr_iterations: int = 25,
        nr_tol: float = 1e-4,
        adaptive_stepping: bool = False,
        dt_min: float = 1e-5,
        dt_max: float | None = None,
        gamma_cut: float = 0.5,
        gamma_grow: float = 1.2,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        save_directory: Path | str | None = None,
        output_name: str = "result",
        format: str = "xdmf",
        save_interval: int = 1,
        save_history: bool = True,
        verbose: bool = True,
        writer: SimulationWriter | None = None,
        initial_time: float = 0.0,
        *,
        nr_displacement_tol: float = 1e-6,
        friction_lag_tol: float = 1e-3,
        friction_lag_iterations: int = 5,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> QuasiStaticResult:
        """
        Solves the nonlinear quasi-static problem across physical time.

        Parameters:
        -----------
        dirichlet : DirichletManager, list of DirichletBoundaryCondition, or callable (step, t, dt)
            Essential boundary conditions.
        f_ext : np.ndarray or callable (t) -> np.ndarray, optional
            External load vector or time-dependent callable.
        total_time : float, default=1.0
            Simulated duration in seconds (> 0), counted from ``initial_time``.
        dt : float, default=0.05
            Default physical time increment in seconds (> 0). Without adaptive stepping,
            total_time / dt is rounded to a whole number of steps.
        time_steps : Sequence of float, optional
            Explicit list of time steps dt to execute sequentially; replaces total_time and dt.
        load_schedule : callable (t) -> float, optional
            Scalar load multiplier function applied to static f_ext.
        contact : ContactPotential or Sequence, optional
            ``SurfaceContact`` / ``ObstacleContact`` objects; each step minimizes
            Π = Π_int − f_extᵀu + Σ E_c with ``IncrementalPotentialSolver`` (contract §3.2;
            residual backtracking for materials without a strain energy, e.g. viscoelastic).
        nr_iterations : int, default=25
            Maximum Newton-Raphson iterations per step.
        nr_tol : float, default=1e-4
            tol_r: ||R_free|| <= tol_r * max(||f_ext||, ||f_int||, ||f_c||).
        adaptive_stepping : bool, default=False
            Cut the time step when Newton fails, and grow it after easy steps. The run ends
            exactly at initial_time + total_time (or + the sum of ``time_steps``): the last
            step is shortened, and steps are added after a cutback. After an easy step the next
            one is gamma_grow times the last one, also if ``time_steps`` lists another value.
        dt_min : float, default=1e-5
            Minimum allowable time step under adaptive cutback.
        dt_max : float, optional
            Maximum allowable time step under adaptive growth.
        save_directory : Path or str, optional
            Output folder for visualization collections.
        format : {'xdmf', 'pvd'}, default='xdmf'
        save_interval : int, default=1
        save_history : bool, default=True
        verbose : bool, default=True
        writer : SimulationWriter, optional
        initial_time : float, default=0.0
            Time at the start, e.g. of a restart; loads and constraints get absolute times.
        nr_displacement_tol : float, default=1e-6
            With contact also ||du||_inf <= tol * h̄.
        friction_lag_tol, friction_lag_iterations :
            Friction lagging loop per step (contract §1.6).
        callback : callable (step, t, u) -> None, optional

        Returns:
        --------
        QuasiStaticResult
        """
        t0_wall = time.perf_counter()

        # Time step list
        if not np.all(np.isfinite([initial_time, total_time, dt, *(time_steps if time_steps is not None else ())])):
            raise ValueError("initial_time, total_time, dt and time_steps must be finite.")
        if time_steps is not None:
            target_dts = [float(s) for s in time_steps]
        elif dt > 0.0 and total_time > 0.0:
            target_dts = [float(dt)] * max(1, int(round(total_time / dt)))
        else:
            raise ValueError(f"total_time and dt must be positive, got {total_time} and {dt}.")
        if not target_dts or min(target_dts) <= 0.0:
            raise ValueError(f"time_steps must hold at least one step and only positive steps, got {target_dts}.")
        total_duration = float(sum(target_dts)) if time_steps is not None else float(total_time)
        t_end = float(initial_time) + total_duration
        # Round-off of the summed steps: it grows with the size of t and the number of steps
        time_tolerance = 1e-9 * min(target_dts) + len(target_dts) * float(np.spacing(abs(t_end)))

        # 1. Contact potentials and Newton solver
        if contact is None:
            contact_list: list[object] = []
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
        failure_reason = ""

        # 2. Dirichlet setup
        p_dofs = np.array([], dtype=np.int64)
        u_p = np.array([], dtype=np.float64)
        if not callable(dirichlet):
            if isinstance(dirichlet, list):
                mgr = DirichletManager(self.domain.n_dofs)
                for c in dirichlet:
                    mgr.add_constraint(c)
                dirichlet = mgr
            free_dofs = dirichlet.free_dofs
            p_dofs = dirichlet.prescribed_dofs
            u_p = dirichlet.prescribed_values
        else:
            free_dofs = np.arange(self.domain.n_dofs, dtype=np.int64)

        # 3. Base External Load vector
        if f_ext is None:
            f_ext_base = np.zeros(self.domain.n_dofs, dtype=np.float64)
        elif not callable(f_ext):
            f_ext_base = np.asarray(f_ext, dtype=np.float64).ravel()
            if len(f_ext_base) != self.domain.n_dofs:
                raise ValueError(f"External load length ({len(f_ext_base)}) must match DOFs ({self.domain.n_dofs})")
        else:
            f_ext_base = np.zeros(self.domain.n_dofs, dtype=np.float64)

        def load_at(t: float) -> np.ndarray:
            """External load vector at time t."""
            if callable(f_ext):
                return f_ext(t)
            if load_schedule is not None:
                return float(load_schedule(t)) * f_ext_base
            return f_ext_base.copy()

        # 4. Simulation Writer Initialization
        created_internal_writer = False
        save_dir = Path(save_directory) if save_directory is not None else None
        if save_history and save_dir is not None:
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

            if writer is not None:
                writer.add_timestep(time=initial_time, domain=self.domain, step_index=0)

        max_dt_allowed = float(dt_max) if dt_max is not None else 2.0 * float(dt)

        # Working state
        u_current = self.domain.u.copy()
        current_time = float(initial_time)
        steps_completed = 0
        iteration_history: list[int] = []
        time_history: list[float] = [current_time]
        displacement_history: list[np.ndarray] = [u_current.copy()]

        if verbose:
            print("[bold cyan]Quasi-Static Analysis (Rate-Dependent Equilibrium)[/bold cyan]")
            print(
                f"Total DOFs: {len(u_current)} | Free DOFs: {len(free_dofs)} | "
                f"Total Time: {total_duration:.3f} s | Planned Steps: {len(target_dts)} | Tol: {nr_tol:.1e}\n"
            )

        step_idx = 0
        all_converged = True
        f_int_accepted: np.ndarray | None = None  # internal force and load of the last accepted step
        f_ext_accepted: np.ndarray | None = None

        dt_next = target_dts[0]
        while current_time < t_end - time_tolerance if adaptive_stepping else step_idx < len(target_dts):
            dt_step = dt_next
            if adaptive_stepping and current_time + dt_step > t_end - time_tolerance:
                dt_step = t_end - current_time
            step_converged = False

            while not step_converged:
                t_target = current_time + dt_step

                # Set material time step
                if hasattr(self.domain, "set_time_step"):
                    self.domain.set_time_step(dt_step)

                accepted_u = self.domain.u.copy()
                accepted_v = self.domain.v.copy()
                accepted_a = self.domain.a.copy()

                # Update Dirichlet constraints
                if callable(dirichlet):
                    step_manager = dirichlet(steps_completed + 1, t_target, dt_step)
                    if isinstance(step_manager, list):
                        mgr = DirichletManager(self.domain.n_dofs)
                        for c in step_manager:
                            mgr.add_constraint(c)
                        step_manager = mgr
                    free_dofs = step_manager.free_dofs
                    p_dofs = step_manager.prescribed_dofs
                    u_p = step_manager.prescribed_values
                    target_p = np.asarray(u_p, dtype=np.float64)
                elif load_schedule is not None:
                    target_p = float(load_schedule(t_target)) * np.asarray(u_p, dtype=np.float64)
                else:
                    target_p = np.asarray(u_p, dtype=np.float64)

                # Compute external load for this step
                f_step = load_at(t_target)

                if verbose:
                    print(
                        f"[bold cyan]--- Step {steps_completed + 1} (t = {t_target:.4f} s, dt = {dt_step:.4e} s) ---[/bold cyan]"
                    )

                for c in contact_list:
                    if hasattr(c, "set_time_step"):
                        c.set_time_step(None)  # static friction smoothing ε_u = ρ_f h̄
                potential = IncrementalPotential(self.domain, contact_list, linear_term=f_step)
                result = newton.solve_lagged(
                    potential,
                    u_current,
                    free_dofs,
                    p_dofs,
                    target_p,
                    u_start=accepted_u,
                    lag_tolerance=friction_lag_tol,
                    max_lag_iterations=friction_lag_iterations,
                    verbose=verbose,
                )
                total_nr_iters = result.iterations
                if result.converged:
                    u_current = result.u.copy()
                    f_int_accepted, f_ext_accepted = result.internal_force, f_step
                    iteration_history.append(total_nr_iters)
                    if hasattr(self.domain, "commit_state"):
                        self.domain.commit_state()
                    step_converged = True
                    if verbose:
                        print(f"  [bold green]✓ Step accepted (t = {t_target:.4f} s).[/bold green]\n")
                else:
                    failure_reason = result.reason

                if step_converged:
                    current_time = t_target
                    steps_completed += 1
                    time_history.append(current_time)
                    displacement_history.append(u_current.copy())

                    if callback is not None:
                        callback(steps_completed, current_time, u_current)

                    if writer is not None and (steps_completed % save_interval == 0):
                        writer.add_timestep(
                            time=current_time,
                            domain=self.domain,
                            step_index=steps_completed,
                        )

                    # Next step: growth under adaptive stepping, else the planned one
                    step_idx += 1
                    if adaptive_stepping and total_nr_iters <= 4:
                        dt_next = min(max_dt_allowed, dt_step * gamma_grow)
                    elif step_idx < len(target_dts):
                        dt_next = target_dts[step_idx]
                else:
                    # Step failed: cutback or terminate
                    if hasattr(self.domain, "revert_state"):
                        self.domain.revert_state()
                    self.domain.update_state(u=accepted_u, v=accepted_v, a=accepted_a)
                    u_current = accepted_u.copy()

                    if adaptive_stepping and (dt_step * gamma_cut >= dt_min):
                        dt_step *= gamma_cut
                        if verbose:
                            print(
                                f"  [bold yellow]⚠️ Newton stall. Cutting time step to dt = {dt_step:.4e} s and retrying...[/bold yellow]"
                            )
                    else:
                        if verbose:
                            print(f"[bold red]✗ Step failed at t = {current_time:.4f} s: {failure_reason}.[/bold red]")
                        all_converged = False
                        break

            if not all_converged:
                break

        # Reactions of the last accepted step, with the force of its Newton solve: evaluating
        # it again after commit_state would start another step of a history-dependent material.
        self.domain.update_state(u=u_current)
        if f_int_accepted is None:  # no accepted step: force and load of the start state
            if self.domain.has_material_history:
                self.domain.set_time_step(0.0)  # no relaxation since the last commit
            f_int_accepted, f_ext_accepted = self.domain.assemble_internal_force_vector(), load_at(current_time)
            if self.domain.has_material_history:
                self.domain.revert_state()
                self.domain.set_time_step(dt_step)
        x_final = np.asarray(self.domain.current_nodes, dtype=np.float64)
        contact_gradient = np.zeros(self.domain.n_dofs, dtype=np.float64)
        for c in contact_list:
            c.update_candidates(x_final)
            contact_gradient += c.compute_gradient(x_final)
        reactions = f_int_accepted + contact_gradient - f_ext_accepted

        saved_file = None
        exported_files: list[Path] = []
        if writer is not None:
            if created_internal_writer:
                writer.close()
            saved_file = getattr(writer, "output_path", None)
            exported_files = list(getattr(writer, "exported_files", []))

        t_wall_total = time.perf_counter() - t0_wall

        return QuasiStaticResult(
            displacement=u_current,
            reactions=reactions,
            converged=all_converged,
            steps_completed=steps_completed,
            time_history=time_history,
            displacement_history=displacement_history,
            iteration_history=iteration_history,
            time_series_files=exported_files,
            saved_file=saved_file,
            failure_reason=failure_reason,
            wall_time=t_wall_total,
        )
