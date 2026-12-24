from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rich import print

from psierra.analysis.base import Analysis
from psierra.analysis.newton import (
    IncrementalPotential,
    IncrementalPotentialSolver,
    NewtonResult,
    NewtonSettings,
)
from psierra.boundary import (
    DirichletBoundaryCondition,
    DirichletManager,
)
from psierra.domain.base import Domain
from psierra.exchange.writer import SimulationWriter
from psierra.solver.sparse_linear_solver import DirectSolver, SparseLinearSolver


@dataclass
class NonlinearStaticResult:
    """Container for nonlinear static simulation results."""

    displacement: np.ndarray  # Final displacement vector (n_dofs,)
    reactions: np.ndarray  # Support reaction forces (n_dofs,)
    converged: bool  # Whether the solve succeeded
    steps_completed: int  # Number of successful load steps
    iteration_history: list[int] = field(default_factory=list)  # Newton iterations per step
    time_series_files: list[Path] = field(default_factory=list)  # Exported .vtu file paths
    saved_file: Path | None = None  # Saved primary visualization file (e.g. result.xdmf)
    newton_history: list[NewtonResult] = field(default_factory=list)  # Per-step Newton outcome
    failure_reason: str = ""  # Why the failed step stopped ('' when converged)


class NonlinearStaticAnalysis(Analysis):
    """
    Nonlinear Static Solver: incremental load steps, each solved by minimizing

        Π(u) = Π_int(u) − λ f_extᵀ u + Σ_c E_c(x(u))

    with ``IncrementalPotentialSolver`` (contact contract §3.2): Newton
    directions, candidate update over the step, CCD step bound, Armijo
    backtracking on Π (residual backtracking for domains without a strain
    energy), never accepting residual growth. Contacts are
    ``psierra.contact.model`` potentials (``SurfaceContact``,
    ``ObstacleContact``); frictional contacts are solved inside the lagging loop
    of contract §1.6. Prescribed displacements ramp with the load (callable
    constraints supply their own step values) and are reached through
    CCD-limited predictor steps.

    Convergence per step: ‖R_free‖ ≤ nr_tol · max(‖f_ext‖, ‖f_int‖, ‖f_c‖) and,
    with contact, ‖Δu‖_∞ ≤ nr_displacement_tol · h̄. A failed step restores the
    last accepted (u, v, a); reactions use that accepted load factor. An
    evaluation error (e.g. inverted element) at a state the solver must accept
    is re-raised after the restore.

    See docs/06_solvers_and_analysis_pipelines.md and Bathe, Finite Element
    Procedures, ch. 6 and §8.4; Li et al. (2020), Incremental Potential Contact, §5.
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
            | Callable[[int, int], DirichletManager | list[DirichletBoundaryCondition]]
        ),
        f_ext: np.ndarray | None = None,
        contact: object | Sequence[object] | None = None,
        n_steps: int = 10,
        nr_iterations: int = 25,
        nr_tol: float = 1e-4,
        include_stresses: bool = False,
        smooth_to_nodes: bool = False,
        save_directory: Path | str | None = None,
        output_name: str = "result",
        format: str = "xdmf",
        save_interval: int = 1,
        save_history: bool = True,
        factor: float = 0.0,
        verbose: bool = True,
        writer: SimulationWriter | None = None,
        initial_step: int = 0,
        initial_time: float = 0.0,
        *,
        nr_displacement_tol: float = 1e-6,
        friction_lag_tol: float = 1e-3,
        friction_lag_iterations: int = 5,
    ) -> NonlinearStaticResult:
        """
        Solves the nonlinear equilibrium equation incrementally.

        Parameters:
        -----------
        dirichlet : DirichletManager, list of DirichletBoundaryCondition, or callable (step, n_steps) -> DirichletManager
            Essential boundary conditions. Can be a static constraint manager or a step-dependent callable.
        f_ext : np.ndarray of shape (n_dofs,), optional
            Total external load vector to be reached at lambda = 1.0. Defaults to zero vector for displacement control.
        contact : ContactPotential or Sequence, optional
            ``SurfaceContact`` / ``ObstacleContact`` objects (default: ``domain.contacts`` if present).
        n_steps : int, default=10
            Number of incremental load steps.
        nr_iterations : int, default=25
            Maximum Newton iterations per load step (per friction lagging pass).
        nr_tol : float, default=1e-4
            tol_r: ||R_free|| <= tol_r * max(||f_ext||, ||f_int||, ||f_c||).
        include_stresses, smooth_to_nodes, save_directory, output_name, format,
        save_interval, save_history, factor, verbose, writer, initial_step, initial_time :
            Output controls (unchanged).
        nr_displacement_tol : float, default=1e-6, keyword-only
            tol_u: with contact also ||du||_inf <= tol_u * h̄ (h̄: contact mean edge length).
        friction_lag_tol : float, default=1e-3, keyword-only
            Relative change of the lagged normal contact force ending the lagging loop.
        friction_lag_iterations : int, default=5, keyword-only
            Maximum Newton solves of the lagging loop per step.

        Returns:
        --------
        result : NonlinearStaticResult
        """
        self._validate_count("n_steps", n_steps)
        self._validate_count("nr_iterations", nr_iterations)
        self._validate_count("friction_lag_iterations", friction_lag_iterations)
        self._validate_scalar("nr_displacement_tol", nr_displacement_tol)
        self._validate_scalar("friction_lag_tol", friction_lag_tol)
        self._validate_count("save_interval", save_interval)
        record_history = bool(save_history)
        stride = save_interval
        self._validate_scalar("nr_tol", nr_tol)
        if f_ext is None:
            f_ext = np.zeros(self.domain.n_dofs, dtype=np.float64)
        f_ext = np.asarray(f_ext, dtype=np.float64)
        if f_ext.shape != (self.domain.n_dofs,) or not np.all(np.isfinite(f_ext)):
            raise ValueError("f_ext must be a finite vector of shape (n_dofs,)")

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

        # Initialize DirichletManager
        if callable(dirichlet):
            initial_manager = dirichlet(1, n_steps)
            if isinstance(initial_manager, list):
                mgr = DirichletManager(self.domain.n_dofs)
                for c in initial_manager:
                    mgr.add_constraint(c)
                initial_manager = mgr
            manager = initial_manager
        elif isinstance(dirichlet, list):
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
        if record_history:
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

            # Save Step 0 (Initial state at lambda = 0.0) only when recording history
            if writer is not None and initial_step == 0:
                writer.add_timestep(time=initial_time, domain=self.domain, step_index=0)

        u_current = self.domain.u.copy()
        iteration_history: list[int] = []
        exported_files: list[Path] = []

        if verbose:
            print("[bold cyan]Nonlinear Static Analysis (Incremental Newton-Raphson)[/bold cyan]")
            print(
                f"Total DOFs: {len(u_current)} | Free DOFs: {len(free_dofs)} | Load Steps: {n_steps} | Max Iter/Step: {nr_iterations} | Tol: {nr_tol:.1e}\n"
            )

        newton_history: list[NewtonResult] = []
        # Internal force of the last accepted step. Evaluating it again after commit_state
        # would start another step of a history-dependent material.
        f_int: np.ndarray | None = None
        for step in range(1, n_steps + 1):
            load_factor = step / n_steps
            accepted_u = self.domain.u.copy()
            accepted_v = self.domain.v.copy()
            accepted_a = self.domain.a.copy()

            # Update Dirichlet constraints for the current step
            if callable(dirichlet):
                step_manager = dirichlet(step, n_steps)
                if isinstance(step_manager, list):
                    mgr = DirichletManager(self.domain.n_dofs)
                    for c in step_manager:
                        mgr.add_constraint(c)
                    step_manager = mgr
                free_dofs = step_manager.free_dofs
                p_dofs = step_manager.prescribed_dofs
                u_p = step_manager.prescribed_values
                target_p = np.asarray(u_p, dtype=np.float64)
            else:
                target_p = load_factor * np.asarray(u_p, dtype=np.float64)

            if verbose:
                print(
                    f"[bold cyan]--- Step {step:2d}/{n_steps} (Load Factor lambda = {load_factor:.2f}) ---[/bold cyan]"
                )

            for c in contact_list:
                if hasattr(c, "set_time_step"):
                    c.set_time_step(None)  # static friction smoothing ε_u = ρ_f h̄
            potential = IncrementalPotential(self.domain, contact_list, linear_term=load_factor * f_ext)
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
            newton_history.append(result)

            if not result.converged:
                if verbose:
                    print(f"[bold red]✗ Step {step} failed: {result.reason}.[/bold red]")
                u_current = accepted_u
                self.domain.update_state(u=accepted_u, v=accepted_v, a=accepted_a)
                if hasattr(self.domain, "revert_state"):
                    self.domain.revert_state()
                if result.reason.startswith("evaluation failed"):
                    if writer is not None:
                        writer.close()
                    raise ValueError(f"Step {step}: {result.reason}")
                if created_internal_writer and writer is not None:
                    writer.close()
                elif writer is not None and hasattr(writer, "write"):
                    writer.write()
                if f_int is None:  # no accepted step: force of the start state
                    f_int = self.domain.assemble_internal_force_vector()
                    if hasattr(self.domain, "revert_state"):
                        self.domain.revert_state()
                reactions = f_int - ((step - 1) / n_steps) * f_ext + self._contact_gradient(contact_list)
                return NonlinearStaticResult(
                    displacement=u_current,
                    reactions=reactions,
                    converged=False,
                    steps_completed=step - 1,
                    iteration_history=iteration_history,
                    time_series_files=getattr(writer, "exported_files", []) if writer is not None else [],
                    newton_history=newton_history,
                    failure_reason=result.reason,
                )

            u_current = result.u.copy()
            f_int = result.internal_force
            iteration_history.append(result.iterations)
            if hasattr(self.domain, "commit_state"):
                self.domain.commit_state()
            if verbose:
                lag = (
                    f", friction lagging {result.friction_lag_iterations} (change {result.friction_lag_change:.1e}"
                    f"{'' if result.friction_lag_converged else ', NOT converged'})"
                    if result.friction_lag_iterations
                    else ""
                )
                print(
                    f"  [bold green]✓ Step {step} accepted in {result.iterations} Newton iteration(s){lag}.[/bold green]\n"
                )

            # Save frame if history recording requested and matching stride or final step
            step_idx = initial_step + step
            t_current = initial_time + float(load_factor)
            if record_history and writer is not None and (step % stride == 0 or step == n_steps):
                writer.add_timestep(time=t_current, domain=self.domain, step_index=step_idx)

        # Simulation successfully completed all steps
        self.domain.update_state(u=u_current)
        if f_int is None:  # n_steps = 0
            f_int = self.domain.assemble_internal_force_vector()
        reactions = f_int - f_ext + self._contact_gradient(contact_list)

        # Finalize writer output
        if not record_history:
            # Default static solve: save converged static equilibrium state directly (matching LinearStaticAnalysis)
            if save_dir is not None and writer is None:
                save_dir.mkdir(parents=True, exist_ok=True)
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
                writer.add_timestep(time=0.0, domain=self.domain, step_index=0)
                if created_internal_writer:
                    writer.close()
                elif hasattr(writer, "write"):
                    writer.write()
                exported_files = getattr(writer, "exported_files", [])
            else:
                exported_files = []
        else:
            if writer is not None:
                if created_internal_writer:
                    writer.close()
                elif hasattr(writer, "write"):
                    writer.write()
                exported_files = getattr(writer, "exported_files", [])
            else:
                exported_files = []

        saved_file = exported_files[0] if exported_files else None

        if verbose:
            print(
                f"[bold green]✓ Nonlinear Static Analysis converged successfully ({n_steps}/{n_steps} steps).[/bold green]\n"
            )

        return NonlinearStaticResult(
            displacement=u_current,
            reactions=reactions,
            converged=True,
            steps_completed=n_steps,
            iteration_history=iteration_history,
            time_series_files=exported_files,
            saved_file=saved_file,
            newton_history=newton_history,
        )

    def _contact_gradient(self, contacts: list[object]) -> np.ndarray:
        """Σ_c ∇E_c at the current domain state (reaction bookkeeping: R = f_int − f_ext + ∇E_c)."""
        g = np.zeros(self.domain.n_dofs, dtype=np.float64)
        x = np.asarray(self.domain.current_nodes, dtype=np.float64)
        for c in contacts:
            c.update_candidates(x)
            g += c.compute_gradient(x)
        return g
