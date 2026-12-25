"""
Hyper-Reduced Static Solver.

HyperReducedStaticSolver: dense r x r Newton-Raphson static equilibrium in generalized coordinates u_r in R^r.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as spla

from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.hyperreduction.elements import compute_reference_force


class HyperReducedStaticSolver:
    """
    Hyper-reduced nonlinear static equilibrium solver using dense Newton-Raphson on R^r.

    Solves:
        f_r_int(u_r) - f_r_ext = 0

    Because the system is reduced to r dimensions (r << n) and evaluated on a sparse
    cubature sub-mesh of elements (|RID| << N_e), each iteration takes < 0.05 ms,
    converging in 2-5 iterations without assembling full-order sparse matrices.

    The increments ramp the load and the prescribed displacements together, as in
    ``NonlinearStaticAnalysis``. An increment that does not reach the tolerance is still accepted for
    materials without history, but ``last_converged`` is False then.

    Materials with history (viscoelastic): every increment advances the history by the time step that is
    set on the model (``model.set_time_step``; without one the response is instantaneous) and commits it.
    An increment that does not converge raises RuntimeError. After any error ``u_r`` and the prescribed
    factor are those of the last converged increment.
    """

    def __init__(
        self,
        model: HyperReducedECSWModel | Any,
        max_iter: int = 25,
        tol: float = 1e-6,
        contact: Any = None,
    ) -> None:
        """
        Parameters:
        -----------
        model : HyperReducedECSWModel or HyperReducedDEIMModel or Any
            Hyper-reduced continuum model.
        max_iter : int, default=25
            Maximum Newton-Raphson iterations per load step.
        tol : float, default=1e-6
            Relative residual convergence tolerance ||r_r|| / max(||f_r_ext||, prescribed force, 1), see ``compute_reference_force``.
        contact : ReducedObstacleContact or Sequence, optional
            Active contact operators enforcing non-penetration constraints.
        """
        self.model = model
        self.r = model.n_modes
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        if contact is None:
            self.contacts = []
        elif isinstance(contact, (list, tuple)):
            self.contacts = list(contact)
        else:
            self.contacts = [contact]

        # State in reduced coordinates
        self.u_r = np.zeros(self.r, dtype=np.float64)
        self._has_history = getattr(model, "has_material_history", False)
        self.last_converged = True  # False if an increment of the last solve did not reach the tolerance

    def solve(
        self,
        f_ext_r: np.ndarray | None = None,
        n_increments: int = 1,
        verbose: bool = False,
    ) -> np.ndarray:
        """
        Solves for the static equilibrium displacement u_r in R^r.

        Parameters:
        -----------
        f_ext_r : np.ndarray of shape (r,), optional
            Target external load vector in reduced coordinates. If None, uses model.f_r_base.
        n_increments : int, default=1
            Number of load increments to step through for high geometric non-linearity.
        verbose : bool, default=False
            Print iteration residuals.

        Returns:
        --------
        u_r : np.ndarray of shape (r,)
            Equilibrium reduced displacement coordinates.
        """
        f_target = np.asarray(f_ext_r, dtype=np.float64).ravel() if f_ext_r is not None else self.model.f_r_base
        if f_target.size != self.r:
            raise ValueError(f"Target load size ({f_target.size}) must match reduced dimension ({self.r}).")

        n_inc = max(1, int(n_increments))
        self.last_converged = True

        for inc in range(1, n_inc + 1):
            factor = float(inc) / float(n_inc)
            f_inc = factor * f_target
            u_r_prev, factor_prev = self.u_r.copy(), getattr(self.model, "prescribed_factor", 1.0)
            self.model.prescribed_factor = factor
            try:
                converged = self._iterate(f_inc, f"{inc}/{n_inc}", verbose)
                if self._has_history and not converged:
                    raise RuntimeError(f"Increment {inc}/{n_inc} did not converge within {self.max_iter} iterations.")
            except Exception:
                self.last_converged = False
                self.u_r[:] = u_r_prev
                self.model.prescribed_factor = factor_prev
                if self._has_history:
                    self.model.revert_state()
                raise
            self.last_converged &= converged
            if self._has_history:
                self.model.commit_state()

        return self.u_r

    def _iterate(self, f_inc: np.ndarray, label: str, verbose: bool) -> bool:
        """Newton iterations on ``u_r`` at the load f_inc; returns whether the tolerance was reached."""
        f_ref_norm = compute_reference_force(self.model, f_inc)
        for it in range(1, self.max_iter + 1):
            f_r_int, K_r_t = self.model.compute_forces_and_stiffness(self.u_r)

            f_r_c = np.zeros(self.r, dtype=np.float64)
            K_r_c = np.zeros((self.r, self.r), dtype=np.float64)
            for c in self.contacts:
                fc, kc = c.compute_reduced_forces_and_stiffness(self.u_r)
                f_r_c += fc
                K_r_c += kc

            residual = f_r_int - f_inc - f_r_c
            res_norm = float(np.linalg.norm(residual))
            rel_res = res_norm / f_ref_norm

            if verbose:
                print(f"  [Increment {label} | Iter {it:2d}] ||r_r|| = {res_norm:.3e} | Rel = {rel_res:.3e}")

            if rel_res <= self.tol:
                return True

            K_total = K_r_t + K_r_c
            # Dense r x r linear solve: K_total * delta_u_r = -residual
            try:
                delta_u_r = spla.solve(K_total, -residual, assume_a="sym")
            except Exception:
                delta_u_r = spla.solve(K_total, -residual)

            self.u_r += delta_u_r

        if verbose:
            print(f"  ⚠️ Warning: Increment {label} reached max iterations ({self.max_iter}).")
        return False

    def reconstruct_displacement(self) -> np.ndarray:
        """Reconstructs full volumetric 3D displacement u in R^n_dofs."""
        return self.model.reconstruct_displacement(self.u_r)

    def reconstruct_surface_displacement(self) -> np.ndarray:
        """Reconstructs 3D boundary surface mesh displacement (N_surf, 3)."""
        return self.model.reconstruct_surface_displacement(self.u_r)
