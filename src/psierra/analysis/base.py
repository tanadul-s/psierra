from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import scipy.sparse as spsp


class Analysis(ABC):
    """
    Abstract base class for all physical simulation analyses in psierra.

    Subclasses orchestrate equilibrium equations, load incrementation,
    time integration schemes, and boundary condition enforcement.
    """

    @staticmethod
    def _validate_count(name: str, value: int, minimum: int = 1) -> None:
        """Reject noninteger counts before altering the physical state."""
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value}")

    @staticmethod
    def _validate_scalar(name: str, value: float, allow_zero: bool = False) -> None:
        """Require finite positive numerical controls (optionally including zero)."""
        if not np.isfinite(value) or (value < 0.0 if allow_zero else value <= 0.0):
            relation = ">= 0" if allow_zero else "> 0"
            raise ValueError(f"{name} must be finite and {relation}, got {value}")

    @classmethod
    def _validate_dynamic_controls(
        cls,
        dt: float,
        n_steps: int,
        save_interval: int,
        steady_state_tol: float | None,
        kinetic_energy_tol: float | None,
        consecutive_hold_steps: int,
    ) -> None:
        """Validate time controls; zero steps retain the consistent initial state."""
        cls._validate_scalar("dt", dt)
        cls._validate_count("n_steps", n_steps, minimum=0)
        cls._validate_count("save_interval", save_interval)
        cls._validate_count("consecutive_hold_steps", consecutive_hold_steps)
        for name, value in (
            ("steady_state_tol", steady_state_tol),
            ("kinetic_energy_tol", kinetic_energy_tol),
        ):
            if value is not None:
                cls._validate_scalar(name, value, allow_zero=True)

    @staticmethod
    def _compute_force_scale(load: np.ndarray, *forces: np.ndarray) -> float:
        """Force that a residual is compared with: ‖load‖, or without a load the largest ‖force‖.

        ``load`` is the external load on the free DOFs. A run without one (prescribed
        displacement, initial velocity, release from a deformed state) has no load to
        compare with, so the forces acting in the body set the scale. Pass their free
        rows only: reactions inside a strained, stiff prescribed body never enter the
        residual, and would hide the motion of a soft body next to it.
        """
        load_norm = float(np.linalg.norm(load))
        if load_norm > 0.0:
            return load_norm
        return max((float(np.linalg.norm(f)) for f in forces), default=0.0)

    @staticmethod
    def _is_negligible_motion(motion: np.ndarray, x_max: float, reference: float = 0.0) -> bool:
        """max|motion| ≤ max(10³ eps · x_max, reference): below the resolution of the coordinates, or below ``reference``.

        A residual at roundoff level counts as converged only if the remaining Newton
        correction is negligible too. The roundoff of a force is an upper estimate, and
        a small force can still belong to a large motion (rigid motion of a stiff body,
        bending of a slender one).
        """
        limit = max(1e3 * float(np.finfo(float).eps) * x_max, reference)
        return float(np.max(np.abs(motion), initial=0.0)) <= limit

    @classmethod
    def _compute_static_imbalance(
        cls,
        residual: float,
        load: float,
        peak_force: float,
        roundoff: float,
        step_motion: np.ndarray,
        x_max: float,
    ) -> float:
        """Relative static residual of the steady-state test.

        ``residual`` / ``load``, or without an external load ``residual`` / ``peak_force``
        (the largest static force reached so far). Without a load a residual at roundoff
        level is equilibrium (0) if the body moves by a negligible ``step_motion`` = v dt,
        and no equilibrium (inf) otherwise, e.g. in free flight.
        """
        if load > 0.0:
            return residual / load
        if residual <= roundoff:
            return 0.0 if cls._is_negligible_motion(step_motion, x_max) else float("inf")
        return residual / peak_force

    @staticmethod
    def _compute_static_roundoff(K_abs: spsp.spmatrix, u: np.ndarray, x_max: float) -> float:
        """Roundoff of the internal force on the free DOFs: eps ‖ |K| (10³ |u| + x_max) ‖ (``newton.py``, step 5)."""
        return float(np.finfo(float).eps * np.linalg.norm(K_abs @ (1e3 * np.abs(u) + x_max)))

    @staticmethod
    def _compute_dynamic_roundoff(
        K_abs: spsp.spmatrix,
        M_abs: spsp.spmatrix,
        C_abs: spsp.spmatrix,
        u: np.ndarray,
        x_max: float,
        u_f: np.ndarray,
        v_f: np.ndarray,
        a_f: np.ndarray,
        constants: tuple[float, float, float, float, float, float],
    ) -> float:
        """Size below which the residual of an implicit dynamic step is roundoff.

            eps ‖ |K| (10³ |u| + x_max) + 10³ |M| (a₀|u_f| + a₂|v_f| + a₃|a_f|)
                                       + 10³ |C| (a₁|u_f| + a₄|v_f| + a₅|a_f|) ‖

        The terms are the magnitudes that are added and cancel in the balance of
        forces: f_int with the nodal positions rounded (as in ``newton.py``, step 5),
        and the acceleration and velocity from the Newmark relations.

        Args:
            K_abs: |K| rows of the free DOFs (n_free, n_dofs).
            M_abs, C_abs: |M_ff|, |C_ff| (n_free, n_free).
            u: displacement (n_dofs,).
            x_max: largest nodal coordinate magnitude.
            u_f, v_f, a_f: free-DOF state at the start of the step (n_free,).
            constants: Newmark constants (a₀, …, a₅).
        """
        a0, a1, a2, a3, a4, a5 = np.abs(constants)
        u_abs, v_abs, a_abs = np.abs(u_f), np.abs(v_f), np.abs(a_f)
        size = K_abs @ (1e3 * np.abs(u) + x_max)
        size = size + 1e3 * (M_abs @ (a0 * u_abs + a2 * v_abs + a3 * a_abs))
        size = size + 1e3 * (C_abs @ (a1 * u_abs + a4 * v_abs + a5 * a_abs))
        return float(np.finfo(float).eps * np.linalg.norm(size))

    @abstractmethod
    def solve(self, *args: Any, **kwargs: Any) -> Any:
        """Executes the simulation analysis procedure."""
        raise NotImplementedError("Subclasses must implement solve.")
