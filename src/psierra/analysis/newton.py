"""Newton solver for incremental potentials with contact (contact contract §3.2).

Every implicit analysis minimizes one incremental potential per step

    Π(u) = Π_int(u) + ½ uᵀ A u − ℓᵀ u + Σ_c E_c(x(u))                    [F·L]

    Π_int   strain energy of the domain (``Domain.compute_strain_energy``)
    A       constant symmetric matrix: 0 in statics; M/Δt² + C/Δt in
            backward Euler dynamics (inertia and Rayleigh damping)
    ℓ       constant load vector: f_ext in statics; f_ext + A ũ (+ damping
            terms) in dynamics
    E_c     contact potentials (``psierra.contact.model.ContactPotential``)
    x(u)    current nodal coordinates

with gradient g = f_int + A u − ℓ + Σ ∇E_c (the negative residual) and
Hessian K = K_int + A + Σ ∇²E_c.

Per iteration:

1. Assemble g, K. The direction d solves K_ff d_f = −g_f − K_fp d_p, where
   d_p = u_p^target − u_p is the prescribed increment still to be applied.
   Newton matrix (contract §3.2, decision 2026-12-07): with contact, K is
   first assembled with the **exact** contact Hessian ∇²E_c, as K_int already
   is. If that solve fails or gives no descent direction (g_fᵀd_f ≥ 0), K is
   reassembled with the PSD-projected contact Hessian (per-point projection,
   contract §1.3a caveat iv) and solved with the regularization below.
   Predictor iterations (d_p ≠ 0) use the projected matrix directly. Reason:
   near d̂ the barrier term b′∇²s (b′ < 0) makes E_c concave in some
   directions; the projection then replaces negative curvature by positive
   curvature and the step is too short (measured on example 0801, deformable
   floor: dᵀK d 5.95× the finite-difference curvature, linear convergence at
   rate 0.83, step 12 failed; with the exact matrix 50/50 steps, ≤ 9
   iterations per step). The exact direction is accepted only if its full
   CCD-limited step α₀ passes the acceptance test of step 4 (no
   backtracking); otherwise the iteration is redone from the same u with the
   projected matrix (a simple trust test: a rejected full step means the
   exact quadratic model is poor here, e.g. at exact feature ties where the
   exact Hessian is wrong laterally, contract §5 Phase 4 note (b)). Only
   descent along d is checked, not positive definiteness of K_ff, as for
   K_int without contact.
2. ``contact.update_candidates(x, dx)`` with dx the nodal motion of d, so the
   candidate set covers every trial state.
3. α₀ = min(1, min_c ``compute_max_step(x, dx)``) (continuous collision
   detection: no candidate pair can intersect on [0, α₀]).
4. If d_p ≠ 0 (predictor: constraints not yet met) the step α₀ is taken.
   Otherwise backtracking from α₀ (factor ½) until the Armijo condition
   Π(u + α d) ≤ Π(u) + c₁ α gᵀd holds (c₁ = 10⁻⁴). Close to the solution the
   decrease of Π (~ ½ |gᵀd|) is smaller than the roundoff of Π, and the Armijo
   test would reject good Newton steps at random. So when a trial fails it, the
   roundoff of Π is measured (``IncrementalPotential.measure_energy_roundoff``);
   if the energy change is not larger than that, the energy cannot decide and
   the trial is accepted only if ‖g_f(u + α d)‖ ≤ (1 − c₁ α) ‖g_f(u)‖. Domains without a strain energy use residual backtracking,
   ‖g_f(u + α d)‖ ≤ (1 − c₁ α) ‖g_f(u)‖, which never accepts residual growth.

   Documented exception to project rule 5 (user decision 2026-11-29, to be
   revisited in a later development loop): with an energy the acceptance test
   is the Armijo decrease of Π alone, as in IPC, so an accepted step may raise
   ‖g_f‖ while Π decreases (measured by the tests: up to 1.13× for a block
   starting outside the contact zone, 1.89× in a drop test). Π is the merit
   function being minimized and its decrease is guaranteed; the residual is
   not monotone in Newton's method for nonconvex Π.
5. Convergence: d_p = 0, ‖g_f‖ ≤ tol_r · max(‖f_ext‖, ‖f_int‖, ‖f_c‖, ‖A u − A ũ‖)
   (norms over all DOFs, so reactions set the scale in displacement control;
   the first-iteration residual is included so an unloaded problem converges
   by relative reduction), and ‖d‖_∞ ≤ tol_u · h (h: smallest contact mean edge
   length, or ``length_scale``). A residual below the roundoff level
   eps · ‖(|K| (10³ |u| + max|x|))_free‖ also counts, if the remaining correction
   is negligible: ‖d‖_∞ ≤ max(tol_r ‖u‖_∞, 10³ eps · max|x|). The second condition
   is needed because the level is an upper estimate, and a small force can still
   bend a slender body or move a loose one.

If the projected K_ff d is not a descent direction (gᵀd ≥ 0, possible when K_int is
indefinite), or K_ff is singular (e.g. a body that is pushed towards an obstacle but
does not touch it yet), K_ff is regularized by τ I with τ increased by 10× up to
five times; if that fails the solve fails (the analysis cuts back or reports).

References: Li et al. (2020), *Incremental Potential Contact*, §5 (barrier-aware
projected Newton with CCD line search); Nocedal & Wright, *Numerical
Optimization*, §3.1 (Armijo backtracking); Bathe, *Finite Element Procedures*,
§8.4 (Newton–Raphson with line search).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as spsp

from psierra.domain.base import Domain
from psierra.solver.sparse_linear_solver import DirectSolver, SparseLinearSolver


@dataclass(frozen=True)
class NewtonSettings:
    """Tolerances and line-search constants of ``IncrementalPotentialSolver``.

    Attributes:
        max_iterations: Newton iterations per solve.
        residual_tolerance: tol_r, relative to the largest force norm.
        displacement_tolerance: tol_u, ‖d‖_∞ ≤ tol_u · h.
        armijo: c₁ of the Armijo condition.
        backtrack: step reduction factor per rejected trial.
        min_step: smallest α (relative to α₀) before the line search fails.
        exact_contact_hessian: try the exact contact Hessian first and fall back
            to the PSD-projected one (module docstring, step 1); False uses the
            projected matrix only.
    """

    max_iterations: int = 50
    residual_tolerance: float = 1e-6
    displacement_tolerance: float = 1e-6
    armijo: float = 1e-4
    backtrack: float = 0.5
    min_step: float = 1e-10
    exact_contact_hessian: bool = True


@dataclass
class NewtonResult:
    """Outcome of one Newton solve.

    Attributes:
        u: final displacement (n_dofs,).
        converged: all convergence criteria met.
        iterations: Newton iterations performed.
        residual_history: ‖g_f‖ at the start of each iteration.
        step_history: accepted α per iteration.
        reason: failure description ('' when converged).
        energy_line_search: True if the energy (not the residual) line search was used.
        friction_lag_iterations: Newton solves in the friction lagging loop (0 without friction).
        friction_lag_change: last relative change of the lagged normal force.
        friction_lag_converged: change below the lagging tolerance (True without friction).
        hessian_history: Newton matrix used per solved iteration: 'exact' or
            'projected' contact Hessian ('projected' also without contact).
        internal_force: f_int(u) (n_dofs,) of the last evaluation; at ``u`` when converged.
            Use it for reactions: with a history-dependent material, evaluating the
            force again after ``commit_state`` would start another time step.
    """

    u: np.ndarray
    converged: bool
    iterations: int
    residual_history: list[float] = field(default_factory=list)
    step_history: list[float] = field(default_factory=list)
    reason: str = ""
    energy_line_search: bool = True
    friction_lag_iterations: int = 0
    friction_lag_change: float = 0.0
    friction_lag_converged: bool = True
    hessian_history: list[str] = field(default_factory=list)
    internal_force: np.ndarray | None = None


class IncrementalPotential:
    """Π(u) = Π_int(u) + ½ uᵀ A u − ℓᵀ u + Σ E_c(x(u)) evaluated on a domain.

    Args:
        domain: the discretized body (its state is set to each evaluated u).
        contacts: contact potentials (``update_candidates``, ``compute_energy``,
            ``compute_gradient``, ``compute_hessian``, ``compute_max_step``).
        linear_term: ℓ (n_dofs,) [F].
        quadratic_term: A (n_dofs, n_dofs) [F/L], symmetric, or None.
        reference_force: optional extra force norm for the convergence scale
            (e.g. ‖f_ext‖ when ℓ also contains inertia terms).
        inertia_offset: b such that the dynamic force is A u − b (Newmark:
            M a_{n+1} + C v_{n+1}); used only for the convergence scale.
    """

    def __init__(
        self,
        domain: Domain,
        contacts: Sequence[object] = (),
        linear_term: np.ndarray | None = None,
        quadratic_term: spsp.spmatrix | None = None,
        reference_force: float = 0.0,
        inertia_offset: np.ndarray | None = None,
    ) -> None:
        self.domain = domain
        self.contacts = tuple(contacts)
        n = domain.n_dofs
        self.linear_term = np.zeros(n) if linear_term is None else np.asarray(linear_term, dtype=np.float64)
        self.quadratic_term = None if quadratic_term is None else spsp.csr_matrix(quadratic_term)
        self.inertia_offset = None if inertia_offset is None else np.asarray(inertia_offset, dtype=np.float64)
        self.reference_force = float(reference_force)
        self._has_energy: bool | None = None

    # ------------------------------------------------------------------ state

    def set_state(self, u: np.ndarray) -> np.ndarray:
        """Set the domain state to u and return the current nodal coordinates x(u)."""
        self.domain.update_state(u=u)
        return np.asarray(self.domain.current_nodes, dtype=np.float64)

    def compute_nodal_motion(self, u: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x(u) and dx = x(u + d) − x(u) (leaves the domain at u)."""
        x1 = self.set_state(u + d).copy()
        x0 = self.set_state(u)
        return x0, x1 - x0

    @property
    def has_energy(self) -> bool:
        """Whether Π_int is available (otherwise residual backtracking is used)."""
        if self._has_energy is None:
            try:
                self.domain.compute_strain_energy()
                self._has_energy = True
            except NotImplementedError:
                self._has_energy = False
        return self._has_energy

    # ------------------------------------------------------------------ evaluation

    def compute_energy(self, u: np.ndarray) -> float:
        """Π(u) [F·L]."""
        x = self.set_state(u)
        value = self.domain.compute_strain_energy() - float(self.linear_term @ u)
        if self.quadratic_term is not None:
            value += 0.5 * float(u @ (self.quadratic_term @ u))
        for c in self.contacts:
            value += c.compute_energy(x)
        return float(value)

    def measure_energy_roundoff(self, u: np.ndarray, energy: float, samples: int = 4) -> float:
        """Estimate of the roundoff in differences of Π near u [F·L].

        Π is evaluated at ``samples`` states u + δ with |δ_i| = eps · max|x|, the
        rounding error of a nodal position, with random signs (fixed seed, so the
        result is repeatable). The spread max |Π(u + δ) − Π(u)| is returned times 4,
        a safety factor for the small sample. The roundoff cannot be derived from
        |Π|: the element energies are differences of terms of size (modulus ×
        volume), e.g. μ/2 (I₁ − 3), and are much smaller than those terms at small
        strain. States that cannot be evaluated are skipped.

        Reference: Moré & Wild (2011), *Estimating computational noise*, SIAM J.
        Sci. Comput. 33 (the idea of sampling at tiny perturbations; the simple
        spread is used here instead of their difference table).

        Args:
            u: displacement (n_dofs,).
            energy: Π(u).
            samples: number of perturbed evaluations.
        """
        eps = float(np.finfo(float).eps)
        delta = eps * float(np.max(np.abs(self.set_state(u)), initial=0.0))
        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(samples, u.size))
        spread = eps * abs(energy)
        for sign in signs:
            try:
                change = abs(self.compute_energy(u + delta * sign) - energy)
            except (ValueError, FloatingPointError):
                continue
            if np.isfinite(change):
                spread = max(spread, change)
        return 4.0 * spread

    def compute_gradient(self, u: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """g = ∇Π(u) (n_dofs,) and its parts {'internal', 'contact', 'inertia'} [F]."""
        x = self.set_state(u)
        f_int = self.domain.assemble_internal_force_vector()
        f_c = np.zeros_like(f_int)
        for c in self.contacts:
            f_c += c.compute_gradient(x)
        g = f_int + f_c - self.linear_term
        inertia = np.zeros_like(g)
        if self.quadratic_term is not None:
            inertia = self.quadratic_term @ u
            g = g + inertia
            if self.inertia_offset is not None:
                inertia = inertia - self.inertia_offset
        return g, {"internal": f_int, "contact": f_c, "inertia": inertia}

    def compute_hessian(self, u: np.ndarray, project: bool = True) -> spsp.csr_matrix:
        """K = K_int + A + Σ ∇²E_c (n_dofs, n_dofs) [F/L].

        Contact parts PSD-projected when ``project`` is True, exact otherwise.
        """
        x = self.set_state(u)
        K = self.domain.assemble_tangent_stiffness_matrix().tocsr()
        if self.quadratic_term is not None:
            K = K + self.quadratic_term
        for c in self.contacts:
            K = K + c.compute_hessian(x, project=project)
        return K.tocsr()

    @property
    def length_scale(self) -> float:
        """Smallest contact mean edge length h̄ [L] (inf without contact)."""
        scales = [float(c.mean_edge_length) for c in self.contacts if hasattr(c, "mean_edge_length")]
        return min(scales) if scales else np.inf


class IncrementalPotentialSolver:
    """Newton's method with CCD-limited backtracking line search on Π (see module docstring).

    Args:
        linear_solver: sparse solver for K_ff d_f = rhs (default ``DirectSolver``).
        settings: tolerances and line-search constants.
    """

    def __init__(self, linear_solver: SparseLinearSolver | None = None, settings: NewtonSettings | None = None) -> None:
        self.linear_solver = linear_solver if linear_solver is not None else DirectSolver()
        self.settings = settings if settings is not None else NewtonSettings()

    def solve(
        self,
        potential: IncrementalPotential,
        u0: np.ndarray,
        free_dofs: np.ndarray,
        prescribed_dofs: np.ndarray,
        prescribed_values: np.ndarray,
        length_scale: float | None = None,
        verbose: bool = False,
    ) -> NewtonResult:
        """Minimize Π over the free DOFs with u_p = prescribed_values.

        Args:
            potential: the incremental potential.
            u0: start displacement (n_dofs,); its prescribed entries may differ
                from the targets (they are reached through CCD-limited steps).
            free_dofs, prescribed_dofs: DOF partition.
            prescribed_values: targets u_p (same order as prescribed_dofs).
            length_scale: h for the displacement criterion (default: the
                contacts' smallest mean edge length; without contact the
                displacement criterion is not used).
            verbose: print one line per iteration.

        Returns:
            ``NewtonResult``; the domain is left at ``result.u``.
        """
        s = self.settings
        u = np.array(u0, dtype=np.float64)
        free = np.asarray(free_dofs, dtype=np.int64)
        fixed = np.asarray(prescribed_dofs, dtype=np.int64)
        target = np.asarray(prescribed_values, dtype=np.float64)
        h = potential.length_scale if length_scale is None else float(length_scale)
        use_energy = potential.has_energy
        exact_first = s.exact_contact_hessian and bool(potential.contacts)
        result = NewtonResult(u=u, converged=False, iterations=0, energy_line_search=use_energy)
        # Candidates at the start state; afterwards each line search rebuilds them
        # over its whole path, which contains the next iterate.
        x_start = potential.set_state(u)
        for c in potential.contacts:
            c.update_candidates(x_start)

        for iteration in range(1, s.max_iterations + 1):
            result.iterations = iteration
            # Prescribed increment still to apply (predictor iterations use the projected matrix).
            d_p = target - u[fixed] if fixed.size else np.zeros(0)
            predictor = bool(fixed.size) and bool(np.any(d_p != 0.0))
            exact = exact_first and not predictor
            try:
                g, parts = potential.compute_gradient(u)
                K = potential.compute_hessian(u, project=not exact)
            except (ValueError, FloatingPointError) as error:
                result.reason = f"evaluation failed: {error}"
                break
            result.internal_force = parts["internal"]
            g_f = g[free]
            r_norm = float(np.linalg.norm(g_f))
            result.residual_history.append(r_norm)
            first_residual = result.residual_history[0]
            # Norms over all DOFs: in displacement control the free-DOF forces vanish
            # at equilibrium, while the reactions carry the force scale.
            scale = max(
                float(np.linalg.norm(potential.linear_term)),
                float(np.linalg.norm(parts["internal"])),
                float(np.linalg.norm(parts["contact"])),
                float(np.linalg.norm(parts["inertia"])),
                potential.reference_force,
                first_residual,  # relative reduction when every force vanishes (e.g. unloading to u = 0)
            )
            d = np.zeros_like(u)
            d[fixed] = d_p
            # Roundoff floor: the internal force is a sum of element contributions of
            # size ~ max_i Σ_j |K_ij| · ‖u‖_∞, so a residual below 10³ eps times that
            # is not resolvable (e.g. a stress-free prescribed rigid translation,
            # where every force and the residual are roundoff).
            # Per free row the roundoff of the force is ~ eps (|K| |u|)_i; only free rows
            # count (a far-moved, stiff prescribed body must not raise the floor).
            # The second term is the force change when the nodal positions x are
            # rounded (eps · max|x|). It matters for tiny u: strains come from
            # F = I + ∇u, whose rounding error does not shrink with u.
            x_max = float(np.max(np.abs(potential.set_state(u)), initial=0.0))
            row_bound = np.abs(K[free]) @ (1e3 * np.abs(u) + x_max) if free.size else np.zeros(0)
            floor = np.finfo(float).eps * float(np.linalg.norm(row_bound))
            residual_ok = r_norm <= s.residual_tolerance * scale
            if not predictor and residual_ok and not np.isfinite(h):
                # No displacement criterion (no contact length scale): converged
                # without another linear solve.
                if verbose:
                    print(f"    Newton {iteration:2d} | ||g_f|| = {r_norm:.4e} (scale {scale:.3e}) | converged")
                result.converged = True
                break
            try:
                rhs = -g_f
                if predictor:
                    rhs = rhs - K[free][:, fixed] @ d_p
                d_f = self._solve_exact(K[free][:, free].tocsc(), rhs, g_f) if exact else None
                if d_f is None:
                    if exact:
                        exact = False
                        K = potential.compute_hessian(u, project=True)
                    d_f = self._solve_descent(K[free][:, free].tocsc(), rhs, g_f, predictor)
            except (RuntimeError, np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                result.reason = f"linear solve failed: {error}"
                break
            if d_f is None:
                result.reason = "no descent direction after regularization"
                break
            d[free] = d_f
            result.hessian_history.append("exact" if exact else "projected")

            step_inf = float(np.max(np.abs(d))) if d.size else 0.0
            negligible = max(
                s.residual_tolerance * float(np.max(np.abs(u), initial=0.0)), 1e3 * np.finfo(float).eps * x_max
            )
            residual_ok = residual_ok or (r_norm <= floor and step_inf <= negligible)
            displacement_ok = (not np.isfinite(h)) or step_inf <= s.displacement_tolerance * h
            if verbose:
                print(
                    f"    Newton {iteration:2d} | ||g_f|| = {r_norm:.4e} (scale {scale:.3e}) | ||d||_inf = {step_inf:.3e}"
                )
            if not predictor and residual_ok and displacement_ok:
                result.converged = True
                break

            try:
                # Exact matrix: only the full (CCD-limited) step α₀ is tried. If it is
                # not accepted, the quadratic model of the exact Hessian is not
                # trusted here and the iteration is redone with the projected matrix.
                alpha = self._line_search(
                    potential, u, d, free, g_f, r_norm, predictor, use_energy, full_step_only=exact
                )
                if exact and alpha is None:
                    K = potential.compute_hessian(u, project=True)
                    d_f = self._solve_descent(K[free][:, free].tocsc(), -g_f, g_f, predictor)
                    if d_f is None:
                        result.reason = "no descent direction after regularization"
                        break
                    d[free] = d_f
                    result.hessian_history[-1] = "projected"
                    alpha = self._line_search(potential, u, d, free, g_f, r_norm, predictor, use_energy)
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as error:
                result.reason = f"evaluation failed: {error}"
                break
            if alpha is None:
                result.reason = "line search failed (no decrease within the CCD-safe interval)"
                break
            u = u + alpha * d
            if predictor and alpha == 1.0:
                u[fixed] = target  # remove roundoff
            result.step_history.append(alpha)
        else:
            result.reason = f"no convergence in {s.max_iterations} iterations"

        result.u = u
        potential.set_state(u)
        return result

    def solve_lagged(
        self,
        potential: IncrementalPotential,
        u0: np.ndarray,
        free_dofs: np.ndarray,
        prescribed_dofs: np.ndarray,
        prescribed_values: np.ndarray,
        u_start: np.ndarray | None = None,
        lag_tolerance: float = 1e-3,
        max_lag_iterations: int = 5,
        length_scale: float | None = None,
        verbose: bool = False,
    ) -> NewtonResult:
        """``solve`` inside the friction lagging loop of contract §1.6.

        The lagged normal forces, tangents and closest-point weights are taken at
        the start state x(u_start) (which is also the slip anchor x^n), the
        potential is minimized, the lagged data are updated at the solution, and
        this repeats until the relative change of the normal contact force is
        below ``lag_tolerance`` or ``max_lag_iterations`` solves were done. The
        result reports whether the lagging converged; without frictional
        contacts this is one plain ``solve``.
        """
        frictional = [c for c in potential.contacts if getattr(c, "friction", None) is not None]
        start = np.asarray(u0 if u_start is None else u_start, dtype=np.float64)
        if frictional:
            x_start = potential.set_state(start).copy()
            for c in potential.contacts:
                c.update_candidates(x_start)
            for c in frictional:
                c.update_lagged_state(x_start, x_start)
        u = np.asarray(u0, dtype=np.float64)
        total = NewtonResult(u=u, converged=False, iterations=0)
        for lag in range(1, max_lag_iterations + 1):
            result = self.solve(potential, u, free_dofs, prescribed_dofs, prescribed_values, length_scale, verbose)
            total.iterations += result.iterations
            total.residual_history += result.residual_history
            total.step_history += result.step_history
            total.hessian_history += result.hessian_history
            total.u, total.converged, total.reason = result.u, result.converged, result.reason
            total.energy_line_search = result.energy_line_search
            total.internal_force = result.internal_force
            if not result.converged or not frictional:
                break
            u = result.u
            x = potential.set_state(u).copy()
            total.friction_lag_iterations = lag
            total.friction_lag_change = max(c.update_lagged_state(x) for c in frictional)
            if verbose:
                print(f"    Friction lagging {lag}: relative normal-force change {total.friction_lag_change:.3e}")
            if total.friction_lag_change < lag_tolerance:
                break
        total.friction_lag_converged = (not frictional) or total.friction_lag_change < lag_tolerance
        potential.set_state(total.u)
        return total

    def _solve_exact(self, K_ff: spsp.csc_matrix, rhs: np.ndarray, g_f: np.ndarray) -> np.ndarray | None:
        """Solve K_ff d = rhs with the exact contact Hessian; None if it fails or d is not a descent direction."""
        try:
            d = self.linear_solver.solve(K_ff, rhs)
        except (RuntimeError, np.linalg.LinAlgError, ValueError):
            return None
        if not np.all(np.isfinite(d)):
            return None
        if float(g_f @ d) < 0.0 or not np.any(g_f):
            return d
        return None

    def _solve_descent(
        self, K_ff: spsp.csc_matrix, rhs: np.ndarray, g_f: np.ndarray, predictor: bool
    ) -> np.ndarray | None:
        """Solve K_ff d = rhs; regularize until d is a descent direction (free-only steps).

        A singular K_ff (``LinAlgError``, e.g. a body not yet in contact with the
        obstacle that will support it) is regularized in the same way. Predictor
        steps need no descent and take the first system that can be solved. Returns
        None if no direction is a descent direction, and raises the last
        ``LinAlgError`` if the last system could not be solved.
        """
        diag = np.abs(K_ff.diagonal())
        tau = 1e-6 * (float(diag.max()) if diag.size and diag.max() > 0 else 1.0)
        eye = spsp.identity(K_ff.shape[0], format="csc")
        failure: np.linalg.LinAlgError | None = None
        for attempt in range(6):
            matrix = K_ff
            if attempt > 0:
                matrix = (K_ff + tau * eye).tocsc()
                tau *= 10.0
            try:
                d = self.linear_solver.solve(matrix, rhs)
            except np.linalg.LinAlgError as error:
                failure = error
                continue
            failure = None
            if not np.all(np.isfinite(d)):
                if attempt == 0:
                    raise ValueError("non-finite Newton direction")
                continue
            if predictor or float(g_f @ d) < 0.0 or not np.any(g_f):
                return d
        if failure is not None:
            raise failure
        return None

    def _line_search(
        self,
        potential: IncrementalPotential,
        u: np.ndarray,
        d: np.ndarray,
        free: np.ndarray,
        g_f: np.ndarray,
        r_norm: float,
        predictor: bool,
        use_energy: bool,
        full_step_only: bool = False,
    ) -> float | None:
        """Accepted α, or None if no admissible step exists (with ``full_step_only``: if α₀ is not accepted)."""
        s = self.settings
        x, dx = potential.compute_nodal_motion(u, d)
        alpha0 = 1.0
        for c in potential.contacts:
            c.update_candidates(x, dx)
        for c in potential.contacts:
            alpha0 = min(alpha0, float(c.compute_max_step(x, dx)))
        if not alpha0 > 0.0:
            return None
        if predictor:
            # Constraints not yet met: take the CCD-safe step (the energy is not a
            # merit function while prescribed DOFs move); the free response is the
            # linearized equilibrium of the moved constraints. A trial state that
            # cannot be evaluated (e.g. inadmissible material state) is halved;
            # if none can, the last evaluation error is raised.
            alpha, error = alpha0, None
            while alpha >= s.min_step * alpha0:
                try:
                    potential.compute_gradient(u + alpha * d)
                    if use_energy:
                        potential.compute_energy(u + alpha * d)
                    return alpha
                except (ValueError, FloatingPointError) as exc:
                    error = exc
                alpha *= s.backtrack
            if error is not None:
                raise error
            return None

        slope = float(g_f @ d[free])
        if use_energy:
            pi0 = potential.compute_energy(u)
            resolution: float | None = None  # measured only if a trial fails the Armijo test
        alpha = alpha0
        while alpha >= s.min_step * alpha0:
            trial = u + alpha * d
            try:
                if use_energy:
                    pi = potential.compute_energy(trial)
                    if pi <= pi0 + s.armijo * alpha * slope:
                        return alpha
                    if resolution is None:
                        resolution = potential.measure_energy_roundoff(u, pi0)
                    if abs(pi - pi0) <= resolution:
                        g_trial, _ = potential.compute_gradient(trial)
                        if np.linalg.norm(g_trial[free]) <= (1.0 - s.armijo * alpha) * r_norm:
                            return alpha
                else:
                    g_trial, _ = potential.compute_gradient(trial)
                    if np.linalg.norm(g_trial[free]) <= (1.0 - s.armijo * alpha) * r_norm:
                        return alpha
            except (ValueError, FloatingPointError):
                pass
            if full_step_only:
                return None
            alpha *= s.backtrack
        return None
