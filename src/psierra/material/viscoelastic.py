"""
Viscoelastic Constitutive Laws (Generalized Maxwell / Prony Series Formulation).

Formulates finite-strain and small-strain viscoelasticity via a discrete spectrum
of Maxwell relaxation branches wrapping an arbitrary hyperelastic or elastic base model:
    S(t) = S_inf(t) + sum_{m=1}^{Np} Q_m(t)
    g(t) = g_inf + sum_{m=1}^{Np} g_m * exp(-t / tau_m)
where g_inf + sum_{m=1}^{Np} g_m = 1.0.

Provides recursive exponential time integration (Simo 1987, Holzapfel 2000)
with exact algorithmic tangent modulus C_{n+1} = eta(dt) * C0_{n+1}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from psierra.material.base import Material
from psierra.material.parameters import IsotropicElasticParameters

# Voigt pairs (I, J) in the order xx, yy, zz, xy, yz, zx.
_VOIGT_I = np.array([0, 1, 2, 0, 1, 2])
_VOIGT_J = np.array([0, 1, 2, 1, 2, 0])


@dataclass(frozen=True)
class PronyTerm:
    """
    A single Maxwell branch in the discrete Prony series relaxation spectrum.

    Parameters:
    -----------
    relative_modulus : float
        Normalized relaxation factor g_m = G_m / G_0 in (0, 1).
    relaxation_time : float
        Characteristic relaxation time constant tau_m in seconds (> 0).
    """

    relative_modulus: float
    relaxation_time: float

    def __post_init__(self) -> None:
        g = float(self.relative_modulus)
        tau = float(self.relaxation_time)
        if not (0.0 < g < 1.0):
            raise ValueError(f"Prony relative modulus g_m must satisfy 0 < g_m < 1, got {g}")
        if tau <= 0.0:
            raise ValueError(f"Prony relaxation time tau_m must be strictly positive, got {tau}")


class Viscoelastic(Material):
    """
    Generalized Maxwell / Prony Series Finite-Strain Viscoelastic Material.

    Wraps an instantaneous elastic or hyperelastic base material (e.g. NeoHookean,
    Hookean, Yeoh, Mooney-Rivlin) and models time-dependent stress relaxation,
    creep, and rate-dependent hysteretic energy dissipation.

    Governing Equations:
    --------------------
    Instantaneous 2nd Piola-Kirchhoff stress:
        S^0(F) = 2 * dPsi_0 / dC
    Viscoelastic stress convolution:
        S(t) = g_inf * S^0(t) + sum_{m=1}^{Np} Q_m(t)
    where Q_m satisfies:
        d/dt(Q_m) + Q_m / tau_m = g_m * d/dt(S^0)

    Algorithmic Update over [t_n, t_{n+1}] with time step dt:
    ----------------------------------------------------------
        gamma_m = exp(-dt / tau_m)
        beta_m  = (tau_m / dt) * (1 - gamma_m)   [lim_{dt -> 0} beta_m = 1.0]
        Q_{m, n+1} = gamma_m * Q_{m, n} + g_m * beta_m * (S^0_{n+1} - S^0_n)
        S_{n+1} = eta(dt) * S^0_{n+1} + H_n
        where eta(dt) = g_inf + sum_{m=1}^{Np} g_m * beta_m
              H_n = sum_{m=1}^{Np} (gamma_m * Q_{m, n} - g_m * beta_m * S^0_n)
        C_{n+1} = eta(dt) * C0_{n+1}

    Deviatoric relaxation only (``deviatoric_only=True``):
    ------------------------------------------------------
    The base energy is split into its value under pure dilatation and the rest,
        Psi_0(F) = U(J) + Psi_iso(F),   U(J) = Psi_0(J^(1/3) I),
    and only S^0_iso = S^0 - S_vol relaxes, with S_vol = J U'(J) C^{-1}:
        S(t) = S_vol(t) + g_inf * S^0_iso(t) + sum_m Q_m(t)
        C_{n+1} = C_vol + eta(dt) * (C0 - C_vol),   C_vol = 2 dS_vol/dC.
    The update above then applies with S^0_iso in place of S^0. For base materials
    with a decoupled energy U(J) + Psi_iso(J^(-1/3) F) (all hyperelastic models here
    except Hookean) this is the Flory split. S_vol never relaxes, but the mean Cauchy
    stress tr(C S) / (3 J) equals its elastic value only under pure dilatation or while
    a strain applied in one step is held: Q_m keeps stresses that were trace-free with
    respect to an earlier C, so tr(C Q_m) != 0 after F changes (about 1 % of the mean
    stress for displacement gradients of 0.2). For Hookean (St. Venant-Kirchhoff) it is
    elastic under pure dilatation only.

    History storage:
    ----------------
    One set of Q_m and S^0 per material point; point q of element e is at index
    e * points_per_element + q. Tet4 has one point per element, Tet10 one per
    quadrature point.

    References: Simo (1987), On a fully three-dimensional finite-strain viscoelastic
    damage model, CMAME 60; Holzapfel, Nonlinear Solid Mechanics, sec. 6.10.
    """

    supports_element_indexing: bool = True

    def __init__(
        self,
        base_material: Material,
        prony_series: Sequence[PronyTerm | tuple[float, float]],
        deviatoric_only: bool = False,
    ) -> None:
        """
        Parameters:
        -----------
        base_material : Material
            Underlying instantaneous elastic or hyperelastic material model.
        prony_series : Sequence of PronyTerm or (g_m, tau_m) tuples
            Prony relaxation spectrum components.
        deviatoric_only : bool, default=False
            If True, only the isochoric stress relaxes; the response to pure
            dilatation stays elastic (see the class docstring).
        """
        if not isinstance(base_material, Material):
            raise TypeError(f"base_material must be an instance of Material, got {type(base_material)}")
        self._base_material = base_material
        self._deviatoric_only = bool(deviatoric_only)

        # Parse and validate Prony series terms
        parsed_terms: list[PronyTerm] = []
        for term in prony_series:
            if isinstance(term, PronyTerm):
                parsed_terms.append(term)
            elif isinstance(term, (tuple, list)) and len(term) == 2:
                parsed_terms.append(PronyTerm(float(term[0]), float(term[1])))
            else:
                raise TypeError(f"Expected PronyTerm or (g_m, tau_m) tuple, got {term}")

        if not parsed_terms:
            raise ValueError("prony_series must contain at least one relaxation term.")

        sum_g = sum(t.relative_modulus for t in parsed_terms)
        if sum_g >= 1.0:
            raise ValueError(
                f"Sum of Prony relative moduli must be strictly less than 1.0 (sum = {sum_g:.4f}). "
                "g_infinity = 1 - sum(g_m) must be positive."
            )

        self._prony_terms: tuple[PronyTerm, ...] = tuple(parsed_terms)
        self._n_terms = len(self._prony_terms)
        self._g_infinity = 1.0 - sum_g

        # Active time step integration coefficients
        self._dt: float | None = None
        self._gamma: np.ndarray = np.ones(self._n_terms, dtype=np.float64)
        self._beta: np.ndarray = np.ones(self._n_terms, dtype=np.float64)
        self._eta: float = 1.0

        # History per material point, n_points = n_elements * points_per_element:
        # _Q: 2nd PK stress of each Maxwell branch, shape (n_terms, n_points, 3, 3)
        # _S0_prev: relaxing part of the elastic 2nd PK stress at the last commit, shape (n_points, 3, 3)
        # _Q_trial, _S0_trial: the same at the last evaluation of the active time step
        self.initialize_history()

    # =========================================================================
    # Material Properties & Delegations
    # =========================================================================

    @property
    def base_material(self) -> Material:
        """Underlying instantaneous elastic or hyperelastic material model."""
        return self._base_material

    @property
    def parameters(self) -> IsotropicElasticParameters:
        """Elastic parameters of the underlying base material."""
        if hasattr(self._base_material, "parameters"):
            return self._base_material.parameters
        raise AttributeError("Base material does not expose parameters attribute.")

    @property
    def mass_density(self) -> float:
        """Mass density delegated to base material."""
        return self._base_material.mass_density

    @property
    def prony_terms(self) -> tuple[PronyTerm, ...]:
        """Sequence of Prony series terms (g_m, tau_m)."""
        return self._prony_terms

    @property
    def g_infinity(self) -> float:
        """Normalized long-term equilibrium modulus g_inf = 1 - sum(g_m)."""
        return self._g_infinity

    @property
    def deviatoric_only(self) -> bool:
        """Whether only the isochoric stress relaxes."""
        return self._deviatoric_only

    @property
    def dt(self) -> float | None:
        """Currently active time increment dt in seconds."""
        return self._dt

    @property
    def algorithmic_factor(self) -> float:
        """Active algorithmic tangent scaling factor eta(dt) in [g_inf, 1.0]."""
        return self._eta

    def relaxation_factor(self, t: float) -> float:
        """
        Computes continuous analytical relaxation factor g(t):
            g(t) = g_inf + sum_{m=1}^{Np} g_m * exp(-t / tau_m)

        Parameters:
        -----------
        t : float
            Elapsed physical time in seconds (t >= 0).

        Returns:
        --------
        g : float
            Normalized instantaneous/relaxed shear modulus ratio in [g_inf, 1.0].
        """
        if t < 0.0:
            raise ValueError(f"Time t must be non-negative, got {t}")
        val = self._g_infinity
        for term in self._prony_terms:
            val += term.relative_modulus * np.exp(-t / term.relaxation_time)
        return float(val)

    # =========================================================================
    # History & State Allocation / Lifecycle
    # =========================================================================

    def initialize_history(self, n_elements: int = 1, points_per_element: int = 1) -> None:
        """
        Allocates zero history for every material point.

        Parameters:
        -----------
        n_elements : int
            Total continuum elements in the domain.
        points_per_element : int
            Material points per element (``Element.n_material_points``).
        """
        self._n_elements: int = max(1, int(n_elements))
        self._points_per_element: int = max(1, int(points_per_element))
        n_points = self._n_elements * self._points_per_element
        self._Q = np.zeros((self._n_terms, n_points, 3, 3), dtype=np.float64)
        self._S0_prev = np.zeros((n_points, 3, 3), dtype=np.float64)
        self._Q_trial = np.zeros((self._n_terms, n_points, 3, 3), dtype=np.float64)
        self._S0_trial = np.zeros((n_points, 3, 3), dtype=np.float64)

    def _get_history_index(self, elem_index: int | None, quad_index: int | None) -> int:
        """
        Position of a material point in the history arrays.

        A missing index is accepted only when there is a single choice. Otherwise it
        raises, because a default would silently use the history of another point.
        """
        if elem_index is None:
            if self._n_elements > 1:
                raise ValueError(f"The history covers {self._n_elements} elements: give the index of the element.")
            elem_index = 0
        if quad_index is None:
            if self._points_per_element > 1:
                raise ValueError(
                    f"The history has {self._points_per_element} points per element: give the index of the point."
                )
            quad_index = 0
        if not 0 <= quad_index < self._points_per_element:
            raise ValueError(
                f"Quadrature point {quad_index} has no history: it was allocated for "
                f"{self._points_per_element} point(s) per element (see initialize_history)."
            )
        if elem_index < 0:
            raise ValueError(f"Element index must not be negative, got {elem_index}.")
        if elem_index >= self._n_elements:
            self._resize_history(max(elem_index + 1, self._n_elements * 2))
        return elem_index * self._points_per_element + quad_index

    def set_time_step(self, dt: float) -> None:
        """
        Configures algorithmic integration coefficients for the active time step dt.

        Parameters:
        -----------
        dt : float
            Time increment in seconds (>= 0). dt = 0 gives the instantaneous elastic
            change: Q_m grows by g_m (S^0 - S^0_n) and nothing relaxes, so a strain
            present at the start of an analysis can be committed without loss.
        """
        if dt < 0.0:
            raise ValueError(f"Time step dt must not be negative, got {dt}")
        self._dt = float(dt)

        # Precompute exponential relaxation coefficients
        eta = self._g_infinity
        for m, term in enumerate(self._prony_terms):
            tau = term.relaxation_time
            gm = term.relative_modulus
            ratio = self._dt / tau
            gamma_m = float(np.exp(-ratio))
            # Limit as dt -> 0: beta_m -> 1.0; for finite dt: (1 - gamma_m) / ratio
            if ratio < 1e-12:
                beta_m = 1.0 - 0.5 * ratio
            else:
                beta_m = (1.0 - gamma_m) / ratio

            self._gamma[m] = gamma_m
            self._beta[m] = beta_m
            eta += gm * beta_m

        self._eta = float(eta)

    def commit_state(self) -> None:
        """Commits converged trial state into the accepted history state at t_{n+1}."""
        self._Q[:] = self._Q_trial[:]
        self._S0_prev[:] = self._S0_trial[:]

    def revert_state(self) -> None:
        """Reverts trial state buffers upon Newton rejection or time step cutback."""
        self._Q_trial[:] = self._Q[:]
        self._S0_trial[:] = self._S0_prev[:]

    def reset_state(self) -> None:
        """Resets all internal history variables to initial undeformed reference state."""
        self._Q.fill(0.0)
        self._S0_prev.fill(0.0)
        self._Q_trial.fill(0.0)
        self._S0_trial.fill(0.0)

    def get_history_variables(self) -> dict[str, np.ndarray]:
        """Returns deep copies of internal state history tensors for checkpointing."""
        return {
            "Q": self._Q.copy(),
            "S0_prev": self._S0_prev.copy(),
        }

    def set_history_variables(self, vars: dict[str, np.ndarray]) -> None:
        """Restores the history from a checkpoint; raises ValueError if it has another shape."""
        for name, current in (("Q", self._Q), ("S0_prev", self._S0_prev)):
            if name in vars and np.shape(vars[name]) != current.shape:
                raise ValueError(
                    f"History '{name}' has shape {np.shape(vars[name])}, expected {current.shape} "
                    f"({self._n_elements} elements x {self._points_per_element} point(s))."
                )
        if "Q" in vars:
            self._Q = np.array(vars["Q"], dtype=np.float64)
            self._Q_trial = self._Q.copy()
        if "S0_prev" in vars:
            self._S0_prev = np.array(vars["S0_prev"], dtype=np.float64)
            self._S0_trial = self._S0_prev.copy()

    # =========================================================================
    # Constitutive Stress & Tangent Evaluation
    # =========================================================================

    def compute_constitutive_matrix(self) -> np.ndarray:
        """
        Computes the small-strain 6x6 isotropic elasticity matrix C.
        Scaled by the active algorithmic factor eta(dt); with ``deviatoric_only`` the
        bulk part kappa (1 x 1) is not scaled.
        """
        C0 = self._base_material.compute_constitutive_matrix()
        C_vol = np.zeros((6, 6), dtype=np.float64)
        if self._deviatoric_only:
            C_vol[:3, :3] = np.sum(C0[:3, :3]) / 9.0  # bulk modulus kappa
        return C_vol + self._eta * (C0 - C_vol)

    def _compute_batch_volumetric_response(
        self, F: np.ndarray, tangents: bool = True
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """
        The part that does not relax, for p deformation gradients: C_vol (p, 6, 6), or None
        without ``tangents``, and S_vol (p, 3, 3).

        Zero unless ``deviatoric_only``. Otherwise the response of U(J) = Psi_0(J^(1/3) I):
            S_vol = J p C^{-1},   p = U'(J) = tr(S^0) / (3 l)  at F = l I, l = J^(1/3)
            C_vol = J (p + J p') C^{-1} x C^{-1} - 2 J p I_{C^{-1}}
            p'    = (K9 / 3 - tr(S^0) / (3 l^2)) / (3 l^2),   K9 = sum_IJ C0_IIJJ at F = l I.
        """
        n = len(F)
        if not self._deviatoric_only:
            return np.zeros((n, 6, 6), dtype=np.float64) if tangents else None, np.zeros((n, 3, 3), dtype=np.float64)
        J = np.linalg.det(F)
        if np.any(J <= 0.0):
            raise ValueError(f"Element inversion detected: det(F) = {J.min():.4e} <= 0.")
        l = J ** (1.0 / 3.0)
        F_vol = l[:, None, None] * np.identity(3, dtype=np.float64)
        C_inv = np.linalg.inv(F.transpose(0, 2, 1) @ F)
        if not tangents:
            trace = np.trace(self._base_material.compute_batch_stresses(F_vol), axis1=1, axis2=2)
            return None, (J * trace / (3.0 * l))[:, None, None] * C_inv

        C0, S0 = self._base_material.compute_batch_stresses_and_tangents(F_vol)
        trace = np.trace(S0, axis1=1, axis2=2)
        p = trace / (3.0 * l)
        dp_dJ = (C0[:, :3, :3].sum(axis=(1, 2)) / 3.0 - trace / (3.0 * l**2)) / (3.0 * l**2)
        c = C_inv[:, _VOIGT_I, _VOIGT_J]
        i, j, k, m = _VOIGT_I[:, None], _VOIGT_J[:, None], _VOIGT_I[None], _VOIGT_J[None]
        I_C_inv = 0.5 * (C_inv[:, i, k] * C_inv[:, j, m] + C_inv[:, i, m] * C_inv[:, j, k])
        J, p, dp_dJ = J[:, None, None], p[:, None, None], dp_dJ[:, None, None]
        C_vol = J * (p + J * dp_dJ) * c[:, :, None] * c[:, None, :] - 2.0 * J * p * I_C_inv
        return C_vol, J * p * C_inv

    def _compute_volumetric_response(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``_compute_batch_volumetric_response`` for one deformation gradient: C_vol (6, 6) and S_vol (3, 3)."""
        C_vol, S_vol = self._compute_batch_volumetric_response(F[None])
        return C_vol[0], S_vol[0]

    def compute_stress_and_tangent(
        self, deformation_gradient: np.ndarray, elem_index: int | None = None, quad_index: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes the 6x6 tangent constitutive matrix C and 3x3 Second Piola-Kirchhoff
        stress S with viscoelastic history accumulation.

        Parameters:
        -----------
        deformation_gradient : np.ndarray of shape (3, 3)
            Current spatial deformation gradient tensor F.
        elem_index : int, optional
            Element being evaluated. Required once a time step is set, unless the
            history covers a single element.
        quad_index : int, optional
            Quadrature point in the element. Required once a time step is set, unless
            each element has a single point.

        Returns:
        --------
        C_tan : np.ndarray of shape (6, 6)
            Algorithmic material tangent stiffness matrix.
        S_total : np.ndarray of shape (3, 3)
            Total 2nd Piola-Kirchhoff stress tensor.
        """
        # Query instantaneous base material
        C0, S0 = self._base_material.compute_stress_and_tangent(deformation_gradient)

        # If time step is unconfigured, return instantaneous elastic response
        if self._dt is None:
            return C0, S0

        e = self._get_history_index(elem_index, quad_index)
        C_vol, S_vol = self._compute_volumetric_response(deformation_gradient)
        S0 = S0 - S_vol  # relaxing part
        S0_n = self._S0_prev[e]
        delta_S0 = S0 - S0_n

        # Update Maxwell branch history tensors:
        # Q_{m, n+1} = gamma_m * Q_{m, n} + g_m * beta_m * (S0_{n+1} - S0_n)
        S_non_eq = np.zeros((3, 3), dtype=np.float64)
        for m in range(self._n_terms):
            gm = self._prony_terms[m].relative_modulus
            gamma_m = self._gamma[m]
            beta_m = self._beta[m]

            Q_m_new = gamma_m * self._Q[m, e] + gm * beta_m * delta_S0
            self._Q_trial[m, e] = Q_m_new
            S_non_eq += Q_m_new

        self._S0_trial[e] = S0

        # Total 2nd PK Stress: S_{n+1} = S_vol + g_inf * S^0_{n+1} + sum_{m} Q_{m, n+1}
        S_total = S_vol + self._g_infinity * S0 + S_non_eq

        # Algorithmic Tangent: C_{n+1} = C_vol + eta(dt) * (C0_{n+1} - C_vol)
        C_tan = C_vol + self._eta * (C0 - C_vol)

        return C_tan, S_total

    def compute_batch_stresses_and_tangents(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Vectorized ``compute_stress_and_tangent`` for one material point in each of p elements:

            S_{n+1} = S_vol + g_inf S^0_{n+1} + sum_m Q_{m, n+1},   C_{n+1} = C_vol + eta(dt) (C0 - C_vol)

        Writes the trial state of the elements ``elem_indices``, after the whole batch has been
        evaluated: if one point is inverted, no history changes. Vectorized in the base material
        as far as that is.

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray of shape (p,), optional
            Elements being evaluated. Required once a time step is set, unless the history
            covers a single element.

        Returns:
        --------
        C_tan : np.ndarray of shape (p, 6, 6)
        S_total : np.ndarray of shape (p, 3, 3)
        """
        F = np.asarray(deformation_gradients, dtype=np.float64)
        C0, S0 = self._base_material.compute_batch_stresses_and_tangents(F)
        if self._dt is None:
            return C0, S0
        C_vol, S_vol = self._compute_batch_volumetric_response(F)
        S_total = S_vol + self._update_batch_trial_state(S0 - S_vol, elem_indices)
        return C_vol + self._eta * (C0 - C_vol), S_total

    def compute_batch_stresses(
        self, deformation_gradients: np.ndarray, elem_indices: np.ndarray | None = None
    ) -> np.ndarray:
        """
        The stresses (p, 3, 3) of ``compute_batch_stresses_and_tangents`` without the tangents.

        Writes the same trial state, so ``commit_state`` may follow a force evaluation.
        """
        F = np.asarray(deformation_gradients, dtype=np.float64)
        S0 = self._base_material.compute_batch_stresses(F)
        if self._dt is None:
            return S0
        _, S_vol = self._compute_batch_volumetric_response(F, tangents=False)
        return S_vol + self._update_batch_trial_state(S0 - S_vol, elem_indices)

    def _update_batch_trial_state(self, S0: np.ndarray, elem_indices: np.ndarray | None) -> np.ndarray:
        """
        Writes Q_{m, n+1} and S^0_{n+1} of the given elements and returns g_inf S^0_{n+1} + sum_m Q_{m, n+1}.

        S0 (p, 3, 3) is the relaxing part of the elastic stress; Q_m follows the update in the class docstring.
        """
        if elem_indices is None:
            points = np.full(len(S0), self._get_history_index(None, None))
        else:
            points = np.asarray(elem_indices, dtype=np.int64)
            for e in (int(points.min()), int(points.max())):
                self._get_history_index(e, None)  # one point per element; raises or enlarges the history
        g = np.array([term.relative_modulus for term in self._prony_terms])
        gamma, g_beta = self._gamma[:, None, None, None], (g * self._beta)[:, None, None, None]
        Q = gamma * self._Q[:, points] + g_beta * (S0 - self._S0_prev[points])
        self._Q_trial[:, points] = Q
        self._S0_trial[points] = S0
        return self._g_infinity * S0 + Q.sum(axis=0)

    def compute_stress(self, deformation_gradient: np.ndarray, elem_index: int) -> np.ndarray:
        """
        Second Piola-Kirchhoff stress S of one element for post-processing; changes no state.

            S = S_vol(F) + g_inf S0(F) + sum_m [Q_m + g_m beta_m (S0(F) - S0*)]

        where S0 is the relaxing part of the elastic stress, and Q_m and S0* are the
        branch and relaxing elastic stresses of the last evaluation (the trial buffers,
        which equal the history after a commit). For elements with several points,
        Q_m and S0* are the means over the points: their linear interpolation to the
        centroid, where ``SolidDomain.compute_element_stresses`` takes F. Valid cases:

        - F is the last evaluated state: S0(F) = S0*, and S is the stress of that
          evaluation, before and after ``commit_state``. Calling
          ``compute_stress_and_tangent`` after the commit would instead start a new
          step and relax Q_m by a further factor gamma_m.
        - F has changed since an evaluation in the current, uncommitted step: the
          g_m beta_m term turns Q_m into the value of the regular update at F, since
          that update is linear in S0.

        Limitations: in a new step (F changed after a commit) the stress is wrong until
        the internal force has been evaluated once, because Q_m has not decayed yet.
        Before ``set_time_step`` S is the elastic stress S0, even if a history was
        restored from a checkpoint.

        Parameters:
        -----------
        deformation_gradient : np.ndarray of shape (3, 3)
            Deformation gradient tensor F.
        elem_index : int
            Element whose history applies.

        Returns:
        --------
        S : np.ndarray of shape (3, 3)
        """
        _, S0 = self._base_material.compute_stress_and_tangent(deformation_gradient)
        if self._dt is None:
            return S0
        if not 0 <= elem_index < self._n_elements:
            raise ValueError(f"Element {elem_index} has no history: it covers {self._n_elements} element(s).")
        _, S_vol = self._compute_volumetric_response(deformation_gradient)
        S0 = S0 - S_vol
        first = elem_index * self._points_per_element
        points = slice(first, first + self._points_per_element)
        delta_S0 = S0 - self._S0_trial[points].mean(axis=0)
        S = S_vol + self._g_infinity * S0
        for m, term in enumerate(self._prony_terms):
            S = S + self._Q_trial[m, points].mean(axis=0) + term.relative_modulus * self._beta[m] * delta_S0
        return S

    def compute_batch_output_stresses(self, deformation_gradients: np.ndarray, elem_indices: np.ndarray) -> np.ndarray:
        """
        Vectorized ``compute_stress`` for p elements: S (p, 3, 3), same equation and limitations; changes no state.

        Parameters:
        -----------
        deformation_gradients : np.ndarray of shape (p, 3, 3)
        elem_indices : np.ndarray of shape (p,)
            Elements whose history applies.
        """
        F = np.asarray(deformation_gradients, dtype=np.float64)
        S0 = self._base_material.compute_batch_stresses(F)
        if self._dt is None:
            return S0
        ids = np.asarray(elem_indices, dtype=np.int64)
        outside = ids[(ids < 0) | (ids >= self._n_elements)]
        if outside.size:
            raise ValueError(f"Element {outside[0]} has no history: it covers {self._n_elements} element(s).")
        _, S_vol = self._compute_batch_volumetric_response(F, tangents=False)
        S0 = S0 - S_vol
        points = ids[:, None] * self._points_per_element + np.arange(self._points_per_element)  # (p, points)
        delta_S0 = S0 - self._S0_trial[points].mean(axis=1)
        g_beta = np.array([term.relative_modulus for term in self._prony_terms]) @ self._beta
        Q = self._Q_trial[:, points].mean(axis=2).sum(axis=0)
        return S_vol + self._g_infinity * S0 + Q + g_beta * delta_S0

    def _resize_history(self, n_elements: int) -> None:
        """Enlarges the history to n_elements; existing points keep their values."""
        old = (self._Q, self._S0_prev, self._Q_trial, self._S0_trial)
        n_old = self._S0_prev.shape[0]
        self.initialize_history(n_elements, self._points_per_element)
        for new, values in zip((self._Q, self._S0_prev, self._Q_trial, self._S0_trial), old, strict=True):
            new[..., :n_old, :, :] = values
