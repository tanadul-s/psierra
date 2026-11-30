"""Reduced dynamics with ``ReducedObstacleContact``: frictionless impact (contact v2 §1.4, §3.5).

Replaces the tests of the removed ``HyperReducedRigidContact`` (Uzawa / augmented
Lagrangian multipliers, telemetry). Those were deleted, not ported: the reduced
model has no multipliers any more (contract §3.5).

Benchmark: one reduced mode = uniform z-translation t/√N of a free block, which
starts touching a rigid plane and moves into it with reduced velocity v₀. The
internal force of a rigid translation is zero, so the reduced equation is a 1-DOF
oscillator with a one-sided linear spring,

    m ü = −k ⟨−u⟩ ... (k = K_r,c in contact),  m = M_r = Φᵀ M Φ,

with the closed-form answer: contact lasts T_c = π √(m / k) and the block leaves
with velocity −v₀ (elastic penalty, frictionless). The penalty potential is
conservative, so with the trapezoidal rule (ρ∞ = 1) E = ½ m v² + E_c must be
conserved; with ρ∞ < 1 the energy error must vanish with Δt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _contact_v2_solver_helpers import neohookean_block  # noqa: E402

from psierra.contact.model import ObstacleContact  # noqa: E402
from psierra.contact.obstacle import PlaneObstacle  # noqa: E402
from psierra.contact.surface import ContactSurface  # noqa: E402
from psierra.hyperreduction import (  # noqa: E402
    HyperReducedDynamicSolver,
    HyperReducedECSWModel,
    ReducedIntegrationDomain,
    ReducedObstacleContact,
)
from psierra.reduction.basis import PODBasis  # noqa: E402


@pytest.fixture(scope="module")
def translating_block():  # noqa: ANN201
    dom = neohookean_block((3, 3, 3))
    N = dom.mesh.n_nodes
    Phi = np.zeros((dom.n_dofs, 1))
    Phi[2::3, 0] = 1.0 / np.sqrt(N)
    n_el = dom.mesh.n_elements
    model = HyperReducedECSWModel(
        dom,
        PODBasis(basis=Phi, singular_values=np.ones(1), cumulative_energy=1.0, total_energy=1.0),
        ReducedIntegrationDomain(np.arange(n_el), np.ones(n_el), n_el, 0.0),
    )
    oc = ObstacleContact(ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])],
                         youngs_modulus=1e3, n_dofs=dom.n_dofs, potential="penalty")
    rc = ReducedObstacleContact(model, oc)
    m = float(model.M_r[0, 0])
    k = float(rc.evaluate_reduced_forces_and_stiffness(np.array([-1e-3]))[1][0, 0])
    return model, rc, m, k


def _impact(model, rc, m: float, k: float, rho_inf: float, steps_per_contact: int):  # noqa: ANN001, ANN202
    T_c = np.pi * np.sqrt(m / k)
    dt = T_c / steps_per_contact
    solver = HyperReducedDynamicSolver(model, dt=dt, spectral_radius=rho_inf, nr_max_iter=20, nr_tol=1e-11,
                                       contact=rc)
    v0 = -1.0
    solver.v_r[:] = v0  # a_r(0) = 0: no internal, contact or external force at the touching start
    E0 = 0.5 * m * v0**2
    energies, in_contact = [], []
    for _ in range(int(1.5 * steps_per_contact)):
        solver.step(np.zeros(1))
        energies.append(0.5 * m * solver.v_r[0] ** 2 + rc.compute_diagnostics(solver.u_r).energy)
        in_contact.append(solver.u_r[0] < 0.0)
    return np.array(energies) / E0, np.array(in_contact), float(solver.v_r[0]), v0, dt, T_c


def test_rigid_mass_is_total_mass_over_n(translating_block) -> None:  # noqa: ANN001
    """M_r = Φᵀ M Φ = (Σ consistent-mass z-entries)/N = ρ V / N for a rigid translation mode."""
    model, _, m, _ = translating_block
    N = model.domain.mesh.n_nodes
    assert m == pytest.approx(1.0 * 1.0 / N, rel=1e-12)  # ρ = 1, unit cube


@pytest.mark.parametrize("steps_per_contact", [20, 60])
def test_trapezoidal_impact_conserves_energy_and_rebounds(translating_block, steps_per_contact: int) -> None:  # noqa: ANN001
    """ρ∞ = 1: the measured rebound speed equals v₀ (1e-3) and E = ½mv² + E_c stays within 1e-3
    (measured: 2e-5 at 20 steps per contact, 7e-8 at 100). Contact duration = π√(m/k) ± 2 Δt."""
    model, rc, m, k = translating_block
    E, contact, v_out, v0, dt, T_c = _impact(model, rc, m, k, 1.0, steps_per_contact)
    assert np.abs(E - 1.0).max() <= 1e-3
    assert v_out == pytest.approx(-v0, rel=1e-3)
    assert abs(contact.sum() * dt - T_c) <= 2.0 * dt


def test_dissipative_impact_energy_error_vanishes_with_dt(translating_block) -> None:  # noqa: ANN001
    """ρ∞ = 0.8. Generalised-α has no discrete energy-decay guarantee for a piecewise-linear
    (one-sided) force: contact entry/exit inside a step gives an O(Δt²) energy error of either
    sign. Measured max(E/E₀) − 1 = 2.7e-4, 5.5e-5, 1.2e-5, 2.7e-6 at 20/40/80/160 steps per
    contact. Checked: the gain is small and converges at second order (no spurious energy source
    in the contact force), and the block rebounds with |v_out| ≈ |v₀|."""
    model, rc, m, k = translating_block
    gains = []
    for n in (40, 80):
        E, _, v_out, v0, _, _ = _impact(model, rc, m, k, 0.8, n)
        gains.append(max(E.max() - 1.0, 0.0))
        assert v_out == pytest.approx(-v0, rel=1e-3)
    assert gains[0] <= 1e-4
    assert gains[1] <= gains[0] / 3.0  # ≥ second order would give /4
