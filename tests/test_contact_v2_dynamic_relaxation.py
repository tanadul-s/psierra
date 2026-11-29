"""Phase 3: dynamic relaxation with contract-v2 contact (contract §3.4).

Reference: the static equilibrium of the same problem solved by
``NonlinearStaticAnalysis`` (Newton, verified in test_contact_v2_newton.py).
DR must reach the same state (it is a different algorithm for the same
stationarity condition f_int = f_ext − ∇E_c), never let the surface touch the
plane, and report contact-limited pseudo-steps.
"""

from __future__ import annotations

import numpy as np
import pytest

from _contact_v2_solver_helpers import DirichletManager, neohookean_block, top_bottom
from psierra.analysis.dynamic_relaxation import DynamicRelaxationAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle
from psierra.contact.surface import ContactSurface


def _problem(z0: float, load: float, with_contact: bool = True):  # noqa: ANN202
    dom = neohookean_block((2, 2, 2), origin=(0.0, 0.0, z0))
    X = dom.mesh.nodes
    top, bot = top_bottom(X)
    mgr = DirichletManager(dom.n_dofs)
    mgr.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
    contacts = []
    if with_contact:
        contacts = [ObstacleContact(ContactSurface.from_domain(dom), [PlaneObstacle([0, 0, 0], [0, 0, 1])],
                                    youngs_modulus=1.0e3, n_dofs=dom.n_dofs)]
    else:
        mgr.prescribe_dofs(3 * bot + 2, 0.0)
    f = np.zeros(dom.n_dofs)
    f[3 * top + 2] = -load / len(top)
    return dom, contacts, mgr, f


def _static(z0: float, load: float, with_contact: bool = True) -> np.ndarray:
    dom, contacts, mgr, f = _problem(z0, load, with_contact)
    res = NonlinearStaticAnalysis(dom).solve(mgr, f_ext=f, contact=contacts, n_steps=3, nr_iterations=60,
                                              nr_tol=1e-8, verbose=False, save_history=False)
    assert res.converged
    return dom.u.copy()


def test_dr_without_contact_matches_newton() -> None:
    """Control: the same block on a z-support, no contact."""
    u_ref = _static(0.0, 300.0, with_contact=False)
    dom, contacts, mgr, f = _problem(0.0, 300.0, with_contact=False)
    res = DynamicRelaxationAnalysis(dom).solve(mgr, f_ext=f, tol=1e-8, max_steps=5000, verbose=False)
    assert res.converged
    assert np.linalg.norm(dom.u - u_ref) / np.linalg.norm(u_ref) < 1e-5


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known limitation accepted 2026-11-29 (contract Phase 3 status): after the crash fix (repeated "
        "halving on inadmissible states, mass recomputed every pseudo-step) DR no longer raises but does not "
        "converge. Tester re-measurement (6000 pseudo-steps): relative residual 3.7 (z0 = 0.03, contact force "
        "352 vs load 300, 2868 CCD-limited steps) and 35 (z0 = 0.08: the block ends 0.092 above the plane, "
        "outside d̂, with zero contact force under a downward load; 2880 CCD-limited); at 20000 steps 71 and 2.0 "
        "(no convergence trend). Newton (NonlinearStaticAnalysis) is the supported solver for static contact."
    ),
)
@pytest.mark.parametrize("z0", [0.03, 0.08], ids=["start_inside_dhat", "start_outside_dhat"])
def test_dr_block_pressed_on_plane_matches_newton(z0: float) -> None:
    """Block loaded by 300 onto a rigid plane (barrier, d̂ ≈ 0.057).

    Measured: DynamicRelaxationAnalysis.solve raises ValueError('Element
    inversion detected', det F between −0.15 and −9.3 depending on start and
    load) for both starts, and for a load of 30 as well. Without contact the same block
    converges in 59 pseudo-steps. Suspected cause: the Gerschgorin mass is
    recomputed only when the candidate count changes (dynamic_relaxation.py,
    ``counts != n_candidates``), but the barrier stiffness grows without bound
    as the gap closes, so the explicit pseudo-dynamics becomes unstable; the
    inversion fallback halves the step once and re-raises.
    """
    u_ref = _static(z0, 300.0)
    dom, contacts, mgr, f = _problem(z0, 300.0)
    res = DynamicRelaxationAnalysis(dom).solve(mgr, f_ext=f, contact=contacts, tol=1e-6, max_steps=6000,
                                               verbose=False)
    assert res.converged
    x = dom.current_nodes
    assert x[:, 2].min() > 0.0
    assert np.linalg.norm(dom.u - u_ref) / np.linalg.norm(u_ref) < 1e-3
    oc = contacts[0]
    oc.update_candidates(x)
    assert -oc.compute_gradient(x)[2::3].sum() == pytest.approx(300.0, rel=1e-3)
