"""Newton with a singular, or not solvable, K_ff (docs/06, section 1.4; ``IncrementalPotentialSolver``).

``plane_force`` is a block 0.08 above a rigid plane, outside the barrier range, held only
in x and y and pushed down: K_ff has a zero-energy motion in z until contact begins.
"""

from __future__ import annotations

import platform
import sys

import numpy as np
import pytest
from _contact_solver_helpers import neohookean_block, scenario, top_bottom

from psierra.analysis.newton import IncrementalPotential, IncrementalPotentialSolver, NewtonSettings
from psierra.analysis.nonlinear_dynamic import NonlinearDynamicAnalysis
from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.solver import DirectSolver
from psierra.solver.base import SparseLinearSolver

needs_pardiso = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64", reason="PARDISO has no package for this platform"
)


@pytest.fixture(params=[pytest.param("pardiso", marks=needs_pardiso), "superlu"])
def backend(request) -> str:  # noqa: ANN001
    return request.param


class ScriptedSolver(SparseLinearSolver):
    """Real solver whose calls ``first <= call number < last`` raise ``error``; records the matrices."""

    def __init__(self, first: int = 0, last: float = np.inf, error: type = np.linalg.LinAlgError) -> None:
        self.inner = DirectSolver()
        self.first, self.last, self.error = first, last, error
        self.matrices: list = []

    @property
    def calls(self) -> int:
        return len(self.matrices)

    def solve(self, A, b):  # noqa: ANN001, ANN201
        number = self.calls
        self.matrices.append(A.copy())
        if self.first <= number < self.last:
            raise self.error("scripted failure")
        return self.inner.solve(A, b)


def _solve_static(name: str, linear_solver: SparseLinearSolver, load_factor: float = 1.0):  # noqa: ANN202
    dom, contacts, manager, f, n_steps = scenario(name)
    result = NonlinearStaticAnalysis(dom, linear_solver=linear_solver).solve(
        manager, f_ext=load_factor * f, contact=contacts, n_steps=n_steps, nr_iterations=60, verbose=False,
        save_history=False,
    )  # fmt: skip
    return dom, contacts[0], result


def test_block_pushed_onto_plane_from_a_distance(backend: str) -> None:
    """Displacements measured with the source before ``DirectSolver`` was rewritten (commit 108c2cf).

    Independent of them: the plane carries the whole load of 300 and nothing penetrates.
    """
    dom, contact, result = _solve_static("plane_force", DirectSolver(backend))
    assert result.converged, result.failure_reason
    u_z = dom.u.reshape(-1, 3)[:, 2]
    assert u_z.min() == pytest.approx(-0.2607349220765, rel=1e-8)
    assert u_z.mean() == pytest.approx(-0.1348579808836, rel=1e-8)
    assert np.linalg.norm(dom.u) == pytest.approx(0.8575261231298, rel=1e-8)
    x = dom.current_nodes
    contact.update_candidates(x)
    force = -contact.compute_gradient(x).reshape(-1, 3).sum(axis=0)
    np.testing.assert_allclose(force, [0.0, 0.0, 300.0], atol=300.0 * 1e-4)  # nr_tol
    assert x[:, 2].min() > 0.0


def test_block_pulled_away_from_plane_is_not_converged(backend: str) -> None:
    """The load has no equilibrium: regularization must not turn this into a 'solution'."""
    _, _, result = _solve_static("plane_force", DirectSolver(backend), load_factor=-1.0)
    assert not result.converged


def _start(name: str, settings: NewtonSettings, solver: SparseLinearSolver, u0: np.ndarray | None = None):  # noqa: ANN202
    dom, contacts, manager, f, _ = scenario(name)
    potential = IncrementalPotential(dom, contacts, linear_term=f)
    u0 = np.zeros(dom.n_dofs) if u0 is None else u0
    result = IncrementalPotentialSolver(solver, settings).solve(
        potential, u0, manager.free_dofs, manager.prescribed_dofs, manager.prescribed_values
    )
    return dom, u0, result


def test_regularization_sequence_and_report_when_all_attempts_fail() -> None:
    """K_ff, then K_ff + τI with τ = 1e-6 max|K_ii|, five attempts, ×10 each."""
    solver = ScriptedSolver()
    dom, u0, result = _start("plane_force", NewtonSettings(exact_contact_hessian=False), solver)
    assert not result.converged
    assert result.reason
    assert not result.step_history
    np.testing.assert_array_equal(result.u, u0)
    np.testing.assert_array_equal(dom.u, u0)
    assert solver.calls == 6
    K = solver.matrices[0].toarray()
    tau = 1e-6 * np.abs(np.diag(K)).max()
    for k, matrix in enumerate(solver.matrices[1:]):
        np.testing.assert_allclose(
            matrix.toarray() - K, tau * 10.0**k * np.eye(len(K)), atol=1e-14 * np.abs(K).max(), err_msg=f"attempt {k}"
        )


def test_static_analysis_reports_failure_of_all_attempts() -> None:
    dom, _, result = _solve_static("plane_force", ScriptedSolver())
    assert not result.converged
    np.testing.assert_array_equal(dom.u, 0.0)


def test_predictor_accepts_the_first_solvable_system_without_descent() -> None:
    class Ascent(ScriptedSolver):
        def solve(self, A, b):  # noqa: ANN001, ANN201
            super().solve(A, b)
            return -1e-9 * self.gradient_sign * np.ones(len(b))

    dom, _, manager, _, _ = scenario("plane_displacement")
    u0 = np.zeros(dom.n_dofs)
    u0[manager.free_dofs] = 1e-3 * np.sin(np.arange(len(manager.free_dofs)))  # so that g_f ≠ 0
    dom.update_state(u=u0)
    g = dom.assemble_internal_force_vector()[manager.free_dofs]  # no contact yet at z = 0.08
    assert abs(g.sum()) > 0.0
    for sign in (1.0, -1.0):  # one of the two is an ascent direction
        solver = Ascent(first=0, last=2)
        solver.gradient_sign = sign
        _, _, result = _start("plane_displacement", NewtonSettings(max_iterations=1), solver, u0)
        assert solver.calls == 3
        assert len(result.step_history) == 1


@pytest.mark.parametrize("exact", [True, False], ids=["exact_hessian", "projected_hessian"])
def test_out_of_memory_leaves_newton_at_once(exact: bool) -> None:
    solver = ScriptedSolver(error=MemoryError)
    with pytest.raises(MemoryError):
        _start("plane_force", NewtonSettings(exact_contact_hessian=exact), solver)
    assert solver.calls == 1


@pytest.mark.parametrize("with_contact", [False, True])
def test_dynamic_step_restores_last_accepted_state(with_contact: bool) -> None:
    def run(solver: ScriptedSolver, n_steps: int):  # noqa: ANN202
        if with_contact:
            dom, contacts, manager, f, _ = scenario("plane_force")
        else:
            dom, contacts = neohookean_block(), None
            top, bottom = top_bottom(dom.mesh.nodes)
            manager = DirichletManager(dom.n_dofs)
            manager.prescribe_dofs((3 * bottom[:, None] + np.arange(3)).ravel(), 0.0)
            f = np.zeros(dom.n_dofs)
            f[3 * top] = 10.0
        result = NonlinearDynamicAnalysis(dom, linear_solver=solver).solve(
            manager, f, dt=5e-3, n_steps=n_steps, contact=contacts, verbose=False
        )
        return dom, result

    good = ScriptedSolver(first=10**9)
    reference, result = run(good, 2)
    assert result.converged
    assert np.abs(reference.u).max() > 0.0
    dom, result = run(ScriptedSolver(first=good.calls), 3)
    assert not result.converged
    assert result.steps_completed == 2
    for name in ("u", "v", "a"):
        expected = getattr(reference, name)
        np.testing.assert_allclose(getattr(dom, name), expected, rtol=0, atol=1e-9 * np.abs(expected).max())
