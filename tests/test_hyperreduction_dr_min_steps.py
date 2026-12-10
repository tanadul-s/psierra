"""``min_steps`` and ``last_relax_steps`` of the hyper-reduced dynamic relaxation solver count per ``relax`` call."""

from __future__ import annotations

import numpy as np
import pytest

from psierra.hyperreduction.dynamic_relaxation import HyperReducedDynamicRelaxationSolver


class _LinearModel:
    """Diagonal linear model f_int = k u with the interface the solver uses."""

    def __init__(self) -> None:
        self.k = np.array([1.0, 2.0, 5.0])
        self.n_modes = 3
        self.f_r_base = np.array([10.0, -4.0, 5.0])

    def compute_forces_and_stiffness(self, u_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.k * u_r, np.diag(self.k)


@pytest.mark.parametrize("min_steps", [1, 5, 12])
def test_min_steps_applies_to_every_relax_call(min_steps: int) -> None:
    model = _LinearModel()
    solver = HyperReducedDynamicRelaxationSolver(model, tol=1e-6, max_steps=500, min_steps=min_steps)
    total = 0
    for _ in range(4):  # the state is already converged from the second call on
        u = solver.relax()
        total += solver.last_relax_steps
        assert solver.converged
        assert min_steps <= solver.last_relax_steps <= 500
        np.testing.assert_allclose(u, model.f_r_base / model.k, rtol=1e-5)
    assert solver.steps_completed == total


def test_min_steps_argument_overrides_default_and_max_steps_caps() -> None:
    solver = HyperReducedDynamicRelaxationSolver(_LinearModel(), tol=1e-6, max_steps=500, min_steps=1)
    solver.relax()
    solver.relax(min_steps=9)
    assert solver.last_relax_steps >= 9
    solver.relax(min_steps=9, max_steps=4)
    assert solver.last_relax_steps == 4


def test_unconverged_relax_reports_its_own_steps() -> None:
    solver = HyperReducedDynamicRelaxationSolver(_LinearModel(), tol=1e-14, max_steps=3, min_steps=1)
    solver.relax()
    assert solver.last_relax_steps == 3 and not solver.converged
    solver.reset_state()
    assert solver.last_relax_steps == 0
