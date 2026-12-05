"""Phase 1 gate: log-barrier, chain/product rules, smoothed Coulomb (contract §1.3, §1.6, §5).

Expected values come from the contract formulas
  b(s) = -(s - ŝ)^2 ln(s/ŝ) for 0 < s < ŝ, else 0      (ŝ = d̂^2)
  f1(y) = 2y/ε - y^2/ε^2 for y < ε, else 1,   f0' = f1
and from central finite differences.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from psierra.contact.barrier import BarrierPotential, PairEnergy, ScalarChainRule
from psierra.contact.distance import EdgeEdgeDistance, EdgeEdgeMollifier, PointTriangleDistance
from psierra.contact.friction import SmoothedCoulomb

FD_RTOL = 1e-6


def _scalar_fd(f, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return (f(x + h) - f(x - h)) / (2.0 * h)


# ---------------------------------------------------------------------------
# Barrier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dhat", [1e-3, 1.0, 1e3])
def test_barrier_closed_form_and_fd(dhat: float) -> None:
    barrier = BarrierPotential(dhat)
    s_hat = dhat**2
    s = s_hat * np.concatenate([np.geomspace(1e-8, 0.5, 60), 1.0 - np.geomspace(1e-3, 0.5, 40)])
    out = barrier.compute(s)
    np.testing.assert_allclose(out.value, -((s - s_hat) ** 2) * np.log(s / s_hat), rtol=1e-12)

    h = 1e-5 * np.minimum(s, s_hat - s)
    b1_fd = _scalar_fd(lambda v: barrier.compute(v).value, s, h)
    b2_fd = _scalar_fd(lambda v: barrier.compute(v).first, s, h)
    assert np.max(np.abs(b1_fd - out.first) / np.abs(out.first)) < FD_RTOL
    assert np.max(np.abs(b2_fd - out.second) / np.abs(out.second)) < FD_RTOL
    # Barrier is repulsive and convex on (0, ŝ).
    assert np.all(out.value > 0) and np.all(out.first < 0) and np.all(out.second > 0)


def test_barrier_c2_at_activation() -> None:
    dhat = 0.7
    barrier = BarrierPotential(dhat)
    s_hat = dhat**2
    at = barrier.compute(np.array([s_hat]))
    assert at.value[0] == 0.0 and at.first[0] == 0.0 and at.second[0] == 0.0
    # Approach from below: b = O(δ^3), b' = O(δ^2), b'' = O(δ) with δ = ŝ - s.
    # Leading terms: b ≈ δ^3/ŝ, b' ≈ -3δ^2/ŝ, b'' ≈ 6δ/ŝ.
    for rel in (1e-2, 1e-4, 1e-6):
        delta = rel * s_hat
        out = barrier.compute(np.array([s_hat - delta]))
        np.testing.assert_allclose(out.value[0], delta**3 / s_hat, rtol=5 * rel)
        np.testing.assert_allclose(out.first[0], -3 * delta**2 / s_hat, rtol=5 * rel)
        np.testing.assert_allclose(out.second[0], 6 * delta / s_hat, rtol=5 * rel)
    above = barrier.compute(s_hat * np.array([1.0 + 1e-12, 1.5, 10.0, 1e6]))
    assert np.all(above.value == 0) and np.all(above.first == 0) and np.all(above.second == 0)


def test_barrier_diverges_at_zero() -> None:
    dhat = 2.0
    s_hat = dhat**2
    barrier = BarrierPotential(dhat)
    s = s_hat * np.geomspace(1e-150, 1e-2, 50)
    b = barrier.compute(s).value
    assert np.all(np.diff(b) < 0)  # monotone: smaller distance, larger energy
    # b(s) ≈ ŝ^2 ln(ŝ/s) as s -> 0.
    np.testing.assert_allclose(b[0], s_hat**2 * np.log(1e150), rtol=1e-10)
    assert b[0] > 1e2 * s_hat**2


def test_barrier_invalid_input() -> None:
    barrier = BarrierPotential(1.0)
    for bad in (0.0, -1e-3, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            barrier.compute(np.array([0.5, bad]))
    for dhat in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            BarrierPotential(dhat)


# ---------------------------------------------------------------------------
# Chain and product rules on distance pairs
# ---------------------------------------------------------------------------


def _fd_pair(energy, q: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """FD gradient (from value) and Hessian (from gradient) of a PairEnergy-valued map."""
    n = len(q)
    E = np.eye(12)
    plus = (q[:, None, :] + h * E[None]).reshape(-1, 12)
    minus = (q[:, None, :] - h * E[None]).reshape(-1, 12)
    ep, em = energy(plus), energy(minus)
    g = (ep.value - em.value).reshape(n, 12) / (2 * h)
    H = np.swapaxes((ep.gradient - em.gradient).reshape(n, 12, 12) / (2 * h), 1, 2)
    return g, H


def _rel(a: np.ndarray, b: np.ndarray, axis) -> np.ndarray:
    return np.linalg.norm(a - b, axis=axis) / np.linalg.norm(b, axis=axis)


def _crossing_edges(rng: np.random.Generator, n: int, angle_range: tuple[float, float]) -> np.ndarray:
    qs = []
    for angle in np.geomspace(*angle_range, n):
        R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        b0 = [0.5 - 0.6 * np.cos(angle), -0.6 * np.sin(angle), 0.05]
        b1 = [0.5 + 0.6 * np.cos(angle), 0.6 * np.sin(angle), 0.05]
        x = np.vstack([[[0, 0, 0], [1, 0, 0]], b0, b1]) + 0.005 * rng.normal(size=(4, 3))
        qs.append((x @ R.T + rng.normal(size=3)).reshape(12))
    return np.array(qs)


def test_compose_barrier_point_triangle_fd() -> None:
    rng = np.random.default_rng(61)
    barrier = BarrierPotential(1.0)
    p = rng.uniform(-0.3, 1.0, size=(60, 3)) * [1, 1, 0] + [0, 0, 1] * rng.uniform(0.05, 0.35, size=(60, 1))
    tri = np.broadcast_to(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float), (60, 3, 3))
    q = np.concatenate([p[:, None], tri], axis=1).reshape(-1, 12)

    def energy(qq: np.ndarray) -> PairEnergy:
        x = qq.reshape(-1, 4, 3)
        d = PointTriangleDistance.compute(x[:, 0], x[:, 1:])
        return ScalarChainRule.compose(barrier.compute(d.value), d.gradient, d.hessian)

    e = energy(q)
    d = PointTriangleDistance.compute(p, tri)
    assert np.all(d.value < 1.0)  # all active
    h = 1e-7
    g_fd, H_fd = _fd_pair(energy, q, h)
    # Exclude stencils that change distance branch.
    E = np.eye(12)
    br = []
    for k in range(12):
        for sgn in (1, -1):
            xx = (q + sgn * h * E[k]).reshape(-1, 4, 3)
            br.append(PointTriangleDistance.compute_branch(xx[:, 0], xx[:, 1:]))
    clean = np.all(np.array([b.reshape(-1) for b in br]) == d.branch[None], axis=0)
    assert clean.sum() > 40
    assert np.max(_rel(g_fd, e.gradient, 1)[clean]) < FD_RTOL
    assert np.max(_rel(H_fd, e.hessian, (1, 2))[clean]) < FD_RTOL
    # compute_pair_energy is the same composition.
    pe = barrier.compute_pair_energy(d.value, d.gradient, d.hessian)
    np.testing.assert_allclose(pe.value, e.value, rtol=1e-14)
    np.testing.assert_allclose(pe.gradient, e.gradient, rtol=1e-12, atol=1e-14)
    # Value FD also against an independent composition b(s(q)) evaluated by hand.
    s_hat = 1.0
    np.testing.assert_allclose(e.value, -((d.value - s_hat) ** 2) * np.log(d.value / s_hat), rtol=1e-12)


def test_multiply_mollified_edge_edge_barrier_fd() -> None:
    """e(q) = m(q) b(s(q)) for near-parallel crossing edges (mollifier active)."""
    rng = np.random.default_rng(62)
    q = _crossing_edges(rng, 30, (3e-3, 0.05))
    x = q.reshape(-1, 4, 3)
    eps = EdgeEdgeMollifier.compute_threshold(x[:, :2], x[:, 2:])
    barrier = BarrierPotential(0.2)

    # FD stencils are generated pair-major, so repeat eps per stencil point.
    def energy_stencil(qq: np.ndarray) -> PairEnergy:
        xx = qq.reshape(-1, 4, 3)
        reps = len(xx) // len(eps)
        e_rep = np.repeat(eps, reps) if reps > 1 else eps
        d = EdgeEdgeDistance.compute(xx[:, :2], xx[:, 2:])
        b = ScalarChainRule.compose(barrier.compute(d.value), d.gradient, d.hessian)
        m = EdgeEdgeMollifier.compute(xx[:, :2], xx[:, 2:], e_rep)
        return ScalarChainRule.multiply(PairEnergy(m.value, m.gradient, m.hessian), b)

    e = energy_stencil(q)
    d = EdgeEdgeDistance.compute(x[:, :2], x[:, 2:])
    m = EdgeEdgeMollifier.compute(x[:, :2], x[:, 2:], eps)
    assert np.all(d.value < 0.04)
    assert np.sum(m.value < 1) >= 20
    np.testing.assert_allclose(e.value, m.value * barrier.compute(d.value).value, rtol=1e-13)

    h = 1e-7
    g_fd, H_fd = _fd_pair(energy_stencil, q, h)
    E = np.eye(12)
    w = np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 2])
    inside = np.sum(w * w, axis=1) < eps
    clean = np.ones(len(q), dtype=bool)
    for k in range(12):
        for sgn in (1, -1):
            xx = (q + sgn * h * E[k]).reshape(-1, 4, 3)
            ww = np.cross(xx[:, 1] - xx[:, 0], xx[:, 3] - xx[:, 2])
            clean &= (np.sum(ww * ww, axis=1) < eps) == inside
            clean &= EdgeEdgeDistance.compute_branch(xx[:, :2], xx[:, 2:]) == d.branch
    assert clean.sum() >= 20
    assert np.max(_rel(g_fd, e.gradient, 1)[clean]) < FD_RTOL
    assert np.max(_rel(H_fd, e.hessian, (1, 2))[clean]) < FD_RTOL


def test_chain_rule_generic_scalars() -> None:
    """compose/multiply on analytic scalar functions of a known s(q) = |q|^2."""
    from psierra.contact.barrier import ScalarDerivatives

    rng = np.random.default_rng(63)
    q = rng.normal(size=(20, 12))
    s = np.sum(q * q, axis=1)
    gs = 2 * q
    Hs = np.broadcast_to(2 * np.eye(12), (20, 12, 12))
    f = ScalarDerivatives(np.sin(s), np.cos(s), -np.sin(s))
    e = ScalarChainRule.compose(f, gs, Hs)
    np.testing.assert_allclose(e.gradient, np.cos(s)[:, None] * 2 * q, rtol=1e-14)
    H_ref = -np.sin(s)[:, None, None] * 4 * np.einsum("ni,nj->nij", q, q) + np.cos(s)[:, None, None] * 2 * np.eye(12)
    np.testing.assert_allclose(e.hessian, H_ref, rtol=1e-12, atol=1e-14)
    # Product with a linear function l(q) = c . q.
    c = rng.normal(size=12)
    lin = PairEnergy(q @ c, np.broadcast_to(c, (20, 12)), np.zeros((20, 12, 12)))
    p = ScalarChainRule.multiply(lin, e)
    np.testing.assert_allclose(p.value, (q @ c) * np.sin(s), rtol=1e-13)
    np.testing.assert_allclose(p.gradient, c * np.sin(s)[:, None] + (q @ c)[:, None] * e.gradient, rtol=1e-12)
    H_p = (q @ c)[:, None, None] * H_ref + np.einsum("i,nj->nij", c, e.gradient) + np.einsum("ni,j->nij", e.gradient, c)
    np.testing.assert_allclose(p.hessian, H_p, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(p.hessian, np.swapaxes(p.hessian, 1, 2), atol=1e-13)


# ---------------------------------------------------------------------------
# Smoothed Coulomb friction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [1e-6, 1e-3, 1.0, 10.0])
def test_friction_closed_form_and_fd(eps: float) -> None:
    fr = SmoothedCoulomb(eps)
    y = eps * np.concatenate([np.linspace(0.01, 0.99, 50), np.linspace(1.01, 5.0, 30)])
    out = fr.compute(y)
    smooth = y < eps
    f1_ref = np.where(smooth, 2 * y / eps - y**2 / eps**2, 1.0)
    np.testing.assert_allclose(out.f1, f1_ref, rtol=1e-13)
    h = 1e-6 * eps
    f0_d = _scalar_fd(lambda v: fr.compute(v).f0, y, h)
    f1_d = _scalar_fd(lambda v: fr.compute(v).f1, y, h)
    np.testing.assert_allclose(f0_d, out.f1, rtol=FD_RTOL, atol=0)
    np.testing.assert_allclose(f1_d[smooth], out.f2[smooth], rtol=FD_RTOL)
    np.testing.assert_allclose(f1_d[~smooth], 0.0, atol=1e-12)
    np.testing.assert_array_equal(out.f2[~smooth], 0.0)
    np.testing.assert_allclose(out.f0[~smooth], y[~smooth], rtol=1e-14)  # f0 = y beyond ε
    np.testing.assert_allclose(out.f1_over_y * y, out.f1, rtol=1e-13)
    assert np.all((out.f1 >= 0) & (out.f1 <= 1))


def test_friction_continuity_at_eps() -> None:
    eps = 0.3
    fr = SmoothedCoulomb(eps)
    at = fr.compute(np.array([eps]))
    for delta in (1e-4, 1e-6, 1e-8):
        below = fr.compute(np.array([eps * (1 - delta)]))
        above = fr.compute(np.array([eps * (1 + delta)]))
        # C^0 of f0, f1 and f2 (=> f0 is C^2): jumps vanish linearly (or faster) in δ.
        assert abs(below.f0[0] - above.f0[0]) <= 3 * eps * delta
        assert abs(below.f1[0] - above.f1[0]) <= 3 * delta
        assert abs(below.f2[0] - above.f2[0]) <= 3 * delta / eps
    assert at.f0[0] == pytest.approx(eps, rel=1e-15)
    assert at.f1[0] == 1.0 and at.f2[0] == 0.0


def test_friction_at_zero_slip() -> None:
    eps = 2e-3
    out = SmoothedCoulomb(eps).compute(np.array([0.0, 1e-300]))
    assert out.f1[0] == 0.0
    assert np.all(np.isfinite(out.f1_over_y))
    np.testing.assert_allclose(out.f1_over_y, 2.0 / eps, rtol=1e-12)
    np.testing.assert_allclose(out.f2[0], 2.0 / eps, rtol=1e-14)
    # f1/y is continuous at 0 from the right.
    small = SmoothedCoulomb(eps).compute(np.array([1e-9 * eps]))
    np.testing.assert_allclose(small.f1 / (1e-9 * eps), out.f1_over_y[0], rtol=1e-8)


def test_friction_invalid_input() -> None:
    fr = SmoothedCoulomb(1.0)
    for bad in (-1e-12, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            fr.compute(np.array([0.1, bad]))
    for eps in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            SmoothedCoulomb(eps)


# ---------------------------------------------------------------------------
# Barrier: scale invariance in d̂
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lam", [1e-4, 0.37, 1e5])
def test_barrier_scale_invariance(lam: float) -> None:
    """b(λ²s; λ²ŝ) = λ⁴ b(s; ŝ), b' scales by λ², b'' is scale-free (b is homogeneous in (s, ŝ))."""
    dhat = 0.8
    s = dhat**2 * np.concatenate([np.geomspace(1e-10, 0.999, 80), [1.0, 1.7]])
    ref = BarrierPotential(dhat).compute(s)
    out = BarrierPotential(lam * dhat).compute(lam**2 * s)
    np.testing.assert_allclose(out.value, lam**4 * ref.value, rtol=1e-11, atol=0)
    np.testing.assert_allclose(out.first, lam**2 * ref.first, rtol=1e-11, atol=0)
    np.testing.assert_allclose(out.second, ref.second, rtol=1e-11, atol=0)
    # Contract §1.3 normalisation: b/d̂² has units L² and scales by λ².
    np.testing.assert_allclose(out.value / (lam * dhat) ** 2, lam**2 * ref.value / dhat**2, rtol=1e-11)


# ---------------------------------------------------------------------------
# Barrier pair energies on every distance branch: FD and momentum balance
# ---------------------------------------------------------------------------

_TRI0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_EA0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
# One configuration per branch, all within distance < 0.7 (barrier active for d̂ = 1).
_PT_CONFIG = {
    "PP0": [-0.3, -0.25, 0.2],
    "PP1": [1.3, -0.2, 0.15],
    "PP2": [-0.2, 1.3, -0.15],
    "PE01": [0.5, -0.3, 0.2],
    "PE12": [0.7, 0.6, -0.2],
    "PE20": [-0.3, 0.45, 0.2],
    "PT": [0.25, 0.3, 0.4],
}
_EE_CONFIG = {
    "EE": [[0.5, -0.5, 0.3], [0.4, 0.5, 0.3]],
    "A0B0": [[-0.3, -0.3, 0.2], [-1.3, -1.3, 0.4]],
    "A0B1": [[-1.3, -1.3, 0.4], [-0.3, -0.3, 0.2]],
    "A1B0": [[1.3, 0.3, 0.2], [2.3, 1.3, 0.3]],
    "A1B1": [[2.3, 1.3, 0.3], [1.3, 0.3, 0.2]],
    "A0EB": [[-0.3, -1.0, 0.2], [-0.3, 1.0, 0.2]],
    "A1EB": [[1.3, -1.0, 0.2], [1.3, 1.0, 0.2]],
    "B0EA": [[0.5, 0.3, 0.2], [0.5, 1.3, 1.2]],
    "B1EA": [[0.5, 1.3, 1.2], [0.5, 0.3, 0.2]],
}


def _random_rigid(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return Rotation.random(random_state=rng.integers(1 << 31)).as_matrix(), rng.normal(size=3)


def _pair_configs(kind: str, rng: np.random.Generator, n: int, gap_scale: float) -> np.ndarray:
    """Jittered, rigidly moved configurations; the gap vector is scaled by ``gap_scale``."""
    table = _PT_CONFIG if kind == "pt" else _EE_CONFIG
    qs = []
    for cfg in table.values():
        for _ in range(n):
            if kind == "pt":
                x = np.vstack([cfg, _TRI0]) + 0.02 * rng.normal(size=(4, 3))
                c, _, _ = PointTriangleDistance.compute_closest_points(x[None, 0], x[None, 1:])
                x[0] = c[0] + gap_scale * (x[0] - c[0])
            else:
                x = np.vstack([_EA0, cfg]) + 0.02 * rng.normal(size=(4, 3))
                # Translate edge b toward edge a along the closest-point direction.
                d = EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
                g_b0 = d.gradient[0, 6:9] + d.gradient[0, 9:12]  # = -2 r  (r = a* - b*)
                x[2:] += (1.0 - gap_scale) * (-0.5 * g_b0)
            R, t = _random_rigid(rng)
            qs.append((x @ R.T + t).reshape(12))
    return np.array(qs)


def _barrier_energy(kind: str, barrier: BarrierPotential, eps_x: np.ndarray | None):
    def energy(qq: np.ndarray) -> PairEnergy:
        x = qq.reshape(-1, 4, 3)
        if kind == "pt":
            d = PointTriangleDistance.compute(x[:, 0], x[:, 1:])
            return barrier.compute_pair_energy(d.value, d.gradient, d.hessian)
        d = EdgeEdgeDistance.compute(x[:, :2], x[:, 2:])
        b = barrier.compute_pair_energy(d.value, d.gradient, d.hessian)
        reps = len(x) // len(eps_x)
        m = EdgeEdgeMollifier.compute(x[:, :2], x[:, 2:], np.repeat(eps_x, reps))
        return ScalarChainRule.multiply(PairEnergy(m.value, m.gradient, m.hessian), b)

    return energy


def _branch(kind: str, qq: np.ndarray) -> np.ndarray:
    x = qq.reshape(-1, 4, 3)
    if kind == "pt":
        return PointTriangleDistance.compute_branch(x[:, 0], x[:, 1:])
    return EdgeEdgeDistance.compute_branch(x[:, :2], x[:, 2:])


@pytest.mark.parametrize("kind", ["pt", "ee"])
@pytest.mark.parametrize("gap_scale", [1.0, 1e-2])
def test_barrier_pair_energy_fd_every_branch(kind: str, gap_scale: float) -> None:
    """e = b(s(q)) (PT) and e = m(q) b(s(q)) (EE), FD on every branch, incl. d ≈ 1e-2 d̂."""
    rng = np.random.default_rng(64)
    q = _pair_configs(kind, rng, 6, gap_scale)
    x = q.reshape(-1, 4, 3)
    eps_x = EdgeEdgeMollifier.compute_threshold(x[:, :2], x[:, 2:]) if kind == "ee" else None
    barrier = BarrierPotential(1.0)
    energy = _barrier_energy(kind, barrier, eps_x)
    e = energy(q)
    branch = _branch(kind, q)
    assert len(set(branch.tolist())) == (7 if kind == "pt" else 9), "not every branch exercised"
    s = (
        PointTriangleDistance.compute(x[:, 0], x[:, 1:])
        if kind == "pt"
        else EdgeEdgeDistance.compute(x[:, :2], x[:, 2:])
    ).value
    assert np.all(s < 1.0) and np.all(e.value > 0)

    h = 1e-5 * np.sqrt(s.min())
    n = len(q)
    E = np.eye(12)
    plus = (q[:, None, :] + h * E[None]).reshape(-1, 12)
    minus = (q[:, None, :] - h * E[None]).reshape(-1, 12)
    ep, em = energy(plus), energy(minus)
    g_fd = (ep.value - em.value).reshape(n, 12) / (2 * h)
    H_fd = np.swapaxes((ep.gradient - em.gradient).reshape(n, 12, 12) / (2 * h), 1, 2)
    clean = np.all(_branch(kind, plus).reshape(n, 12) == branch[:, None], axis=1)
    clean &= np.all(_branch(kind, minus).reshape(n, 12) == branch[:, None], axis=1)
    assert clean.sum() >= 0.8 * n
    g_err = np.linalg.norm(g_fd - e.gradient, axis=1) / np.linalg.norm(e.gradient, axis=1)
    H_err = np.linalg.norm(H_fd - e.hessian, axis=(1, 2)) / np.linalg.norm(e.hessian, axis=(1, 2))
    assert np.max(g_err[clean]) < FD_RTOL, np.max(g_err[clean])
    assert np.max(H_err[clean]) < FD_RTOL, np.max(H_err[clean])

    # Momentum balance of the pair force f = -grad e (rigid-motion invariance of e).
    g = e.gradient.reshape(-1, 4, 3)
    scale = np.linalg.norm(e.gradient, axis=1)
    lever = np.max(np.linalg.norm(x, axis=2), axis=1)
    assert np.max(np.linalg.norm(g.sum(axis=1), axis=1) / scale) < 1e-11
    assert np.max(np.linalg.norm(np.cross(x, g).sum(axis=1), axis=1) / (scale * lever)) < 1e-11


# ---------------------------------------------------------------------------
# Smoothed Coulomb: limits, monotonicity, and the vector potential f0(|u|)
# ---------------------------------------------------------------------------


def test_friction_limits_and_shape() -> None:
    """f1 rises monotonically from 0 to the Coulomb limit 1; f0 is convex; f1 -> 1 for y >> ε."""
    eps = 0.04
    fr = SmoothedCoulomb(eps)
    y = np.concatenate([[0.0], np.geomspace(1e-12, 1e3, 400)]) * eps
    out = fr.compute(y)
    assert out.f1[0] == 0.0 and out.f0[0] == pytest.approx(eps / 3, rel=1e-15)
    assert np.all(np.diff(out.f1) >= 0), "f1 must be nondecreasing (no friction overshoot)"
    assert np.all(out.f2 >= 0), "f0 must be convex"
    assert np.all(np.diff(out.f0) >= 0)
    np.testing.assert_array_equal(out.f1[y >= eps], 1.0)
    # Small slip: f1 ≈ 2y/ε (linear 'stick' stiffness 2μλ/ε).
    small = y[(y > 0) & (y < 1e-6 * eps)]
    np.testing.assert_allclose(fr.compute(small).f1, 2 * small / eps, rtol=1e-5)
    # Scale invariance: f1(λy; λε) = f1(y; ε), f0 scales by λ.
    lam = 7.3
    big = SmoothedCoulomb(lam * eps).compute(lam * y)
    np.testing.assert_allclose(big.f1, out.f1, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(big.f0, lam * out.f0, rtol=1e-12)


@pytest.mark.parametrize("ratio", [1e-6, 1e-3, 0.3, 0.999, 1.001, 4.0])
def test_friction_vector_potential_fd(ratio: float) -> None:
    """Phase 2 uses E(u) = f0(|u|), u ∈ R²: ∇E = (f1/y) u and
    ∇²E = (f1/y) I + (f2 - f1/y) u uᵀ / y². Verified by FD around y = ratio·ε."""
    eps = 2e-3
    fr = SmoothedCoulomb(eps)
    rng = np.random.default_rng(65)
    ang = rng.uniform(0, 2 * np.pi, 20)
    u = ratio * eps * np.column_stack([np.cos(ang), np.sin(ang)])

    def grad(uu: np.ndarray) -> np.ndarray:
        y = np.linalg.norm(uu, axis=1)
        return fr.compute(y).f1_over_y[:, None] * uu

    y = np.linalg.norm(u, axis=1)
    out = fr.compute(y)
    H = out.f1_over_y[:, None, None] * np.eye(2) + ((out.f2 - out.f1_over_y) / y**2)[:, None, None] * np.einsum(
        "ni,nj->nij", u, u
    )
    y0 = float(y.min())
    E = np.eye(2)
    g = grad(u)
    # FD of f0 (which carries the constant ε/3) has relative roundoff ~ 1e-16 (ε/y)² y/h, so
    # the value -> gradient check is only meaningful for y >~ 1e-3 ε; below that the
    # closed form f1/y = 2/ε - y/ε² is checked in test_friction_at_zero_slip.
    if ratio >= 1e-3:
        h_g = min(1e-2 * y0, 1e-4 * eps, 0.1 * abs(y0 - eps))
        g_fd = np.column_stack(
            [
                (
                    fr.compute(np.linalg.norm(u + h_g * e, axis=1)).f0
                    - fr.compute(np.linalg.norm(u - h_g * e, axis=1)).f0
                )
                / (2 * h_g)
                for e in E
            ]
        )
        assert np.max(np.linalg.norm(g_fd - g, axis=1) / np.linalg.norm(g, axis=1)) < FD_RTOL
    h = 1e-4 * min(y0, abs(y0 - eps))
    H_fd = np.stack([(grad(u + h * e) - grad(u - h * e)) / (2 * h) for e in E], axis=2)
    assert np.max(np.linalg.norm(H_fd - H, axis=(1, 2)) / np.linalg.norm(H, axis=(1, 2))) < FD_RTOL
    # Friction force magnitude |∇E| = f1(y) <= 1 (Coulomb bound μλ after scaling).
    assert np.all(np.linalg.norm(g, axis=1) <= 1.0 + 1e-15)


def test_barrier_does_not_detect_tunnelling_discrete_step() -> None:
    """Module docstring (barrier.py): non-penetration holds only along continuous paths;
    a discrete step can jump over s = 0 and needs the CCD step bound (contract §1.5).

    A point moves from 0.05 above a triangle's interior to 0.05 below it in one step:
    s, b(s) and |grad| are identical at both ends and finite, while the straight path
    passes through s = 0 (b = +inf is never evaluated)."""
    tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    barrier = BarrierPotential(0.1)
    start = PointTriangleDistance.compute(np.array([[0.2, 0.2, 0.05]]), tri)
    end = PointTriangleDistance.compute(np.array([[0.2, 0.2, -0.05]]), tri)
    b0, b1 = barrier.compute(start.value), barrier.compute(end.value)
    assert np.isfinite(b0.value[0]) and b0.value[0] > 0.0
    np.testing.assert_allclose(b1.value, b0.value, rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(end.gradient), np.linalg.norm(start.gradient), rtol=1e-14)
    # The barrier force at the end pushes the point further through (away from the triangle,
    # on the wrong side): gradient w.r.t. the point has the sign of its z offset.
    assert start.gradient[0, 2] > 0.0 and end.gradient[0, 2] < 0.0
    midway = PointTriangleDistance.compute(np.array([[0.2, 0.2, 0.0]]), tri)
    assert midway.value[0] == 0.0
