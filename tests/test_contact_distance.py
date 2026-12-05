"""Phase 1 gate: primitive squared distances (contract §1.2, §5).

Independent verification of ``psierra.contact.distance``:

- central finite differences (value -> gradient, gradient -> Hessian) on every
  ``PointTriangleBranch`` and ``EdgeEdgeBranch``, with configurations built
  deliberately per branch and stencils that straddle a branch boundary excluded;
- reference distances from an independent active-set enumeration of the convex
  QP min_z |r(z)|^2 (exact) and from dense sampling refined by scipy.optimize;
- invariance (translation, rotation), linear/angular momentum of the gradient,
  Hessian symmetry, closest-point properties, invalid input;
- edge–edge mollifier (Li et al. 2020, IPC supplement): FD, limits, continuity.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from psierra.contact.distance import (
    EdgeEdgeBranch,
    EdgeEdgeDistance,
    EdgeEdgeMollifier,
    PointTriangleBranch,
    PointTriangleDistance,
    TriangleRegion,
)

FD_RTOL = 1e-6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rigid(rng: np.random.Generator, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
    t = rng.normal(size=3) * scale
    return R, t


def _pt_eval(q: np.ndarray):
    """q (N, 12) = [p, t0, t1, t2] -> SquaredDistance."""
    x = q.reshape(-1, 4, 3)
    return PointTriangleDistance.compute(x[:, 0], x[:, 1:])


def _ee_eval(q: np.ndarray):
    """q (N, 12) = [a0, a1, b0, b1] -> SquaredDistance."""
    x = q.reshape(-1, 4, 3)
    return EdgeEdgeDistance.compute(x[:, :2], x[:, 2:])


def _fd_check(evaluate, q: np.ndarray, h: np.ndarray):
    """Central FD of value->gradient and gradient->Hessian.

    Returns (grad_err, hess_err, same_branch, result) where errors are per-sample
    relative Frobenius errors and ``same_branch`` is True when every stencil
    point q ± h e_k lies on the branch of q.
    """
    n = len(q)
    res = evaluate(q)
    E = np.eye(12)
    hk = h[:, None, None] * E[None]  # (N, 12, 12)
    plus = (q[:, None, :] + hk).reshape(-1, 12)
    minus = (q[:, None, :] - hk).reshape(-1, 12)
    rp, rm = evaluate(plus), evaluate(minus)
    vp, vm = rp.value.reshape(n, 12), rm.value.reshape(n, 12)
    gp, gm = rp.gradient.reshape(n, 12, 12), rm.gradient.reshape(n, 12, 12)
    g_fd = (vp - vm) / (2.0 * h[:, None])
    H_fd = np.swapaxes((gp - gm) / (2.0 * h[:, None, None]), 1, 2)  # column k = dg/dq_k
    same = np.all(rp.branch.reshape(n, 12) == res.branch[:, None], axis=1) & np.all(
        rm.branch.reshape(n, 12) == res.branch[:, None], axis=1
    )
    g_err = np.linalg.norm(g_fd - res.gradient, axis=1) / np.linalg.norm(res.gradient, axis=1)
    H_err = np.linalg.norm(H_fd - res.hessian, axis=(1, 2)) / np.linalg.norm(res.hessian, axis=(1, 2))
    return g_err, H_err, same, res


# Canonical configurations per branch, in a frame where the triangle is
# (0,0,0), (1,0,0), (0,1,0) and edge a is (0,0,0)-(1,0,0).
_PT_POINTS = {
    PointTriangleBranch.POINT_TRIANGLE: [0.25, 0.3, 0.4],
    PointTriangleBranch.POINT_POINT_0: [-0.5, -0.4, 0.3],
    PointTriangleBranch.POINT_POINT_1: [1.5, -0.3, 0.2],
    PointTriangleBranch.POINT_POINT_2: [-0.3, 1.5, -0.2],
    PointTriangleBranch.POINT_EDGE_01: [0.5, -0.5, 0.3],
    PointTriangleBranch.POINT_EDGE_12: [0.8, 0.7, -0.3],
    PointTriangleBranch.POINT_EDGE_20: [-0.5, 0.45, 0.3],
}
_EE_B = {
    EdgeEdgeBranch.EDGE_EDGE: [[0.5, -0.5, 1.0], [0.4, 0.5, 1.0]],
    EdgeEdgeBranch.A0_B0: [[-0.5, -0.5, 0.5], [-1.5, -1.5, 0.7]],
    EdgeEdgeBranch.A0_B1: [[-1.5, -1.5, 0.7], [-0.5, -0.5, 0.5]],
    EdgeEdgeBranch.A1_B0: [[1.5, 0.5, 0.5], [2.5, 1.5, 0.6]],
    EdgeEdgeBranch.A1_B1: [[2.5, 1.5, 0.6], [1.5, 0.5, 0.5]],
    EdgeEdgeBranch.A0_EDGE_B: [[-0.5, -1.0, 0.5], [-0.5, 1.0, 0.5]],
    EdgeEdgeBranch.A1_EDGE_B: [[1.5, -1.0, 0.5], [1.5, 1.0, 0.5]],
    EdgeEdgeBranch.B0_EDGE_A: [[0.5, 0.3, 0.5], [0.5, 1.3, 1.5]],
    EdgeEdgeBranch.B1_EDGE_A: [[0.5, 1.3, 1.5], [0.5, 0.3, 0.5]],
}
_TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_EDGE_A = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])


def _pt_samples(rng: np.random.Generator, branch: int, n: int, scale: float = 1.0, jitter: float = 0.08):
    qs = []
    for _ in range(n):
        x = np.vstack([_PT_POINTS[branch], _TRI]) + jitter * rng.normal(size=(4, 3))
        R, t = _rigid(rng)
        qs.append(((x @ R.T + t) * scale).reshape(12))
    return np.array(qs)


def _ee_samples(rng: np.random.Generator, branch: int, n: int, scale: float = 1.0, jitter: float = 0.08):
    qs = []
    for _ in range(n):
        x = np.vstack([_EDGE_A, _EE_B[branch]]) + jitter * rng.normal(size=(4, 3))
        R, t = _rigid(rng)
        qs.append(((x @ R.T + t) * scale).reshape(12))
    return np.array(qs)


# --- independent reference: exact enumeration of the convex QP -------------


def _ref_point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    t = np.clip(np.dot(p - a, d) / np.dot(d, d), 0.0, 1.0)
    r = p - a - t * d
    return float(r @ r)


def _ref_point_triangle(p: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> float:
    """min over the triangle = interior stationary point if feasible, else min over the 3 edges."""
    e1, e2 = t1 - t0, t2 - t0
    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
    uv = np.linalg.solve(G, np.array([e1 @ (p - t0), e2 @ (p - t0)]))
    cands = [_ref_point_segment(p, t0, t1), _ref_point_segment(p, t1, t2), _ref_point_segment(p, t2, t0)]
    if uv[0] >= 0 and uv[1] >= 0 and uv.sum() <= 1:
        r = p - t0 - uv[0] * e1 - uv[1] * e2
        cands.append(float(r @ r))
    return min(cands)


def _ref_segment_segment(a0, a1, b0, b1) -> float:
    da, db, r = a1 - a0, b1 - b0, a0 - b0
    cands = [
        _ref_point_segment(a0, b0, b1),
        _ref_point_segment(a1, b0, b1),
        _ref_point_segment(b0, a0, a1),
        _ref_point_segment(b1, a0, a1),
    ]
    G = np.array([[da @ da, -da @ db], [-da @ db, db @ db]])
    if np.linalg.cond(G) < 1e12:
        uv = np.linalg.solve(G, np.array([-da @ r, db @ r]))
        if 0 <= uv[0] <= 1 and 0 <= uv[1] <= 1:
            res = a0 + uv[0] * da - b0 - uv[1] * db
            cands.append(float(res @ res))
    return min(cands)


def _sampled_point_triangle(p, t0, t1, t2) -> float:
    """Dense barycentric sampling refined with SLSQP (independent of any closed form)."""
    g = np.linspace(0.0, 1.0, 61)
    U, V = np.meshgrid(g, g)
    mask = U + V <= 1.0
    U, V = U[mask], V[mask]
    pts = t0 + U[:, None] * (t1 - t0) + V[:, None] * (t2 - t0)
    k = int(np.argmin(np.sum((pts - p) ** 2, axis=1)))

    def f(z):
        r = p - t0 - z[0] * (t1 - t0) - z[1] * (t2 - t0)
        return r @ r

    out = minimize(
        f,
        [U[k], V[k]],
        method="SLSQP",
        bounds=[(0, 1), (0, 1)],
        constraints=[{"type": "ineq", "fun": lambda z: 1 - z[0] - z[1]}],
        options={"ftol": 1e-15, "maxiter": 200},
    )
    return float(min(out.fun, f([U[k], V[k]])))


def _sampled_segment_segment(a0, a1, b0, b1) -> float:
    g = np.linspace(0.0, 1.0, 81)
    U, V = np.meshgrid(g, g)
    P = a0 + U.reshape(-1, 1) * (a1 - a0) - b0 - V.reshape(-1, 1) * (b1 - b0)
    k = int(np.argmin(np.sum(P**2, axis=1)))

    def f(z):
        r = a0 + z[0] * (a1 - a0) - b0 - z[1] * (b1 - b0)
        return r @ r

    out = minimize(
        f,
        [U.ravel()[k], V.ravel()[k]],
        method="L-BFGS-B",
        bounds=[(0, 1), (0, 1)],
        options={"ftol": 1e-16, "gtol": 1e-14, "maxiter": 500},
    )
    return float(min(out.fun, f([U.ravel()[k], V.ravel()[k]])))


# ---------------------------------------------------------------------------
# Finite differences on every branch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_point_triangle_fd_every_branch(scale: float) -> None:
    rng = np.random.default_rng(11)
    for branch in PointTriangleBranch:
        q = _pt_samples(rng, branch, 24, scale)
        g_err, H_err, same, res = _fd_check(_pt_eval, q, np.full(len(q), 1e-6 * scale))
        ok = same & (res.branch == branch)
        assert ok.sum() >= 12, f"{branch.name}: only {ok.sum()} samples on branch with clean stencil"
        assert np.max(g_err[ok]) < FD_RTOL, f"{branch.name} gradient FD err {np.max(g_err[ok]):.2e}"
        assert np.max(H_err[ok]) < FD_RTOL, f"{branch.name} Hessian FD err {np.max(H_err[ok]):.2e}"


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_edge_edge_fd_every_branch(scale: float) -> None:
    rng = np.random.default_rng(12)
    for branch in EdgeEdgeBranch:
        q = _ee_samples(rng, branch, 24, scale)
        g_err, H_err, same, res = _fd_check(_ee_eval, q, np.full(len(q), 1e-6 * scale))
        ok = same & (res.branch == branch)
        assert ok.sum() >= 12, f"{branch.name}: only {ok.sum()} samples on branch with clean stencil"
        assert np.max(g_err[ok]) < FD_RTOL, f"{branch.name} gradient FD err {np.max(g_err[ok]):.2e}"
        assert np.max(H_err[ok]) < FD_RTOL, f"{branch.name} Hessian FD err {np.max(H_err[ok]):.2e}"


def test_fd_random_configurations_cover_all_branches() -> None:
    """Unstructured random pairs: every branch that appears is FD-consistent."""
    rng = np.random.default_rng(13)
    for evaluate, enum in ((_pt_eval, PointTriangleBranch), (_ee_eval, EdgeEdgeBranch)):
        q = rng.normal(size=(800, 12))
        g_err, H_err, same, res = _fd_check(evaluate, q, np.full(len(q), 1e-6))
        assert np.all(np.isfinite(res.value))
        assert np.max(g_err[same]) < FD_RTOL
        assert np.max(H_err[same]) < FD_RTOL
        counts = np.bincount(res.branch[same], minlength=len(enum))
        # Every branch must be exercised by a meaningful number of clean samples,
        # not just once (a single lucky sample would make the check vacuous).
        assert np.all(counts >= 10), f"under-sampled branches: {dict(zip([b.name for b in enum], counts))}"


def test_near_zero_distance_fd() -> None:
    """Distance ~1e-8: PT face/edge/vertex and EE interior stay finite and FD-consistent."""
    rng = np.random.default_rng(14)
    d = 1e-8
    qs, expected = [], []
    for _ in range(10):
        R, t = _rigid(rng)
        # point just above the face, above edge 01 (outside), and beyond vertex t0
        for p, br in (
            ([0.3, 0.3, d], PointTriangleBranch.POINT_TRIANGLE),
            ([0.5, -d, 0.0], PointTriangleBranch.POINT_EDGE_01),
            ([-d / np.sqrt(2), -d / np.sqrt(2), 0.0], PointTriangleBranch.POINT_POINT_0),
        ):
            qs.append((np.vstack([p, _TRI]) @ R.T + t).reshape(12))
            expected.append(br)
    q = np.array(qs)
    g_err, H_err, same, res = _fd_check(_pt_eval, q, np.full(len(q), 3e-9))
    np.testing.assert_allclose(np.sqrt(res.value), d, rtol=1e-5)
    assert np.all(res.branch == np.array(expected))
    assert np.all(np.isfinite(res.gradient)) and np.all(np.isfinite(res.hessian))
    assert np.all(same)
    assert np.max(g_err) < FD_RTOL and np.max(H_err) < FD_RTOL

    qs = []
    for _ in range(10):
        R, t = _rigid(rng)
        x = np.vstack([_EDGE_A, [[0.5, -0.5, d], [0.4, 0.5, d]]])
        qs.append((x @ R.T + t).reshape(12))
    q = np.array(qs)
    g_err, H_err, same, res = _fd_check(_ee_eval, q, np.full(len(q), 3e-9))
    np.testing.assert_allclose(np.sqrt(res.value), d, rtol=1e-5)
    assert np.all(res.branch == EdgeEdgeBranch.EDGE_EDGE)
    assert np.all(same)
    assert np.max(g_err) < FD_RTOL and np.max(H_err) < FD_RTOL


@pytest.mark.parametrize("angle", [1e-2, 1e-3])
def test_near_parallel_edges_fd(angle: float) -> None:
    """Crossing edges at a small angle: interior EE branch, exact value, FD-consistent."""
    rng = np.random.default_rng(15)
    qs = []
    for _ in range(8):
        R, t = _rigid(rng)
        b0 = np.array([-0.5 * np.cos(angle) + 0.5, -0.5 * np.sin(angle), 0.3])
        b1 = np.array([0.5 * np.cos(angle) + 0.5, 0.5 * np.sin(angle), 0.3])
        x = np.vstack([[[-0.2, 0, 0], [1.2, 0, 0]], b0, b1])
        qs.append((x @ R.T + t).reshape(12))
    q = np.array(qs)
    # The third derivative of s grows like angle^-4 near parallel, so the FD step
    # must shrink like angle^2 (h = 1e-2 angle^2); below angle ~1e-3 double-precision
    # FD hits roundoff, which is why 1e-4 is checked against exact rational arithmetic.
    g_err, H_err, same, res = _fd_check(_ee_eval, q, np.full(len(q), 1e-2 * angle**2))
    assert np.all(res.branch == EdgeEdgeBranch.EDGE_EDGE)
    np.testing.assert_allclose(res.value, 0.09, rtol=1e-8)
    assert np.all(same)
    assert np.max(g_err) < FD_RTOL, g_err
    assert np.max(H_err) < FD_RTOL, H_err


def _line_line_s_exact(v: list[Fraction]) -> Fraction:
    """Interior EE branch in closed form: s = ((a0 - b0) . w)^2 / |w|^2, w = da x db."""
    a0, a1, b0, b1 = (v[3 * i : 3 * i + 3] for i in range(4))
    da = [a1[k] - a0[k] for k in range(3)]
    db = [b1[k] - b0[k] for k in range(3)]
    w = [da[1] * db[2] - da[2] * db[1], da[2] * db[0] - da[0] * db[2], da[0] * db[1] - da[1] * db[0]]
    num = sum((a0[k] - b0[k]) * w[k] for k in range(3))
    return num * num / sum(wk * wk for wk in w)


@pytest.mark.parametrize("angle", [1e-3, 1e-4])
def test_near_parallel_edges_exact_reference(angle: float) -> None:
    """Gradient/Hessian vs FD in exact rational arithmetic (h = 1e-30, no roundoff)."""
    b0 = np.array([-0.5 * np.cos(angle) + 0.5, -0.5 * np.sin(angle), 0.3])
    b1 = np.array([0.5 * np.cos(angle) + 0.5, 0.5 * np.sin(angle), 0.3])
    x = np.vstack([[[-0.2, 0.1, 0.05], [1.2, -0.1, 0.0]], b0, b1])
    res = EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
    assert res.branch[0] == EdgeEdgeBranch.EDGE_EDGE
    q = [Fraction(float(v)) for v in x.reshape(12)]
    h = Fraction(1, 10**30)
    g = np.zeros(12)
    H = np.zeros((12, 12))
    for i in range(12):
        qi_p = list(q)
        qi_p[i] += h
        qi_m = list(q)
        qi_m[i] -= h
        g[i] = float((_line_line_s_exact(qi_p) - _line_line_s_exact(qi_m)) / (2 * h))
        for j in range(i, 12):
            vals = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = list(q)
                v[i] += si * h
                v[j] += sj * h
                vals.append(_line_line_s_exact(v))
            H[i, j] = H[j, i] = float((vals[0] - vals[1] - vals[2] + vals[3]) / (4 * h * h))
    np.testing.assert_allclose(res.value[0], float(_line_line_s_exact(q)), rtol=1e-10)
    assert np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g) < FD_RTOL
    assert np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H) < FD_RTOL


def test_exactly_parallel_edges() -> None:
    """Parallel edges: finite results, exact distance; FD where the minimizer is unique."""
    # Non-overlapping projections: unique closest pair a1-b0 (differentiable).
    x = np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]], dtype=float)
    q = x.reshape(1, 12)
    g_err, H_err, same, res = _fd_check(_ee_eval, q, np.array([1e-6]))
    assert res.branch[0] == EdgeEdgeBranch.A1_B0
    np.testing.assert_allclose(res.value, 2.0, rtol=1e-14)
    assert same[0] and g_err[0] < FD_RTOL and H_err[0] < FD_RTOL

    # Overlapping parallel edges: minimizer is a segment; value must still be exact and finite.
    rng = np.random.default_rng(16)
    for _ in range(10):
        R, t = _rigid(rng)
        x = np.array([[0, 0, 0], [1, 0, 0], [0.3, 0.7, 0.2], [1.6, 0.7, 0.2]], dtype=float) @ R.T + t
        res = EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
        np.testing.assert_allclose(res.value, 0.49 + 0.04, rtol=1e-12)
        assert np.all(np.isfinite(res.gradient)) and np.all(np.isfinite(res.hessian))
        assert res.branch[0] != EdgeEdgeBranch.EDGE_EDGE
        # Any boundary branch at a non-unique minimizer is a valid one-sided
        # linearisation: the gradient must still be a sum-zero (momentum) vector.
        np.testing.assert_allclose(res.gradient.reshape(4, 3).sum(axis=0), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Reference distances
# ---------------------------------------------------------------------------


def test_point_triangle_reference_distance() -> None:
    rng = np.random.default_rng(21)
    q = np.vstack([rng.normal(size=(300, 12))] + [_pt_samples(rng, b, 10) for b in PointTriangleBranch])
    res = _pt_eval(q)
    x = q.reshape(-1, 4, 3)
    ref = np.array([_ref_point_triangle(*xi) for xi in x])
    np.testing.assert_allclose(res.value, ref, rtol=1e-10, atol=0)
    sampled = np.array([_sampled_point_triangle(*xi) for xi in x[:60]])
    np.testing.assert_allclose(res.value[:60], sampled, rtol=1e-7, atol=1e-14)
    assert np.all(res.value[:60] <= sampled * (1 + 1e-12) + 1e-15)  # code is a true minimum


def test_edge_edge_reference_distance() -> None:
    rng = np.random.default_rng(22)
    q = np.vstack([rng.normal(size=(300, 12))] + [_ee_samples(rng, b, 10) for b in EdgeEdgeBranch])
    res = _ee_eval(q)
    x = q.reshape(-1, 4, 3)
    ref = np.array([_ref_segment_segment(*xi) for xi in x])
    np.testing.assert_allclose(res.value, ref, rtol=1e-10, atol=0)
    sampled = np.array([_sampled_segment_segment(*xi) for xi in x[:60]])
    np.testing.assert_allclose(res.value[:60], sampled, rtol=1e-7, atol=1e-14)
    assert np.all(res.value[:60] <= sampled * (1 + 1e-12) + 1e-15)


def test_canonical_closed_form_distances() -> None:
    """Hand-computed distances (unit right triangle, unit edge on x axis)."""
    p = np.array([[0.25, 0.25, 2.0], [-1.0, -1.0, 0.0], [0.5, -2.0, 1.0], [1.0, 1.0, 0.0]])
    tri = np.broadcast_to(_TRI, (4, 3, 3))
    res = PointTriangleDistance.compute(p, tri)
    np.testing.assert_allclose(res.value, [4.0, 2.0, 5.0, 0.5], rtol=1e-14)
    ea = np.broadcast_to(_EDGE_A, (3, 2, 3))
    eb = np.array([[[0.5, -1, 3], [0.5, 1, 3]], [[-2, 0, 0], [-3, 0, 0]], [[0.5, 1, 1], [0.5, 1, 2]]])
    res = EdgeEdgeDistance.compute(ea, eb)
    np.testing.assert_allclose(res.value, [9.0, 4.0, 2.0], rtol=1e-14)


# ---------------------------------------------------------------------------
# Invariance, momentum, symmetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pt", "ee"])
def test_invariance_momentum_symmetry(kind: str) -> None:
    rng = np.random.default_rng(31)
    evaluate = _pt_eval if kind == "pt" else _ee_eval
    enum = PointTriangleBranch if kind == "pt" else EdgeEdgeBranch
    sampler = _pt_samples if kind == "pt" else _ee_samples
    q = np.vstack([sampler(rng, b, 8) for b in enum] + [rng.normal(size=(200, 12))])
    res = evaluate(q)
    x = q.reshape(-1, 4, 3)

    R, t = _rigid(rng, scale=5.0)
    moved = evaluate((x @ R.T + t).reshape(-1, 12))
    np.testing.assert_allclose(moved.value, res.value, rtol=1e-10, atol=1e-14)
    # Gradient is covariant: g' = R g per vertex block.
    np.testing.assert_allclose(
        moved.gradient.reshape(-1, 4, 3), res.gradient.reshape(-1, 4, 3) @ R.T, rtol=1e-8, atol=1e-10
    )

    g = res.gradient.reshape(-1, 4, 3)
    scale = np.linalg.norm(res.gradient, axis=1)
    lin = np.linalg.norm(g.sum(axis=1), axis=1)
    ang = np.linalg.norm(np.cross(x, g).sum(axis=1), axis=1)
    lever = np.max(np.linalg.norm(x, axis=2), axis=1)
    assert np.max(lin / scale) < 1e-12
    assert np.max(ang / (scale * lever)) < 1e-12

    H = res.hessian
    asym = np.linalg.norm(H - np.swapaxes(H, 1, 2), axis=(1, 2)) / np.linalg.norm(H, axis=(1, 2))
    assert np.max(asym) < 1e-14
    # Translation null space of the Hessian: H (1 ⊗ e_a) = 0.
    for a in range(3):
        v = np.zeros(12)
        v[a::3] = 1.0
        assert np.max(np.linalg.norm(H @ v, axis=1) / np.linalg.norm(H, axis=(1, 2))) < 1e-12


# ---------------------------------------------------------------------------
# Closest points on a triangle
# ---------------------------------------------------------------------------


def test_closest_points_properties() -> None:
    rng = np.random.default_rng(41)
    q = np.vstack([_pt_samples(rng, b, 20) for b in PointTriangleBranch] + [rng.normal(size=(500, 12))])
    x = q.reshape(-1, 4, 3)
    p, tri = x[:, 0], x[:, 1:]
    closest, bary, region = PointTriangleDistance.compute_closest_points(p, tri)
    assert np.all(bary >= 0.0)
    np.testing.assert_allclose(bary.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(closest, np.einsum("ni,nia->na", bary, tri), atol=1e-13)
    # On the triangle plane.
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    np.testing.assert_allclose(np.einsum("na,na->n", closest - tri[:, 0], n), 0.0, atol=1e-13)
    # Distance to the closest point equals the reference minimum.
    ref = np.array([_ref_point_triangle(*xi) for xi in x])
    np.testing.assert_allclose(np.sum((p - closest) ** 2, axis=1), ref, rtol=1e-10)

    zero = bary <= 1e-14
    expected_zero = {
        TriangleRegion.FACE: (False, False, False),
        TriangleRegion.VERTEX_0: (False, True, True),
        TriangleRegion.VERTEX_1: (True, False, True),
        TriangleRegion.VERTEX_2: (True, True, False),
        TriangleRegion.EDGE_01: (False, False, True),
        TriangleRegion.EDGE_12: (True, False, False),
        TriangleRegion.EDGE_20: (False, True, False),
    }
    for code, pattern in expected_zero.items():
        sel = region == code
        assert sel.any(), f"region {code.name} never produced"
        assert np.all(zero[sel] == np.array(pattern)), f"barycentric zero pattern wrong for {code.name}"
    # Vertex regions put the full weight on the vertex.
    for code, k in ((TriangleRegion.VERTEX_0, 0), (TriangleRegion.VERTEX_1, 1), (TriangleRegion.VERTEX_2, 2)):
        np.testing.assert_array_equal(bary[region == code, k], 1.0)
    # Branch is consistent with the region.
    branch = PointTriangleDistance.compute_branch(p, tri)
    mapping = {
        TriangleRegion.FACE: PointTriangleBranch.POINT_TRIANGLE,
        TriangleRegion.VERTEX_0: PointTriangleBranch.POINT_POINT_0,
        TriangleRegion.VERTEX_1: PointTriangleBranch.POINT_POINT_1,
        TriangleRegion.VERTEX_2: PointTriangleBranch.POINT_POINT_2,
        TriangleRegion.EDGE_01: PointTriangleBranch.POINT_EDGE_01,
        TriangleRegion.EDGE_12: PointTriangleBranch.POINT_EDGE_12,
        TriangleRegion.EDGE_20: PointTriangleBranch.POINT_EDGE_20,
    }
    for code, br in mapping.items():
        assert np.all(branch[region == code] == br)


def test_closest_point_obtuse_triangle() -> None:
    """Obtuse triangle: closest point must be the true minimizer, not a plane-projection artefact."""
    tri = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.2, 0.0]])
    rng = np.random.default_rng(42)
    p = rng.uniform(-1, 5, size=(400, 3)) * [1, 1, 0.5]
    closest, bary, region = PointTriangleDistance.compute_closest_points(p, np.broadcast_to(tri, (400, 3, 3)))
    ref = np.array([_ref_point_triangle(pi, *tri) for pi in p])
    np.testing.assert_allclose(np.sum((p - closest) ** 2, axis=1), ref, rtol=1e-10, atol=1e-15)


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------


def test_degenerate_triangle_raises() -> None:
    p = np.array([[0.0, 0.0, 1.0]])
    for tri in (
        np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]]], dtype=float),  # collinear
        np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=float),  # point
        np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 0]]], dtype=float),  # repeated vertex
    ):
        with pytest.raises(ValueError):
            PointTriangleDistance.compute(p, tri)
        with pytest.raises(ValueError):
            PointTriangleDistance.compute_closest_points(p, tri)


def test_zero_length_edge_raises() -> None:
    ea = np.array([[[0.0, 0, 0], [0.0, 0, 0]]])
    eb = np.array([[[0.0, 1, 0], [1.0, 1, 0]]])
    with pytest.raises(ValueError):
        EdgeEdgeDistance.compute(ea, eb)
    with pytest.raises(ValueError):
        EdgeEdgeDistance.compute(eb, ea)


def test_non_finite_input_raises() -> None:
    with pytest.raises(ValueError):
        PointTriangleDistance.compute(np.array([[np.nan, 0, 0]]), _TRI[None])
    with pytest.raises(ValueError):
        EdgeEdgeDistance.compute(np.array([[[0, 0, np.inf], [1, 0, 0]]]), _EDGE_A[None])


# ---------------------------------------------------------------------------
# Edge–edge mollifier
# ---------------------------------------------------------------------------


def _cross_sq(q: np.ndarray) -> np.ndarray:
    x = q.reshape(-1, 4, 3)
    w = np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 2])
    return np.sum(w * w, axis=1)


def test_mollifier_threshold() -> None:
    ea = np.array([[[0, 0, 0], [2.0, 0, 0]]])
    eb = np.array([[[0, 1, 0], [0, 1, 3.0]]])
    np.testing.assert_allclose(EdgeEdgeMollifier.compute_threshold(ea, eb), 1e-3 * 4 * 9)
    np.testing.assert_allclose(EdgeEdgeMollifier.compute_threshold(ea, eb, ratio=0.5), 0.5 * 36)


def test_mollifier_fd() -> None:
    rng = np.random.default_rng(51)
    qs = []
    for angle in np.geomspace(1e-3, 0.05, 40):
        R, t = _rigid(rng)
        b0 = np.array([0.5 - 0.6 * np.cos(angle), -0.6 * np.sin(angle), 0.3])
        b1 = np.array([0.5 + 0.6 * np.cos(angle), 0.6 * np.sin(angle), 0.3])
        x = np.vstack([_EDGE_A, b0, b1]) + 0.01 * rng.normal(size=(4, 3))
        qs.append((x @ R.T + t).reshape(12))
    q = np.array(qs)
    x = q.reshape(-1, 4, 3)
    eps = EdgeEdgeMollifier.compute_threshold(x[:, :2], x[:, 2:])
    c = _cross_sq(q)
    m = EdgeEdgeMollifier.compute(x[:, :2], x[:, 2:], eps)
    ratio = c / eps
    np.testing.assert_allclose(m.value, np.where(ratio < 1, (2 - ratio) * ratio, 1.0), rtol=1e-12)
    inside = ratio < 1
    assert inside.sum() >= 15 and (~inside).sum() >= 5

    h = 1e-7
    E = np.eye(12)
    g_fd = np.zeros((len(q), 12))
    H_fd = np.zeros((len(q), 12, 12))
    clean = np.ones(len(q), dtype=bool)
    for k in range(12):
        qp, qm = q + h * E[k], q - h * E[k]
        mp = EdgeEdgeMollifier.compute(qp.reshape(-1, 4, 3)[:, :2], qp.reshape(-1, 4, 3)[:, 2:], eps)
        mm = EdgeEdgeMollifier.compute(qm.reshape(-1, 4, 3)[:, :2], qm.reshape(-1, 4, 3)[:, 2:], eps)
        g_fd[:, k] = (mp.value - mm.value) / (2 * h)
        H_fd[:, :, k] = (mp.gradient - mm.gradient) / (2 * h)
        clean &= ((_cross_sq(qp) < eps) == inside) & ((_cross_sq(qm) < eps) == inside)
    sel = inside & clean
    g_err = np.linalg.norm(g_fd - m.gradient, axis=1)[sel] / np.linalg.norm(m.gradient, axis=1)[sel]
    H_err = np.linalg.norm(H_fd - m.hessian, axis=(1, 2))[sel] / np.linalg.norm(m.hessian, axis=(1, 2))[sel]
    assert np.max(g_err) < FD_RTOL, g_err
    assert np.max(H_err) < FD_RTOL, H_err
    out = ~inside
    np.testing.assert_array_equal(m.gradient[out], 0.0)
    np.testing.assert_array_equal(m.hessian[out], 0.0)
    # Mollifier is rigid-motion invariant -> momentum-free gradient.
    gb = m.gradient.reshape(-1, 4, 3)
    np.testing.assert_allclose(gb.sum(axis=1), 0.0, atol=1e-9 * np.max(np.abs(m.gradient)))
    np.testing.assert_allclose(np.cross(x, gb).sum(axis=1), 0.0, atol=1e-8 * np.max(np.abs(m.gradient)))
    np.testing.assert_allclose(m.hessian, np.swapaxes(m.hessian, 1, 2), atol=1e-12 * np.max(np.abs(m.hessian)))


def test_mollifier_limits_and_continuity() -> None:
    ea = np.array([[[0, 0, 0], [1.0, 0, 0]]])
    # Exactly parallel: c = 0 -> m = 0.
    eb_par = np.array([[[0, 1, 0], [1.0, 1, 0]]])
    m0 = EdgeEdgeMollifier.compute(ea, eb_par, np.array([1e-3]))
    assert m0.value[0] == 0.0
    # Perpendicular: c = 1 >= eps -> m = 1, zero derivatives.
    eb_perp = np.array([[[0, 1, 0], [0, 1, 1.0]]])
    m1 = EdgeEdgeMollifier.compute(ea, eb_perp, np.array([1e-3]))
    assert m1.value[0] == 1.0
    assert np.all(m1.gradient == 0) and np.all(m1.hessian == 0)

    # Continuity of m and m' at c = eps (threshold placed just above / below c).
    angle = 0.02
    eb = np.array([[[0.5, 0, 0.4], [0.5 + np.cos(angle), np.sin(angle), 0.4]]])
    c = _cross_sq(np.concatenate([ea, eb], axis=1).reshape(1, 12))[0]
    grad_c_norm = None
    for delta in (1e-3, 1e-5, 1e-7):
        below = EdgeEdgeMollifier.compute(ea, eb, np.array([c * (1 + delta)]))  # c < eps
        above = EdgeEdgeMollifier.compute(ea, eb, np.array([c * (1 - delta)]))  # c > eps
        assert above.value[0] == 1.0
        assert abs(below.value[0] - 1.0) <= 2 * delta**2
        # |dm/dq| = |m'(c)| |grad c| with m'(c) = 2(1 - c/eps)/eps = O(delta)/eps.
        if grad_c_norm is None:
            mid = EdgeEdgeMollifier.compute(ea, eb, np.array([2 * c]))
            grad_c_norm = np.linalg.norm(mid.gradient) / (2 * (1 - 0.5) / (2 * c))
        assert np.linalg.norm(below.gradient) <= 2.0 * delta / c * grad_c_norm * (1 + 1e-6)


def test_mollifier_invalid_threshold() -> None:
    ea = np.array([[[0, 0, 0], [1.0, 0, 0]]])
    eb = np.array([[[0, 1, 0], [0, 1, 1.0]]])
    for eps in (0.0, -1.0):
        with pytest.raises(ValueError):
            EdgeEdgeMollifier.compute(ea, eb, np.array([eps]))


# ---------------------------------------------------------------------------
# Independent gradient via the envelope theorem (no branch masking)
# ---------------------------------------------------------------------------
#
# s(q) = min_z |r(q, z)|^2 over a fixed convex parameter set. Where the
# minimizer z* is unique, Danskin's theorem gives ds/dq = d|r|^2/dq at fixed z*:
#   point–triangle, closest point c = sum_i beta_i t_i, r = p - c:
#       ds/dp = 2 r,   ds/dt_i = -2 beta_i r
#   edge–edge, closest points a(u), b(v), r = a(u) - b(v):
#       ds/da0 = 2 (1-u) r, ds/da1 = 2 u r, ds/db0 = -2 (1-v) r, ds/db1 = -2 v r
# The minimizer here comes from an independent brute-force enumeration of the
# QP, so this checks branch selection, the gradient formula, and the claimed
# C^1 continuity across branch boundaries at every sample (including samples
# placed exactly on Voronoi boundaries), without excluding any stencil.


def _ref_pt_minimizer(p, t0, t1, t2) -> np.ndarray:
    """Barycentric weights of the closest point (enumeration of the QP's active sets)."""
    best, beta = np.inf, None
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        tri = (t0, t1, t2)
        a, b = tri[i], tri[j]
        d = b - a
        t = float(np.clip(np.dot(p - a, d) / np.dot(d, d), 0.0, 1.0))
        r = p - a - t * d
        if r @ r < best:
            best = float(r @ r)
            beta = np.zeros(3)
            beta[i], beta[j] = 1.0 - t, t
    e1, e2 = t1 - t0, t2 - t0
    G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
    uv = np.linalg.solve(G, np.array([e1 @ (p - t0), e2 @ (p - t0)]))
    if uv[0] >= 0 and uv[1] >= 0 and uv.sum() <= 1:
        r = p - t0 - uv[0] * e1 - uv[1] * e2
        if r @ r <= best:
            beta = np.array([1.0 - uv.sum(), uv[0], uv[1]])
    return beta


def _ref_ee_minimizer(a0, a1, b0, b1) -> tuple[float, float]:
    """(u, v) minimizing |a0 + u da - b0 - v db|^2 on [0, 1]^2 by enumeration."""
    da, db = a1 - a0, b1 - b0
    best, uv_best = np.inf, None

    def consider(u: float, v: float) -> None:
        nonlocal best, uv_best
        r = a0 + u * da - b0 - v * db
        if r @ r < best:
            best, uv_best = float(r @ r), (u, v)

    for u in (0.0, 1.0):
        p = a0 + u * da
        consider(u, float(np.clip(np.dot(p - b0, db) / (db @ db), 0, 1)))
    for v in (0.0, 1.0):
        p = b0 + v * db
        consider(float(np.clip(np.dot(p - a0, da) / (da @ da), 0, 1)), v)
    G = np.array([[da @ da, -da @ db], [-da @ db, db @ db]])
    rhs = np.array([-da @ (a0 - b0), db @ (a0 - b0)])
    uv = np.linalg.solve(G, rhs)
    if 0 <= uv[0] <= 1 and 0 <= uv[1] <= 1:
        consider(float(uv[0]), float(uv[1]))
    return uv_best


def _pt_boundary_samples(rng: np.random.Generator, n: int) -> np.ndarray:
    """Points placed exactly on Voronoi-region boundaries of a random triangle."""
    qs = []
    for _ in range(n):
        tri = rng.normal(size=(3, 3))
        e = tri[1] - tri[0]
        nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nrm /= np.linalg.norm(nrm)
        out = np.cross(e, nrm)  # in-plane, perpendicular to edge 01
        out /= np.linalg.norm(out)
        if out @ (tri[2] - tri[0]) > 0:
            out = -out
        h = rng.uniform(0.1, 1.0)
        kind = rng.integers(3)
        if kind == 0:  # face / edge-01 boundary: above edge 01, in the face-normal plane
            p = tri[0] + rng.uniform(0.2, 0.8) * e + h * nrm
        elif kind == 1:  # edge-01 / vertex-0 boundary: plane through t0 perpendicular to the edge
            p = tri[0] + h * (rng.uniform(0.2, 1.0) * out + rng.normal() * nrm)
        else:  # exactly on the triangle (d = 0, face interior)
            w = rng.dirichlet([2, 2, 2])
            p = w @ tri
        qs.append(np.vstack([p, tri]).reshape(12))
    return np.array(qs)


def test_point_triangle_gradient_envelope_theorem() -> None:
    rng = np.random.default_rng(81)
    q = np.vstack(
        [rng.normal(size=(1500, 12)), _pt_boundary_samples(rng, 300)]
        + [_pt_samples(rng, b, 20) for b in PointTriangleBranch]
    )
    res = _pt_eval(q)
    x = q.reshape(-1, 4, 3)
    g_ref = np.empty((len(q), 4, 3))
    for k, xi in enumerate(x):
        beta = _ref_pt_minimizer(*xi)
        r = xi[0] - beta @ xi[1:]
        g_ref[k, 0] = 2 * r
        g_ref[k, 1:] = -2 * beta[:, None] * r
    g_ref = g_ref.reshape(-1, 12)
    # Coordinates are O(1): |grad| < 1e-10 only occurs for the d = 0 samples.
    nz = np.linalg.norm(g_ref, axis=1) > 1e-10
    assert np.sum(~nz) >= 50
    err = np.linalg.norm(res.gradient - g_ref, axis=1)[nz] / np.linalg.norm(g_ref, axis=1)[nz]
    assert np.max(err) < 1e-9, f"max relative gradient error {np.max(err):.2e}"
    # d = 0 samples: gradient vanishes (to roundoff of the O(1) coordinates).
    np.testing.assert_allclose(res.gradient[~nz], 0.0, atol=1e-13)


def test_edge_edge_gradient_envelope_theorem() -> None:
    rng = np.random.default_rng(82)
    q = np.vstack([rng.normal(size=(1500, 12))] + [_ee_samples(rng, b, 20) for b in EdgeEdgeBranch])
    x = q.reshape(-1, 4, 3)
    da, db = x[:, 1] - x[:, 0], x[:, 3] - x[:, 2]
    sin2 = np.sum(np.cross(da, db) ** 2, 1) / (np.sum(da**2, 1) * np.sum(db**2, 1))
    # Keep the minimizer well-conditioned (unique and stable in double precision).
    q, x = q[sin2 > 1e-4], x[sin2 > 1e-4]
    assert len(q) > 1500
    res = _ee_eval(q)
    g_ref = np.empty((len(q), 4, 3))
    for k, (a0, a1, b0, b1) in enumerate(x):
        u, v = _ref_ee_minimizer(a0, a1, b0, b1)
        r = a0 + u * (a1 - a0) - b0 - v * (b1 - b0)
        g_ref[k] = [2 * (1 - u) * r, 2 * u * r, -2 * (1 - v) * r, -2 * v * r]
    g_ref = g_ref.reshape(-1, 12)
    err = np.linalg.norm(res.gradient - g_ref, axis=1) / np.linalg.norm(g_ref, axis=1)
    assert np.max(err) < 1e-8, f"max relative gradient error {np.max(err):.2e}"


# ---------------------------------------------------------------------------
# Near-zero distance on every branch
# ---------------------------------------------------------------------------


def _shrink_pt(q: np.ndarray, delta: float) -> np.ndarray:
    """Move the point along its closest-point ray to distance delta (closest feature unchanged)."""
    x = q.reshape(-1, 4, 3).copy()
    c, _, _ = PointTriangleDistance.compute_closest_points(x[:, 0], x[:, 1:])
    r = x[:, 0] - c
    x[:, 0] = c + delta * r / np.linalg.norm(r, axis=1, keepdims=True)
    return x.reshape(-1, 12)


def _shrink_ee(q: np.ndarray, delta: float) -> np.ndarray:
    """Translate edge b along the closest-point vector so the distance becomes delta.

    A translation of b along r* = a(u*) - b(v*) scales the QP gradient at (u*, v*)
    by a positive factor, so the KKT point (and hence the branch) is unchanged.
    """
    x = q.reshape(-1, 4, 3).copy()
    for k, (a0, a1, b0, b1) in enumerate(x):
        u, v = _ref_ee_minimizer(a0, a1, b0, b1)
        r = a0 + u * (a1 - a0) - b0 - v * (b1 - b0)
        d = np.linalg.norm(r)
        x[k, 2:] += (1.0 - delta / d) * r
    return x.reshape(-1, 12)


@pytest.mark.parametrize("kind", ["pt", "ee"])
def test_near_zero_distance_every_branch_fd(kind: str) -> None:
    """d = 1e-8 on every PP/PE/PT/EE sub-branch: correct branch, exact value, FD-consistent."""
    rng = np.random.default_rng(83)
    delta = 1e-8
    enum = PointTriangleBranch if kind == "pt" else EdgeEdgeBranch
    for branch in enum:
        if kind == "pt":
            q = _shrink_pt(_pt_samples(rng, branch, 8, jitter=0.03), delta)
            evaluate = _pt_eval
        else:
            q = _shrink_ee(_ee_samples(rng, branch, 8, jitter=0.03), delta)
            evaluate = _ee_eval
        g_err, H_err, same, res = _fd_check(evaluate, q, np.full(len(q), delta / 10))
        assert np.all(res.branch == branch), f"{branch.name}: branch changed when shrinking to d = {delta}"
        np.testing.assert_allclose(np.sqrt(res.value), delta, rtol=1e-6)
        assert np.all(np.isfinite(res.gradient)) and np.all(np.isfinite(res.hessian))
        assert same.sum() >= 6, f"{branch.name}: stencils crossed branches ({same.sum()}/8 clean)"
        assert np.max(g_err[same]) < FD_RTOL, f"{branch.name} gradient FD {np.max(g_err[same]):.2e}"
        assert np.max(H_err[same]) < FD_RTOL, f"{branch.name} Hessian FD {np.max(H_err[same]):.2e}"


# ---------------------------------------------------------------------------
# Rotation covariance of the Hessian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pt", "ee"])
def test_hessian_rotation_covariance(kind: str) -> None:
    """s(Rq + t) = s(q)  =>  Hess' = (I_4 ⊗ R) Hess (I_4 ⊗ R)^T."""
    rng = np.random.default_rng(84)
    evaluate = _pt_eval if kind == "pt" else _ee_eval
    sampler = _pt_samples if kind == "pt" else _ee_samples
    enum = PointTriangleBranch if kind == "pt" else EdgeEdgeBranch
    q = np.vstack([sampler(rng, b, 6) for b in enum])
    R, t = _rigid(rng, scale=3.0)
    res = evaluate(q)
    moved = evaluate((q.reshape(-1, 4, 3) @ R.T + t).reshape(-1, 12))
    np.testing.assert_array_equal(moved.branch, res.branch)
    Rb = np.kron(np.eye(4), R)
    H_expected = Rb @ res.hessian @ Rb.T
    err = np.linalg.norm(moved.hessian - H_expected, axis=(1, 2)) / np.linalg.norm(res.hessian, axis=(1, 2))
    assert np.max(err) < 1e-10


# ---------------------------------------------------------------------------
# Near-parallel edges: boundary branches and the parallel-tolerance switch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [1e-2, 1e-4, 0.0])
def test_near_parallel_edges_boundary_branches_fd(angle: float) -> None:
    """(Near-)parallel edges whose projections do not overlap: unique endpoint minimizer."""
    rng = np.random.default_rng(85)
    qs, expected = [], []
    for _ in range(6):
        R, t = _rigid(rng)
        b_dir = np.array([np.cos(angle), np.sin(angle), 0.0])
        # b starts beyond a1: closest pair is a1-b0 (A1_B0)
        b0 = np.array([1.4, 0.2, 0.3])
        qs.append((np.vstack([_EDGE_A, b0, b0 + b_dir]) @ R.T + t).reshape(12))
        expected.append(EdgeEdgeBranch.A1_B0)
        # b lies before a0, pointing away: closest pair a0-b0 (A0_B0)
        b0 = np.array([-0.4, 0.2, 0.3])
        qs.append((np.vstack([_EDGE_A, b0, b0 - b_dir]) @ R.T + t).reshape(12))
        expected.append(EdgeEdgeBranch.A0_B0)
    q = np.array(qs)
    g_err, H_err, same, res = _fd_check(_ee_eval, q, np.full(len(q), 1e-6))
    assert np.all(res.branch == np.array(expected))
    xs = q.reshape(-1, 4, 3)
    a_end = np.where((np.array(expected) == EdgeEdgeBranch.A1_B0)[:, None], xs[:, 1], xs[:, 0])
    b_start = xs[:, 2]
    np.testing.assert_allclose(res.value, np.sum((a_end - b_start) ** 2, axis=1), rtol=1e-12)
    assert np.all(same)
    assert np.max(g_err) < FD_RTOL and np.max(H_err) < FD_RTOL


def _exact_crossing_gradient(x: np.ndarray) -> np.ndarray:
    """Envelope-theorem gradient of s for crossing edges, with (u, v) solved in exact arithmetic."""
    a0, a1, b0, b1 = ([Fraction(float(c)) for c in xi] for xi in x)
    da = [a1[k] - a0[k] for k in range(3)]
    db = [b1[k] - b0[k] for k in range(3)]
    r0 = [a0[k] - b0[k] for k in range(3)]

    def dot(p, q):
        return sum(pi * qi for pi, qi in zip(p, q))

    A, B, C = dot(da, da), -dot(da, db), dot(db, db)
    f1, f2 = -dot(da, r0), dot(db, r0)
    det = A * C - B * B
    u = (f1 * C - B * f2) / det
    v = (A * f2 - B * f1) / det
    assert 0 < u < 1 and 0 < v < 1
    r = [r0[k] + u * da[k] - v * db[k] for k in range(3)]
    g = [2 * (1 - u) * rk for rk in r] + [2 * u * rk for rk in r]
    g += [-2 * (1 - v) * rk for rk in r] + [-2 * v * rk for rk in r]
    return np.array([float(gi) for gi in g])


def _crossing_pair(angle: float, height: float = 0.05) -> np.ndarray:
    # Unique crossing point at u = v = 0.5 for any angle > 0.
    b0 = np.array([0.5 - 0.5 * np.cos(angle), -0.5 * np.sin(angle), height])
    b1 = np.array([0.5 + 0.5 * np.cos(angle), 0.5 * np.sin(angle), height])
    return np.vstack([_EDGE_A, b0, b1])


@pytest.mark.parametrize(
    "angle",
    np.geomspace(3e-7, 1e-4, 8).tolist() + [1e-3, 1e-2],
)
def test_mollified_barrier_gradient_across_parallel_tolerance(angle: float) -> None:
    """Contract §1.2: the mollified EE potential stays C^1 as edges become parallel.

    The angles span sin^2 from ~1e-13 to 1e-4, i.e. across the old 1e-10
    parallel cut-off that used to select a boundary branch for an interior
    minimizer. grad(m b) must match the exact gradient to the FD gate (1e-6).
    """
    from psierra.contact.barrier import BarrierPotential

    x = _crossing_pair(angle)
    s_res = EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
    # Value: the true s is height^2 exactly for crossing edges.
    np.testing.assert_allclose(s_res.value[0], 0.05**2, rtol=1e-8)
    eps_x = EdgeEdgeMollifier.compute_threshold(x[None, :2], x[None, 2:])
    m = EdgeEdgeMollifier.compute(x[None, :2], x[None, 2:], eps_x)
    barrier = BarrierPotential(0.1)
    b = barrier.compute(s_res.value)
    grad_code = m.value[0] * b.first[0] * s_res.gradient[0] + b.value[0] * m.gradient[0]
    grad_ref = m.value[0] * b.first[0] * _exact_crossing_gradient(x) + b.value[0] * m.gradient[0]
    err = np.linalg.norm(grad_code - grad_ref) / np.linalg.norm(grad_ref)
    assert err < FD_RTOL, f"angle {angle:.1e}: mollified gradient error {err:.2e} (branch {s_res.branch[0]})"


@pytest.mark.parametrize("angle", [1e-8, 3e-7, 5e-6, 1e-4])
def test_raw_edge_edge_gradient_near_parallel_above_tolerance(angle: float) -> None:
    """Nearly parallel crossing edges (sin^2 >= 1e-16 > parallel_tolerance = 1e-20): interior
    branch is selected and the raw gradient equals ds/dq (exact rational reference)."""
    x = _crossing_pair(angle)
    res = EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
    assert res.branch[0] == EdgeEdgeBranch.EDGE_EDGE
    g_ref = _exact_crossing_gradient(x)
    assert np.linalg.norm(res.gradient[0] - g_ref) / np.linalg.norm(g_ref) < FD_RTOL


# ---------------------------------------------------------------------------
# Review of the cross-product (Binet–Cauchy) normal-equation solve
# ---------------------------------------------------------------------------
#
# Exact references: the inputs are floats, hence exact rationals. On the interior
# branches s has the closed forms
#   PT face:     s = (n . (p - t0))^2 / |n|^2,  n = (t1 - t0) x (t2 - t0)
#   EE interior: s = (n . (a0 - b0))^2 / |n|^2, n = (a1 - a0) x (b1 - b0)
# and gradient/Hessian are taken by central differences in exact rational
# arithmetic with h = 1e-40 (truncation O(h^2), no roundoff). This measures the
# forward error of the kernel on the given float data, which is compared with the
# conditioning of the problem (change of the exact derivatives under a relative
# input perturbation of 2.2e-16).


def _cross_f(u, v):
    return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]


def _plane_s_exact(v: list[Fraction], kind: str) -> Fraction:
    x = [v[3 * i : 3 * i + 3] for i in range(4)]
    if kind == "ee":
        n = _cross_f([x[1][k] - x[0][k] for k in range(3)], [x[3][k] - x[2][k] for k in range(3)])
        w = [x[0][k] - x[2][k] for k in range(3)]
    else:
        n = _cross_f([x[2][k] - x[1][k] for k in range(3)], [x[3][k] - x[1][k] for k in range(3)])
        w = [x[0][k] - x[1][k] for k in range(3)]
    num = sum(n[k] * w[k] for k in range(3))
    return num * num / sum(nk * nk for nk in n)


def _exact_plane_derivatives(x: np.ndarray, kind: str) -> tuple[float, np.ndarray, np.ndarray]:
    q = [Fraction(float(c)) for c in np.asarray(x).reshape(12)]
    h = Fraction(1, 10**40)
    g = np.zeros(12)
    H = np.zeros((12, 12))
    for i in range(12):
        qp, qm = list(q), list(q)
        qp[i] += h
        qm[i] -= h
        g[i] = float((_plane_s_exact(qp, kind) - _plane_s_exact(qm, kind)) / (2 * h))
        for j in range(i, 12):
            vals = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = list(q)
                v[i] += si * h
                v[j] += sj * h
                vals.append(_plane_s_exact(v, kind))
            H[i, j] = H[j, i] = float((vals[0] - vals[1] - vals[2] + vals[3]) / (4 * h * h))
    return float(_plane_s_exact(q, kind)), g, H


_REVIEW_ROTATION = Rotation.from_rotvec([0.3, -0.7, 0.5]).as_matrix()


def _review_ee_pair(theta: float, height: float, rotate: bool = True) -> np.ndarray:
    """Edge a = (0,0,0)-(1,0,0); edge b of length 1.5 at angle theta, height `height`,
    crossing a (in projection) at u = 0.5, v = 0.2 (interior minimizer, u != v)."""
    d = np.array([np.cos(theta), np.sin(theta), 0.0])
    L = 1.5
    v = 0.3 / (L * np.cos(theta))
    b0 = np.array([0.2, -v * L * np.sin(theta), height])
    x = np.vstack([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], b0, b0 + L * d])
    return x @ _REVIEW_ROTATION.T if rotate else x


def _review_pt_pair(aspect: float, height: float) -> np.ndarray:
    """Sliver triangle (0,0,0), (1,0,0), (0.4, aspect, 0); point above an interior point."""
    x = np.vstack([[0.45, 0.3 * aspect, height], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.4, aspect, 0.0]])
    return x @ _REVIEW_ROTATION.T


def _kernel(x: np.ndarray, kind: str):
    if kind == "ee":
        return EdgeEdgeDistance.compute(x[None, :2], x[None, 2:])
    return PointTriangleDistance.compute(x[None, 0], x[None, 1:])


@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("kind", ["pt", "ee"])
def test_interior_branch_exact_reference_scale_and_offset(kind: str, scale: float, offset: float) -> None:
    """Well-conditioned interior PT/EE pairs, scaled and translated far from the origin.

    The kernel works on coordinate differences, so a translation by 1e6·scale may not
    degrade accuracy beyond input rounding: s, gradient and Hessian must match the
    exact rational reference to 1e-9 (relative)."""
    rng = np.random.default_rng(301)
    for _ in range(3):
        R, _ = _rigid(rng)
        if kind == "pt":
            local = np.vstack([[0.3, 0.25, 0.4], _TRI]) + 0.05 * rng.normal(size=(4, 3))
        else:
            local = np.vstack([_EDGE_A, [[0.5, -0.5, 0.4], [0.4, 0.5, 0.45]]]) + 0.05 * rng.normal(size=(4, 3))
        x = (local @ R.T) * scale + offset * scale * np.array([1.0, -0.6, 0.8])
        res = _kernel(x, kind)
        assert res.branch[0] == (PointTriangleBranch.POINT_TRIANGLE if kind == "pt" else EdgeEdgeBranch.EDGE_EDGE)
        s, g, H = _exact_plane_derivatives(x, kind)
        assert abs(res.value[0] - s) / s < 1e-9
        assert np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g) < 1e-9
        assert np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H) < 1e-9


@pytest.mark.parametrize("theta", [1e-3, 1e-6])
def test_near_parallel_moderate_distance_exact_reference(theta: float) -> None:
    """Near-parallel EE at distance 1e-2·L (rotated, u != v): the cross-product solve meets
    the FD gate. Measured: gradient error 1e-7 at theta = 1e-6, at the conditioning
    level of the problem (8e-8); Hessian 1e-9."""
    x = _review_ee_pair(theta, 1e-2)
    res = _kernel(x, "ee")
    assert res.branch[0] == EdgeEdgeBranch.EDGE_EDGE
    s, g, H = _exact_plane_derivatives(x, "ee")
    assert abs(res.value[0] - s) / s < 1e-12
    assert np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g) < FD_RTOL
    assert np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H) < FD_RTOL


def test_sliver_triangle_moderate_distance_exact_reference() -> None:
    """Sliver triangle (relative area 1e-6) with the point at distance 1e-2·L above its interior."""
    x = _review_pt_pair(1e-6, 1e-2)
    res = _kernel(x, "pt")
    assert res.branch[0] == PointTriangleBranch.POINT_TRIANGLE
    s, g, H = _exact_plane_derivatives(x, "pt")
    assert abs(res.value[0] - s) / s < 1e-12
    assert np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g) < FD_RTOL
    assert np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H) < FD_RTOL


@pytest.mark.parametrize(
    ("kind", "small", "measured"),
    [
        # "measured": errors of the earlier Binet-Cauchy/adjugate kernel, kept for reference.
        ("ee", 1e-6, "was s 7.3e-11, grad 1.8e-6, Hess 3.4e-5"),
        ("ee", 1e-8, "was s 7.4e-7, grad 8.6e-4, Hess 1.2e-3"),
        ("pt", 1e-6, "was s 9.7e-12, grad 1.4e-6, Hess 1.2e-5"),
        ("pt", 1e-7, "was s 4.1e-10, grad 2.1e-5, Hess 8.0e-5"),
    ],
)
def test_near_singular_normal_equations_small_distance(kind: str, small: float, measured: str) -> None:
    """Gate (contract §5): FD < 1e-6 also for parallel edges at near-zero distance."""
    x = _review_ee_pair(small, 1e-6) if kind == "ee" else _review_pt_pair(small, 1e-6)
    res = _kernel(x, kind)
    assert res.branch[0] in (EdgeEdgeBranch.EDGE_EDGE, PointTriangleBranch.POINT_TRIANGLE)
    s, g, H = _exact_plane_derivatives(x, kind)
    g_err = np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g)
    H_err = np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H)
    assert g_err < FD_RTOL and H_err < FD_RTOL, f"{kind} {small:.0e}: grad {g_err:.2e} Hess {H_err:.2e} ({measured})"


def test_zero_distance_near_parallel_hessian_has_no_tangential_stiffness() -> None:
    """Zero distance, crossing edges at theta = 1e-8: exact Hessian is rank one (normal
    direction only); no spurious stiffness for sliding along the common edge direction."""
    x = _crossing_pair(1e-8, height=0.0)
    res = _kernel(x, "ee")
    assert res.branch[0] == EdgeEdgeBranch.EDGE_EDGE
    eig = np.linalg.eigvalsh(res.hessian[0])
    # Exact: rank one, eigenvalue 2 (s = (n_hat . (a(u) - b(v)))^2 with |grad| = sqrt(2) per unit).
    _, _, H = _exact_plane_derivatives(x, "ee")
    np.testing.assert_allclose(np.linalg.eigvalsh(H)[-1], 2.0, rtol=1e-6)
    assert np.sum(eig > 1e-6) == 1, eig


@pytest.mark.parametrize(("t", "interior"), [(1.1e-10, True), (0.9e-10, False)])
def test_parallel_tolerance_switch(t: float, interior: bool) -> None:
    """Branch switch at sin^2 = parallel_tolerance = 1e-20 (unrotated, exact cross product).

    Above: interior branch and gradient = ds/dq (exact). Below: boundary branch (the
    documented exception) whose value is still within 1e-12 of the true distance here."""
    b0 = np.array([0.0, -0.5 * t, 0.05])
    b1 = np.array([1.0, 0.5 * t, 0.05])
    x = np.vstack([_EDGE_A, b0, b1])
    da, db = x[1] - x[0], x[3] - x[2]
    sin2 = np.sum(np.cross(da, db) ** 2) / (da @ da * (db @ db))
    assert (sin2 > EdgeEdgeDistance.parallel_tolerance) == interior
    res = _kernel(x, "ee")
    assert (res.branch[0] == EdgeEdgeBranch.EDGE_EDGE) == interior
    np.testing.assert_allclose(res.value[0], 0.05**2, rtol=1e-12)
    if interior:
        g_ref = _exact_crossing_gradient(x)
        assert np.linalg.norm(res.gradient[0] - g_ref) / np.linalg.norm(g_ref) < 1e-12


@pytest.mark.parametrize("angle", [9e-11, 5e-11, 1e-12, 1e-15])
def test_mollified_barrier_gradient_below_parallel_tolerance(angle: float) -> None:
    """Docstring claim (EdgeEdgeDistance.parallel_tolerance): below the tolerance the raw
    gradient is not ds/dq, but the mollifier makes its effect on grad(m b) negligible."""
    from psierra.contact.barrier import BarrierPotential

    x = _crossing_pair(angle)
    s_res = _kernel(x, "ee")
    assert s_res.branch[0] != EdgeEdgeBranch.EDGE_EDGE
    eps_x = EdgeEdgeMollifier.compute_threshold(x[None, :2], x[None, 2:])
    m = EdgeEdgeMollifier.compute(x[None, :2], x[None, 2:], eps_x)
    b = BarrierPotential(0.1).compute(s_res.value)
    grad_code = m.value[0] * b.first[0] * s_res.gradient[0] + b.value[0] * m.gradient[0]
    grad_ref = m.value[0] * b.first[0] * _exact_crossing_gradient(x) + b.value[0] * m.gradient[0]
    assert np.linalg.norm(grad_code - grad_ref) / np.linalg.norm(grad_ref) < FD_RTOL


def test_edge_edge_branch_agrees_with_exact_minimizer() -> None:
    """compute_branch selects EDGE_EDGE exactly when the exact (rational) line-line
    minimizer lies inside both segments, for crossings away from the segment ends
    (|u - 1/2|, |v - 1/2| <= 0.4) and angles down to 1e-6; the value then matches the
    exact clipped distance."""
    rng = np.random.default_rng(302)
    for theta in (1e-1, 1e-3, 1e-6):
        for _ in range(15):
            u, v = rng.uniform(-0.3, 1.3, size=2)
            d = np.array([np.cos(theta), np.sin(theta), 0.0])
            L = rng.uniform(0.5, 2.0)
            cross_pt = np.array([u, 0.0, 0.0])
            b0 = cross_pt - v * L * d + np.array([0.0, 0.0, 10 ** rng.uniform(-3, -1)])
            R, t = _rigid(rng)
            x = np.vstack([_EDGE_A, b0, b0 + L * d]) @ R.T + t
            q = [Fraction(float(c)) for c in x.reshape(12)]
            a0, a1, c0, c1 = (q[3 * i : 3 * i + 3] for i in range(4))
            da = [a1[k] - a0[k] for k in range(3)]
            db = [c1[k] - c0[k] for k in range(3)]
            w = [c0[k] - a0[k] for k in range(3)]
            n = _cross_f(da, db)
            nn = sum(nk * nk for nk in n)
            ue = sum(n[k] * _cross_f(w, db)[k] for k in range(3)) / nn
            ve = sum(n[k] * _cross_f(w, da)[k] for k in range(3)) / nn
            if min(abs(ue), abs(ue - 1), abs(ve), abs(ve - 1)) < 0.1:
                continue  # too close to a branch boundary for a crisp check
            res = _kernel(x, "ee")
            exact_interior = 0 < ue < 1 and 0 < ve < 1
            assert (res.branch[0] == EdgeEdgeBranch.EDGE_EDGE) == exact_interior, (theta, float(ue), float(ve))
            ref = _ref_segment_segment(*x) if not exact_interior else float(_plane_s_exact(q, "ee"))
            np.testing.assert_allclose(res.value[0], ref, rtol=1e-8)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Ill-conditioned, not an algorithmic defect (after the dual-basis fix): at relative area "
        "1e-9 and height up to 0.1 L, rounding the rotated input moves the face barycentrics by O(1) "
        "(normal direction error ~ eps/1e-9 = 1e-7 rad, times height 0.1, vs width 1e-9). In exact "
        "rational arithmetic on the rounded input 4/50 of these points are not even in the face; the "
        "code disagrees with exact arithmetic on 3/50 (exact min-barycentric margins -0.18, -0.20, "
        "+0.17). See test_sliver_triangle_region_matches_exact_arithmetic for 1e-8 and 1e-7. "
        "Independently verified (third review): a 1-ulp change of one coordinate moves the exact "
        "margin by up to 2.2 barycentric units for these points, and each of the 3 code answers is "
        "reproduced by exact arithmetic on an input within 2 ulp per coordinate (backward stable); "
        "see test_sliver_triangle_region_backward_stable."
    ),
)
def test_sliver_triangle_interior_points_classified_face() -> None:
    rng = np.random.default_rng(303)
    misclassified = 0
    for _ in range(50):
        tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [rng.uniform(0.1, 0.9), 1e-9, 0.0]])
        bary = 0.1 + 0.7 * rng.dirichlet([3.0, 3.0, 3.0])
        bary /= bary.sum()
        p = bary @ tri + np.array([0.0, 0.0, 10 ** rng.uniform(-6, -1)])
        R, _ = _rigid(rng)
        x = np.vstack([p, tri]) @ R.T
        _, _, region = PointTriangleDistance.compute_closest_points(x[None, 0], x[None, 1:])
        misclassified += int(region[0] != TriangleRegion.FACE)
    assert misclassified == 0, f"{misclassified}/50 interior points not classified FACE"


@pytest.mark.parametrize("area", [1e-8, 1e-7, 1e-5])
def test_sliver_triangle_region_matches_exact_arithmetic(area: float) -> None:
    """Face/boundary classification of thin triangles agrees with exact rational
    arithmetic on the (rounded, rotated) input, with the same sampling as above."""
    from fractions import Fraction

    def exact_face(p: np.ndarray, tri: np.ndarray) -> bool:
        P = [Fraction(float(v)) for v in p]
        T = [[Fraction(float(v)) for v in t] for t in tri]
        ab = [T[1][i] - T[0][i] for i in range(3)]
        ac = [T[2][i] - T[0][i] for i in range(3)]
        ap = [P[i] - T[0][i] for i in range(3)]

        def dot(u: list, v: list) -> Fraction:
            return sum(u[i] * v[i] for i in range(3))

        A, B, C, e, f = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ab, ap), dot(ac, ap)
        det = A * C - B * B
        v, w = (C * e - B * f) / det, (A * f - B * e) / det
        return v >= 0 and w >= 0 and v + w <= 1

    rng = np.random.default_rng(303)
    disagree = 0
    for _ in range(50):
        tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [rng.uniform(0.1, 0.9), area, 0.0]])
        bary = 0.1 + 0.7 * rng.dirichlet([3.0, 3.0, 3.0])
        bary /= bary.sum()
        p = bary @ tri + np.array([0.0, 0.0, 10 ** rng.uniform(-6, -1)])
        R, _ = _rigid(rng)
        x = np.vstack([p, tri]) @ R.T
        _, _, region = PointTriangleDistance.compute_closest_points(x[None, 0], x[None, 1:])
        disagree += int((region[0] == TriangleRegion.FACE) != exact_face(x[0], x[1:]))
    assert disagree == 0, f"{disagree}/50 classifications disagree with exact arithmetic"


# ---------------------------------------------------------------------------
# Third review (after the dual-basis rewrite of both nz == 1 and nz == 2 paths)
# ---------------------------------------------------------------------------
# Boundary branches (nz = 0, 1) are checked against exact rational derivatives of
# independent closed forms: s = |p - a|^2 (point-point) and
# s = |(p - a) x d|^2 / |d|^2 (point-line, d = b - a). Expected forward error is the
# input conditioning: rounding the coordinates moves r by ~eps·L, so
# |ds|/s ~ |dg|/|g| ~ 2 eps L / h, i.e. ~4e-9 at h = 1e-7 L; the tolerance 1e-7 is
# ~25x that and well inside the 1e-6 gate. The Hessian (≈ 2 (w w^T) ⊗ Q plus O(h)
# terms) has error ~eps.


def _s_point_line_exact(p: list, a: list, b: list) -> Fraction:
    d = [b[k] - a[k] for k in range(3)]
    c = _cross_f([p[k] - a[k] for k in range(3)], d)
    return sum(ck * ck for ck in c) / sum(dk * dk for dk in d)


# Closest feature per boundary branch: ("pp", i, j) -> |x_i - x_j|^2,
# ("pl", i, j, k) -> distance of x_i to the line (x_j, x_k).
_BOUNDARY_FEATURE = {
    ("pt", PointTriangleBranch.POINT_POINT_0): ("pp", 0, 1),
    ("pt", PointTriangleBranch.POINT_POINT_1): ("pp", 0, 2),
    ("pt", PointTriangleBranch.POINT_POINT_2): ("pp", 0, 3),
    ("pt", PointTriangleBranch.POINT_EDGE_01): ("pl", 0, 1, 2),
    ("pt", PointTriangleBranch.POINT_EDGE_12): ("pl", 0, 2, 3),
    ("pt", PointTriangleBranch.POINT_EDGE_20): ("pl", 0, 3, 1),
    ("ee", EdgeEdgeBranch.A0_B0): ("pp", 0, 2),
    ("ee", EdgeEdgeBranch.A0_B1): ("pp", 0, 3),
    ("ee", EdgeEdgeBranch.A1_B0): ("pp", 1, 2),
    ("ee", EdgeEdgeBranch.A1_B1): ("pp", 1, 3),
    ("ee", EdgeEdgeBranch.A0_EDGE_B): ("pl", 0, 2, 3),
    ("ee", EdgeEdgeBranch.A1_EDGE_B): ("pl", 1, 2, 3),
    ("ee", EdgeEdgeBranch.B0_EDGE_A): ("pl", 2, 0, 1),
    ("ee", EdgeEdgeBranch.B1_EDGE_A): ("pl", 3, 0, 1),
}


def _feature_s_exact(q: list, feature: tuple) -> Fraction:
    x = [q[3 * i : 3 * i + 3] for i in range(4)]
    if feature[0] == "pp":
        return sum((x[feature[1]][k] - x[feature[2]][k]) ** 2 for k in range(3))
    return _s_point_line_exact(x[feature[1]], x[feature[2]], x[feature[3]])


def _exact_feature_derivatives(x: np.ndarray, feature: tuple) -> tuple[float, np.ndarray, np.ndarray]:
    q = [Fraction(float(c)) for c in np.asarray(x).reshape(12)]
    h = Fraction(1, 10**40)
    g = np.zeros(12)
    H = np.zeros((12, 12))
    for i in range(12):
        qp, qm = list(q), list(q)
        qp[i] += h
        qm[i] -= h
        g[i] = float((_feature_s_exact(qp, feature) - _feature_s_exact(qm, feature)) / (2 * h))
        for j in range(i, 12):
            vals = []
            for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = list(q)
                v[i] += si * h
                v[j] += sj * h
                vals.append(_feature_s_exact(v, feature))
            H[i, j] = H[j, i] = float((vals[0] - vals[1] - vals[2] + vals[3]) / (4 * h * h))
    return float(_feature_s_exact(q, feature)), g, H


def _unit3(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _boundary_config(kind: str, branch: int, h: float) -> np.ndarray:
    """Pair at distance h from the closest feature of `branch`, deep inside its Voronoi region."""
    if kind == "pt":
        anchor, direction = {
            PointTriangleBranch.POINT_POINT_0: (_TRI[0], [-1.0, -1.0, 0.5]),
            PointTriangleBranch.POINT_POINT_1: (_TRI[1], [1.0, -0.3, 0.4]),
            PointTriangleBranch.POINT_POINT_2: (_TRI[2], [-0.3, 1.0, 0.4]),
            PointTriangleBranch.POINT_EDGE_01: ([0.4, 0.0, 0.0], [0.0, -0.6, 0.8]),
            PointTriangleBranch.POINT_EDGE_12: ([0.35, 0.65, 0.0], [0.6, 0.6, 0.5]),
            PointTriangleBranch.POINT_EDGE_20: ([0.0, 0.55, 0.0], [-0.6, 0.0, -0.8]),
        }[branch]
        return np.vstack([np.asarray(anchor, float) + h * _unit3(direction), _TRI])
    if branch in (EdgeEdgeBranch.A0_B0, EdgeEdgeBranch.A0_B1, EdgeEdgeBranch.A1_B0, EdgeEdgeBranch.A1_B1):
        b0 = h * _unit3([-1.0, 0.3, 0.5])  # corner a0 = origin; both segments run away from it
        b1 = b0 + np.array([-0.5, 0.6, 0.7])
        B = np.vstack([b0, b1]) if branch in (EdgeEdgeBranch.A0_B0, EdgeEdgeBranch.A1_B0) else np.vstack([b1, b0])
    elif branch in (EdgeEdgeBranch.A0_EDGE_B, EdgeEdgeBranch.A1_EDGE_B):
        c = h * _unit3([-0.8, 0.0, 0.6])  # foot of a0 on line b; db is perpendicular to c and to a
        B = np.vstack([c + [0.0, -0.5, 0.0], c + [0.0, 0.5, 0.0]])
    else:
        b0 = np.array([0.4, 0.0, 0.0]) + h * _unit3([0.0, -0.6, 0.8])
        b1 = b0 + np.array([0.3, -0.5, 0.8])
        B = np.vstack([b0, b1]) if branch == EdgeEdgeBranch.B0_EDGE_A else np.vstack([b1, b0])
    x = np.vstack([_EDGE_A, B])
    if branch in (EdgeEdgeBranch.A1_B0, EdgeEdgeBranch.A1_B1, EdgeEdgeBranch.A1_EDGE_B):
        x[[0, 1]] = x[[1, 0]]  # relabel: a1 is now the vertex at the origin
    return x


@pytest.mark.parametrize("offset", [0.0, 1e6])
@pytest.mark.parametrize("h", [1e-3, 1e-7])
@pytest.mark.parametrize(("kind", "branch"), list(_BOUNDARY_FEATURE), ids=lambda v: getattr(v, "name", v))
def test_boundary_branches_exact_reference_small_distance_and_offset(
    kind: str, branch: int, h: float, offset: float
) -> None:
    """nz = 0 and nz = 1 paths of the rewritten kernel (point-point, point-edge,
    edge-point) at small distance, rotated, and translated by 1e6 L."""
    x = _boundary_config(kind, branch, h) @ _REVIEW_ROTATION.T + offset * np.array([1.0, -0.6, 0.8])
    res = _kernel(x, kind)
    assert res.branch[0] == branch
    s, g, H = _exact_feature_derivatives(x, _BOUNDARY_FEATURE[(kind, branch)])
    assert abs(res.value[0] - s) / s < 1e-7
    assert np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g) < 1e-7
    assert np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H) < 1e-12


# --- thin triangles: backward stability instead of agreement with unrounded geometry ---


def _exact_min_barycentric(x: np.ndarray) -> float:
    """min barycentric of the in-plane projection of x[0] on triangle x[1:], exact on the float data."""
    P = [Fraction(float(v)) for v in x[0]]
    T = [[Fraction(float(v)) for v in t] for t in x[1:]]
    ab = [T[1][i] - T[0][i] for i in range(3)]
    ac = [T[2][i] - T[0][i] for i in range(3)]
    ap = [P[i] - T[0][i] for i in range(3)]

    def dot(u: list, v: list) -> Fraction:
        return sum(u[i] * v[i] for i in range(3))

    A, B, C, e, f = dot(ab, ab), dot(ab, ac), dot(ac, ac), dot(ab, ap), dot(ac, ap)
    det = A * C - B * B
    v, w = (C * e - B * f) / det, (A * f - B * e) / det
    return float(min(1 - v - w, v, w))


@pytest.mark.parametrize("area", [1e-9, 1e-11])
def test_sliver_triangle_region_backward_stable(area: float) -> None:
    """Thin triangles down to relative area 1e-11 (the accepted range ends at 1e-12),
    points inside and outside the face at heights up to L on both sides.

    The face/boundary decision may disagree with exact arithmetic on the float input
    only where the problem itself is ill-conditioned: |exact margin| must not exceed
    10x the largest change of the exact margin under a 1-ulp change of one input
    coordinate. (Measured: every disagreement is within 1x; with area 1e-9 the 1-ulp
    sensitivity reaches O(1) barycentric units at heights > ~1e-2 L.)"""
    rng = np.random.default_rng(311)
    disagreements = 0
    for _ in range(120):
        tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [rng.uniform(-0.2, 1.2), area, 0.0]])
        bary = rng.uniform(-0.3, 1.0, 3)
        bary[2] = 1.0 - bary[0] - bary[1]
        height = 10 ** rng.uniform(-7, 0) * rng.choice([-1.0, 1.0])
        p = bary @ tri + np.array([0.0, 0.0, height])
        R, _ = _rigid(rng)
        x = np.vstack([p, tri]) @ R.T
        _, _, region = PointTriangleDistance.compute_closest_points(x[None, 0], x[None, 1:])
        m0 = _exact_min_barycentric(x)
        if (region[0] == TriangleRegion.FACE) == (m0 >= 0.0):
            continue
        disagreements += 1
        sensitivity = 0.0
        for i in range(4):
            for j in range(3):
                for direction in (np.inf, -np.inf):
                    y = x.copy()
                    y[i, j] = np.nextafter(y[i, j], direction)
                    sensitivity = max(sensitivity, abs(_exact_min_barycentric(y) - m0))
        assert abs(m0) <= 10.0 * sensitivity, (area, height, m0, sensitivity)
    assert disagreements < 60  # sanity: the sampling is not dominated by ambiguous cases


@pytest.mark.parametrize(("area", "height"), [(1e-6, 1e-1), (1e-8, 1e-3), (1e-10, 1e-6), (1e-11, 1e-6)])
def test_sliver_face_derivatives_within_conditioning(area: float, height: float) -> None:
    """Face branch on thin triangles: the forward error of gradient and Hessian against
    exact derivatives of the float data must not exceed the conditioning of the problem,
    measured as the change of the exact derivatives under a ±1-ulp input perturbation.
    (Gradient conditioning grows like height·eps/area^2: 9e-6, 9e-4, 9e-3, 0.9 here;
    the FD gate 1e-6 is unattainable by any method below area ~5e-6 at height 0.1 L.)"""
    x = _review_pt_pair(area, height)
    res = _kernel(x, "pt")
    assert res.branch[0] == PointTriangleBranch.POINT_TRIANGLE
    s, g, H = _exact_plane_derivatives(x, "pt")
    rng = np.random.default_rng(312)
    g_cond = H_cond = 0.0
    for _ in range(2):
        y = x + rng.choice([-1.0, 1.0], size=x.shape) * np.spacing(np.abs(x))
        _, g2, H2 = _exact_plane_derivatives(y, "pt")
        g_cond = max(g_cond, np.linalg.norm(g2 - g) / np.linalg.norm(g))
        H_cond = max(H_cond, np.linalg.norm(H2 - H) / np.linalg.norm(H))
    g_err = np.linalg.norm(res.gradient[0] - g) / np.linalg.norm(g)
    H_err = np.linalg.norm(res.hessian[0] - H) / np.linalg.norm(H)
    assert abs(res.value[0] - s) / s < 1e-9
    assert g_err <= max(g_cond, 1e-12), (g_err, g_cond)
    assert H_err <= max(H_cond, 1e-12), (H_err, H_cond)
