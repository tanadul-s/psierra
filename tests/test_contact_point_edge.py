"""Point–edge and point–point squared-distance kernels (contract §1.2, §1.3a).

Independent verification of ``PointEdgeDistance`` and ``PointPointDistance``:

- exact references: on the POINT_EDGE branch s(p, e0, e1) = |r|^2 − (r·d)^2/|d|^2
  with r = p − e0, d = e1 − e0; on the vertex branches s = |p − e_k|^2. Their
  gradients and Hessians are evaluated by the complex-step method (Squire &
  Trapp 1998): ∂f/∂q_k = Im f(q + i h e_k)/h, exact to roundoff because there
  is no subtractive cancellation. The gradient reference is the envelope
  theorem ∂s/∂q = [2r*, −2(1−t) r*, −2t r*], r* = p − c(t*), whose complex step
  gives the Hessian;
- central finite differences of the kernel itself (value -> gradient, gradient
  -> Hessian) on every branch, with stencils that cross a branch boundary
  excluded;
- the clamped-projection distance of ``_contact_reference`` and a dense
  sampling of the segment refined by bounded scalar minimization;
- C¹ continuity across the branch boundaries t* = 0 and t* = 1 (value and
  gradient jump vanish linearly with the offset; the Hessian is allowed to jump);
- invariance (rigid motion), translation/rotation momentum of the gradient,
  symmetry, bitwise consistency of ``compute(...).value`` with
  ``compute_squared_distance``, input validation.
"""

from __future__ import annotations

import numpy as np
import pytest
from _contact_reference import point_segment_distance
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from psierra.contact.distance import (
    PointEdgeBranch,
    PointEdgeDistance,
    PointPointDistance,
)

FD_RTOL = 1e-6
BRANCHES = [PointEdgeBranch.POINT_POINT_0, PointEdgeBranch.POINT_POINT_1, PointEdgeBranch.POINT_EDGE]


# ---------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------


def _ref_s(q: np.ndarray, branch: int) -> np.ndarray:
    """Analytic squared distance on a fixed branch; works for complex q (N, 9)."""
    p, a, b = q[:, 0:3], q[:, 3:6], q[:, 6:9]
    if branch == PointEdgeBranch.POINT_POINT_0:
        return np.sum((p - a) ** 2, axis=1)
    if branch == PointEdgeBranch.POINT_POINT_1:
        return np.sum((p - b) ** 2, axis=1)
    r, d = p - a, b - a
    return np.sum(r * r, axis=1) - np.sum(r * d, axis=1) ** 2 / np.sum(d * d, axis=1)


def _ref_grad(q: np.ndarray, branch: int) -> np.ndarray:
    """Envelope-theorem gradient [2 r, −2(1 − t) r, −2 t r] with t fixed by the branch."""
    p, a, b = q[:, 0:3], q[:, 3:6], q[:, 6:9]
    d = b - a
    if branch == PointEdgeBranch.POINT_POINT_0:
        t = np.zeros(len(q), dtype=q.dtype)
    elif branch == PointEdgeBranch.POINT_POINT_1:
        t = np.ones(len(q), dtype=q.dtype)
    else:
        t = np.sum((p - a) * d, axis=1) / np.sum(d * d, axis=1)
    r = p - a - t[:, None] * d
    return np.concatenate([2.0 * r, -2.0 * (1.0 - t)[:, None] * r, -2.0 * t[:, None] * r], axis=1)


def _complex_step(f, q: np.ndarray, width: int) -> np.ndarray:
    """Jacobian of f: (N, 9) -> (N, width) by complex step, shape (N, width, 9)."""
    h = 1e-30
    J = np.zeros((len(q), width, q.shape[1]))
    for k in range(q.shape[1]):
        qc = q.astype(np.complex128)
        qc[:, k] += 1j * h
        J[:, :, k] = np.imag(f(qc)).reshape(len(q), width) / h
    return J


def _sampled_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Dense sampling of the segment, refined by bounded scalar minimization."""
    t = np.linspace(0.0, 1.0, 2001)
    pts = a[None] + t[:, None] * (b - a)[None]
    d = np.sum((pts - p) ** 2, axis=1)
    k = int(np.argmin(d))
    lo, hi = t[max(k - 1, 0)], t[min(k + 1, len(t) - 1)]
    res = minimize_scalar(
        lambda u: float(np.sum((a + u * (b - a) - p) ** 2)),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-14},
    )
    return float(min(res.fun, d.min()))


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------


def _pe_samples(rng: np.random.Generator, branch: int, n: int, scale: float = 1.0, margin: float = 0.05) -> np.ndarray:
    """(n, 9) point–edge pairs whose closest feature is ``branch``, with margin to the boundaries."""
    q = np.zeros((n, 9))
    for k in range(n):
        a = rng.normal(size=3)
        d = rng.normal(size=3)
        d *= rng.uniform(0.5, 2.0) / np.linalg.norm(d)
        b = a + d
        u = d / np.linalg.norm(d)
        perp = np.cross(u, rng.normal(size=3))
        perp /= np.linalg.norm(perp)
        h = rng.uniform(0.1, 1.0)
        if branch == PointEdgeBranch.POINT_EDGE:
            t = rng.uniform(margin, 1.0 - margin)
            p = a + t * d + h * perp
        elif branch == PointEdgeBranch.POINT_POINT_0:
            p = a - rng.uniform(margin, 1.0) * np.linalg.norm(d) * u + h * perp
        else:
            p = b + rng.uniform(margin, 1.0) * np.linalg.norm(d) * u + h * perp
        q[k] = scale * np.concatenate([p, a, b])
    return q


def _pe(q: np.ndarray):
    x = q.reshape(-1, 3, 3)
    return PointEdgeDistance.compute(x[:, 0], x[:, 1:])


def _pp(q: np.ndarray):
    x = q.reshape(-1, 2, 3)
    return PointPointDistance.compute(x[:, 0], x[:, 1])


def _fd(evaluate, q: np.ndarray, h: float):
    """Per-sample relative FD errors of gradient and Hessian, and whether the stencil kept the branch."""
    n, m = q.shape
    res = evaluate(q)
    E = np.eye(m)
    plus = (q[:, None, :] + h * E[None]).reshape(-1, m)
    minus = (q[:, None, :] - h * E[None]).reshape(-1, m)
    rp, rm = evaluate(plus), evaluate(minus)
    g_fd = (rp.value.reshape(n, m) - rm.value.reshape(n, m)) / (2.0 * h)
    H_fd = np.swapaxes((rp.gradient.reshape(n, m, m) - rm.gradient.reshape(n, m, m)) / (2.0 * h), 1, 2)
    same = np.all(rp.branch.reshape(n, m) == res.branch[:, None], axis=1) & np.all(
        rm.branch.reshape(n, m) == res.branch[:, None], axis=1
    )
    g_err = np.linalg.norm(g_fd - res.gradient, axis=1) / np.linalg.norm(res.gradient, axis=1)
    H_err = np.linalg.norm(H_fd - res.hessian, axis=(1, 2)) / np.linalg.norm(res.hessian, axis=(1, 2))
    return g_err, H_err, same, res


# ---------------------------------------------------------------------------
# Point–edge: derivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_point_edge_fd_every_branch(branch: int, scale: float) -> None:
    rng = np.random.default_rng(int(branch) + 7)
    q = _pe_samples(rng, branch, 40, scale)
    res = _pe(q)
    assert np.all(res.branch == branch)
    g_err, H_err, same, _ = _fd(_pe, q, 1e-6 * scale)
    assert same.all()
    assert g_err.max() < FD_RTOL, f"gradient FD error {g_err.max():.2e}"
    assert H_err.max() < FD_RTOL, f"Hessian FD error {H_err.max():.2e}"


@pytest.mark.parametrize("branch", BRANCHES)
def test_point_edge_matches_complex_step_reference(branch: int) -> None:
    """Value, gradient (envelope theorem) and Hessian (complex step) of the analytic branch formula."""
    rng = np.random.default_rng(int(branch) + 100)
    q = _pe_samples(rng, branch, 50)
    res = _pe(q)
    s_ref = _ref_s(q, branch)
    np.testing.assert_allclose(res.value, s_ref, rtol=1e-13)
    # Gradient of the analytic formula by complex step agrees with the envelope gradient.
    g_cs = _complex_step(lambda z: _ref_s(z, branch), q, 1)[:, 0, :]
    g_env = _ref_grad(q, branch)
    np.testing.assert_allclose(g_cs, g_env, rtol=1e-12, atol=1e-13 * np.abs(g_env).max())
    np.testing.assert_allclose(res.gradient, g_env, rtol=1e-11, atol=1e-12 * np.abs(g_env).max())
    H_ref = _complex_step(lambda z: _ref_grad(z, branch), q, 9)
    scale = np.abs(H_ref).max()
    np.testing.assert_allclose(res.hessian, H_ref, rtol=1e-10, atol=1e-11 * scale)
    np.testing.assert_array_equal(res.hessian, np.swapaxes(res.hessian, 1, 2))


def test_point_edge_closed_form_canonical() -> None:
    """p = (t, h, 0) over the edge (0,0,0)-(L,0,0): s = h^2 inside, |p − e_k|^2 outside."""
    L, h = 2.0, 0.3
    q = np.array(
        [
            [0.7, h, 0.0, 0.0, 0.0, 0.0, L, 0.0, 0.0],
            [-0.4, h, 0.0, 0.0, 0.0, 0.0, L, 0.0, 0.0],
            [L + 0.5, 0.0, h, 0.0, 0.0, 0.0, L, 0.0, 0.0],
        ]
    )
    res = _pe(q)
    np.testing.assert_array_equal(
        res.branch, [PointEdgeBranch.POINT_EDGE, PointEdgeBranch.POINT_POINT_0, PointEdgeBranch.POINT_POINT_1]
    )
    np.testing.assert_allclose(res.value, [h * h, 0.4**2 + h * h, 0.5**2 + h * h], rtol=1e-15)
    # Interior: ∂s/∂p = 2 (0, h, 0); edge vertices share −2 (0, h, 0) with weights (1 − t, t), t = 0.35.
    np.testing.assert_allclose(res.gradient[0, :3], [0.0, 2 * h, 0.0], atol=1e-15)
    np.testing.assert_allclose(res.gradient[0, 3:6], [0.0, -2 * h * 0.65, 0.0], atol=1e-15)
    np.testing.assert_allclose(res.gradient[0, 6:], [0.0, -2 * h * 0.35, 0.0], atol=1e-15)
    # Vertex branch: s = |p − e0|^2, Hessian 2 [[I, −I, 0], [−I, I, 0], [0, 0, 0]].
    H = np.zeros((9, 9))
    H[:3, :3] = H[3:6, 3:6] = 2.0 * np.eye(3)
    H[:3, 3:6] = H[3:6, :3] = -2.0 * np.eye(3)
    np.testing.assert_allclose(res.hessian[1], H, atol=1e-15)


# ---------------------------------------------------------------------------
# Point–edge: values against brute force
# ---------------------------------------------------------------------------


def test_point_edge_value_matches_clamped_projection_and_sampling() -> None:
    rng = np.random.default_rng(3)
    q = rng.normal(size=(300, 9)) * rng.choice([1e-2, 1.0, 50.0], size=(300, 1))
    s = PointEdgeDistance.compute_squared_distance(q[:, :3], q[:, 3:].reshape(-1, 2, 3))
    d_ref = point_segment_distance(q[:, :3], q[:, 3:6], q[:, 6:])
    np.testing.assert_allclose(s, d_ref**2, rtol=1e-12)
    for k in range(0, 300, 10):
        s_sample = _sampled_distance(q[k, :3], q[k, 3:6], q[k, 6:])
        assert s[k] == pytest.approx(s_sample, rel=1e-9, abs=1e-14 * np.sum(q[k] ** 2))
        assert s[k] <= s_sample * (1 + 1e-12)  # s is the minimum over the segment


def test_value_is_bitwise_equal_to_squared_distance() -> None:
    rng = np.random.default_rng(4)
    q = rng.normal(size=(500, 9))
    # Include exact boundary points (t = 0, t = 1) and points on the edge's line.
    q[:5, :3] = q[:5, 3:6]
    q[5:10, :3] = q[5:10, 6:9]
    q[10:15, :3] = q[10:15, 3:6] + 0.5 * (q[10:15, 6:9] - q[10:15, 3:6])
    p, e = q[:, :3], q[:, 3:].reshape(-1, 2, 3)
    assert np.array_equal(PointEdgeDistance.compute(p, e).value, PointEdgeDistance.compute_squared_distance(p, e))
    pa, pb = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    assert np.array_equal(PointPointDistance.compute(pa, pb).value, PointPointDistance.compute_squared_distance(pa, pb))


def test_branch_classification_at_the_boundaries() -> None:
    """t* = (p − e0)·d/|d|^2: t* <= 0 -> PP0, t* >= 1 -> PP1, else PE (values agree at t* = 0, 1)."""
    e = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]] * 5)
    p = np.array([[0.0, 0.2, 0.0], [1.0, 0.2, 0.0], [0.5, 0.2, 0.0], [-1e-12, 0.2, 0.0], [1.0 + 1e-12, 0.2, 0.0]])
    br = PointEdgeDistance.compute_branch(p, e)
    np.testing.assert_array_equal(
        br,
        [
            PointEdgeBranch.POINT_POINT_0,
            PointEdgeBranch.POINT_POINT_1,
            PointEdgeBranch.POINT_EDGE,
            PointEdgeBranch.POINT_POINT_0,
            PointEdgeBranch.POINT_POINT_1,
        ],
    )
    np.testing.assert_allclose(PointEdgeDistance.compute_squared_distance(p, e)[:3], 0.04, rtol=1e-15)


# ---------------------------------------------------------------------------
# Point–edge: C¹ continuity across branch boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", [0, 1])
def test_point_edge_is_c1_across_branch_boundaries(end: int) -> None:
    """Gradient jump between t* = ±δ around a vertex boundary is O(δ); Hessian jump is O(1).

    s is the squared distance to a convex set, hence C^{1,1}: the value and the
    gradient are continuous, the Hessian is not (it switches from the
    point–point to the point–line form).
    """
    rng = np.random.default_rng(10 + end)
    for _ in range(10):
        a = rng.normal(size=3)
        b = a + rng.normal(size=3)
        d = b - a
        u = d / np.linalg.norm(d)
        perp = np.cross(u, rng.normal(size=3))
        perp *= rng.uniform(0.2, 1.0) / np.linalg.norm(perp)
        base = (a if end == 0 else b) + perp
        jumps_g, jumps_s = [], []
        for delta in (1e-3, 1e-4, 1e-5):
            p_in = base + (1 if end == 0 else -1) * delta * u
            p_out = base - (1 if end == 0 else -1) * delta * u
            r = PointEdgeDistance.compute(np.array([p_in, p_out]), np.array([[a, b], [a, b]]))
            assert r.branch[0] == PointEdgeBranch.POINT_EDGE
            assert r.branch[1] == (PointEdgeBranch.POINT_POINT_0 if end == 0 else PointEdgeBranch.POINT_POINT_1)
            # Compare with the first-order Taylor prediction across the boundary.
            jumps_s.append(abs(r.value[0] - r.value[1]) / r.value.mean())
            jumps_g.append(np.linalg.norm(r.gradient[0] - r.gradient[1]) / np.linalg.norm(r.gradient[0]))
        # Linear decay: ten times smaller offset -> about ten times smaller jump.
        assert jumps_g[2] < 2e-4 and jumps_g[0] / jumps_g[2] > 50.0, jumps_g
        assert jumps_s[2] < 1e-4
        # The Hessian does jump (C^1, not C^2).
        r = PointEdgeDistance.compute(np.array([base + 1e-9 * u, base - 1e-9 * u]), np.array([[a, b], [a, b]]))
        assert np.linalg.norm(r.hessian[0] - r.hessian[1]) > 0.1


def test_point_edge_c1_along_line_through_the_edge() -> None:
    """Along p(τ) = e0 + τ d + h n, the gradient integrates the value exactly through both boundaries."""
    a, b = np.array([0.1, -0.2, 0.3]), np.array([1.3, 0.4, -0.1])
    d = b - a
    n = np.cross(d, [0.0, 0.0, 1.0])
    n *= 0.25 / np.linalg.norm(n)
    tau = np.linspace(-0.5, 1.5, 4001)
    p = a[None] + tau[:, None] * d[None] + n[None]
    r = PointEdgeDistance.compute(p, np.repeat(np.array([[a, b]]), len(tau), 0))
    ds = r.gradient[:, :3] @ d  # ds/dτ
    # Trapezoid integral of ds/dτ reproduces s(τ) − s(τ0) with O(Δτ^2) error, which a jump would spoil.
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(tau))])
    np.testing.assert_allclose(r.value - r.value[0], integral, atol=1e-6 * r.value.max())


# ---------------------------------------------------------------------------
# Point–edge / point–point: invariance, momentum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pe", "pp"])
def test_invariance_and_momentum(kind: str) -> None:
    rng = np.random.default_rng(20)
    k = 3 if kind == "pe" else 2
    q = np.vstack([_pe_samples(rng, b, 20) for b in BRANCHES]) if kind == "pe" else rng.normal(size=(60, 6))
    ev = _pe if kind == "pe" else _pp
    res = ev(q)
    R = Rotation.random(random_state=5).as_matrix()
    t = rng.normal(size=3) * 10.0
    q2 = (q.reshape(-1, k, 3) @ R.T + t).reshape(len(q), -1)
    res2 = ev(q2)
    np.testing.assert_allclose(res2.value, res.value, rtol=1e-11)
    np.testing.assert_array_equal(res2.branch, res.branch)
    g = res.gradient.reshape(-1, k, 3)
    np.testing.assert_allclose((res2.gradient.reshape(-1, k, 3)), g @ R.T, atol=1e-11 * np.abs(g).max())
    # Σ_i ∂s/∂x_i = 0 and Σ_i x_i × ∂s/∂x_i = 0 (s depends on relative positions only).
    x = q.reshape(-1, k, 3)
    scale = np.abs(g).max() * (1 + np.abs(x).max())
    np.testing.assert_allclose(g.sum(axis=1), 0.0, atol=1e-13 * np.abs(g).max())
    np.testing.assert_allclose(np.cross(x, g).sum(axis=1), 0.0, atol=1e-13 * scale)
    # Hessian: rows of each 3x3 block column sum to zero (translation is a null direction).
    H = res.hessian.reshape(-1, k, 3, k, 3)
    np.testing.assert_allclose(H.sum(axis=1), 0.0, atol=1e-12 * np.abs(H).max())


def test_point_point_exact() -> None:
    rng = np.random.default_rng(30)
    pa, pb = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    res = PointPointDistance.compute(pa, pb)
    np.testing.assert_allclose(res.value, np.sum((pa - pb) ** 2, axis=1), rtol=1e-15)
    np.testing.assert_allclose(res.gradient, np.concatenate([2 * (pa - pb), -2 * (pa - pb)], axis=1), rtol=1e-15)
    H = np.block([[2 * np.eye(3), -2 * np.eye(3)], [-2 * np.eye(3), 2 * np.eye(3)]])
    np.testing.assert_allclose(res.hessian, np.broadcast_to(H, (40, 6, 6)), atol=1e-15)
    np.testing.assert_array_equal(res.branch, 0)
    g_err, H_err, same, _ = _fd(_pp, np.concatenate([pa, pb], axis=1), 1e-6)
    assert same.all() and g_err.max() < FD_RTOL and H_err.max() < FD_RTOL


def test_unbatched_input_is_one_pair() -> None:
    res = PointEdgeDistance.compute(np.array([0.5, 1.0, 0.0]), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert res.value.shape == (1,) and res.gradient.shape == (1, 9) and res.hessian.shape == (1, 9, 9)
    assert res.value[0] == pytest.approx(1.0, rel=1e-15)
    res = PointPointDistance.compute(np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0]))
    assert res.value.shape == (1,) and res.gradient.shape == (1, 6) and res.hessian.shape == (1, 6, 6)
    assert res.value[0] == pytest.approx(25.0, rel=1e-15)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_point_edge_degenerate_edge_raises() -> None:
    p = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    e = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]])
    for f in (PointEdgeDistance.compute, PointEdgeDistance.compute_squared_distance, PointEdgeDistance.compute_branch):
        with pytest.raises(ValueError, match="[Dd]egenerate"):
            f(p, e)


@pytest.mark.parametrize(
    ("points", "edges"),
    [
        (np.zeros((3, 3)), np.ones((2, 2, 3))),  # length mismatch
        (np.zeros((2, 2)), np.ones((2, 2, 3))),  # points not 3-D
        (np.zeros((2, 3)), np.ones((2, 3, 3))),  # 3 vertices per edge
        (np.zeros((2, 3)), np.ones((2, 2, 2))),  # edge vertices not 3-D
        (np.array([[np.nan, 0.0, 0.0]]), np.array([[[0.0, 0, 0], [1.0, 0, 0]]])),  # non-finite
        (np.zeros((1, 3)), np.array([[[0.0, 0, 0], [np.inf, 0, 0]]])),
    ],
)
def test_point_edge_invalid_input_raises(points: np.ndarray, edges: np.ndarray) -> None:
    for f in (PointEdgeDistance.compute, PointEdgeDistance.compute_squared_distance):
        with pytest.raises(ValueError):
            f(points, edges)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.zeros((3, 3)), np.ones((2, 3))),
        (np.zeros((2, 2)), np.ones((2, 2))),
        (np.zeros((2, 3)), np.ones((2, 4))),
        (np.array([[np.nan, 0.0, 0.0]]), np.zeros((1, 3))),
    ],
)
def test_point_point_invalid_input_raises(a: np.ndarray, b: np.ndarray) -> None:
    for f in (PointPointDistance.compute, PointPointDistance.compute_squared_distance):
        with pytest.raises(ValueError):
            f(a, b)
