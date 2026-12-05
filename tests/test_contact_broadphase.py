"""Phase 2 gate: broad phase ⊇ brute force (contract §2.4, §5).

Reference sets are computed without the broad phase:
- static: every (vertex, face) and (edge, edge) pair whose exact Euclidean
  distance (independent closest-point code in ``_contact_reference``) is
  below δ;
- swept: every pair whose exact distance at some sampled time t ∈ [0, 1] along
  x + t dx is below δ. Sampled distances are true distances, so this set is a
  subset of the exact swept set and the superset requirement is necessary.
- box overlap: the documented construction (vertex boxes at x and x + dx,
  inflated by δ/2, primitive box = hull of its vertex boxes) evaluated by brute
  force, which the hash must reproduce exactly (no lost and no extra pairs).
"""

from __future__ import annotations

import numpy as np
import pytest

from _contact_reference import point_triangle_distance, rotation_matrix, segment_segment_distance
from psierra.contact.broadphase import CandidatePairs, SpatialHashBroadPhase


def _edges(F: np.ndarray) -> np.ndarray:
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def _sheet(n: int, h: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    g = np.arange(n + 1) * h
    gx, gy = np.meshgrid(g, g, indexing="ij")
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    X += 0.15 * h * rng.standard_normal(X.shape)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    F = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return X, F


def _random_scene(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three perturbed sheets with random poses, stacked close to each other, plus one loose triangle."""
    rng = np.random.default_rng(seed)
    Xs, Fs, off = [], [], 0
    for k in range(3):
        X, F = _sheet(5, 0.2, rng)
        R = rotation_matrix(rng.standard_normal(3), rng.uniform(-0.6, 0.6))
        X = (X - X.mean(axis=0)) @ R.T + np.array([0.0, 0.0, 0.08 * k]) + 0.1 * rng.standard_normal(3)
        Xs.append(X)
        Fs.append(F + off)
        off += len(X)
    tri = rng.uniform(-0.4, 0.4, size=(3, 3))
    Xs.append(tri)
    Fs.append(np.array([[off, off + 1, off + 2]]))
    X, F = np.vstack(Xs), np.vstack(Fs)
    return X, F, _edges(F)


def _pt_distances(X: np.ndarray, F: np.ndarray) -> np.ndarray:
    """(n_v, n_f) exact point–triangle distances."""
    nv, nf = len(X), len(F)
    v = np.repeat(np.arange(nv), nf)
    f = np.tile(np.arange(nf), nv)
    return point_triangle_distance(X[v], X[F[f, 0]], X[F[f, 1]], X[F[f, 2]]).reshape(nv, nf)


def _ee_distances(X: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(i, j) with i < j and the exact edge–edge distances."""
    i, j = np.triu_indices(len(E), k=1)
    d = segment_segment_distance(X[E[i, 0]], X[E[i, 1]], X[E[j, 0]], X[E[j, 1]])
    return np.column_stack([i, j]), d


def _as_set(pairs: np.ndarray) -> set[tuple[int, int]]:
    return set(map(tuple, np.asarray(pairs, dtype=np.int64).tolist()))


def _box_overlap_reference(
    X: np.ndarray, dX: np.ndarray | None, F: np.ndarray, E: np.ndarray, delta: float
) -> tuple[set, set]:
    Y = X if dX is None else X + dX
    lo_v, hi_v = np.minimum(X, Y) - 0.5 * delta, np.maximum(X, Y) + 0.5 * delta
    lo_f, hi_f = lo_v[F].min(axis=1), hi_v[F].max(axis=1)
    lo_e, hi_e = lo_v[E].min(axis=1), hi_v[E].max(axis=1)
    pt = np.all((lo_v[:, None] <= hi_f[None]) & (lo_f[None] <= hi_v[:, None]), axis=2)
    ee = np.all((lo_e[:, None] <= hi_e[None]) & (lo_e[None] <= hi_e[:, None]), axis=2)
    ee = np.triu(ee, k=1)
    return _as_set(np.argwhere(pt)), _as_set(np.argwhere(ee))


def _check_format(c: CandidatePairs, n_v: int, n_f: int, n_e: int) -> None:
    pt, ee = np.asarray(c.point_triangle), np.asarray(c.edge_edge)
    assert pt.ndim == 2 and pt.shape[1] == 2 and ee.ndim == 2 and ee.shape[1] == 2
    if len(pt):
        assert pt[:, 0].min() >= 0 and pt[:, 0].max() < n_v and pt[:, 1].min() >= 0 and pt[:, 1].max() < n_f
        assert len(np.unique(pt, axis=0)) == len(pt)
    if len(ee):
        assert np.all(ee[:, 0] < ee[:, 1]) and ee[:, 1].max() < n_e
        assert len(np.unique(ee, axis=0)) == len(ee)


# ---------------------------------------------------------------------------
# Static queries
# ---------------------------------------------------------------------------


# A user cell size far below the box size costs (box/cell)^3 hash entries per box,
# so the small cell is only combined with small δ here.
_STATIC_CASES = [(d, c) for d in (1e-3, 0.02, 0.1, 0.5) for c in (None, 1.0)] + [(1e-3, 0.05), (0.1, 0.05)]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(("delta", "cell_size"), _STATIC_CASES)
def test_static_superset_of_brute_force(seed: int, delta: float, cell_size: float | None) -> None:
    X, F, E = _random_scene(seed)
    bp = SpatialHashBroadPhase(F, E, cell_size=cell_size)
    c = bp.find_candidates(X, None, delta)
    _check_format(c, len(X), len(F), len(E))

    dpt = _pt_distances(X, F)
    ref_pt = _as_set(np.argwhere(dpt < delta))
    ee_idx, dee = _ee_distances(X, E)
    ref_ee = _as_set(ee_idx[dee < delta])
    missing_pt = ref_pt - _as_set(c.point_triangle)
    missing_ee = ref_ee - _as_set(c.edge_edge)
    assert not missing_pt, f"{len(missing_pt)} PT pairs within δ missed, e.g. {sorted(missing_pt)[:5]}"
    assert not missing_ee, f"{len(missing_ee)} EE pairs within δ missed, e.g. {sorted(missing_ee)[:5]}"

    # Exactly the documented box-overlap set (hash loses nothing, adds nothing).
    box_pt, box_ee = _box_overlap_reference(X, None, F, E, delta)
    assert _as_set(c.point_triangle) == box_pt
    assert _as_set(c.edge_edge) == box_ee


def test_static_pairs_just_inside_delta_are_found() -> None:
    """δ chosen between consecutive exact pair distances, on both sides of many pairs."""
    X, F, E = _random_scene(11)
    dpt = np.sort(_pt_distances(X, F)[_pt_distances(X, F) > 0].ravel())
    bp = SpatialHashBroadPhase(F, E)
    for q in (0.01, 0.05, 0.2):
        k = int(q * len(dpt))
        delta = np.nextafter(dpt[k], np.inf)  # the k-th pair is at distance < δ by one ulp
        c = bp.find_candidates(X, None, delta)
        dmat = _pt_distances(X, F)
        assert _as_set(np.argwhere(dmat < delta)) <= _as_set(c.point_triangle)


def test_zero_inflation_includes_touching_pairs() -> None:
    X, F, E = _random_scene(0)
    c = SpatialHashBroadPhase(F, E).find_candidates(X, None, 0.0)
    # Every vertex touches its own faces (distance 0) and edges sharing a vertex touch.
    for f, tri in enumerate(F):
        for v in tri:
            assert (int(v), f) in _as_set(c.point_triangle)
    ee = _as_set(c.edge_edge)
    for i in range(len(E)):
        for j in range(i + 1, min(len(E), i + 40)):
            if set(E[i]) & set(E[j]):
                assert (i, j) in ee


@pytest.mark.parametrize("offset", [1e6, -3.7e4])
def test_static_superset_far_from_origin(offset: float) -> None:
    X, F, E = _random_scene(2)
    X = X + offset
    delta = 0.05
    c = SpatialHashBroadPhase(F, E).find_candidates(X, None, delta)
    ref = _as_set(np.argwhere(_pt_distances(X, F) < delta))
    assert ref <= _as_set(c.point_triangle)
    idx, d = _ee_distances(X, E)
    assert _as_set(idx[d < delta]) <= _as_set(c.edge_edge)


# ---------------------------------------------------------------------------
# Swept queries
# ---------------------------------------------------------------------------


def _swept_reference(X: np.ndarray, dX: np.ndarray, F: np.ndarray, E: np.ndarray, delta: float, n_t: int):
    ts = np.linspace(0.0, 1.0, n_t)
    pt_hit = np.zeros((len(X), len(F)), dtype=bool)
    ee_idx, _ = _ee_distances(X, E)
    ee_hit = np.zeros(len(ee_idx), dtype=bool)
    for t in ts:
        Y = X + t * dX
        pt_hit |= _pt_distances(Y, F) < delta
        ee_hit |= _ee_distances(Y, E)[1] < delta
    return _as_set(np.argwhere(pt_hit)), _as_set(ee_idx[ee_hit])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("motion", ["random", "rotation", "shear"])
def test_swept_superset_of_brute_force(seed: int, motion: str) -> None:
    rng = np.random.default_rng(100 + seed)
    X, F, E = _random_scene(seed)
    if motion == "random":
        dX = 0.3 * rng.standard_normal(X.shape)
    elif motion == "rotation":
        R = rotation_matrix(rng.standard_normal(3), 2.5)  # large rotation: chord path shrinks mid-way
        c0 = X.mean(axis=0)
        dX = (X - c0) @ R.T + c0 - X
    else:
        dX = np.zeros_like(X)
        dX[:, 0] = 0.6 * np.sign(X[:, 2] - np.median(X[:, 2]))  # layers slide past each other
    delta = 0.03
    c = SpatialHashBroadPhase(F, E).find_candidates(X, dX, delta)
    _check_format(c, len(X), len(F), len(E))
    ref_pt, ref_ee = _swept_reference(X, dX, F, E, delta, n_t=17)
    missing_pt = ref_pt - _as_set(c.point_triangle)
    missing_ee = ref_ee - _as_set(c.edge_edge)
    assert not missing_pt, f"{len(missing_pt)} swept PT pairs missed"
    assert not missing_ee, f"{len(missing_ee)} swept EE pairs missed"
    box_pt, box_ee = _box_overlap_reference(X, dX, F, E, delta)
    assert _as_set(c.point_triangle) == box_pt
    assert _as_set(c.edge_edge) == box_ee


def test_swept_mid_path_crossing_edges_and_vertex_through_face() -> None:
    """Pairs far apart at t = 0 and t = 1 that collide at t = 1/2 must be candidates."""
    X = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, -0.5],  # triangle A (edge 0-1 along x)
            [0.0, -1.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.5, 0.0, 3.0],  # triangle B (edge 3-4 along y), above
            [0.2, -0.3, 3.0],  # loose vertex of triangle C, far above A
            [5.0, 5.0, 3.0],
            [5.0, 6.0, 3.0],
        ]
    )
    F = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    E = _edges(F)
    dX = np.zeros_like(X)
    dX[3:6, 2] = -4.0  # B passes through A's edge plane, its edge 3-4 crosses edge 0-1 at t = 0.5
    dX[6, 2] = -6.0  # vertex 6 passes through face A at t ≈ 0.5
    delta = 1e-3
    c = SpatialHashBroadPhase(F, E).find_candidates(X, dX, delta)
    e01 = int(np.flatnonzero(np.all(E == [0, 1], axis=1))[0])
    e34 = int(np.flatnonzero(np.all(E == [3, 4], axis=1))[0])
    assert (min(e01, e34), max(e01, e34)) in _as_set(c.edge_edge)
    assert (6, 0) in _as_set(c.point_triangle)
    # Endpoints are far: the static query at either end must not need them.
    for Y in (X, X + dX):
        assert segment_segment_distance(Y[0], Y[1], Y[3], Y[4])[0] > 1.0


def test_single_fast_vertex_swept() -> None:
    rng = np.random.default_rng(7)
    X, F, E = _random_scene(3)
    dX = np.zeros_like(X)
    dX[5] = [3.0, -2.0, 1.5]  # one vertex sweeps across the whole scene
    delta = 0.01
    c = SpatialHashBroadPhase(F, E).find_candidates(X, dX, delta)
    ref_pt, ref_ee = _swept_reference(X, dX, F, E, delta, n_t=65)
    assert ref_pt <= _as_set(c.point_triangle)
    assert ref_ee <= _as_set(c.edge_edge)
    del rng


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_input_validation() -> None:
    X, F, E = _random_scene(0)
    bp = SpatialHashBroadPhase(F, E)
    with pytest.raises(ValueError):
        bp.find_candidates(X, None, -1e-3)
    with pytest.raises(ValueError):
        bp.find_candidates(X, None, np.nan)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        bp.find_candidates(bad, None, 0.1)
    dX = np.zeros_like(X)
    dX[1, 1] = np.nan
    with pytest.raises(ValueError):
        bp.find_candidates(X, dX, 0.1)
    for cell in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            SpatialHashBroadPhase(F, E, cell_size=cell)


def test_find_candidates_is_pure() -> None:
    X, F, E = _random_scene(1)
    dX = 0.1 * np.random.default_rng(0).standard_normal(X.shape)
    X0, dX0 = X.copy(), dX.copy()
    bp = SpatialHashBroadPhase(F, E)
    a = bp.find_candidates(X, dX, 0.05)
    b = bp.find_candidates(X, dX, 0.05)
    np.testing.assert_array_equal(a.point_triangle, b.point_triangle)
    np.testing.assert_array_equal(a.edge_edge, b.edge_edge)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(dX, dX0)
