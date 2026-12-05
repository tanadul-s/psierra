"""Improved max approximator of ``SurfaceContact`` (contract §1.3a; Li et al. 2023, §4.2–4.5).

What the formulation claims, and how it is checked here:

1. Ψ_s(x) of a point over a flat interior patch equals one barrier b(g²), g the
   plane distance, at every lateral position (vertex, edge, face, near edge,
   near vertex), with no tangential gradient. The point's own terms are
   isolated with the model's term groups (the first vertex of a PT, PE or PP
   term is the point x); the isolated sum is tied to the public
   ``compute_energy`` / ``compute_gradient`` and to the brute-force
   ``ImprovedMaxReference``. Expected values: κ/d̂² (A_x/2) b(g²) and
   −κ/d̂² (A_x/2) b'(g²) 2g ẑ (contract §1.3, §1.3a).
2. Sheet on sheet (α = 1): every vertex away from the rim of the finite upper
   patch carries exactly one barrier, at every lateral offset. The rim is
   excluded from the measurement (vertex quadrature at a patch boundary is
   O(h) and is not the duplicate-counting defect, contract §1.3a decision).
3. α = 1/2: the edge term Ψ_w of an edge over a flat sheet is not one barrier
   (contract §1.3a decision; documented as a strict xfail).
4. Open surfaces: near a boundary edge or vertex the restriction to interior
   edges / vertices gives exactly one barrier, b of the distance to the sheet.
5. Self-contact: the closed star St(x) is excluded (no PE/PP term inside it),
   also when an edge next to x is shorter than d̂.
6. C¹ continuity of the energy along a probe path that crosses edges and a
   vertex of a wavy sheet (gradient jump vanishes with the sampling step).
7. Convex ridge: Ψ_s = max_t b(x,t) exactly. Concave valley: Ψ_s over-estimates
   the max by b(g² cos²θ) − b(g²) (Li et al. 2023, §4.5), asserted and reported.
8. α < 1: an exactly parallel edge–edge pair (no mollifier) makes the energy
   non-differentiable (documented as a strict xfail).
"""

from __future__ import annotations

import numpy as np
import pytest
from _contact_reference import (
    ImprovedMaxReference,
    barrier,
    grid_sheet,
    point_triangle_distance,
)

import psierra.contact.model as model_module
from psierra.contact.model import SurfaceContact
from psierra.contact.surface import ContactSurface

E_REF = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _point_terms(sc: SurfaceContact, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Energy and own-DOF gradient of the terms of each point x (α = 1: PT, PE, PP only).

    The first local vertex of every PT, PE and PP term is the point x of Ψ_s(x).
    The attribution is checked against the public energy and gradient.
    """
    assert sc.point_fraction == 1.0
    nv = len(sc.vertex_nodes)
    row_of_dof = {int(d): i for i, d in enumerate(sc.vertex_dofs[:, 0])}
    e, g = np.zeros(nv), np.zeros((nv, 3))
    grad = np.zeros(sc.n_dofs)
    for grp in sc._pair_terms(x, with_hessian=False):
        v = np.array([row_of_dof[int(d)] for d in grp.dofs[:, 0]])
        np.add.at(e, v, grp.value)
        np.add.at(g, v, grp.gradient[:, :3])
        np.add.at(grad, grp.dofs.ravel(), grp.gradient.ravel())
    assert e.sum() == pytest.approx(sc.compute_energy(x), rel=1e-13)
    np.testing.assert_allclose(grad, sc.compute_gradient(x), rtol=0, atol=1e-12 * max(np.abs(grad).max(), 1e-300))
    return e, g


def _probe(p: np.ndarray, up: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Triangle with one vertex at p and the other two ``up`` above it (only p is near the sheet)."""
    return np.array([p, p + [0.7, 0.0, up], p + [0.0, 0.7, up]]), np.array([[0, 2, 1]])


def _probe_model(
    XL: np.ndarray, FL: np.ndarray, p_xy: tuple, gap_fraction: float, rho: float, alpha: float = 1.0, z0: float = 0.0
):
    """Lower sheet + probe triangle whose vertex 0 is at (p_xy, z0 + gap), gap = gap_fraction · d̂."""
    XU, FU = _probe(np.array([p_xy[0], p_xy[1], 0.0]))
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(3), body_index=1)
    sc = SurfaceContact(
        [sl, su],
        self_contact=False,
        youngs_modulus=E_REF,
        n_dofs=3 * (len(XL) + 3),
        dhat_ratio=rho,
        point_fraction=alpha,
    )
    dhat = sc.activation_distance
    XU[:, 2] += z0 + gap_fraction * dhat
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    ref = ImprovedMaxReference([(XL, FL, np.arange(len(XL))), (XU, FU, len(XL) + np.arange(3))])
    return sc, x, len(XL), dhat, ref


def _one_barrier(sc: SurfaceContact, i: int, s: float) -> tuple[float, float]:
    """κ/d̂² (A_i/2) b(s) and κ/d̂² (A_i/2) b'(s) (contract §1.3)."""
    dhat = sc.activation_distance
    b, db, _ = barrier(np.array([s]), dhat * dhat)
    c = sc.stiffness / dhat**2 * 0.5 * sc.vertex_areas[i]
    return c * b[0], c * db[0]


# Lateral probe positions on a unit grid around vertex (4, 4).
FLAT_POSITIONS = {
    "vertex": (4.0, 4.0),
    "x_edge_mid": (4.5, 4.0),
    "y_edge_mid": (4.0, 4.5),
    "diag_edge_mid": (4.5, 4.5),
    "face_centroid": (4.0 + 2.0 / 3.0, 4.0 + 1.0 / 3.0),
    "near_edge": (4.3, 4.02),
    "near_vertex": (4.03, 3.98),
    "near_diag_edge": (4.4, 4.43),
    "generic": (4.17, 4.61),
}


# ---------------------------------------------------------------------------
# 1. A single point over a flat interior patch: one barrier, no tangential force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("diagonal", ["same", "alternate"])
@pytest.mark.parametrize("gap_fraction", [0.3, 0.8])
@pytest.mark.parametrize("where", list(FLAT_POSITIONS))
def test_point_term_over_flat_patch_is_one_barrier(where: str, gap_fraction: float, diagonal: str) -> None:
    XL, FL = grid_sheet(8, 8, 1.0, diagonal=diagonal)
    sc, x, i, dhat, ref = _probe_model(XL, FL, FLAT_POSITIONS[where], gap_fraction, rho=0.1)
    g = gap_fraction * dhat
    e, grad = _point_terms(sc, x)
    E1, dE1 = _one_barrier(sc, i, g * g)
    assert E1 > 0.0
    assert e[i] == pytest.approx(E1, rel=1e-12)
    # Own-term force: normal, magnitude −κ/d̂² (A/2) b'(g²) 2g; tangential part cancels exactly.
    assert grad[i, 2] == pytest.approx(dE1 * 2.0 * g, rel=1e-10)
    assert np.abs(grad[i, :2]).max() <= 1e-10 * abs(grad[i, 2])
    # The brute-force reference agrees: Ψ_s(x) = b(g²).
    assert ref.point_term(x, i, False, dhat) == pytest.approx(barrier(np.array([g * g]), dhat**2)[0][0], rel=1e-12)


@pytest.mark.parametrize(
    "where", ["x_edge_mid", "y_edge_mid", "diag_edge_mid", "face_centroid", "near_edge", "generic"]
)
def test_total_force_on_probe_vertex_is_position_independent(where: str) -> None:
    """Public API, no attribution: where no lower vertex is within d̂ of the probe triangle,
    the total force on the probe vertex is the one-barrier force (positions above or near a
    lower vertex also carry that vertex's own quadrature term and are covered above)."""
    XL, FL = grid_sheet(8, 8, 1.0, diagonal="same")
    sc, x, i, dhat, _ = _probe_model(XL, FL, FLAT_POSITIONS[where], 0.3, rho=0.1)
    # Precondition: every lower vertex is farther than d̂ from the probe triangle.
    t = x[i : i + 3]
    d = point_triangle_distance(XL, *(np.repeat(t[k][None], len(XL), 0) for k in range(3)))
    assert d.min() > dhat
    g = 0.3 * dhat
    _, dE1 = _one_barrier(sc, i, g * g)
    f = -sc.compute_gradient(x).reshape(-1, 3)
    assert f[i, 2] == pytest.approx(-dE1 * 2.0 * g, rel=1e-10)
    assert np.abs(f[i, :2]).max() <= 1e-10 * f[i, 2]
    assert np.abs(f[i + 1 : i + 3]).max() == 0.0  # the far vertices carry nothing


# ---------------------------------------------------------------------------
# 2. Sheet on sheet, α = 1: uniform away from the rim
# ---------------------------------------------------------------------------

SHEET_OFFSETS = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.33, 0.17), (0.21, 0.73)]


def _sheet_on_sheet(offset: tuple, alpha: float, gap_fraction: float = 0.4):
    XL, FL = grid_sheet(12, 12, 1.0, diagonal="same")
    XU, FU = grid_sheet(6, 6, 1.0, diagonal="same")
    FU = FU[:, [0, 2, 1]]  # facing down
    XU = XU + [3.0 + offset[0], 3.0 + offset[1], 0.0]
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(len(XU)), body_index=1)
    sc = SurfaceContact(
        [sl, su],
        self_contact=False,
        youngs_modulus=E_REF,
        n_dofs=3 * (len(XL) + len(XU)),
        dhat_ratio=0.1,
        point_fraction=alpha,
    )
    g = gap_fraction * sc.activation_distance
    XU[:, 2] = g
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    return sc, x, XL, FL, XU, FU, g


@pytest.mark.parametrize("offset", SHEET_OFFSETS)
def test_sheet_on_sheet_central_patch_is_uniform(offset: tuple) -> None:
    sc, x, XL, _, XU, _, g = _sheet_on_sheet(offset, alpha=1.0)
    dhat = sc.activation_distance
    e, grad = _point_terms(sc, x)
    nl = len(XL)
    corner = XU[:, :2].min(axis=0)
    # Central window: at least 1.5 h from the upper rim (>> d̂ = 0.1 h̄), on both sheets.
    lo, hi = 1.5, 4.5
    central_u = np.all((XU[:, :2] - corner >= lo) & (XU[:, :2] - corner <= hi), axis=1)
    central_l = np.all((XL[:, :2] - corner >= lo) & (XL[:, :2] - corner <= hi), axis=1)
    idx = np.concatenate([np.flatnonzero(central_l), nl + np.flatnonzero(central_u)])
    assert len(idx) >= 18
    b, db, _ = barrier(np.array([g * g]), dhat * dhat)
    c = sc.stiffness / dhat**2 * 0.5 * sc.vertex_areas[idx]
    np.testing.assert_allclose(e[idx], c * b[0], rtol=1e-12)
    np.testing.assert_allclose(np.abs(grad[idx, 2]), np.abs(c * db[0] * 2.0 * g), rtol=1e-10)
    assert np.abs(grad[idx, :2]).max() <= 1e-10 * np.abs(grad[idx, 2]).max()
    # Energy density of the central window: same value at every offset.
    density = e[idx].sum() / sc.vertex_areas[idx].sum()
    assert density == pytest.approx(sc.stiffness / dhat**2 * 0.5 * b[0], rel=1e-12)


# ---------------------------------------------------------------------------
# 3. α = 1/2: the edge term over a flat sheet is not one barrier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offset", SHEET_OFFSETS[1:2])
def test_sheet_on_sheet_blend_matches_reference(offset: tuple) -> None:
    """The model at α = 1/2 is the §1.3a formula (so it shares the Ψ_w non-uniformity below)."""
    XL, FL = grid_sheet(8, 8, 1.0, diagonal="same")
    XU, FU = grid_sheet(4, 4, 1.0, diagonal="same")
    FU = FU[:, [0, 2, 1]]
    XU = XU + [2.0 + offset[0], 2.0 + offset[1], 0.0]
    sl = ContactSurface.from_arrays(XL, FL, vertex_nodes=np.arange(len(XL)))
    su = ContactSurface.from_arrays(XU, FU, vertex_nodes=len(XL) + np.arange(len(XU)), body_index=1)
    sc = SurfaceContact(
        [sl, su],
        self_contact=False,
        youngs_modulus=E_REF,
        n_dofs=3 * (len(XL) + len(XU)),
        dhat_ratio=0.1,
        point_fraction=0.5,
    )
    XU[:, 2] = 0.4 * sc.activation_distance
    x = np.vstack([XL, XU])
    sc.update_candidates(x)
    ref = ImprovedMaxReference([(XL, FL, np.arange(len(XL))), (XU, FU, len(XL) + np.arange(len(XU)))])
    assert sc.compute_energy(x) == pytest.approx(ref.energy(x, False, 0.5, 0.1, 1.0, E_REF), rel=1e-10)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Formulation property (contract §1.3a decision, Li et al. 2023 edge term Ψ_w): an interior edge of a "
        "flat upper sheet at gap 0.4 d̂ over a flat interior sheet gets Ψ_w/b(g²) = 1 at offset (0, 0) but, "
        "by edge direction (x, y, diagonal): (1, 3, 3) at (0.5, 0); (3, 3, 1) at (0.5, 0.5); (2, 2, 2) at "
        "(0.33, 0.17) and (0.21, 0.73) (central-window average 1.0, 2.4, 2.2, 2.0, 2.0). The α = 1/2 energy "
        "density is therefore 1.0-1.7x the one-barrier value depending on lateral offset. Default α = 1 "
        "avoids it."
    ),
)
@pytest.mark.parametrize("offset", SHEET_OFFSETS[1:])
def test_edge_term_over_flat_sheet_is_one_barrier(offset: tuple) -> None:
    XL, FL = grid_sheet(10, 10, 1.0, diagonal="same")
    XU, FU = grid_sheet(6, 6, 1.0, diagonal="same")
    FU = FU[:, [0, 2, 1]]
    XU = XU + [2.0 + offset[0], 2.0 + offset[1], 0.0]
    ref = ImprovedMaxReference([(XL, FL, np.arange(len(XL))), (XU, FU, len(XL) + np.arange(len(XU)))])
    dhat = 0.1 * ref.hbar
    g = 0.4 * dhat
    XU[:, 2] = g
    x = np.vstack([XL, XU])
    mid = 0.5 * (ref.X[ref.E[:, 0]] + ref.X[ref.E[:, 1]])
    loc = mid[:, :2] - XU[:, :2].min(axis=0)
    central = np.flatnonzero((ref.se == 1) & np.all((loc >= 1.5) & (loc <= 4.5), axis=1))
    assert len(central) > 10
    b = barrier(np.array([g * g]), dhat * dhat)[0][0]
    ratios = np.array([ref.edge_term(x, e, False, dhat) / b for e in central])
    np.testing.assert_allclose(ratios, 1.0, rtol=1e-10)


def test_edge_term_aligned_sheets_is_one_barrier() -> None:
    """The aligned offset (0, 0) is the one case where Ψ_w is exact (control for the xfail above)."""
    XL, FL = grid_sheet(10, 10, 1.0, diagonal="same")
    XU, FU = grid_sheet(6, 6, 1.0, diagonal="same")
    FU = FU[:, [0, 2, 1]]
    XU = XU + [2.0, 2.0, 0.0]
    ref = ImprovedMaxReference([(XL, FL, np.arange(len(XL))), (XU, FU, len(XL) + np.arange(len(XU)))])
    dhat = 0.1 * ref.hbar
    g = 0.4 * dhat
    XU[:, 2] = g
    x = np.vstack([XL, XU])
    mid = 0.5 * (ref.X[ref.E[:, 0]] + ref.X[ref.E[:, 1]])
    loc = mid[:, :2] - XU[:, :2].min(axis=0)
    central = np.flatnonzero((ref.se == 1) & np.all((loc >= 1.5) & (loc <= 4.5), axis=1))
    b = barrier(np.array([g * g]), dhat * dhat)[0][0]
    ratios = np.array([ref.edge_term(x, e, False, dhat) / b for e in central])
    np.testing.assert_allclose(ratios, 1.0, rtol=1e-10)


# ---------------------------------------------------------------------------
# 4. Open surface: near a boundary edge or vertex, one barrier
# ---------------------------------------------------------------------------

# Lateral positions relative to a 6x6 sheet on [0, 6]^2, in units of d̂ where they are offsets.
BOUNDARY_POSITIONS = {
    "inside_near_boundary_edge": lambda dh: (2.5, 0.2 * dh),
    "above_boundary_edge": lambda dh: (2.5, 0.0),
    "outside_boundary_edge": lambda dh: (2.5, -0.5 * dh),
    "above_side_boundary_vertex": lambda dh: (3.0, 0.0),
    "outside_side_boundary_vertex": lambda dh: (3.0 + 0.1 * dh, -0.5 * dh),
    "above_corner": lambda dh: (0.0, 0.0),
    "outside_corner": lambda dh: (-0.4 * dh, -0.3 * dh),
    "outside_corner_along_edge": lambda dh: (-0.5 * dh, 0.1 * dh),
    "inside_near_corner": lambda dh: (0.2 * dh, 0.1 * dh),
    "above_opposite_corner": lambda dh: (6.0, 6.0),
    "outside_opposite_corner": lambda dh: (6.0 + 0.3 * dh, 6.0 + 0.4 * dh),
}


@pytest.mark.parametrize("diagonal", ["same", "alternate"])
@pytest.mark.parametrize("where", list(BOUNDARY_POSITIONS))
def test_open_boundary_point_gets_one_barrier(where: str, diagonal: str) -> None:
    XL, FL = grid_sheet(6, 6, 1.0, diagonal=diagonal)
    # d̂ from a dry run (depends only on reference edge lengths).
    sc0, *_ = _probe_model(XL, FL, (3.0, 3.0), 0.5, rho=0.1)
    dh = sc0.activation_distance
    p = BOUNDARY_POSITIONS[where](dh)
    sc, x, i, dhat, ref = _probe_model(XL, FL, p, 0.4, rho=0.1)
    assert dhat == dh
    # Exact distance of the probe vertex to the open sheet.
    d = point_triangle_distance(np.repeat(x[i][None], len(FL), 0), XL[FL[:, 0]], XL[FL[:, 1]], XL[FL[:, 2]]).min()
    assert d < dhat, "probe must be in range"
    e, grad = _point_terms(sc, x)
    E1, dE1 = _one_barrier(sc, i, d * d)
    assert e[i] == pytest.approx(E1, rel=1e-11)
    # Own-term gradient = gradient of one barrier of the distance to the closest point c:
    # 2 b'(d²) (x − c), i.e. normal to the sheet inside, pointing away from the rim outside.
    c_dir = grad[i] / np.linalg.norm(grad[i])
    assert np.linalg.norm(grad[i]) == pytest.approx(abs(dE1) * 2.0 * d, rel=1e-10)
    lateral = np.array([max(0.0, -x[i, 0], x[i, 0] - 6.0), max(0.0, -x[i, 1], x[i, 1] - 6.0)])
    expected = -np.array([np.sign(x[i, 0] - 3.0) * lateral[0], np.sign(x[i, 1] - 3.0) * lateral[1], x[i, 2]]) / d
    np.testing.assert_allclose(c_dir, expected, atol=1e-10)
    assert ref.point_term(x, i, False, dhat) == pytest.approx(barrier(np.array([d * d]), dhat**2)[0][0], rel=1e-11)


# ---------------------------------------------------------------------------
# 5. Self-contact: closed-star exclusion with an edge shorter than d̂
# ---------------------------------------------------------------------------


def _folded_strip(gap: float, nx: int = 4, ny: int = 3):
    """Strip folded into a U with fold edges of length ``gap`` (bottom z = 0, top z = gap).

    Top layer vertices are shifted by (0.45, 0.3) like the patch of test_contact_model,
    except the fold column, which sits straight above the bottom fold column so the fold
    edges are vertical and of length ``gap``.
    """
    bottom = np.array([[i, j, 0.0] for i in range(nx + 1) for j in range(ny + 1)], dtype=float)
    top = np.array(
        [[i + (0.0 if i == nx else 0.45 * i / nx), j, gap] for i in range(nx + 1) for j in range(ny + 1)], dtype=float
    )
    X = np.vstack([bottom, top])
    nb = len(bottom)
    idx_b = np.arange(nb).reshape(nx + 1, ny + 1)
    idx_t = nb + np.arange(len(top)).reshape(nx + 1, ny + 1)
    F = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = idx_b[i, j], idx_b[i + 1, j], idx_b[i + 1, j + 1], idx_b[i, j + 1]
            F += [[a, b, c], [a, c, d]]
            a, b, c, d = idx_t[i, j], idx_t[i + 1, j], idx_t[i + 1, j + 1], idx_t[i, j + 1]
            F += [[a, c, b], [a, d, c]]
    for j in range(ny):
        a, b = idx_b[nx, j], idx_b[nx, j + 1]
        c, d = idx_t[nx, j], idx_t[nx, j + 1]
        F += [[a, d, b], [a, c, d]]
    return X, np.array(F)


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_folded_sheet_short_fold_edges_have_no_star_terms(alpha: float) -> None:
    """Fold edges of length 0.3 d̂: the neighbour across the fold is within d̂ but in St(x)."""
    X0, F = _folded_strip(1.0)
    s0 = ContactSurface.from_arrays(X0, F)
    dhat0 = 0.3 * s0.mean_edge_length
    X, F = _folded_strip(0.3 * dhat0)
    s = ContactSurface.from_arrays(X, F)
    sc = SurfaceContact(
        [s], self_contact=True, youngs_modulus=E_REF, n_dofs=3 * len(X), dhat_ratio=0.3, point_fraction=alpha
    )
    dhat = sc.activation_distance
    assert s.mean_edge_length < s0.mean_edge_length  # d̂ shrinks with the fold edges; still > fold edge
    ref = ImprovedMaxReference([(X, F, np.arange(len(X)))])
    sc.update_candidates(X)
    fold_len = np.linalg.norm(X[sc.edges[:, 1]] - X[sc.edges[:, 0]], axis=1)
    assert np.any(fold_len < dhat), "precondition: an edge shorter than d̂"
    # Precondition: some star member of a vertex is within d̂ (neighbour across a short edge,
    # or the opposite edge of a face containing x) and would be active if it were not excluded.
    near_star = [
        (i, y)
        for i in range(len(X))
        for y in ref.star_vertices[i]
        if y != i and np.linalg.norm(X[i] - X[y]) < dhat and ref.interior_vertex[y]
    ]
    assert near_star
    node = sc.vertex_nodes
    for p, y in sc._pp:
        assert int(node[y]) not in ref.star_vertices[int(node[p])]
    if alpha == 1.0:
        for p, e in sc._pe:
            assert tuple(sorted(node[sc.edges[e]].tolist())) not in ref.star_edges[int(node[p])]
    # Energy equals the brute-force formula with the closed star excluded.
    E = sc.compute_energy(X)
    assert np.isfinite(E)
    assert E == pytest.approx(ref.energy(X, True, alpha, 0.3, 1.0, E_REF), rel=1e-10)


def _sheet_with_narrow_column(width: float):
    xs = np.array([0.0, 1.0, 2.0, 2.0 + width, 3.0, 4.0])
    ys = np.arange(5.0)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    X = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    idx = np.arange(len(X)).reshape(len(xs), len(ys))
    F = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            v00, v10, v11, v01 = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            F += [[v00, v10, v11], [v00, v11, v01]]
    return X, np.array(F)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Formulation limitation (contract §1.3a caveat (i), d̂ not 'acceptable', Li et al. 2023 Def. 1): an "
        "undeformed flat sheet with one column of edges 0.05 long (< d̂ = 0.102, ρ_d = 0.1), self_contact=True, "
        "has E_c = 0.174 κ̂E_ref·L³ units and in-plane forces up to 2.3 (α = 1; α = 1/2: E_c = 0.027). The terms "
        "are point-triangle barriers to faces adjacent to the star of x (one ring further out), which the "
        "closed-star exclusion does not remove; model and brute-force reference agree, so it is the formula, "
        "not the code."
    ),
)
def test_flat_sheet_with_short_edges_has_no_self_contact_energy() -> None:
    X, F = _sheet_with_narrow_column(0.05)
    s = ContactSurface.from_arrays(X, F)
    sc = SurfaceContact([s], self_contact=True, youngs_modulus=E_REF, n_dofs=3 * len(X), dhat_ratio=0.1)
    sc.update_candidates(X)
    assert sc.activation_distance > 0.05
    assert sc.compute_energy(X) == 0.0
    assert np.all(sc.compute_gradient(X) == 0.0)


def test_flat_sheet_with_short_edges_matches_reference() -> None:
    """Control for the xfail above: the spurious energy is the §1.3a formula, and it is in-plane."""
    X, F = _sheet_with_narrow_column(0.05)
    s = ContactSurface.from_arrays(X, F)
    for alpha in (1.0, 0.5):
        sc = SurfaceContact(
            [s], self_contact=True, youngs_modulus=E_REF, n_dofs=3 * len(X), dhat_ratio=0.1, point_fraction=alpha
        )
        sc.update_candidates(X)
        ref = ImprovedMaxReference([(X, F, np.arange(len(X)))])
        E = sc.compute_energy(X)
        assert E > 0.0
        assert E == pytest.approx(ref.energy(X, True, alpha, 0.1, 1.0, E_REF), rel=1e-10)
        g = sc.compute_gradient(X).reshape(-1, 3)
        assert np.all(g[:, 2] == 0.0)
        terms = ref.terms(X, True, alpha, sc.activation_distance)
        assert not any(k == "PP" for k, _ in terms)  # no point-point term: neighbours are in St(x)


# ---------------------------------------------------------------------------
# 6. C¹ continuity along a probe path across edges and a vertex
# ---------------------------------------------------------------------------


def _wavy_sheet():
    XL, FL = grid_sheet(6, 6, 1.0, diagonal="alternate")
    XL[:, 2] = 0.01 * np.sin(1.3 * XL[:, 0] + 0.4) * np.cos(0.9 * XL[:, 1] - 0.2)
    return XL, FL


@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("direction", [(1.0, 0.37), (1.0, 1.0), (0.0, 1.0)])
def test_energy_is_c1_along_path_across_edges_and_vertex(alpha: float, direction: tuple) -> None:
    """Probe vertex moves through lower vertex (3, 3) and across several edges at fixed height.

    C¹ check: the largest gradient change per unit path length, max |ΔG|/Δτ, stays the
    same when the sampling step drops from 1e-4 to 1e-6 if G is Lipschitz; a jump J would
    make it J/Δτ, a hundred times larger. The directional derivative also matches a
    central difference of the energy along the path.
    """
    XL, FL = _wavy_sheet()
    v = np.array([direction[0], direction[1], 0.0])
    v /= np.linalg.norm(v)
    # Probe at 0.5 d̂ above z = 0; wave amplitude 0.01 < 0.2 d̂ keeps the distance in (0.3, 0.7) d̂.
    sc, x0, i, dhat, _ = _probe_model(XL, FL, (3.0, 3.0), 0.5, rho=0.1, alpha=alpha)
    assert 0.01 < 0.2 * dhat

    def state(tau: float) -> np.ndarray:
        x = x0.copy()
        x[i : i + 3] += tau * v
        return x

    span = 0.6
    dx = np.zeros_like(x0)
    dx[i : i + 3] = 2.0 * span * v
    sc.update_candidates(state(-span), dx)  # one swept candidate set for the whole path

    def G(tau: float) -> np.ndarray:
        return sc.compute_gradient(state(tau)).reshape(-1, 3)[i]

    def max_rate(taus: np.ndarray) -> tuple[float, float]:
        g = np.array([G(t) for t in taus])
        r = np.linalg.norm(np.diff(g, axis=0), axis=1) / np.diff(taus)
        k = int(np.argmax(r))
        return float(r[k]), float(0.5 * (taus[k] + taus[k + 1]))

    _, at = max_rate(np.linspace(-span, span, 601))  # locate the steepest gradient change
    # Lipschitz gradient: the rate saturates under refinement (measured 1.25e2 at steps 1e-4..1e-7
    # for α = 1 and 1.86e2 for α = 1/2 at the lower vertex). A jump J gives J/step (×100 here);
    # the same detector reports ×10 for one decade on the α = 1/2 parallel-edge kink.
    rate_4, _ = max_rate(at + 1e-4 * np.arange(-30, 31))
    rate_6, _ = max_rate(at + 1e-6 * np.arange(-30, 31))
    rate_6v, _ = max_rate(1e-6 * np.arange(-30, 31))  # straddling the lower vertex τ = 0
    rate_4v, _ = max_rate(1e-4 * np.arange(-30, 31))
    assert rate_6 < 1.5 * rate_4, f"gradient jump near τ = {at:.2e}: {rate_4:.3e} -> {rate_6:.3e}"
    assert rate_6v < 1.5 * rate_4v, f"gradient jump at the vertex: {rate_4v:.3e} -> {rate_6v:.3e}"
    # Directional derivative consistency at points of the path (including the vertex τ = 0).
    for tau in (-0.41, -0.05, 0.0, 0.13, 0.5):
        h = 1e-6
        dE = (sc.compute_energy(state(tau + h)) - sc.compute_energy(state(tau - h))) / (2 * h)
        assert G(tau) @ v == pytest.approx(dE, rel=1e-5, abs=1e-8 * np.linalg.norm(G(tau)))


# ---------------------------------------------------------------------------
# 7. Convex ridge (exact) and concave valley (over-estimate, reported)
# ---------------------------------------------------------------------------


def _fold(theta: float, valley: bool):
    XL, FL = grid_sheet(6, 6, 1.0, diagonal="same")
    XL[:, 1] -= 3.0
    XL[:, 2] = (1.0 if valley else -1.0) * np.tan(theta) * np.abs(XL[:, 1])
    return XL, FL


@pytest.mark.parametrize("theta_deg", [5.0, 15.0, 30.0])
@pytest.mark.parametrize("px", [3.5, 3.0, 3.3])  # above a ridge edge midpoint, a ridge vertex, elsewhere
@pytest.mark.parametrize("gap_fraction", [0.3, 0.7])
def test_convex_ridge_is_exact_max(theta_deg: float, px: float, gap_fraction: float) -> None:
    """Above a convex crease Ψ_s(x) = max_t b(x,t) (docstring claim of ``SurfaceContact``)."""
    XL, FL = _fold(np.radians(theta_deg), valley=False)
    sc, x, i, dhat, _ = _probe_model(XL, FL, (px, 0.0), gap_fraction, rho=0.1)
    e, grad = _point_terms(sc, x)
    d = point_triangle_distance(np.repeat(x[i][None], len(FL), 0), XL[FL[:, 0]], XL[FL[:, 1]], XL[FL[:, 2]]).min()
    E_max, dE_max = _one_barrier(sc, i, d * d)
    assert e[i] == pytest.approx(E_max, rel=1e-12)
    assert np.linalg.norm(grad[i]) == pytest.approx(abs(dE_max) * 2.0 * d, rel=1e-10)


@pytest.mark.parametrize("theta_deg", [5.0, 15.0, 30.0])
@pytest.mark.parametrize("px", [3.5, 3.0])
@pytest.mark.parametrize("gap_fraction", [0.3, 0.7])
def test_concave_valley_overestimates_max_by_paper_bound(theta_deg: float, px: float, gap_fraction: float) -> None:
    """Above a concave crease of half-angle θ at height g, the two flank faces have plane
    distance g cos θ and the crease edge distance g, so (Li et al. 2023, §4.5)

        Ψ_s = 2 b(g² cos²θ) − b(g²) = max_t b + [b(g² cos²θ) − b(g²)].

    Measured relative over-estimate (Ψ_s − max)/max, ρ_d = 0.1, both at an edge midpoint
    and at a crease vertex:
        θ =  5°: 0.47 % (g = 0.3 d̂), 2.5 % (g = 0.7 d̂)
        θ = 15°: 4.1 %,               19.5 %
        θ = 30°: 14.9 %,              53.7 %
    """
    th = np.radians(theta_deg)
    XL, FL = _fold(th, valley=True)
    sc, x, i, dhat, _ = _probe_model(XL, FL, (px, 0.0), gap_fraction, rho=0.1)
    g = gap_fraction * dhat
    e, _ = _point_terms(sc, x)
    d = point_triangle_distance(np.repeat(x[i][None], len(FL), 0), XL[FL[:, 0]], XL[FL[:, 1]], XL[FL[:, 2]]).min()
    assert d == pytest.approx(g * np.cos(th), rel=1e-12)
    E_max, _ = _one_barrier(sc, i, d * d)
    E_edge, _ = _one_barrier(sc, i, g * g)
    assert e[i] == pytest.approx(2.0 * E_max - E_edge, rel=1e-11)
    overestimate = e[i] / E_max - 1.0
    expected = {
        (5.0, 0.3): 4.6528e-3,
        (5.0, 0.7): 2.4862e-2,
        (15.0, 0.3): 4.0741e-2,
        (15.0, 0.7): 1.9548e-1,
        (30.0, 0.3): 1.4931e-1,
        (30.0, 0.7): 5.3669e-1,
    }[(theta_deg, gap_fraction)]
    assert overestimate == pytest.approx(expected, rel=1e-4)


# ---------------------------------------------------------------------------
# 8. α < 1: exactly parallel edges (no mollifier) make the energy non-differentiable
# ---------------------------------------------------------------------------


def _parallel_edges(d: float):
    """Lower edge (0,0,0)-(1,0,0) and upper edge (0.2,0,d)-(1.3,0,d), parallel and overlapping;
    their triangles fall away steeply so only the edge pair (and its PE corrections) is within d̂."""
    XL = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, -0.3, -2.0]])
    XU = np.array([[0.2, 0.0, d], [1.3, 0.0, d], [0.75, 0.3, d + 2.0]])
    sl = ContactSurface.from_arrays(XL, [[0, 1, 2]], vertex_nodes=[0, 1, 2])
    su = ContactSurface.from_arrays(XU, [[0, 2, 1]], vertex_nodes=[3, 4, 5], body_index=1)
    return [sl, su], np.vstack([XL, XU])


def _one_sided_derivatives(alpha: float) -> tuple[float, float]:
    surfaces, x0 = _parallel_edges(0.0)
    sc = SurfaceContact(
        surfaces, self_contact=False, youngs_modulus=E_REF, n_dofs=18, dhat_ratio=0.05, point_fraction=alpha
    )
    x = x0.copy()
    x[3:, 2] += 0.5 * sc.activation_distance
    sc.update_candidates(x)
    h = 1e-7 * sc.activation_distance
    E0 = sc.compute_energy(x)
    xp, xm = x.copy(), x.copy()
    xp[3, 2] += h
    xm[3, 2] -= h
    return (sc.compute_energy(xp) - E0) / h, (E0 - sc.compute_energy(xm)) / h


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Formulation property (contract §1.3a decision: no edge-edge mollifier): at α < 1 an exactly parallel, "
        "overlapping edge pair makes E_c non-differentiable (squared segment distance has a kink where the "
        "closest pair jumps between endpoints). One-sided derivatives of E_c w.r.t. the z of an upper "
        "endpoint: -1.2105 / -1.7677 at α = 1/2 (-1.3150 / -2.1508 at α = 1/4; α = 1: -1.00161 / -1.00161); on the aligned two-sheet patch of test_contact_model the FD gradient error is "
        "3.3e-2 (forward/backward derivatives -42814 / -47689 at one DOF, independent of the step)."
    ),
)
def test_parallel_edge_pair_energy_is_differentiable_for_blend() -> None:
    fwd, bwd = _one_sided_derivatives(0.5)
    assert fwd == pytest.approx(bwd, rel=1e-4)


def test_parallel_edge_pair_is_differentiable_for_point_fraction_one() -> None:
    """Control: α = 1 has no EE term; the same configuration (whose endpoints carry PT terms)
    has equal one-sided derivatives (measured −1.0016050 / −1.0016053, difference O(h))."""
    fwd, bwd = _one_sided_derivatives(1.0)
    assert fwd != 0.0
    assert fwd == pytest.approx(bwd, rel=1e-4)


# ---------------------------------------------------------------------------
# Projected Hessian with correction terms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["vertex", "near_edge", "near_vertex"])
def test_projected_hessian_is_psd_with_negative_weight_terms(where: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative-weight PE terms: the projected Newton matrix (per-point projection, caveat iv) is PSD,
    differs from the true (unprojected) Hessian, and only adds a PSD part to it. Accuracy of the
    per-point projection is tested in test_contact_point_hessian."""
    XL, FL = grid_sheet(8, 8, 1.0, diagonal="same")
    XL[:, 2] += 0.005 * np.random.default_rng(1).standard_normal(len(XL))
    sc, x, i, dhat, _ = _probe_model(XL, FL, FLAT_POSITIONS[where], 0.4, rho=0.1, z0=0.02)
    Hp = sc.compute_hessian(x).toarray()
    assert np.linalg.eigvalsh(Hp).min() >= -1e-10 * np.linalg.norm(Hp, 2)
    with monkeypatch.context() as m:
        m.setattr(model_module._Assembly, "project_psd", staticmethod(lambda H: H))
        Hr = sc.compute_hessian(x).toarray()
    assert np.linalg.norm(Hp - Hr) > 0.0
    assert np.linalg.eigvalsh(Hp - Hr).min() >= -1e-10 * np.linalg.norm(Hr, 2)
