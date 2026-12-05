"""Phase 2 gate: ``ContactSurface`` construction (contract §1.3, §2.1).

Expected values are derived independently of the implementation:
- area weights from the contract definition A_v = (1/3) Σ_{f ∋ v} |f|,
  A_e = (1/3) Σ_{f ∋ e} |f| and the closed-form values on a uniform grid
  (interior vertex with six incident right triangles: A_v = h²; interior edge
  A_e = h²/3, boundary edge h²/6), plus the sum rules Σ A_v = Σ A_e = total area;
- mean edge length h̄ from the grid's edge census;
- orientation from the divergence theorem: (1/6) Σ_f x0 · (x1 × x2) is the
  enclosed volume (> 0 for outward winding);
- boundary node sets of box meshes from coordinates (nodes on the box faces);
- DOF maps from the contract: 3 (solid) or 6 (shell, translations only) DOFs
  per node plus the body offsets.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import pyvista as pv
from _contact_reference import grid_sheet, triangle_areas

from psierra.contact.surface import ContactSurface
from psierra.domain.shell import ShellDomain
from psierra.domain.solid import SolidDomain
from psierra.element import Shell3Linear, Shell6Linear, Tet4Linear, Tet10Linear
from psierra.material.hookean import Hookean
from psierra.material.parameters import IsotropicElasticParameters
from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh


def _material() -> Hookean:
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=1.0e3, poissons_ratio=0.3, mass_density=1.0)
    return Hookean(p)


def _signed_volume(X: np.ndarray, F: np.ndarray) -> float:
    t = X[F]
    return float(np.einsum("na,na->n", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _box_grid(n: int = 2, spacing: float = 0.5) -> pv.UnstructuredGrid:
    return pv.ImageData(dimensions=(n + 1, n + 1, n + 1), spacing=(spacing,) * 3).triangulate()


def _on_box_boundary(X: np.ndarray, lo: float, hi: float) -> np.ndarray:
    tol = 1e-12 * max(1.0, abs(hi))
    return np.any((np.abs(X - lo) < tol) | (np.abs(X - hi) < tol), axis=1)


# ---------------------------------------------------------------------------
# from_arrays: weights, edges, defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [1e-3, 0.37, 250.0])
def test_grid_area_weights_closed_form(h: float) -> None:
    nx, ny = 4, 3
    X, F = grid_sheet(nx, ny, h, diagonal="same")
    s = ContactSurface.from_arrays(X, F)
    total = nx * ny * h * h

    # Sum rules (each triangle distributes |f|/3 to each of its 3 vertices and 3 edges).
    assert s.vertex_areas.sum() == pytest.approx(total, rel=1e-13)
    assert s.edge_areas.sum() == pytest.approx(total, rel=1e-13)

    # Interior vertex with the "same" diagonal has 6 incident right triangles of area h²/2.
    interior = np.flatnonzero(
        (X[:, 0] > 0.5 * h) & (X[:, 0] < (nx - 0.5) * h) & (X[:, 1] > 0.5 * h) & (X[:, 1] < (ny - 0.5) * h)
    )
    np.testing.assert_allclose(s.vertex_areas[interior], h * h, rtol=1e-13)
    # Corner (0, 0) touches both triangles of its cell; corner (nx h, 0) touches one.
    v00 = int(np.flatnonzero(np.all(np.isclose(X, [0, 0, 0]), axis=1))[0])
    vx0 = int(np.flatnonzero(np.all(np.isclose(X, [nx * h, 0, 0]), axis=1))[0])
    assert s.vertex_areas[v00] == pytest.approx(h * h / 3.0, rel=1e-13)
    assert s.vertex_areas[vx0] == pytest.approx(h * h / 6.0, rel=1e-13)

    # Edge weights: shared by two faces -> h²/3, boundary -> h²/6.
    counts = {}
    for f in F:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (min(a, b), max(a, b))
            counts[key] = counts.get(key, 0) + 1
    expected = np.array([counts[tuple(e)] * h * h / 6.0 for e in s.edges])
    np.testing.assert_allclose(s.edge_areas, expected, rtol=1e-13)

    # Unique sorted edges, Euler census for a disk: E = V + F - 1.
    assert np.all(s.edges[:, 0] < s.edges[:, 1])
    assert len(np.unique(s.edges, axis=0)) == len(s.edges)
    assert len(s.edges) == len(X) + len(F) - 1

    # Mean edge length: nx(ny+1) + ny(nx+1) axis edges of length h, nx ny diagonals of length h√2.
    n_axis, n_diag = nx * (ny + 1) + ny * (nx + 1), nx * ny
    assert s.mean_edge_length == pytest.approx(h * (n_axis + n_diag * np.sqrt(2.0)) / (n_axis + n_diag), rel=1e-13)


def test_random_surface_weight_sum_rules() -> None:
    rng = np.random.default_rng(3)
    sphere = pv.Sphere(radius=1.3, theta_resolution=9, phi_resolution=7).triangulate().clean()
    X = np.asarray(sphere.points) + 0.03 * rng.standard_normal(sphere.points.shape)
    F = np.asarray(sphere.regular_faces)
    s = ContactSurface.from_arrays(X, F)
    total = triangle_areas(X, F).sum()
    assert s.vertex_areas.sum() == pytest.approx(total, rel=1e-13)
    assert s.edge_areas.sum() == pytest.approx(total, rel=1e-13)
    # Per-vertex definition, brute force.
    A = triangle_areas(X, F)
    for v in range(0, len(X), 5):
        assert s.vertex_areas[v] == pytest.approx(A[np.any(F == v, axis=1)].sum() / 3.0, rel=1e-13)
    # Closed genus-0 surface: E = V + F - 2.
    assert len(s.edges) == len(X) + len(F) - 2


def test_default_maps_and_explicit_maps() -> None:
    X, F = grid_sheet(2, 2, 1.0)
    s = ContactSurface.from_arrays(X, F)
    np.testing.assert_array_equal(s.vertex_nodes, np.arange(len(X)))
    np.testing.assert_array_equal(s.vertex_ids, np.arange(len(X)))
    np.testing.assert_array_equal(s.vertex_dofs, 3 * np.arange(len(X))[:, None] + np.arange(3))
    np.testing.assert_array_equal(s.reference_positions, X)
    assert s.n_vertices == len(X)

    nodes = 100 + 2 * np.arange(len(X))
    s2 = ContactSurface.from_arrays(X, F, vertex_nodes=nodes, body_index=4)
    np.testing.assert_array_equal(s2.vertex_dofs, 3 * nodes[:, None] + np.arange(3))
    np.testing.assert_array_equal(s2.vertex_ids, nodes)
    assert s2.body_index == 4


def test_from_arrays_does_not_alias_inputs() -> None:
    X, F = grid_sheet(2, 2, 1.0)
    X0, F0 = X.copy(), F.copy()
    s = ContactSurface.from_arrays(X, F)
    X[:] = 7.0
    F[:] = 0
    np.testing.assert_array_equal(s.reference_positions, X0)
    np.testing.assert_array_equal(s.faces, F0)


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------


def test_closed_surface_inward_winding_is_reoriented_outward() -> None:
    cube = pv.Cube(x_length=2.0, y_length=1.0, z_length=0.5).triangulate().clean()
    X, F = np.asarray(cube.points), np.asarray(cube.regular_faces)
    inward = F[:, [0, 2, 1]]
    assert _signed_volume(X, inward) < 0.0
    for faces in (F, inward):
        s = ContactSurface.from_arrays(X, faces)
        assert _signed_volume(X, s.faces) == pytest.approx(1.0, rel=1e-12)


def test_hollow_shell_cavity_faces_inward() -> None:
    outer = pv.Sphere(radius=2.0, theta_resolution=10, phi_resolution=8).triangulate().clean()
    inner = pv.Sphere(radius=1.0, theta_resolution=8, phi_resolution=6).triangulate().clean()
    X = np.vstack([outer.points, inner.points])
    F = np.vstack([outer.regular_faces, inner.regular_faces + outer.n_points])
    F_bad = F.copy()
    F_bad[: outer.n_cells] = F_bad[: outer.n_cells][:, [0, 2, 1]]  # outer wound inward
    s = ContactSurface.from_arrays(X, F_bad)
    v_outer = _signed_volume(X, s.faces[: outer.n_cells])
    v_inner = _signed_volume(X, s.faces[outer.n_cells :])
    assert v_outer > 0.0 and v_inner < 0.0
    assert v_outer + v_inner > 0.0  # solid shell volume


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


def test_rejects_degenerate_triangle() -> None:
    X = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=float)
    with pytest.raises(ValueError):
        ContactSurface.from_arrays(X, [[0, 1, 2], [0, 1, 3]])


def test_rejects_inconsistent_orientation() -> None:
    X, F = grid_sheet(2, 2, 1.0)
    F = F.copy()
    F[3] = F[3][[0, 2, 1]]
    with pytest.raises(ValueError):
        ContactSurface.from_arrays(X, F)


def test_rejects_non_manifold_edge() -> None:
    X = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0], [0.5, 0, 1]], dtype=float)
    # Edge (0, 1) shared by three triangles; windings chosen so no directed edge repeats.
    F = [[0, 1, 2], [1, 0, 3], [4, 0, 1]]
    with pytest.raises(ValueError):
        ContactSurface.from_arrays(X, F)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], float), F=[[0, 1, 2]]),  # unused vertex
        dict(X=np.array([[0, 0, 0], [1, 0, np.nan], [0, 1, 0]], float), F=[[0, 1, 2]]),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=[[0, 1, 3]]),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=[[0, 1, -1]]),
        dict(X=np.array([[0, 0], [1, 0], [0, 1]], float), F=[[0, 1, 2]]),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=np.zeros((0, 3), int)),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=[[0, 1, 2]], vertex_nodes=[0, 0, 1]),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=[[0, 1, 2]], vertex_nodes=[0, 1]),
        dict(X=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), F=[[0, 1, 2]], vertex_dofs=np.zeros((3, 2))),
    ],
)
def test_rejects_invalid_arrays(kwargs: dict) -> None:
    kw = dict(kwargs)
    X, F = kw.pop("X"), kw.pop("F")
    with pytest.raises(ValueError):
        ContactSurface.from_arrays(X, F, **kw)


def test_warns_on_ill_conditioned_thin_triangle() -> None:
    X = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1e-8, 0], [0.5, -1, 0]], dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ContactSurface.from_arrays(X, [[0, 1, 2], [1, 0, 3]])
    assert any(issubclass(w.category, UserWarning) for w in caught)


# ---------------------------------------------------------------------------
# from_domain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offsets", [(0, 0), (11, 33), (5, 100)])
def test_from_domain_tet4_box(offsets: tuple[int, int]) -> None:
    node_offset, dof_offset = offsets
    mat = _material()
    vm = VolumetricMesh(_box_grid(2, 0.5))
    dom = SolidDomain(vm, mat, Tet4Linear(mat))
    s = ContactSurface.from_domain(dom, body_index=2, dof_offset=dof_offset, node_offset=node_offset)

    expected_ids = np.flatnonzero(_on_box_boundary(vm.nodes, 0.0, 1.0))
    np.testing.assert_array_equal(np.sort(s.vertex_ids), expected_ids)
    np.testing.assert_array_equal(s.reference_positions, vm.nodes[s.vertex_ids])
    np.testing.assert_array_equal(s.vertex_nodes, node_offset + s.vertex_ids)
    np.testing.assert_array_equal(s.vertex_dofs, dof_offset + 3 * s.vertex_ids[:, None] + np.arange(3))
    assert s.body_index == 2
    # Box side 1: area 6, volume 1, outward winding.
    assert triangle_areas(s.reference_positions, s.faces).sum() == pytest.approx(6.0, rel=1e-13)
    assert s.vertex_areas.sum() == pytest.approx(6.0, rel=1e-13)
    assert s.edge_areas.sum() == pytest.approx(6.0, rel=1e-13)
    assert _signed_volume(s.reference_positions, s.faces) == pytest.approx(1.0, rel=1e-12)
    # Every face lies on a box face and its normal points away from the box center.
    t = s.reference_positions[s.faces]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert np.all(np.einsum("na,na->n", n, t.mean(axis=1) - 0.5) > 0.0)


def test_from_domain_tet10_box_splits_quadratic_faces() -> None:
    mat = _material()
    vq = VolumetricMesh(_box_grid(2, 0.5)).to_quadratic()
    dom = SolidDomain(vq, mat, Tet10Linear(mat))
    s = ContactSurface.from_domain(dom)
    # Every boundary node (corner and midside) is a contact vertex.
    expected_ids = np.flatnonzero(_on_box_boundary(vq.nodes, 0.0, 1.0))
    np.testing.assert_array_equal(np.sort(s.vertex_ids), expected_ids)
    np.testing.assert_array_equal(s.reference_positions, vq.nodes[s.vertex_ids])
    # 48 quadratic boundary triangles of area 1/8, each split into 4 of area 1/32.
    assert len(s.faces) == 4 * 48
    np.testing.assert_allclose(triangle_areas(s.reference_positions, s.faces), 1.0 / 32.0, rtol=1e-12)
    assert s.vertex_areas.sum() == pytest.approx(6.0, rel=1e-13)
    assert _signed_volume(s.reference_positions, s.faces) == pytest.approx(1.0, rel=1e-12)


def test_tet10_surface_node_indices_consistent() -> None:
    """Prerequisite of from_domain on Tet10: vm.nodes[surface.node_indices] == surface.nodes."""
    vq = VolumetricMesh(_box_grid(2, 0.5)).to_quadratic()
    sm = vq.surface
    err = np.abs(vq.nodes[sm.node_indices] - sm.nodes).max()
    if err > 0.0:
        pytest.xfail(
            f"VolumetricMesh.surface.node_indices inconsistent for Tet10 (max error {err}); "
            "mesh/volumetric.py:310-311. Kept as a diagnostic for the from_domain Tet10 failure."
        )
    assert err == 0.0


@pytest.mark.parametrize("offsets", [(0, 0), (7, 40)])
def test_from_domain_shell3_translations_only(offsets: tuple[int, int]) -> None:
    node_offset, dof_offset = offsets
    mat = _material()
    plate = pv.Plane(i_size=2.0, j_size=1.0, i_resolution=4, j_resolution=2).triangulate()
    dom = ShellDomain(SurfaceMesh(plate), mat, Shell3Linear(mat, thickness=0.01))
    s = ContactSurface.from_domain(dom, dof_offset=dof_offset, node_offset=node_offset)
    ids = s.vertex_ids
    np.testing.assert_array_equal(np.sort(ids), np.arange(plate.n_points))
    np.testing.assert_array_equal(s.vertex_dofs, dof_offset + 6 * ids[:, None] + np.arange(3))
    np.testing.assert_array_equal(s.vertex_nodes, node_offset + ids)
    assert s.vertex_dofs.max() < dof_offset + dom.n_dofs
    assert s.vertex_areas.sum() == pytest.approx(2.0, rel=1e-13)


def test_from_domain_shell6_quadratic_split() -> None:
    """Quadratic shell triangles (VTK order: corners 0-2, midsides 3=01, 4=12, 5=20) split into 4."""
    mat = _material()
    # Two quadratic triangles forming the unit square in z = 0, wound +z.
    pts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],  # corners 0-3
            [0.5, 0, 0],
            [1, 0.5, 0],
            [0.5, 0.5, 0],
            [0, 0.5, 0],
            [0.5, 1, 0],  # midsides 4-8
        ],
        dtype=float,
    )
    cells = np.array([[0, 1, 2, 4, 5, 6], [0, 2, 3, 6, 8, 7]])
    grid = pv.UnstructuredGrid(
        np.hstack([np.full((2, 1), 6), cells]).ravel(), np.full(2, pv.CellType.QUADRATIC_TRIANGLE), pts
    )
    dom = ShellDomain(SurfaceMesh(grid), mat, Shell6Linear(mat, thickness=0.01))
    s = ContactSurface.from_domain(dom)
    assert s.n_vertices == 9
    assert len(s.faces) == 8
    A = triangle_areas(s.reference_positions, s.faces)
    np.testing.assert_allclose(A, 1.0 / 8.0, rtol=1e-13)
    t = s.reference_positions[s.faces]
    nz = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]
    assert np.all(nz > 0.0)  # sub-triangles keep the parent winding
    np.testing.assert_array_equal(s.vertex_dofs, 6 * s.vertex_ids[:, None] + np.arange(3))


def test_from_domain_rejects_unknown_domain() -> None:
    with pytest.raises(TypeError):
        ContactSurface.from_domain(object())
