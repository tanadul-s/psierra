"""Surface checks: topology, orientation, and triangle altitude on surfaces with known faults."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from psierra.contact.surface import ContactSurface
from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import SurfaceReport

CUBE_NODES = np.array([[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)])
# Outward-wound unit cube, two triangles per side
CUBE_FACES = np.array(
    [
        [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],  # z = 0, z = 1
        [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],  # y = 0, y = 1
        [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5],  # x = 0, x = 1
    ]
)  # fmt: skip


def make_surface(nodes: np.ndarray, faces: np.ndarray) -> SurfaceMesh:
    return SurfaceMesh(pv.PolyData.from_regular_faces(np.asarray(nodes, dtype=np.float64), faces))


def make_nested_cubes(inner_faces: np.ndarray) -> SurfaceMesh:
    """Unit cube with a cube of side 0.2 inside it."""
    return make_surface(np.vstack([CUBE_NODES, 0.4 + 0.2 * CUBE_NODES]), np.vstack([CUBE_FACES, inner_faces + 8]))


def edge_set(edges: np.ndarray) -> set[frozenset[int]]:
    return {frozenset(edge) for edge in edges.tolist()}


def test_cube_passes_with_analytical_altitude() -> None:
    report = SurfaceReport.from_surface(make_surface(CUBE_NODES, CUBE_FACES))
    assert report.passed and report.is_closed and report.is_oriented
    assert report.issues == []
    # 12 unit edges and 6 diagonals; every altitude on the diagonal is 1/√2
    mean_edge = (12.0 + 6.0 * np.sqrt(2.0)) / 18.0
    assert report.mean_edge_length == pytest.approx(mean_edge, rel=1e-12)
    assert report.min_altitude_ratio == pytest.approx(1.0 / np.sqrt(2.0) / mean_edge, rel=1e-12)


def test_missing_triangle_reports_its_three_edges() -> None:
    report = SurfaceReport.from_surface(make_surface(CUBE_NODES, CUBE_FACES[1:]))
    assert not report.is_closed and not report.is_oriented and not report.passed
    assert edge_set(report.open_edges) == {frozenset({0, 2}), frozenset({2, 3}), frozenset({0, 3})}


def test_extra_triangle_gives_nonmanifold_edge() -> None:
    nodes = np.vstack([CUBE_NODES, [0.5, 0.5, 2.0]])
    report = SurfaceReport.from_surface(make_surface(nodes, np.vstack([CUBE_FACES, [4, 7, 8]])))
    assert edge_set(report.nonmanifold_edges) == {frozenset({4, 7})}
    assert edge_set(report.open_edges) == {frozenset({4, 8}), frozenset({7, 8})}
    assert not report.is_closed


def test_one_flipped_triangle_reports_its_edges() -> None:
    faces = CUBE_FACES.copy()
    faces[0] = faces[0][::-1]
    report = SurfaceReport.from_surface(make_surface(CUBE_NODES, faces))
    assert report.is_closed and not report.is_oriented
    assert edge_set(report.misoriented_edges) == {frozenset({0, 2}), frozenset({2, 3}), frozenset({0, 3})}


def test_inside_out_cube_is_inward() -> None:
    report = SurfaceReport.from_surface(make_surface(CUBE_NODES + 100.0, CUBE_FACES[:, ::-1]))
    assert len(report.misoriented_edges) == 0
    assert np.array_equal(report.inward_triangles, np.arange(12))
    assert len(report.nested_triangles) == 0
    assert not report.is_oriented and not report.passed


def test_cavity_wound_inward_passes() -> None:
    assert SurfaceReport.from_surface(make_nested_cubes(CUBE_FACES[:, ::-1])).passed


def test_nested_part_wound_outward_is_reported_as_nested() -> None:
    report = SurfaceReport.from_surface(make_nested_cubes(CUBE_FACES))
    assert np.array_equal(report.nested_triangles, np.arange(12, 24))
    assert len(report.inward_triangles) == 0
    assert not report.passed


def test_separate_bodies_pass_and_only_the_flipped_one_is_reported() -> None:
    nodes = np.vstack([CUBE_NODES, CUBE_NODES + [3.0, 0.0, 0.0]])
    assert SurfaceReport.from_surface(make_surface(nodes, np.vstack([CUBE_FACES, CUBE_FACES + 8]))).passed
    report = SurfaceReport.from_surface(make_surface(nodes, np.vstack([CUBE_FACES, CUBE_FACES[:, ::-1] + 8])))
    assert np.array_equal(report.inward_triangles, np.arange(12, 24))


def test_duplicate_nodes_are_merged_and_indices_refer_to_the_input() -> None:
    soup_nodes, soup_faces = CUBE_NODES[CUBE_FACES].reshape(-1, 3), np.arange(36).reshape(-1, 3)
    report = SurfaceReport.from_surface(make_surface(soup_nodes, soup_faces))
    assert report.passed
    assert report.n_duplicate_nodes == 36 - 8

    open_report = SurfaceReport.from_surface(make_surface(soup_nodes, soup_faces[1:]))
    positions = {frozenset(map(tuple, soup_nodes[edge])) for edge in open_report.open_edges}
    assert positions == {frozenset(map(tuple, CUBE_NODES[[a, b]])) for a, b in ((0, 2), (2, 3), (0, 3))}


def test_collapsed_triangle_is_reported_and_left_out_of_topology() -> None:
    faces = np.vstack([[0, 0, 1], CUBE_FACES])
    report = SurfaceReport.from_surface(make_surface(CUBE_NODES, faces))
    assert np.array_equal(report.collapsed_triangles, [0])
    assert report.is_closed and report.is_oriented and not report.passed


def test_thin_triangles_follow_the_threshold() -> None:
    # Tetrahedron with its apex just above the edge (0, 1) of the base
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.01, 0.01]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    report = SurfaceReport.from_surface(make_surface(nodes, faces))
    assert report.is_closed and report.is_oriented
    assert np.array_equal(report.thin_triangles, [1])
    assert report.min_altitude_ratio == pytest.approx(0.01 * np.sqrt(2.0) / report.mean_edge_length, rel=1e-12)
    below = 0.99 * report.min_altitude_ratio
    assert SurfaceReport.from_surface(make_surface(nodes, faces), altitude_threshold=below).passed


def test_ratio_is_invariant_under_scaling_and_rigid_motion() -> None:
    sphere = SurfaceMesh(pv.Sphere(radius=10.0, theta_resolution=12, phi_resolution=12).clean())
    reference = SurfaceReport.from_surface(sphere)
    moved = sphere.copy()
    moved.transform(translation=(5.0, -3.0, 2.0), scale=7.0)
    report = SurfaceReport.from_surface(moved)
    assert reference.is_closed and reference.is_oriented and report.is_closed and report.is_oriented
    assert report.min_altitude_ratio == pytest.approx(reference.min_altitude_ratio, rel=1e-4)  # float32 points


def test_real_surface_matches_contact_and_vtk() -> None:
    surface = VolumetricMesh(Path("data/bunny1/mesh/bunny1.vtk")).surface
    report = SurfaceReport.from_surface(surface)
    contact = ContactSurface.from_arrays(surface.nodes, surface.elements)
    assert report.mean_edge_length == pytest.approx(contact.mean_edge_length, rel=1e-12)
    assert np.array_equal(contact.faces, surface.elements)  # contact did not have to flip anything
    assert report.is_closed and report.is_oriented
    assert surface.polydata.n_open_edges == 0 and surface.polydata.is_manifold
    # Known sliver (example 0803 uses dhat_ratio = 0.08 because of it)
    assert len(report.thin_triangles) == 1
    assert 0.08 < report.min_altitude_ratio < 0.1


def test_brain_surface_contains_the_lesion() -> None:
    folder = Path("data/mrbraintumor1/scan/segmented")
    brain, lesion = SurfaceMesh(folder / "brain_remeshed.stl"), SurfaceMesh(folder / "lesion_remeshed.stl")
    report = SurfaceReport.from_surface(brain)
    assert len(report.nested_triangles) == lesion.n_elements
    nested_nodes = brain.nodes[np.unique(brain.elements[report.nested_triangles])]
    assert {tuple(x) for x in nested_nodes} == {tuple(x) for x in lesion.nodes}


def test_quadratic_triangles_use_corner_nodes() -> None:
    sphere = pv.Sphere(radius=10.0, theta_resolution=8, phi_resolution=8).clean()
    linear = VolumetricMesh(sphere.delaunay_3d()).surface
    corner_faces = linear.elements
    midsides = np.concatenate([linear.nodes[corner_faces[:, [k, (k + 1) % 3]]].mean(axis=1) for k in range(3)])
    n_f, n_v = len(corner_faces), linear.n_nodes
    faces6 = np.hstack([corner_faces, n_v + np.arange(3 * n_f).reshape(3, n_f).T])
    grid = pv.UnstructuredGrid({pv.CellType.QUADRATIC_TRIANGLE: faces6}, np.vstack([linear.nodes, midsides]))
    quadratic_report, linear_report = (SurfaceReport.from_surface(s) for s in (SurfaceMesh(grid), linear))
    assert quadratic_report.is_closed and quadratic_report.is_oriented
    assert quadratic_report.min_altitude_ratio == pytest.approx(linear_report.min_altitude_ratio, rel=1e-12)


def test_invalid_input_raises() -> None:
    cube = make_surface(CUBE_NODES, CUBE_FACES)
    with pytest.raises(ValueError, match="no triangles"):
        SurfaceReport.from_surface(SurfaceMesh(pv.PolyData()))
    with pytest.raises(ValueError, match="collapsed"):
        SurfaceReport.from_surface(make_surface(CUBE_NODES, np.array([[0, 0, 1]])))
    with pytest.raises(ValueError, match="altitude_threshold"):
        SurfaceReport.from_surface(cube, altitude_threshold=-0.1)
    nodes = CUBE_NODES.copy()
    nodes[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        SurfaceReport.from_surface(make_surface(nodes, CUBE_FACES))
