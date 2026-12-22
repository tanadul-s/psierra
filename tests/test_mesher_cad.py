"""read_step: sizes from CAD curvature (elements_per_circle), closed result, invalid input, gmsh session state.

Expected values come from the geometry of an inscribed polygon: a circle of radius R resolved by m
edges has chord length 2 R sin(π/m) and encloses (m/2) R² sin(2π/m) instead of π R². gmsh sizes from
curvature as h = 2π / (n κ) (gmsh manual, "Mesh element sizes"), so a circle of radius R gets
2πR / h = n edges, clipped to [min_mesh_size, max_mesh_size] (contract surface_cleaning.md §1.1, §2.2).
"""

from __future__ import annotations

from pathlib import Path

import gmsh
import numpy as np
import pytest
import pyvista as pv

from psierra.mesh import SurfaceMesh
from psierra.mesher import GmshMesher, SurfaceReport, read_step

# Block 40 x 40 x 10 with a vertical through-hole of radius 5 at (20, 20)
BLOCK, THICKNESS, RADIUS, AXIS = 40.0, 10.0, 5.0, np.array([20.0, 20.0])
BOX = (10.0, 20.0, 30.0)


@pytest.fixture(scope="module")
def step_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """STEP files written with gmsh OCC: a block with a cylindrical hole and a plain box."""
    folder = tmp_path_factory.mktemp("step")
    paths = {"hole": folder / "hole.step", "box": folder / "box.step"}
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("hole")
        block = gmsh.model.occ.addBox(0.0, 0.0, 0.0, BLOCK, BLOCK, THICKNESS)
        cylinder = gmsh.model.occ.addCylinder(*AXIS, -1.0, 0.0, 0.0, THICKNESS + 2.0, RADIUS)
        gmsh.model.occ.cut([(3, block)], [(3, cylinder)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(paths["hole"]))
        gmsh.model.add("box")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, *BOX)
        gmsh.model.occ.synchronize()
        gmsh.write(str(paths["box"]))
    finally:
        gmsh.finalize()
    return paths


def compute_radius(surface: pv.PolyData) -> np.ndarray:
    points = np.asarray(surface.points)
    return np.linalg.norm(points[:, :2] - AXIS, axis=1)


def count_rim_nodes(surface: pv.PolyData, z: float) -> int:
    """Nodes on the circle where the hole meets the flat face at height z."""
    points = np.asarray(surface.points)
    return int(np.sum(np.isclose(compute_radius(surface), RADIUS, atol=1e-6) & np.isclose(points[:, 2], z, atol=1e-6)))


def compute_polygon_deficit(m: int) -> float:
    """π R² minus the area of the inscribed m-gon."""
    return np.pi * RADIUS**2 - 0.5 * m * RADIUS**2 * np.sin(2.0 * np.pi / m)


def assert_closed_and_oriented(surface: pv.PolyData) -> None:
    report = SurfaceReport.from_surface(SurfaceMesh(surface))
    assert surface.n_open_edges == 0
    assert report.is_closed and report.is_oriented, report.issues
    assert len(report.intersecting_triangles) == 0


@pytest.mark.parametrize("n", [12, 24, 48])
def test_elements_per_circle_sets_the_edges_around_the_hole(step_files: dict[str, Path], n: int) -> None:
    surface = read_step(step_files["hole"], elements_per_circle=n)
    for z in (0.0, THICKNESS):
        # 2πR / h with h = 2πR / n; one edge of slack for rounding of the segment count
        assert n <= count_rim_nodes(surface, z) <= n + 1
    # Rim edges are chords of the circle: length 2 R sin(π/m)
    points = np.asarray(surface.points)
    on_rim = np.isclose(compute_radius(surface), RADIUS, atol=1e-6) & np.isclose(points[:, 2], THICKNESS, atol=1e-6)
    angles = np.sort(np.arctan2(*(points[on_rim, :2] - AXIS).T[::-1]))
    gaps = np.diff(np.append(angles, angles[0] + 2.0 * np.pi))
    assert gaps.max() == pytest.approx(2.0 * np.pi / n, rel=0.1)


def test_more_elements_per_circle_give_more_nodes_on_the_hole(step_files: dict[str, Path]) -> None:
    counts = []
    for n in (None, 12, 24, 48):
        surface = read_step(step_files["hole"], elements_per_circle=n)
        counts.append(int(np.sum(np.isclose(compute_radius(surface), RADIUS, atol=1e-6))))
    assert counts == sorted(counts) and len(set(counts)) == len(counts), counts
    # Without the option the rim follows the default curve sizing, coarser than 12 per circle
    assert count_rim_nodes(read_step(step_files["hole"]), THICKNESS) < 12


def test_curvature_sizes_are_clipped_by_min_and_max(step_files: dict[str, Path]) -> None:
    # n = 48 asks for h = 2π·5/48 ≈ 0.65; min 2 clips it to 2, i.e. ceil(2π·5 / 2) = 16 edges
    clipped = read_step(step_files["hole"], min_mesh_size=2.0, max_mesh_size=4.0, elements_per_circle=48)
    assert 15 <= count_rim_nodes(clipped, THICKNESS) <= 17
    # A fixed mesh_size sets min = max, so curvature cannot change anything
    fixed = read_step(step_files["hole"], mesh_size=4.0)
    fixed_curved = read_step(step_files["hole"], mesh_size=4.0, elements_per_circle=48)
    assert np.array_equal(fixed.points, fixed_curved.points)
    assert np.array_equal(fixed.regular_faces, fixed_curved.regular_faces)


def test_flat_faces_are_not_refined_by_curvature(step_files: dict[str, Path]) -> None:
    # A box has κ = 0 on every face and edge: the option must not change the triangulation
    for sizes in ({"mesh_size": 5.0}, {"mesh_size": 3.0}, {}):
        plain = read_step(step_files["box"], **sizes)
        curved = read_step(step_files["box"], elements_per_circle=24, **sizes)
        assert np.array_equal(plain.points, curved.points), sizes
        assert np.array_equal(plain.regular_faces, curved.regular_faces), sizes


def test_refinement_stays_near_the_hole(step_files: dict[str, Path]) -> None:
    h_max, n = 4.0, 48
    surface = read_step(step_files["hole"], max_mesh_size=h_max, elements_per_circle=n)
    points, faces = np.asarray(surface.points), np.asarray(surface.regular_faces)
    corners = points[faces]
    edges = np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2)
    distance = np.linalg.norm(corners.mean(axis=1)[:, :2] - AXIS, axis=1)
    top = np.isclose(corners[:, :, 2], THICKNESS).all(axis=1)
    near, far = top & (distance < RADIUS + 1.0), top & (distance > 3.0 * RADIUS)
    # Near the rim: the curvature size 2πR/n; far from it (3R, on a flat face): close to h_max. gmsh
    # interpolates boundary sizes across a planar face, so some grading is expected far away too.
    assert np.median(edges[near]) < 1.5 * 2.0 * np.pi * RADIUS / n
    assert np.median(edges[far]) > 0.75 * h_max


@pytest.mark.parametrize("n", [None, 24])
def test_hole_block_is_closed_with_area_and_volume_of_the_cad(step_files: dict[str, Path], n: int | None) -> None:
    surface = read_step(step_files["hole"], elements_per_circle=n)
    assert_closed_and_oriented(surface)
    m = count_rim_nodes(surface, THICKNESS)
    deficit = compute_polygon_deficit(m)
    volume = (BLOCK**2 - np.pi * RADIUS**2) * THICKNESS
    lateral = 2.0 * np.pi * RADIUS * THICKNESS
    area = 2.0 * (BLOCK**2 - np.pi * RADIUS**2) + 4.0 * BLOCK * THICKNESS + lateral
    # The hole triangles are chords of the cylinder, so the hole is smaller than in the CAD: the volume
    # is at least the exact one, and at most the volume with an inscribed m-gon as hole.
    assert volume - 1e-6 <= surface.volume <= volume + THICKNESS * deficit + 1e-6
    # Area error: two flat faces with an m-gon hole, plus the lateral chord error 1 - sin(π/m)/(π/m)
    lateral_error = lateral * (1.0 - np.sin(np.pi / m) / (np.pi / m))
    assert abs(surface.area - area) <= 2.0 * deficit + lateral_error
    assert np.allclose(surface.bounds, (0.0, BLOCK, 0.0, BLOCK, 0.0, THICKNESS), atol=1e-6)
    # Bounded by the CAD surface: no node inside the hole
    assert compute_radius(surface).min() >= RADIUS - 1e-6


def test_box_is_exact_and_can_be_filled(step_files: dict[str, Path]) -> None:
    surface = read_step(step_files["box"], mesh_size=5.0, elements_per_circle=24)
    assert_closed_and_oriented(surface)
    a, b, c = BOX
    assert surface.area == pytest.approx(2.0 * (a * b + b * c + c * a), rel=1e-9)
    assert surface.volume == pytest.approx(a * b * c, rel=1e-9)
    vmesh = GmshMesher(optimize_netgen=False).generate(surface)
    assert vmesh.volume == pytest.approx(a * b * c, rel=1e-9)


@pytest.mark.parametrize("n", [2, 0, -3, 24.5, float("nan"), float("inf"), True, "24"])
def test_invalid_elements_per_circle_raise(step_files: dict[str, Path], n: object) -> None:
    with pytest.raises(ValueError):
        read_step(step_files["hole"], elements_per_circle=n)  # type: ignore[arg-type]
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("name", ["mesh_size", "min_mesh_size", "max_mesh_size"])
@pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_sizes_raise(step_files: dict[str, Path], name: str, size: float) -> None:
    with pytest.raises(ValueError, match=name):
        read_step(step_files["hole"], **{name: size})


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_step(tmp_path / "missing.step")


def test_gmsh_is_finalized_when_it_was_not_open(step_files: dict[str, Path], tmp_path: Path) -> None:
    assert not gmsh.isInitialized()
    read_step(step_files["hole"], elements_per_circle=24)
    assert not gmsh.isInitialized()
    broken = tmp_path / "broken.step"
    broken.write_text("not a STEP file")
    with pytest.raises(RuntimeError, match="could not triangulate"):
        read_step(broken, elements_per_circle=24)
    assert not gmsh.isInitialized()


def test_open_gmsh_session_keeps_options_and_model(step_files: dict[str, Path], tmp_path: Path) -> None:
    broken = tmp_path / "broken.step"
    broken.write_text("not a STEP file")
    user_options = {
        "Mesh.MeshSizeMax": 7.0,
        "Mesh.MeshSizeMin": 0.5,
        "Mesh.MeshSizeFromCurvature": 5.0,
        "Mesh.Algorithm": 1.0,
        "Mesh.Optimize": 0.0,
        "General.Terminal": 0.0,
    }
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        for name, value in user_options.items():
            gmsh.option.setNumber(name, value)
        gmsh.model.add("user_model")
        sphere = gmsh.model.occ.addSphere(100.0, 0.0, 0.0, 1.0)
        gmsh.model.occ.synchronize()
        models = gmsh.model.list()
        entities = gmsh.model.getEntities()
        surface = read_step(step_files["hole"], max_mesh_size=3.0, elements_per_circle=24)
        assert count_rim_nodes(surface, THICKNESS) >= 24  # the call used its own options, not the session's
        with pytest.raises(RuntimeError):
            read_step(broken, elements_per_circle=24)
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == "user_model"
        assert gmsh.model.list() == models
        assert gmsh.model.getEntities() == entities
        assert gmsh.model.getBoundingBox(3, sphere)[0] == pytest.approx(99.0, abs=1e-3)
        for name, value in user_options.items():
            assert gmsh.option.getNumber(name) == value, name
    finally:
        gmsh.finalize()


def test_session_model_with_the_internal_name_is_kept(step_files: dict[str, Path]) -> None:
    # read_step uses a model named after the file stem; a user model of that name must survive
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("psierra_step_import_hole")
        gmsh.model.occ.addSphere(100.0, 0.0, 0.0, 1.0)
        gmsh.model.occ.synchronize()
        read_step(step_files["hole"])
        assert gmsh.model.getCurrent() == "psierra_step_import_hole"
        assert gmsh.model.getBoundingBox(-1, -1)[0] == pytest.approx(99.0, abs=1e-3)
    finally:
        gmsh.finalize()
