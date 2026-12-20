"""Self-intersection test against an independent linear-programming oracle and known geometries."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from psierra.mesh import SurfaceMesh
from psierra.mesher import SelfIntersectionDetector, SurfaceReport


def find(nodes: np.ndarray, faces: list | np.ndarray) -> list[int]:
    return (
        SelfIntersectionDetector(np.asarray(nodes, dtype=float), np.asarray(faces))
        .find_intersecting_triangles()
        .tolist()
    )


def intersects_by_linear_program(nodes: np.ndarray, f: np.ndarray, g: np.ndarray) -> bool:
    """
    Maximises the barycentric weight of f's unshared nodes over all points common to f and g.
    A positive maximum means a common point away from the shared node or edge.
    """
    unshared = ~np.isin(f, g)
    if not unshared.any():
        return True
    A_eq = np.zeros((5, 6))
    A_eq[:3, :3], A_eq[:3, 3:] = nodes[f].T, -nodes[g].T
    A_eq[3, :3] = A_eq[4, 3:] = 1.0
    cost = np.concatenate([-unshared.astype(float), np.zeros(3)])
    result = linprog(cost, A_eq=A_eq, b_eq=[0, 0, 0, 1, 1], bounds=(0, None), method="highs")
    assert result.status in (0, 2)  # optimal or infeasible
    return result.status == 0 and -result.fun > 1e-7


def find_by_linear_program(nodes: np.ndarray, faces: np.ndarray) -> list[int]:
    hits: set[int] = set()
    for i, j in combinations(range(len(faces)), 2):
        if not {i, j} <= hits and intersects_by_linear_program(nodes, faces[i], faces[j]):
            hits |= {i, j}
    return sorted(hits)


def random_faces(rng: np.random.Generator, nodes: np.ndarray, count: int) -> np.ndarray:
    """Random triangles with non-zero area on the given nodes."""
    faces = np.array([rng.choice(len(nodes), 3, replace=False) for _ in range(4 * count)])
    tri = nodes[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return faces[area > 1e-9][:count]


@pytest.mark.parametrize("seed", range(40))
def test_random_triangles_in_space_match_oracle(seed: int) -> None:
    rng = np.random.default_rng(seed)
    nodes = rng.random((24, 3)) * [1.0, 1.0, 3.0]
    faces = random_faces(rng, nodes, 4)
    assert find(nodes, faces) == find_by_linear_program(nodes, faces)


@pytest.mark.parametrize("extent", [(4, 4, 1), (3, 3, 3), (6, 6, 2)], ids=["flat", "cube", "slab"])
@pytest.mark.parametrize("seed", range(40))
def test_random_lattice_triangles_match_oracle(seed: int, extent: tuple[int, int, int]) -> None:
    """Small integer coordinates give many coplanar, touching, folded and collinear cases."""
    rng = np.random.default_rng(seed)
    lattice = np.stack(np.meshgrid(*(np.arange(n, dtype=float) for n in extent), indexing="ij"), axis=-1).reshape(-1, 3)
    faces = random_faces(rng, lattice, 4)
    assert find(lattice, faces) == find_by_linear_program(lattice, faces)


def test_oracle_cases_contain_hits_and_misses() -> None:
    """Guards the two tests above against comparing only empty or only full results."""
    rng = np.random.default_rng(0)
    nodes = rng.random((24, 3)) * [1.0, 1.0, 3.0]
    sizes = {len(find(nodes, random_faces(rng, nodes, 4))) for _ in range(30)}
    assert {0, 2, 4} <= sizes


BASE = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        ([[1, 1, -1], [1, 1, 1], [5, 5, 1]], True),  # an edge pierces the triangle
        ([[1, 1, 0], [1, 1, 1], [2, 1, 1]], True),  # a node touches the interior
        ([[2, 0, 0], [2, -1, 1], [2, -1, -1]], True),  # a node touches an edge
        ([[1, 1, 0], [2, 1, 0], [1, 2, 0]], True),  # coplanar, inside
        ([[-1, -1, 0], [9, -1, 0], [-1, 9, 0]], True),  # coplanar, around
        ([[4, 4, 0], [3, 4, 0], [4, 3, 0]], False),  # coplanar, overlapping boxes only
        ([[1, 1, 1e-9], [2, 1, 1e-9], [1, 2, 1e-9]], False),  # parallel, tiny gap
        ([[3, 3, -1], [3, 3, 1], [4, 4, 0]], False),  # crosses the plane outside the triangle
    ],
)
def test_pairs_without_common_node(other: list, expected: bool) -> None:
    nodes = np.array(BASE + other, dtype=float)
    assert find(nodes, [[0, 1, 2], [3, 4, 5]]) == ([0, 1] if expected else [])
    assert find(nodes, [[3, 4, 5], [2, 1, 0]]) == ([0, 1] if expected else [])


def test_pairs_with_common_edge() -> None:
    nodes = np.array(BASE + [[4, 4, 0], [1, 1, 0], [1, 1, 1e-9], [0, 4, 4]], dtype=float)
    assert find(nodes, [[0, 1, 2], [2, 1, 3]]) == []  # coplanar neighbours on opposite sides
    assert find(nodes, [[0, 1, 2], [1, 2, 4]]) == [0, 1]  # folded flat onto the neighbour
    assert find(nodes, [[0, 1, 2], [1, 2, 5]]) == []  # almost folded
    assert find(nodes, [[0, 1, 2], [2, 1, 0]]) == [0, 1]  # same triangle twice
    assert find(nodes, [[0, 1, 2], [0, 1, 6]]) == []  # ordinary dihedral


@pytest.mark.parametrize("seed", range(5))
def test_rotated_flat_grid_has_no_false_hits(seed: int) -> None:
    """After a rotation the plane is only flat up to rounding, the worst case for sign tests."""
    plane = pv.Plane(i_resolution=15, j_resolution=15).triangulate()
    rotation = Rotation.random(random_state=seed).as_matrix()
    nodes = np.asarray(plane.points, dtype=float) @ rotation.T + [10.0, -20.0, 30.0]
    assert find(nodes, plane.regular_faces) == []


@pytest.mark.parametrize("scale", [1e-30, 1e-3, 1e6, 1e30])
def test_result_does_not_depend_on_scale(scale: float) -> None:
    touching = np.array(BASE + [[1, 1, 0], [1, 1, 1], [2, 1, 1]], dtype=float)
    apart = np.array(BASE + [[1, 1, 1e-9], [2, 1, 1e-9], [1, 2, 1e-9]], dtype=float)
    assert find(scale * touching, [[0, 1, 2], [3, 4, 5]]) == [0, 1]
    assert find(scale * apart, [[0, 1, 2], [3, 4, 5]]) == []


def make_spheres(distance: float) -> SurfaceMesh:
    sphere = pv.Sphere(radius=1.0, theta_resolution=14, phi_resolution=14).clean()
    nodes, faces = np.asarray(sphere.points, dtype=float), sphere.regular_faces
    nodes = np.vstack([nodes, nodes + [distance, 0.013, 0.007]])
    return SurfaceMesh(pv.PolyData.from_regular_faces(nodes, np.vstack([faces, faces + sphere.n_points])))


def test_report_flags_overlapping_spheres_only() -> None:
    apart = SurfaceReport.from_surface(make_spheres(2.5), altitude_threshold=0.0)
    assert apart.passed
    overlapping = SurfaceReport.from_surface(make_spheres(1.5), altitude_threshold=0.0)
    assert overlapping.is_closed and overlapping.is_oriented and not overlapping.passed
    assert any("intersecting" in issue for issue in overlapping.issues)
    # Hits lie around the circle where the spheres cross, at x = 0.75, and on both spheres
    surface = make_spheres(1.5)
    tri = surface.nodes[surface.elements[overlapping.intersecting_triangles]]
    assert np.all((tri[:, :, 0].min(axis=1) < 0.8) & (tri[:, :, 0].max(axis=1) > 0.7))
    half = surface.n_elements // 2
    assert np.any(overlapping.intersecting_triangles < half) and np.any(overlapping.intersecting_triangles >= half)


def test_one_displaced_node_of_a_patient_surface_is_found() -> None:
    surface = SurfaceMesh(Path("data/mrbraintumor1/scan/segmented/lesion_remeshed.stl"))
    assert len(SurfaceReport.from_surface(surface).intersecting_triangles) == 0
    nodes = surface.nodes
    node = 100
    nodes[node] = nodes.mean(axis=0) + 1.5 * (nodes.mean(axis=0) - nodes[node])  # out through the far side
    surface.nodes = nodes
    report = SurfaceReport.from_surface(surface, altitude_threshold=0.0)
    moved = np.flatnonzero(np.any(surface.elements == node, axis=1))
    assert np.any(np.isin(report.intersecting_triangles, moved))
    assert np.any(~np.isin(report.intersecting_triangles, moved))
