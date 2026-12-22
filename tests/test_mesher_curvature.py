"""SurfaceCurvature: discrete mean, Gaussian and largest curvature (Meyer et al. 2003).

Expected values come from differential geometry, not from runs of the operator:

- Sphere of radius R: H = 1/R, K = 1/R^2, kappa = 1/R.
- Cylinder of radius R: principal curvatures 1/R and 0, so H = 1/(2R), K = 0, kappa = 1/R.
  For a regular m-gon prism (phi = 2 pi / m, chord c = 2 R sin(phi/2), rings dz apart) split into right
  triangles the cotangent formula is exact at interior nodes: chord edges have weight 2 dz / c, vertical
  edges 2 c / dz (their terms cancel), diagonals 0 (right angle opposite), so
  |sum_j (cot a + cot b)(x_i - x_j)| = (2 dz / c) 4 R sin^2(phi/2) = 4 sin(phi/2) dz, the mixed area
  is c dz, and H = |.| / (4 A) = 1/(2R) for every m.
- Torus with major radius R0 and minor radius r, at the angle v around the tube:
  K = cos v / (r (R0 + r cos v)), H = (R0 + 2 r cos v) / (2 r (R0 + r cos v)), and the principal
  curvatures are 1/r and cos v / (R0 + r cos v), so kappa = 1/r when R0 > 2r (do Carmo §3-3).
  K < 0 on the inner half (cos v < 0).
- Flat regions: H = K = 0. A straight fold of exterior angle theta in a structured grid of spacing h:
  K = 0 (the angles of two flat faces sum to 2 pi), H_i A_i = h sin(theta / 2) per node, so
  kappa h = 2 sin(theta/2) h^2 / A_i = sqrt(2) for a 90-degree cube edge (A_i = h^2).
- Discrete Gauss-Bonnet: sum_i K_i A_i = sum_i (2 pi - angle sum) = 2 pi chi exactly for a closed
  mesh (chi = 2 sphere/cube, 0 torus); a cube corner carries pi/2.
- kappa = |H| + sqrt(H^2 - K) = max(|k1|, |k2|) for H = (k1 + k2)/2, K = k1 k2.
- Mixed areas (Meyer §3.3) tile the surface: sum_i A_i = polyhedral area, also with obtuse triangles.
"""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from psierra.mesher import SurfaceCurvature

# --- procedural surfaces (float64 throughout: pv.Box/pv.Sphere store float32 points) -------------


def triangle_areas(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = nodes[faces]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def structured_torus(R0: float, r: float, m: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """m nodes around the axis, n around the tube; returns nodes, faces, and v (tube angle) per node."""
    u = np.arange(m) * 2.0 * np.pi / m
    v = np.arange(n) * 2.0 * np.pi / n
    U, V = np.meshgrid(u, v, indexing="ij")
    nodes = np.stack(
        [(R0 + r * np.cos(V)) * np.cos(U), (R0 + r * np.cos(V)) * np.sin(U), r * np.sin(V)], axis=-1
    ).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()

    def idx(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a % m) * n + (b % n)

    a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return nodes, faces, V.ravel()


def structured_cylinder(R: float, m: int, nz: int, dz: float) -> tuple[np.ndarray, np.ndarray]:
    """Open tube: m nodes on each circle of radius R (exactly on the cylinder), nz circles dz apart."""
    u = np.arange(m) * 2.0 * np.pi / m
    U, Z = np.meshgrid(u, np.arange(nz) * dz, indexing="ij")
    nodes = np.stack([R * np.cos(U), R * np.sin(U), Z], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(m), np.arange(nz - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    a, b = i * nz + j, ((i + 1) % m) * nz + j
    faces = np.concatenate([np.stack([a, b, b + 1], 1), np.stack([a, b + 1, a + 1], 1)])
    return nodes, faces


def structured_cube(a: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cube [0, a]^3 with k x k squares per face, each split into two triangles; nodes snapped in float64."""
    box = pv.Box(bounds=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), level=k - 1, quads=True).triangulate().clean()
    nodes = np.round(np.asarray(box.points, dtype=np.float64) * k) / k * a  # exact grid positions
    faces = np.asarray(box.regular_faces, dtype=np.int64)
    assert len(np.unique(nodes, axis=0)) == len(nodes)
    return nodes, faces


def icosphere(level: int, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    mesh = pv.Icosphere(radius=1.0, nsub=level)
    nodes = np.asarray(mesh.points, dtype=np.float64)
    nodes *= radius / np.linalg.norm(nodes, axis=1, keepdims=True)
    return nodes, np.asarray(mesh.regular_faces, dtype=np.int64)


def uv_sphere(radius: float, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    mesh = pv.Sphere(radius=radius, theta_resolution=resolution, phi_resolution=resolution).clean()
    nodes = np.asarray(mesh.points, dtype=np.float64)
    nodes *= radius / np.linalg.norm(nodes, axis=1, keepdims=True)
    return nodes, np.asarray(mesh.regular_faces, dtype=np.int64)


# --- sphere -------------------------------------------------------------------------------------


@pytest.mark.parametrize("radius", [0.01, 1.0, 10.0, 1000.0])
def test_uv_sphere_curvatures_are_one_over_radius(radius: float) -> None:
    nodes, faces = uv_sphere(radius, 60)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    for value, exact in ((c.mean * radius, 1.0), (c.gaussian * radius**2, 1.0), (c.largest * radius, 1.0)):
        lo, hi = np.percentile(value, [1.0, 99.0])
        assert abs(lo - exact) < 0.01 and abs(hi - exact) < 0.035
        assert np.median(value) == pytest.approx(exact, abs=2e-3)
    assert np.all(np.isfinite(c.largest))


def test_icosphere_curvature_converges() -> None:
    """Errors of H and K on a projected icosphere fall with each subdivision (h halves)."""
    errors_H, errors_K = [], []
    for level in range(2, 6):
        c = SurfaceCurvature.from_arrays(*icosphere(level))
        errors_H.append(np.abs(c.mean - 1.0).max())
        errors_K.append(np.abs(c.gaussian - 1.0).max())
        # kappa = |H| + sqrt(max(H^2 - K, 0)) and on a sphere H^2 ~ K, so kappa ~ H
        assert np.abs(c.largest - 1.0).max() <= errors_H[-1] + np.sqrt(abs(errors_H[-1] * 2 + errors_K[-1])) + 1e-12
    assert all(b < a for a, b in zip(errors_H, errors_H[1:], strict=False))
    assert all(b < a / 3.0 for a, b in zip(errors_K, errors_K[1:], strict=False))  # O(h^2)
    assert errors_H[-1] < 1e-6 and errors_K[-1] < 1e-3


# --- cylinder -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("radius", "m"), [(5.0, 60), (5.0, 17), (0.3, 200)])
def test_structured_cylinder_is_exact(radius: float, m: int) -> None:
    """H = 1/(2R), K = 0, kappa = 1/R exactly at interior nodes; H alone would give half of kappa."""
    nz, dz = 40, 0.5 * radius
    nodes, faces = structured_cylinder(radius, m, nz, dz)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    interior = (nodes[:, 2] > 0.5 * dz) & (nodes[:, 2] < (nz - 1.5) * dz)
    assert np.allclose(c.mean[interior] * radius, 0.5, rtol=0, atol=1e-10)
    assert np.allclose(c.gaussian[interior] * radius**2, 0.0, rtol=0, atol=1e-10)
    assert np.allclose(c.largest[interior] * radius, 1.0, rtol=0, atol=1e-10)


# --- torus: negative Gaussian curvature on the inside -------------------------------------------


@pytest.fixture(scope="module")
def torus_errors() -> list[tuple[float, float, float]]:
    R0, r = 3.0, 1.0
    errors = []
    for m in (40, 80, 160):
        nodes, faces, v = structured_torus(R0, r, m, m // 2)
        c = SurfaceCurvature.from_arrays(nodes, faces)
        K = np.cos(v) / (r * (R0 + r * np.cos(v)))
        H = (R0 + 2.0 * r * np.cos(v)) / (2.0 * r * (R0 + r * np.cos(v)))
        errors.append(
            (
                float(np.abs(c.gaussian - K).max() * r**2),
                float(np.abs(c.mean - H).max() * r),
                float(np.abs(c.largest - 1.0 / r).max() * r),
            )
        )
    return errors


def test_torus_matches_analytic_curvatures(torus_errors: list[tuple[float, float, float]]) -> None:
    eK, eH, ekappa = torus_errors[-1]
    assert eK < 1e-3 and eH < 1e-3 and ekappa < 1e-3


def test_torus_curvature_converges_quadratically(torus_errors: list[tuple[float, float, float]]) -> None:
    for coarse, fine in zip(torus_errors, torus_errors[1:], strict=False):
        for a, b in zip(coarse, fine, strict=True):
            assert b < a / 3.0  # halving h: O(h^2) gives 4x


def test_torus_inner_half_has_negative_gaussian_curvature() -> None:
    nodes, faces, v = structured_torus(3.0, 1.0, 80, 40)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    inner, outer = np.cos(v) < -0.1, np.cos(v) > 0.1
    assert np.all(c.gaussian[inner] < 0.0) and np.all(c.gaussian[outer] > 0.0)
    # kappa = max(|k1|, |k2|) = 1/r on both halves, including where K < 0
    assert np.allclose(c.largest[inner], 1.0, atol=2e-3)


# --- box: flat faces, edges, corners ------------------------------------------------------------


@pytest.mark.parametrize("k", [4, 8, 16])
def test_cube_flat_faces_edges_and_corners(k: int) -> None:
    a = 20.0
    h = a / k
    nodes, faces = structured_cube(a, k)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    on_face = np.isclose(nodes, 0.0) | np.isclose(nodes, a)
    n_faces_touching = on_face.sum(axis=1)
    face, edge, corner = n_faces_touching == 1, n_faces_touching == 2, n_faces_touching == 3
    assert corner.sum() == 8 and edge.sum() == 12 * (k - 1)

    # Face nodes whose ring is flat: H = K = 0 to round-off
    not_flat = np.unique(faces[np.isin(faces, np.flatnonzero(~face)).any(axis=1)])
    flat = face.copy()
    flat[not_flat] = False
    assert flat.any() or k == 4
    assert np.abs(c.largest[flat]).max(initial=0.0) * h < 1e-10
    assert np.abs(c.gaussian[flat]).max(initial=0.0) * h**2 < 1e-10

    # Edge nodes: K = 0, kappa h = 2 sin(pi/4) = sqrt(2), so kappa grows like 1/h
    assert np.abs(c.gaussian[edge]).max() * h**2 < 1e-10
    assert np.allclose(c.largest[edge] * h, np.sqrt(2.0), rtol=1e-10)
    assert np.allclose(c.mean[edge] * c.area[edge], h * np.sin(np.pi / 4.0), rtol=1e-10)

    # Corners carry the angle defect pi/2; Gauss-Bonnet gives 4 pi in total
    assert np.allclose(c.gaussian[corner] * c.area[corner], np.pi / 2.0, rtol=1e-12)
    assert np.sum(c.gaussian * c.area) == pytest.approx(4.0 * np.pi, rel=1e-12)


# --- invariants ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "make", "chi"),
    [
        ("icosphere", lambda: icosphere(3, 7.0), 2),
        ("uv_sphere", lambda: uv_sphere(3.0, 40), 2),
        ("torus", lambda: structured_torus(3.0, 1.0, 30, 12)[:2], 0),
        ("cube", lambda: structured_cube(5.0, 5), 2),
    ],
)
def test_gauss_bonnet_and_mixed_areas_tile_the_surface(name: str, make, chi: int) -> None:
    nodes, faces = make()
    c = SurfaceCurvature.from_arrays(nodes, faces)
    assert np.sum(c.gaussian * c.area) == pytest.approx(2.0 * np.pi * chi, abs=1e-9)
    assert c.area.sum() == pytest.approx(triangle_areas(nodes, faces).sum(), rel=1e-12)
    assert np.all(c.area > 0.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mixed_areas_tile_a_surface_with_obtuse_triangles(seed: int) -> None:
    """Convex hull of random points on a sphere: many obtuse triangles, still sum A_i = area, A_i > 0."""
    points = np.random.default_rng(seed).standard_normal((400, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    faces = ConvexHull(points).simplices
    tri = points[faces]
    angles = []
    for c in range(3):
        u, w = tri[:, (c + 1) % 3] - tri[:, c], tri[:, (c + 2) % 3] - tri[:, c]
        angles.append(np.arccos(np.einsum("ij,ij->i", u, w) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1)))
    assert (np.max(angles, axis=0) > np.pi / 2.0).sum() > 50  # the test needs obtuse triangles
    c = SurfaceCurvature.from_arrays(points, faces)
    assert c.area.sum() == pytest.approx(triangle_areas(points, faces).sum(), rel=1e-12)
    assert np.all(c.area > 0.0)
    assert np.sum(c.gaussian * c.area) == pytest.approx(4.0 * np.pi, abs=1e-9)


@pytest.mark.parametrize(
    ("corners", "expected_fraction"),
    [
        (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, np.sqrt(3.0) / 2.0, 0.0]]), [1 / 3, 1 / 3, 1 / 3]),
        (np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.3, 0.0]]), [1 / 4, 1 / 4, 1 / 2]),  # obtuse at 2
        (np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), [1 / 2, 1 / 4, 1 / 4]),  # right angle at 0
    ],
    ids=["equilateral", "obtuse", "right"],
)
def test_mixed_area_of_one_triangle(corners: np.ndarray, expected_fraction: list[float]) -> None:
    """Meyer §3.3: Voronoi (1/3 each for equilateral); obtuse: 1/2 at the obtuse corner, 1/4 at the others;
    right angle: the Voronoi formula gives area/2 at the right corner (circumcentre on the hypotenuse)."""
    faces = np.array([[0, 1, 2]])
    c = SurfaceCurvature.from_arrays(corners, faces)
    area = triangle_areas(corners, faces)[0]
    assert np.allclose(c.area, area * np.array(expected_fraction), rtol=1e-12)
    # Every node is on an open edge
    assert np.all(c.mean == 0.0) and np.all(c.gaussian == 0.0) and np.all(c.largest == 0.0)


@pytest.mark.parametrize("scale", [1e-3, 0.5, 7.0, 1e3])
def test_curvature_scales_as_inverse_length(scale: float) -> None:
    nodes, faces, _ = structured_torus(3.0, 1.0, 40, 20)
    base = SurfaceCurvature.from_arrays(nodes, faces)
    scaled = SurfaceCurvature.from_arrays(scale * nodes, faces)
    assert np.allclose(scaled.mean * scale, base.mean, rtol=1e-9, atol=0)
    assert np.allclose(scaled.gaussian * scale**2, base.gaussian, rtol=1e-9, atol=1e-12)
    assert np.allclose(scaled.largest * scale, base.largest, rtol=1e-9, atol=0)
    assert np.allclose(scaled.area / scale**2, base.area, rtol=1e-9, atol=0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rigid_motion_relabelling_and_winding_leave_curvature_unchanged(seed: int) -> None:
    rng = np.random.default_rng(seed)
    nodes, faces, _ = structured_torus(3.0, 1.0, 40, 20)
    base = SurfaceCurvature.from_arrays(nodes, faces)

    moved = nodes @ Rotation.random(random_state=seed).as_matrix().T + rng.uniform(-50.0, 50.0, 3)
    perm = rng.permutation(len(nodes))  # new node i is old node perm[i]
    inverse = np.argsort(perm)
    new_faces = inverse[faces][rng.permutation(len(faces))][:, ::-1]  # relabel, reorder, flip winding
    c = SurfaceCurvature.from_arrays(moved[perm], new_faces)
    for got, want, scale in (
        (c.mean, base.mean, 1.0),
        (c.gaussian, base.gaussian, 1.0),
        (c.largest, base.largest, 1.0),
        (c.area, base.area, base.area.max()),
    ):
        assert np.allclose(got[inverse], want, rtol=0, atol=1e-9 * scale)


# --- open edges and unused nodes -----------------------------------------------------------------


def test_open_edge_nodes_get_zero_and_interior_stays_correct() -> None:
    """Upper half of a sphere: border nodes 0; interior nodes keep kappa = 1/R."""
    radius = 4.0
    nodes, faces = uv_sphere(radius, 60)
    keep = nodes[faces].mean(axis=1)[:, 2] > 0.3
    faces = faces[keep]
    c = SurfaceCurvature.from_arrays(nodes, faces)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    border = np.unique(unique[count == 1])
    assert len(border) > 20
    assert np.all(c.mean[border] == 0.0) and np.all(c.gaussian[border] == 0.0) and np.all(c.largest[border] == 0.0)
    interior = np.setdiff1d(np.unique(faces), border)
    assert np.all(c.area[border] > 0.0)
    assert np.median(c.largest[interior] * radius) == pytest.approx(1.0, abs=2e-3)


def test_flat_open_disk_has_zero_curvature() -> None:
    rng = np.random.default_rng(3)
    xy = rng.uniform(-1.0, 1.0, (300, 2))
    xy = xy[np.linalg.norm(xy, axis=1) < 1.0]
    poly = pv.PolyData(np.column_stack([xy, np.zeros(len(xy))])).delaunay_2d()
    nodes, faces = np.asarray(poly.points, dtype=np.float64), np.asarray(poly.regular_faces, dtype=np.int64)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    assert np.abs(c.mean).max() < 1e-9 and np.abs(c.gaussian).max() < 1e-9
    # kappa takes sqrt(H^2 - K): a round-off K ~ -1e-14 becomes kappa ~ 1e-7. Relative to the mesh
    # scale 1/h that is still negligible (kappa h << 2 pi / n for any n used in refinement)
    h = np.sqrt(np.median(triangle_areas(nodes, faces)))
    assert np.abs(c.largest).max() * h < 1e-6
    assert c.area.sum() == pytest.approx(triangle_areas(nodes, faces).sum(), rel=1e-12)


def test_unused_nodes_get_zero_area_and_curvature() -> None:
    nodes, faces = icosphere(2)
    nodes = np.vstack([nodes, [[5.0, 5.0, 5.0]]])
    c = SurfaceCurvature.from_arrays(nodes, faces)
    assert c.area[-1] == 0.0 and c.mean[-1] == 0.0 and c.gaussian[-1] == 0.0 and c.largest[-1] == 0.0
    assert np.all(np.isfinite(c.largest))


def test_largest_is_max_abs_principal_curvature() -> None:
    """kappa = |H| + sqrt(max(H^2 - K, 0)) from the stored H, K: consistency of the three arrays."""
    nodes, faces, _ = structured_torus(3.0, 1.0, 40, 20)
    c = SurfaceCurvature.from_arrays(nodes, faces)
    assert np.allclose(c.largest, np.abs(c.mean) + np.sqrt(np.maximum(c.mean**2 - c.gaussian, 0.0)), rtol=1e-14)
    assert np.all(c.mean >= 0.0)
