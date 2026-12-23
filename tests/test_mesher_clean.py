"""SurfaceCleaner, phases 2 and 3 (contract `.claude/memory/contracts/surface_cleaning.md` §5 targets 1-10, 12, §4).

Expected values come from the geometry of the test surfaces, not from runs of the cleaner:

- A flat triangle with circumradius rho whose corners lie on a sphere of radius R is at most
  s(rho) = R - sqrt(R^2 - rho^2) ~ rho^2 / (2R) inside the sphere (sagitta). An equilateral triangle of
  edge h has rho = h / sqrt(3), so s ~ h^2 / (6R). The remesher keeps edges in [4L/5, 4L/3]
  (Botsch & Kobbelt 2004), so the result lies within delta_L = (4L/3)^2 / (6R) inside the sphere on
  which its nodes lie.
- The input sphere itself is a polyhedron; its depth delta_in = R - min_f (distance of the plane of
  face f from the centre) is measured from its faces.
- A closed star-shaped polyhedron between the spheres of radius r_lo and R has a volume between
  (4/3) pi r_lo^3 and (4/3) pi R^3, so |V / V_sphere - 1| <= 1 - (r_lo / R)^3.
- Two closed surfaces within distance d of each other (everywhere, both directions) enclose volumes
  that differ by at most about A d, A the area of either.

Distances to the true sphere are radial: d(x, sphere) = | |x| - R |.
"""

from __future__ import annotations

import dataclasses
import hashlib
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import (
    CleaningResult,
    GmshMesher,
    SurfaceCleaner,
    SurfaceCleaningError,
    SurfaceCurvature,
    SurfaceParts,
    SurfaceReport,
    export_mesh,
)
from psierra.mesher.clean import _orient_outer_parts

RAW_LESION = Path("data/mrbraintumor1/scan/segmented/lesion.stl")
RAW_BRAIN = Path("data/mrbraintumor1/scan/segmented/brain.stl")  # the lesion is a nested outward part
R = 10.0  # sphere radius [mm]
L = 1.0  # target edge length [mm]
DELTA_L = (4.0 * L / 3.0) ** 2 / (6.0 * R)  # sagitta of the longest remeshed triangle [mm]


# --- helpers -------------------------------------------------------------------------------------


def make_surface(nodes: np.ndarray, faces: np.ndarray) -> SurfaceMesh:
    return SurfaceMesh(pv.PolyData.from_regular_faces(np.asarray(nodes, dtype=np.float64), np.asarray(faces)))


def signed_volume(nodes: np.ndarray, faces: np.ndarray) -> float:
    """V = (1/6) sum_f x0 . (x1 x x2), divergence theorem."""
    tri = nodes[faces]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def surface_area(nodes: np.ndarray, faces: np.ndarray) -> float:
    tri = nodes[faces]
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def unique_edges(faces: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)


def plane_depth(nodes: np.ndarray, faces: np.ndarray, radius: float) -> float:
    """radius - smallest distance of a face plane from the origin: how far the polyhedron dips inside."""
    tri = nodes[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return float(radius - np.abs(np.einsum("ij,ij->i", normal, tri[:, 0])).min())


def point_triangle_distance(points: np.ndarray, nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    Exact unsigned distance from each point to the union of triangles, by brute force: the smaller of
    the distance to the plane (if the projection falls inside the triangle) and the distances to the
    three edge segments. Independent of VTK.
    """
    a, b, c = (nodes[faces[:, k]] for k in range(3))  # (F, 3)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    result = np.empty(len(points))
    for start in range(0, len(points), 256):
        p = points[start : start + 256, None, :]  # (P, 1, 3)
        h = np.einsum("pfi,fi->pf", p - a, n)  # signed height above the plane
        q = p - h[..., None] * n  # projection
        inside = (
            (np.einsum("pfi,fi->pf", np.cross(b - a, q - a), n) >= 0.0)
            & (np.einsum("pfi,fi->pf", np.cross(c - b, q - b), n) >= 0.0)
            & (np.einsum("pfi,fi->pf", np.cross(a - c, q - c), n) >= 0.0)
        )
        d = np.where(inside, np.abs(h), np.inf)
        for u, v in ((a, b), (b, c), (c, a)):
            e = v - u
            t = np.clip(np.einsum("pfi,fi->pf", p - u, e) / np.einsum("fi,fi->f", e, e), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(p - (u + t[..., None] * e), axis=2))
        result[start : start + 256] = d.min(axis=1)
    return result


def surface_hash(surface: SurfaceMesh) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(surface.nodes, dtype=np.float64).tobytes()
        + np.ascontiguousarray(surface.elements, dtype=np.int64).tobytes()
    ).hexdigest()


def assert_clean_and_closed(result: CleaningResult, embedded_regions: bool = False) -> None:
    """The result is what GmshMesher needs, independently re-checked."""
    assert isinstance(result, CleaningResult)
    assert result.rescue is None
    report = SurfaceReport.from_surface(result.surface, embedded_regions=embedded_regions)
    assert report.passed, report.issues
    assert result.report.passed
    assert result.distance_median <= result.distance_p99 <= result.distance_max


def make_sphere(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Outward sphere of radius R in a random orientation, every node on the sphere, edges <= 1.2 mm."""
    mesh = pv.Sphere(radius=R, theta_resolution=60, phi_resolution=60).clean()
    nodes = np.asarray(mesh.points, dtype=np.float64) @ Rotation.random(random_state=seed).as_matrix().T
    nodes *= R / np.linalg.norm(nodes, axis=1, keepdims=True)  # exactly on the sphere
    faces = np.asarray(mesh.regular_faces, dtype=np.int64)
    assert signed_volume(nodes, faces) > 0.0
    return nodes, faces


@pytest.fixture(scope="module")
def sphere() -> tuple[np.ndarray, np.ndarray]:
    return make_sphere(7)


def centroids_near(nodes: np.ndarray, faces: np.ndarray, point: np.ndarray, radius: float) -> np.ndarray:
    return np.linalg.norm(nodes[faces].mean(axis=1) - point, axis=1) < radius


# Damage sites, far apart on the sphere so that the damages do not interact
SITE = {
    "hole": np.array([R, 0.0, 0.0]),
    "duplicates": np.array([0.0, R, 0.0]),
    "t_vertices": np.array([-R, 0.0, 0.0]),
    "spike": np.array([0.0, -R, 0.0]),
    "sheet": np.array([0.0, 0.0, R]),
}
HOLE_RADIUS = 2.0  # faces with centroid closer than this to the site are removed [mm]
SPIKE_HEIGHT = 3.0  # [mm]
SHEET_OUT, SHEET_IN = 1.5, 2.0  # how far the crossing sheet sticks out of / into the sphere [mm]


def add_hole(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A round hole of radius ~2 mm (about 20 boundary edges, below max_hole_edges = 100)."""
    return nodes, faces[~centroids_near(nodes, faces, SITE["hole"], HOLE_RADIUS)]


def add_duplicates(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle within 2 mm stored twice, the copy with rotated corner order."""
    copies = faces[centroids_near(nodes, faces, SITE["duplicates"], 2.0)][:, [1, 2, 0]]
    return nodes, np.vstack([faces, copies])


def add_t_vertices(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Five triangles (a, b, c) split into (a, m, c), (m, b, c) at the midpoint m of a-b, while the
    neighbour across a-b is left alone: m is a T-vertex, a-m, m-b, a-b are open edges.
    """
    chosen = np.flatnonzero(centroids_near(nodes, faces, SITE["t_vertices"], 3.0))[::7][:5]
    new_nodes, new_faces = [nodes], []
    for i, (a, b, c) in enumerate(faces[chosen]):
        m = len(nodes) + i
        new_nodes.append(0.5 * (nodes[a] + nodes[b])[None])
        new_faces += [[a, m, c], [m, b, c]]
    keep = np.ones(len(faces), dtype=bool)
    keep[chosen] = False
    return np.vstack(new_nodes), np.vstack([faces[keep], new_faces])


def add_spike(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The node nearest the site moved radially outward by SPIKE_HEIGHT = 3 L."""
    nodes = nodes.copy()
    i = np.argmin(np.linalg.norm(nodes - SITE["spike"], axis=1))
    nodes[i] *= (R + SPIKE_HEIGHT) / np.linalg.norm(nodes[i])
    return nodes, faces


def add_crossing_sheet(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    A two-triangle flap hinged on an edge a-b of the sphere (a non-manifold edge with three faces):
    (a, b, P) with P 1.5 mm outside, and (b, Q, P) with Q 2 mm inside, so that the second triangle
    crosses the sphere wall about 2 mm from the hinge. It is part of the same connected component.
    """
    i = np.argmin(np.linalg.norm(nodes[faces].mean(axis=1) - SITE["sheet"], axis=1))
    a, b, _ = faces[i]
    mid = 0.5 * (nodes[a] + nodes[b])
    normal = mid / np.linalg.norm(mid)
    tangent = np.cross(normal, nodes[b] - nodes[a])
    tangent /= np.linalg.norm(tangent)
    P = mid + SHEET_OUT * normal + 1.5 * tangent
    Q = mid - SHEET_IN * normal + 3.0 * tangent
    k = len(nodes)
    return np.vstack([nodes, P, Q]), np.vstack([faces, [[a, b, k], [b, k + 1, k]]])


def unmerge_nodes(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Triangle soup: every corner its own node, offset randomly by ~1e-4 L (<< merge distance 0.01 L,
    and << the smallest input edge 0.05 mm), as in a badly exported STL.
    """
    soup = nodes[faces].reshape(-1, 3) + 1e-4 * L * np.random.default_rng(0).standard_normal((3 * len(faces), 3))
    return soup, np.arange(3 * len(faces)).reshape(-1, 3)


DAMAGES = {
    "hole": [add_hole],
    "duplicates": [add_duplicates],
    "unmerged_nodes": [unmerge_nodes],
    "t_vertices": [add_t_vertices],
    "spike": [add_spike],
    "crossing_sheet": [add_crossing_sheet],
    "combined": [add_hole, add_duplicates, add_t_vertices, add_spike, add_crossing_sheet, unmerge_nodes],
}


# --- §5.1 clean input stays correct --------------------------------------------------------------


@pytest.mark.parametrize("winding", [1, -1], ids=["outward", "inward"])
def test_clean_sphere_keeps_radius_volume_and_edge_length(sphere: tuple[np.ndarray, np.ndarray], winding: int) -> None:
    nodes, faces = sphere
    faces = faces[:, ::winding]
    delta_in = plane_depth(nodes, faces, R)

    result = SurfaceCleaner(edge_length=L).clean(make_surface(nodes, faces))

    assert_clean_and_closed(result)
    assert result.n_repairs == 0
    x, f = result.surface.nodes, result.surface.elements
    # Nodes are projected onto the input polyhedron, which lies in [R - delta_in, R]
    r = np.linalg.norm(x, axis=1)
    assert r.max() <= R + 1e-9
    assert r.min() >= R - delta_in - 1e-9
    # The result's faces dip at most delta_L below its nodes
    assert plane_depth(x, f, R) <= delta_in + DELTA_L
    # Outward, whatever the input winding, and the enclosed volume within the sagitta bound
    V_sphere = 4.0 / 3.0 * np.pi * R**3
    V_in, V_out = abs(signed_volume(nodes, faces)), signed_volume(x, f)
    assert V_out > 0.0
    bound = 1.0 - ((R - delta_in - DELTA_L) / R) ** 3
    assert abs(V_out / V_sphere - 1.0) <= bound
    assert result.volume_change == pytest.approx((V_out - V_in) / V_in, rel=1e-9, abs=1e-12)
    assert abs(result.volume_change) <= bound
    # Median edge within 10 % of L (contract §5.1)
    e = unique_edges(f)
    assert np.median(np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)) == pytest.approx(L, rel=0.1)
    # Both surfaces lie in the shell [R - delta_in - delta_L, R], so they are that close to each other
    assert result.distance_max <= delta_in + DELTA_L


def test_inward_sphere_gives_the_same_surface_as_the_outward_one(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    outward = SurfaceCleaner(L).clean(make_surface(nodes, faces))
    inward = SurfaceCleaner(L).clean(make_surface(nodes, faces[:, ::-1]))
    assert signed_volume(inward.surface.nodes, inward.surface.elements) > 0.0
    assert inward.volume_change == pytest.approx(outward.volume_change, abs=0.005)


# --- §5.2 known damage ---------------------------------------------------------------------------


@pytest.mark.parametrize("damage", list(DAMAGES), ids=list(DAMAGES))
def test_damaged_sphere_is_repaired_close_to_the_undamaged_one(
    sphere: tuple[np.ndarray, np.ndarray], damage: str
) -> None:
    """
    Bound on the radial distance of the result from the true sphere:
    - away from the damage (> 5 mm, i.e. beyond the damage plus a few rings of L) the cleaning is
      local, so the clean-sphere bound delta_in + delta_L holds there;
    - near the damage the result may not be farther from the sphere than the damaged input is
      (the remesher projects onto the input), plus the sagitta of a flat hole fill of radius a,
      a^2 / (2R), plus delta_L.
    The volume must still match the sphere: the damage sites are small.
    """
    nodes, faces = sphere
    delta_in = plane_depth(nodes, faces, R)
    damaged_nodes, damaged_faces = nodes, faces
    for apply in DAMAGES[damage]:
        damaged_nodes, damaged_faces = apply(damaged_nodes, damaged_faces)
    assert not SurfaceReport.from_surface(make_surface(damaged_nodes, damaged_faces)).is_closed or damage == "spike"
    used = np.unique(damaged_faces)
    input_excursion = np.abs(np.linalg.norm(damaged_nodes[used], axis=1) - R).max()
    hole_sagitta = (HOLE_RADIUS + 4.0 / 3.0 * L) ** 2 / (2.0 * R)

    result = SurfaceCleaner(L).clean(make_surface(damaged_nodes, damaged_faces))

    assert_clean_and_closed(result)
    x, f = result.surface.nodes, result.surface.elements
    radial = np.abs(np.linalg.norm(x, axis=1) - R)
    sites = np.array([SITE[k] for k in SITE])
    far = np.linalg.norm(x[:, None, :] - sites[None], axis=2).min(axis=1) > 5.0
    assert radial[far].max() <= delta_in + DELTA_L
    assert radial.max() <= max(input_excursion, hole_sagitta) + DELTA_L
    # One closed outward part with the volume of the sphere, up to the small damaged caps
    parts = SurfaceParts.from_arrays(x, f)
    assert len(parts.volume) == 1 and parts.volume[0] > 0.0
    V_sphere = 4.0 / 3.0 * np.pi * R**3
    # Each site that can move the surface (hole, spike, sheet) changes the volume by at most a cylinder
    # of radius 3.5 mm (damage plus a ring of 4L/3) and height 3 mm (the largest excursion)
    n_sites = sum(apply in DAMAGES[damage] for apply in (add_hole, add_spike, add_crossing_sheet))
    cap = n_sites * np.pi * 3.5**2 * SPIKE_HEIGHT / V_sphere
    assert abs(parts.volume[0] / V_sphere - 1.0) <= 1.0 - ((R - delta_in - DELTA_L) / R) ** 3 + cap


@pytest.mark.parametrize("seed", [7, 1, 3])
def test_max_hole_edges_is_inclusive(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Contract §2: `max_hole_edges` ... larger holes stay open. A hole of exactly k edges closes with
    max_hole_edges = k; with k - 1 it stays open and the cleaner raises at once, without local repair
    (repair would only enlarge the hole), naming the hole size and the limit.
    """
    nodes, faces = add_hole(*make_sphere(seed))
    k = len(SurfaceReport.from_surface(make_surface(nodes, faces)).open_edges)
    assert len(np.unique(SurfaceReport.from_surface(make_surface(nodes, faces)).open_edges)) == k  # one simple loop

    result = SurfaceCleaner(L, max_hole_edges=k).clean(make_surface(nodes, faces))
    assert_clean_and_closed(result)
    assert result.n_repairs == 0

    repairs: list[int] = []
    original = SurfaceCleaner._delete_with_ring
    monkeypatch.setattr(
        SurfaceCleaner, "_delete_with_ring", lambda self, *args: repairs.append(1) or original(self, *args)
    )
    with pytest.raises(
        SurfaceCleaningError, match=rf"hole with (\d+) edges, more than max_hole_edges={k - 1}"
    ) as caught:
        SurfaceCleaner(L, max_hole_edges=k - 1).clean(make_surface(nodes, faces))
    assert repairs == []  # raised before any local repair
    assert len(caught.value.report.open_edges) > k - 1


# --- §5.3 failure is reported --------------------------------------------------------------------


def test_hole_larger_than_max_hole_edges_raises_with_the_last_surface(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = add_hole(*sphere)
    k = len(SurfaceReport.from_surface(make_surface(nodes, faces)).open_edges)
    assert 10 < k < 100

    with pytest.raises(
        SurfaceCleaningError, match=rf"hole with \d+ edges, more than max_hole_edges={k // 2}\b"
    ) as caught:
        SurfaceCleaner(L, max_hole_edges=k // 2).clean(make_surface(nodes, faces))
    assert "open edge" in str(caught.value)

    error = caught.value
    assert isinstance(error, ValueError)
    assert isinstance(error.surface, SurfaceMesh) and isinstance(error.report, SurfaceReport)
    assert not error.report.passed and len(error.report.open_edges) > 0
    # The attached report describes the attached surface
    again = SurfaceReport.from_surface(error.surface)
    assert np.array_equal(np.sort(again.open_edges, axis=1), np.sort(error.report.open_edges, axis=1))
    # The hole is refused before remeshing: the attached surface is the cleaned input with its k-edge hole
    assert len(error.report.open_edges) == k
    assert np.abs(np.linalg.norm(error.surface.nodes, axis=1) - R).max() <= plane_depth(*sphere, R) + DELTA_L


def test_max_repairs_zero_raises_instead_of_repairing() -> None:
    """The crossing sheet needs a local repair: its crossing triangles survive the cleaning filters."""
    nodes, faces = add_crossing_sheet(*make_sphere(1))
    assert SurfaceCleaner(L).clean(make_surface(nodes, faces)).n_repairs >= 1  # precondition
    with pytest.raises(SurfaceCleaningError, match="after 0 local repair") as caught:
        SurfaceCleaner(L, max_repairs=0).clean(make_surface(nodes, faces))
    assert not caught.value.report.passed


@pytest.mark.parametrize("seed", [1, 2, 3, 7])
def test_crossing_sheet_is_repaired_in_any_orientation(seed: int) -> None:
    """The same damage on the same sphere, only rotated: the outcome must not depend on the orientation."""
    nodes, faces = make_sphere(seed)
    result = SurfaceCleaner(L).clean(make_surface(*add_crossing_sheet(nodes, faces)))
    assert_clean_and_closed(result)
    assert np.abs(np.linalg.norm(result.surface.nodes, axis=1) - R).max() <= SHEET_IN + DELTA_L
    assert result.n_repairs >= 1  # the flap is removed by local repair, not by the cleaning filters


@pytest.mark.parametrize("embedded_regions", [False, True])
def test_unrepairable_faults_other_than_holes_do_not_blame_max_hole_edges(
    sphere: tuple[np.ndarray, np.ndarray], embedded_regions: bool
) -> None:
    """
    A cavity (inward, radius 7) holding another inward sphere (radius 4): the inner one has normals
    pointing into the solid. The surface is closed and nothing intersects, so local repair has no
    triangle to delete; nested parts keep their winding (the geometry cannot tell what was meant).
    """
    nodes, faces = sphere
    surface = make_surface(
        np.vstack([nodes, 0.7 * nodes, 0.4 * nodes]),
        np.vstack([faces, faces[:, ::-1] + len(nodes), faces[:, ::-1] + 2 * len(nodes)]),
    )
    with pytest.raises(SurfaceCleaningError, match="Local repair cannot fix the remaining faults") as caught:
        SurfaceCleaner(L, embedded_regions=embedded_regions).clean(surface)
    assert "max_hole_edges" not in str(caught.value)
    assert "normals pointing into the solid" in str(caught.value)
    assert caught.value.report.is_closed and len(caught.value.report.inward_triangles) > 0


# --- §5.4, §5.5 repeatable, no state between calls -----------------------------------------------

SUBPROCESS_SCRIPT = """
import hashlib, sys, warnings
warnings.simplefilter("ignore")
import numpy as np
from psierra.mesher import SurfaceCleaner
if sys.argv[2] == "after_other_options":
    SurfaceCleaner(1.5, feature_angle=30.0, max_hole_edges=10, max_repairs=1).clean(sys.argv[1])
s = SurfaceCleaner(2.0).clean(sys.argv[1]).surface
print(hashlib.sha256(np.ascontiguousarray(s.nodes, dtype=np.float64).tobytes()
      + np.ascontiguousarray(s.elements, dtype=np.int64).tobytes()).hexdigest())
"""


@pytest.fixture(scope="module")
def process_hashes() -> dict[str, list[str]]:
    """Hashes of SurfaceCleaner(2).clean(raw lesion) in fresh processes, plain and after another run."""
    runs = {
        mode: [
            subprocess.Popen(
                [sys.executable, "-c", SUBPROCESS_SCRIPT, str(RAW_LESION), mode], stdout=subprocess.PIPE, text=True
            )
            for _ in range(2 if mode == "plain" else 1)
        ]
        for mode in ("plain", "after_other_options")
    }
    hashes = {}
    for mode, processes in runs.items():
        hashes[mode] = []
        for process in processes:
            out, _ = process.communicate(timeout=120)
            assert process.returncode == 0
            hashes[mode].append(out.strip())
    return hashes


def test_same_surface_in_repeated_runs_and_new_processes(process_hashes: dict[str, list[str]]) -> None:
    first, second = SurfaceCleaner(2.0).clean(RAW_LESION), SurfaceCleaner(2.0).clean(RAW_LESION)
    assert np.array_equal(first.surface.nodes, second.surface.nodes)
    assert np.array_equal(first.surface.elements, second.surface.elements)
    plain = process_hashes["plain"]
    assert len(plain[0]) == 64 and plain[0] == plain[1]
    assert surface_hash(first.surface) == plain[0]


def test_other_options_before_leave_no_state(process_hashes: dict[str, list[str]]) -> None:
    # The earlier run must actually differ, else the comparison proves nothing
    other = SurfaceCleaner(1.5, feature_angle=30.0, max_hole_edges=10, max_repairs=1).clean(RAW_LESION)
    plain = SurfaceCleaner(2.0).clean(RAW_LESION)
    assert other.surface.n_nodes != plain.surface.n_nodes
    assert process_hashes["after_other_options"][0] == process_hashes["plain"][0]
    assert surface_hash(plain.surface) == process_hashes["plain"][0]  # this process has run other options too


# --- §5.6 nested parts ---------------------------------------------------------------------------

NEST_SCALES = {"outer": (1.0, 1), "region": (0.6, 1), "cavity": (0.3, -1)}  # scale, winding


def nest(sphere: tuple[np.ndarray, np.ndarray], order: list[str]) -> SurfaceMesh:
    nodes, faces = sphere
    all_nodes = np.vstack([NEST_SCALES[name][0] * nodes for name in order])
    all_faces = np.vstack([faces[:, :: NEST_SCALES[name][1]] + k * len(nodes) for k, name in enumerate(order)])
    return make_surface(all_nodes, all_faces)


def compute_region_volumes(vmesh: VolumetricMesh) -> np.ndarray:
    return np.bincount(vmesh["Region"], weights=vmesh.volumes)


@pytest.mark.parametrize(
    "order", [["outer", "region", "cavity"], ["cavity", "outer", "region"]], ids=["io", "permuted"]
)
def test_nested_spheres_keep_count_winding_order_and_regions(
    sphere: tuple[np.ndarray, np.ndarray], order: list[str]
) -> None:
    result = SurfaceCleaner(L, embedded_regions=True).clean(nest(sphere, order))

    assert_clean_and_closed(result, embedded_regions=True)
    x, f = result.surface.nodes, result.surface.elements
    parts = SurfaceParts.from_arrays(x, f)
    assert len(parts.volume) == 3
    # Parts in input order, with the input winding and the sphere volume within the sagitta bound
    delta_in = plane_depth(*sphere, R)
    for k, name in enumerate(order):
        scale, winding = NEST_SCALES[name]
        r = scale * R
        expected = winding * 4.0 / 3.0 * np.pi * r**3
        bound = 1.0 - (1.0 - (scale * delta_in + (4.0 * L / 3.0) ** 2 / (6.0 * r)) / r) ** 3
        assert np.sign(parts.volume[k]) == winding, name
        assert abs(parts.volume[k] / expected - 1.0) <= bound, name
    # Each part's nodes come before the next part's nodes (faces and nodes ordered by input part)
    first_node = [f[parts.label == k].min() for k in range(3)]
    assert first_node == sorted(first_node)

    vmesh = GmshMesher(embedded_regions=True).generate(result.surface)
    V = {name: abs(parts.volume[order.index(name)]) for name in order}
    assert compute_region_volumes(vmesh) == pytest.approx(
        [V["outer"] - V["region"], V["region"] - V["cavity"]], rel=1e-9
    )
    x = vmesh.nodes[vmesh.elements]
    assert np.all(np.linalg.det(x[:, 1:] - x[:, :1]) > 0.0)


def test_nested_parts_need_embedded_regions(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    with pytest.raises(SurfaceCleaningError, match="embedded_regions=True") as caught:
        SurfaceCleaner(L).clean(nest(sphere, ["outer", "region"]))
    assert len(caught.value.report.nested_triangles) > 0
    # An inward cavity alone is not an embedded region and needs no option
    assert_clean_and_closed(SurfaceCleaner(L).clean(nest(sphere, ["outer", "cavity"])))


# --- §5.8 scale ----------------------------------------------------------------------------------


def test_scaling_input_and_edge_length_scales_the_result() -> None:
    """
    Every length in the cleaner derives from L, so x -> 1000 x, L -> 1000 L must give 1000 times the
    same surface. Coordinates are compared to 1e-4 L, a hundredth of the merge distance; the
    topology must be identical.
    """
    surface = SurfaceMesh(RAW_LESION)
    big = make_surface(1000.0 * surface.nodes, surface.elements)

    small_result = SurfaceCleaner(2.0).clean(surface)
    big_result = SurfaceCleaner(2000.0).clean(big)

    assert big_result.n_repairs == small_result.n_repairs
    assert np.array_equal(big_result.surface.elements, small_result.surface.elements)
    assert np.abs(big_result.surface.nodes / 1000.0 - small_result.surface.nodes).max() <= 1e-4 * 2.0
    for name in ("distance_median", "distance_p99", "distance_max"):
        assert getattr(big_result, name) == pytest.approx(1000.0 * getattr(small_result, name), rel=1e-3, abs=1e-4)
    assert big_result.volume_change == pytest.approx(small_result.volume_change, abs=1e-6)


# --- §5.9 distances ------------------------------------------------------------------------------


def test_distances_agree_with_an_independent_computation(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Input: the sphere with an inward fin of depth 5 mm hinged on one edge. The fin tip Q is an input
    node 5 mm inside the sphere; after cleaning it is about 5 mm from the result (less any dent near
    the hinge), so distance_max is set by the input -> result direction. Every field is compared with
    an exact brute-force point-triangle distance over both node sets.
    """
    nodes, faces = sphere
    a, b, _ = faces[0]
    mid = 0.5 * (nodes[a] + nodes[b])
    depth = 5.0
    Q = mid * (1.0 - depth / np.linalg.norm(mid))
    fin_nodes, fin_faces = np.vstack([nodes, Q]), np.vstack([faces, [[a, b, len(nodes)]]])

    result = SurfaceCleaner(L).clean(make_surface(fin_nodes, fin_faces))

    x, f = result.surface.nodes, result.surface.elements
    d = np.concatenate(
        [
            point_triangle_distance(fin_nodes[np.unique(fin_faces)], x, f),
            point_triangle_distance(x, fin_nodes, fin_faces),
        ]
    )
    assert result.distance_median == pytest.approx(np.median(d), rel=1e-6, abs=1e-9)
    assert result.distance_p99 == pytest.approx(np.percentile(d, 99.0), rel=1e-6, abs=1e-9)
    assert result.distance_max == pytest.approx(d.max(), rel=1e-6, abs=1e-9)
    # Known offset: Q lies (depth - local dent) from the result, and the dent is bounded by the radial range
    r_min = np.linalg.norm(x, axis=1).min()
    assert result.distance_max >= depth - (R - r_min) - DELTA_L
    assert result.distance_max <= depth + 1e-9


def test_hole_fill_distance_is_the_hole_radius(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Result -> input direction: a node of the fill near the axis of the hole is about the rim radius a
    from the input, because the input has no triangle there. With remeshed edges <= 4L/3 some node
    lies within (4L/3)/sqrt(3) of the axis, so distance_max >= a_min - (4L/3)/sqrt(3); no point of a
    fill spanning the rim is farther than a_max plus the cap sagitta from the rim.
    """
    nodes, faces = add_hole(*sphere)
    rim = np.unique(SurfaceReport.from_surface(make_surface(nodes, faces)).open_edges)
    axis = SITE["hole"] / R
    rim_radius = np.linalg.norm(np.cross(nodes[rim], axis), axis=1)  # distance from the hole axis

    result = SurfaceCleaner(L).clean(make_surface(nodes, faces))

    assert result.volume_change is None  # the input was not closed
    assert result.distance_max >= rim_radius.min() - 4.0 / 3.0 * L / np.sqrt(3.0)
    assert result.distance_max <= rim_radius.max() + rim_radius.max() ** 2 / (2.0 * R) + DELTA_L
    # Away from the hole both surfaces coincide to the sagitta: the median is small
    assert result.distance_median <= plane_depth(*sphere, R) + DELTA_L


# --- §4 errors and warnings ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"edge_length": 0.0},
        {"edge_length": -1.0},
        {"edge_length": np.inf},
        {"edge_length": np.nan},
        {"edge_length": True},
        {"edge_length": 1.0, "feature_angle": 0.0},
        {"edge_length": 1.0, "feature_angle": 180.0},
        {"edge_length": 1.0, "feature_angle": -30.0},
        {"edge_length": 1.0, "feature_angle": np.nan},
        {"edge_length": 1.0, "max_hole_edges": 0},
        {"edge_length": 1.0, "max_hole_edges": -5},
        {"edge_length": 1.0, "max_hole_edges": 2.5},
        {"edge_length": 1.0, "max_hole_edges": True},
        {"edge_length": 1.0, "max_repairs": -1},
        {"edge_length": 1.0, "max_repairs": 1.5},
        {"edge_length": 1.0, "max_repairs": True},
    ],
)
def test_invalid_parameters_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SurfaceCleaner(**kwargs)


def test_valid_boundary_parameters_are_accepted() -> None:
    SurfaceCleaner(1e-6, feature_angle=1e-3, max_hole_edges=3, max_repairs=0)
    SurfaceCleaner(1.0, feature_angle=179.9, max_hole_edges=np.int64(50), max_repairs=np.int32(2))


def test_volume_mesh_is_rejected(tmp_path: Path, sphere: tuple[np.ndarray, np.ndarray]) -> None:
    vmesh = GmshMesher(optimize_netgen=False).generate(make_surface(*sphere))
    for source in (vmesh, export_mesh(vmesh, tmp_path / "volume.vtu")):
        with pytest.raises(TypeError):
            SurfaceCleaner(L).clean(source)  # type: ignore[arg-type]


def test_large_volume_change_warns(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    L = 6 mm on a sphere of R = 10 mm: the remeshed polyhedron has a few dozen nodes, its faces dip
    about (4L/3)^2/(6R) ~ 1 mm inside, i.e. a volume loss of order 3 * 1/10 = 30 %, well above 10 %.
    """
    nodes, faces = sphere
    with pytest.warns(UserWarning, match=r"The volume changed during cleaning \(enclosed volume -\d"):
        result = SurfaceCleaner(6.0).clean(make_surface(nodes, faces))
    V_in = signed_volume(nodes, faces)
    V_out = signed_volume(result.surface.nodes, result.surface.elements)
    assert result.volume_change == pytest.approx((V_out - V_in) / V_in, rel=1e-9)
    assert result.volume_change < -0.1


def tiny_sphere_beside(sphere: tuple[np.ndarray, np.ndarray], radius: float, first: bool) -> SurfaceMesh:
    """The sphere and a separate sphere of `radius` 20 mm beyond it, the small one first or second."""
    nodes, faces = sphere
    tiny = pv.Sphere(radius=radius, theta_resolution=12, phi_resolution=12).clean()
    tiny_nodes = np.asarray(tiny.points, dtype=np.float64) + [3.0 * R, 0.0, 0.0]
    tiny_faces = np.asarray(tiny.regular_faces, dtype=np.int64)
    if first:
        return make_surface(np.vstack([tiny_nodes, nodes]), np.vstack([tiny_faces, faces + len(tiny_nodes)]))
    return make_surface(np.vstack([nodes, tiny_nodes]), np.vstack([faces, tiny_faces + len(nodes)]))


@pytest.mark.parametrize("first", [False, True], ids=["small_second", "small_first"])
def test_volume_lost_by_one_part_warns(sphere: tuple[np.ndarray, np.ndarray], first: bool) -> None:
    """
    A sphere of radius 0.3 L cannot be represented with edges of length L: an inscribed polyhedron with
    edges >= 4L/5 > its diameter-scale has a few nodes only, so most of its volume is lost. The total
    volume hardly changes (the small part is 1/37000 of it), so only the per-part check can warn,
    and it must name the part by its input position.
    """
    surface = tiny_sphere_beside(sphere, 0.3 * L, first)
    small, big = (0, 1) if first else (1, 0)
    with pytest.warns(UserWarning, match=rf"The volume changed during cleaning \(part {small} [-+]\d") as caught:
        result = SurfaceCleaner(L).clean(surface)
    assert abs(result.volume_change) < 0.1
    messages = [str(w.message) for w in caught if "volume changed" in str(w.message)]
    assert len(messages) == 1 and f"part {big}" not in messages[0] and "enclosed volume" not in messages[0]
    parts = SurfaceParts.from_arrays(result.surface.nodes, result.surface.elements)
    V_small = 4.0 / 3.0 * np.pi * (0.3 * L) ** 3
    assert abs(parts.volume[small]) < 0.9 * V_small  # independent confirmation that > 10 % was lost


def test_part_volume_checks_do_not_warn_for_well_resolved_parts(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """Nested spheres of radius 10, 6, 3 at L = 1: each part changes by well under 10 % (sagitta bound)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        SurfaceCleaner(L, embedded_regions=True).clean(nest(sphere, ["outer", "region", "cavity"]))


def test_small_volume_change_does_not_warn(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        SurfaceCleaner(L).clean(make_surface(*sphere))


def test_vanishing_part_raises(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """A separate sphere of radius 0.05 L cannot be remeshed at L; its loss must not pass silently."""
    nodes, faces = sphere
    tiny = pv.Sphere(radius=0.05 * L, theta_resolution=12, phi_resolution=12).clean()
    tiny_nodes = np.asarray(tiny.points, dtype=np.float64) + [3.0 * R, 0.0, 0.0]
    surface = make_surface(
        np.vstack([nodes, tiny_nodes]), np.vstack([faces, np.asarray(tiny.regular_faces) + len(nodes)])
    )
    with pytest.raises(SurfaceCleaningError, match="disappeared, merged or split") as caught:
        SurfaceCleaner(L).clean(surface)
    assert isinstance(caught.value.surface, SurfaceMesh)


# --- §5.12 patient surfaces ----------------------------------------------------------------------


def assert_positive_tets(vmesh: VolumetricMesh) -> None:
    x = vmesh.nodes[vmesh.elements]
    assert np.all(np.linalg.det(x[:, 1:4] - x[:, :1]) > 0.0)


def test_raw_lesion_to_tetrahedra() -> None:
    edge = 2.0
    surface = SurfaceMesh(RAW_LESION)
    result = SurfaceCleaner(edge).clean(RAW_LESION)
    assert_clean_and_closed(result)
    # Remeshing may move the surface at most 0.25 L from the cleaned input (maxsurfdist)
    assert result.distance_p99 <= 0.25 * edge
    x, f = result.surface.nodes, result.surface.elements
    V_in = abs(signed_volume(surface.nodes, surface.elements))
    assert abs(signed_volume(x, f) - V_in) <= surface_area(x, f) * result.distance_max

    vmesh = GmshMesher().generate(result.surface)
    assert_positive_tets(vmesh)
    assert vmesh.volume == pytest.approx(signed_volume(x, f), rel=1e-9)


@pytest.fixture(scope="module")
def raw_brain_result() -> CleaningResult:
    return SurfaceCleaner(3.5, embedded_regions=True, feature_angle=30.0).clean(str(RAW_BRAIN))


def test_raw_brain_with_tumor_to_two_regions(raw_brain_result: CleaningResult) -> None:
    edge = 3.5
    result = raw_brain_result
    assert_clean_and_closed(result, embedded_regions=True)
    assert result.distance_p99 <= 0.25 * edge
    raw = SurfaceMesh(RAW_BRAIN)
    X, inverse = np.unique(raw.nodes, axis=0, return_inverse=True)
    raw_parts = SurfaceParts.from_arrays(X, inverse.ravel()[raw.elements])
    x, f = result.surface.nodes, result.surface.elements
    parts = SurfaceParts.from_arrays(x, f)
    assert len(parts.volume) == len(raw_parts.volume) == 2
    assert np.all(parts.volume > 0.0)  # tumor and brain both outward, as in the input
    # Same order as the input, each volume within area * distance_max of the input part
    for k in range(2):
        area = surface_area(x, f[parts.label == k])
        assert abs(parts.volume[k] - raw_parts.volume[k]) <= area * result.distance_max

    vmesh = GmshMesher(embedded_regions=True).generate(result.surface)
    assert_positive_tets(vmesh)
    tumor = int(np.argmin(parts.volume))
    brain = 1 - tumor
    assert compute_region_volumes(vmesh) == pytest.approx(
        [parts.volume[brain] - parts.volume[tumor], parts.volume[tumor]], rel=1e-9
    )


# =================================================================================================
# Phase 3: refinement from curvature (§1.1, §5.7) and rescue (§1.2, §5.10)
#
# Expected values:
# - Refinement selects triangles with a node where kappa L > 2 pi / n, kappa the largest principal
#   curvature (contract §1.1): 1/R on a sphere and on a cylinder (where H = 1/(2R) is half of it),
#   0 on flat faces, and ~ sqrt(2)/h on a 90-degree edge discretised with spacing h
#   (tests/test_mesher_curvature.py). The discrete kappa of a remeshed surface is noisy (+- ~10 %),
#   so n is chosen with a margin of at least ~30 % on each side of the threshold.
# - The remesher keeps edges in [4/5, 4/3] of its target (Botsch & Kobbelt 2004); median edge
#   lengths of plain runs are ~1.03-1.07 x the target, so "reaches about L_r" is |median/L_r - 1| <= 0.15.
# - Alpha wrapping with offset d = 0.05 L (contract §2) puts the wrap on the offset surface of the
#   input: a node of the wrap is at distance d from the input, so on a sphere of radius R its radius
#   is at most R + d.
# =================================================================================================


def edge_lengths(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges (E, 2) and their lengths."""
    edges = unique_edges(faces)
    return edges, np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)


def fine_sphere(radius: float = R, resolution: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """UV sphere with every node exactly on the sphere (float64), edges ~0.5 mm for R = 10."""
    mesh = pv.Sphere(radius=radius, theta_resolution=resolution, phi_resolution=resolution).clean()
    nodes = np.asarray(mesh.points, dtype=np.float64)
    nodes *= radius / np.linalg.norm(nodes, axis=1, keepdims=True)
    return nodes, np.asarray(mesh.regular_faces, dtype=np.int64)


def capped_cylinder(radius: float, height: float, m: int, nz: int, n_rings: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed outward cylinder: structured lateral grid (m around, nz rings, nodes exactly on the
    cylinder) and flat caps made of n_rings concentric rings. Sharp 90-degree rims.
    """
    u = np.arange(m) * 2.0 * np.pi / m
    ring = np.column_stack([np.cos(u), np.sin(u)])
    nodes = [np.column_stack([radius * ring, np.full(m, z)]) for z in np.linspace(0.0, height, nz)]
    faces = []
    i = np.arange(m)
    for j in range(nz - 1):
        a, b = j * m + i, j * m + (i + 1) % m
        faces += [np.stack([a, b, b + m], 1), np.stack([a, b + m, a + m], 1)]
    count = nz * m
    for z, flip, previous in ((0.0, True, i.copy()), (height, False, (nz - 1) * m + i)):
        for k in range(1, n_rings):
            nodes.append(np.column_stack([radius * (1.0 - k / n_rings) * ring, np.full(m, z)]))
            current = count + i
            count += m
            quad = [np.stack([previous, previous[(i + 1) % m], current[(i + 1) % m]], 1)]
            quad.append(np.stack([previous, current[(i + 1) % m], current], 1))
            faces += [q[:, ::-1] if flip else q for q in quad]
            previous = current
        nodes.append(np.array([[0.0, 0.0, z]]))
        fan = np.stack([previous, previous[(i + 1) % m], np.full(m, count)], 1)
        count += 1
        faces.append(fan[:, ::-1] if flip else fan)
    nodes, faces = np.vstack(nodes), np.vstack(faces)
    assert signed_volume(nodes, faces) > 0.0
    return nodes, faces


def cube_surface(half: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Cube [-half, half]^3, k x k squares per face, float64 grid nodes."""
    box = pv.Box(bounds=(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), level=k - 1, quads=True).triangulate().clean()
    nodes = np.round(np.asarray(box.points, dtype=np.float64) * k / 2.0) * 2.0 / k * half
    faces = np.asarray(box.regular_faces, dtype=np.int64)
    if signed_volume(nodes, faces) < 0.0:
        faces = faces[:, ::-1]
    return nodes, faces


def distance_to_cube_edges(points: np.ndarray, half: float) -> np.ndarray:
    """Distance of points on the cube surface to the nearest of its 12 edges."""
    s = np.sort(np.abs(points), axis=1)
    return np.hypot(half - s[:, 2], half - s[:, 1])


@pytest.fixture(scope="module")
def fine_sphere_mesh() -> tuple[np.ndarray, np.ndarray]:
    return fine_sphere()


@pytest.fixture(scope="module")
def sphere_plain_L2(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> CleaningResult:
    return SurfaceCleaner(2.0).clean(make_surface(*fine_sphere_mesh))


# --- §5.7 refinement: selection --------------------------------------------------------------------


def test_no_elements_per_circle_selects_nothing(sphere_plain_L2: CleaningResult) -> None:
    assert len(SurfaceCleaner(2.0).compute_refined_triangles(sphere_plain_L2.surface)) == 0


@pytest.mark.parametrize(
    ("n", "refined"),
    [(12, False), (16, False), (48, True), (64, True)],  # 2 pi / n = 0.52, 0.39 | 0.131, 0.098; kappa L = 0.2
)
def test_sphere_selection_matches_kappa_L_threshold(sphere_plain_L2: CleaningResult, n: int, refined: bool) -> None:
    surface = sphere_plain_L2.surface
    selected = SurfaceCleaner(2.0, elements_per_circle=n).compute_refined_triangles(surface)
    expected = np.arange(surface.n_elements) if refined else np.empty(0, dtype=np.int64)
    assert np.array_equal(np.sort(selected), expected)


@pytest.mark.parametrize("n", [12, 16])
def test_sphere_below_threshold_is_not_refined(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], sphere_plain_L2: CleaningResult, n: int
) -> None:
    """kappa L = 0.2 < 2 pi / n: the result is the plain result, node for node."""
    result = SurfaceCleaner(2.0, elements_per_circle=n).clean(make_surface(*fine_sphere_mesh))
    assert surface_hash(result.surface) == surface_hash(sphere_plain_L2.surface)


@pytest.mark.parametrize(("refined_edge_length", "n"), [(None, 48), (0.7, 48), (1.4, 64)])
def test_sphere_above_threshold_is_refined_to_L_r(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], refined_edge_length: float | None, n: int
) -> None:
    edge = 2.0
    L_r = edge / 2.0 if refined_edge_length is None else refined_edge_length
    cleaner = SurfaceCleaner(edge, elements_per_circle=n, refined_edge_length=refined_edge_length)
    assert cleaner.refined_edge_length == pytest.approx(L_r)
    result = cleaner.clean(make_surface(*fine_sphere_mesh))
    assert_clean_and_closed(result)
    x, f = result.surface.nodes, result.surface.elements
    _, length = edge_lengths(x, f)
    assert abs(np.median(length) / L_r - 1.0) <= 0.15
    assert np.percentile(length, 99) <= 4.0 / 3.0 * L_r * 1.1


def test_refined_sphere_stays_on_the_input_surface(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Refinement exists to resolve curvature: the refined nodes must lie on the input surface
    (contract §1 step 2: "project back onto the input"), i.e. within delta_in of the true sphere,
    and the refined polyhedron dips at most (4 L_r / 3)^2 / (6R) inside. The discrete kappa of a
    surface sampled on the sphere at spacing L_r is 1/R to a few per cent (test_mesher_curvature).
    """
    nodes, faces = fine_sphere_mesh
    edge, L_r = 2.0, 1.0
    delta_in = plane_depth(nodes, faces, R)
    result = SurfaceCleaner(edge, elements_per_circle=48).clean(make_surface(nodes, faces))
    x, f = result.surface.nodes, result.surface.elements
    radial = np.abs(np.linalg.norm(x, axis=1) - R)
    assert radial.max() <= delta_in + (4.0 * L_r / 3.0) ** 2 / (6.0 * R), (
        f"refined nodes up to {radial.max():.4f} mm off the sphere; the unrefined run at L=2 keeps "
        f"{np.abs(np.linalg.norm(SurfaceCleaner(edge).clean(make_surface(nodes, faces)).surface.nodes, axis=1) - R).max():.4f}"
    )
    kappa = SurfaceCurvature.from_arrays(x, f).largest
    assert np.median(kappa * R) == pytest.approx(1.0, abs=0.05)


@pytest.fixture(scope="module")
def cylinder_input() -> SurfaceMesh:
    return make_surface(*capped_cylinder(5.0, 20.0, 120, 81, 20))


@pytest.fixture(scope="module")
def cylinder_plain(cylinder_input: SurfaceMesh) -> CleaningResult:
    return SurfaceCleaner(1.0, feature_angle=30.0).clean(cylinder_input)


def cylinder_regions(points: np.ndarray) -> dict[str, np.ndarray]:
    """Masks on a capped cylinder R = 5, height 20: lateral middle, cap middle, rims."""
    radius = np.hypot(points[:, 0], points[:, 1])
    return {
        "lateral": (np.abs(radius - 5.0) < 0.2) & (points[:, 2] > 3.0) & (points[:, 2] < 17.0),
        "cap": radius < 3.0,
        "rim": ((points[:, 2] < 0.6) | (points[:, 2] > 19.4)) & (radius > 4.4),
    }


def test_cylinder_selection_uses_largest_not_mean_curvature(cylinder_plain: CleaningResult) -> None:
    """
    L = 1, R = 5: kappa L = 0.2, H L = 0.1. With n = 44 (2 pi / n = 0.143) the lateral surface is
    selected; H alone would not select it. Flat caps (kappa = 0) are not selected.
    """
    x, f = cylinder_plain.surface.nodes, cylinder_plain.surface.elements
    curvature = SurfaceCurvature.from_arrays(x, f)
    region = cylinder_regions(x[f].mean(axis=1))
    threshold = 2.0 * np.pi / 44
    lateral_nodes = np.unique(f[region["lateral"]])
    assert np.median(curvature.mean[lateral_nodes]) * 1.0 < threshold < np.median(curvature.largest[lateral_nodes])

    selected = np.zeros(len(f), dtype=bool)
    selected[SurfaceCleaner(1.0, elements_per_circle=44).compute_refined_triangles(cylinder_plain.surface)] = True
    assert selected[region["lateral"]].mean() >= 0.99
    assert not selected[region["cap"]].any()
    assert selected[region["rim"]].all()

    # n = 12 (2 pi / n = 0.52 > 0.2): only the sharp rims
    selected[:] = False
    selected[SurfaceCleaner(1.0, elements_per_circle=12).compute_refined_triangles(cylinder_plain.surface)] = True
    assert selected[region["lateral"]].mean() <= 0.01
    assert not selected[region["cap"]].any()
    assert selected[region["rim"]].all()


@pytest.mark.parametrize(("n", "lateral_refined"), [(44, True), (12, False)])
def test_cylinder_is_refined_where_selected(
    cylinder_input: SurfaceMesh, cylinder_plain: CleaningResult, n: int, lateral_refined: bool
) -> None:
    L_r = 0.5
    result = SurfaceCleaner(1.0, feature_angle=30.0, elements_per_circle=n).clean(cylinder_input)
    assert_clean_and_closed(result)
    edges, length = edge_lengths(result.surface.nodes, result.surface.elements)
    region = cylinder_regions(0.5 * (result.surface.nodes[edges[:, 0]] + result.surface.nodes[edges[:, 1]]))
    p_edges, p_length = edge_lengths(cylinder_plain.surface.nodes, cylinder_plain.surface.elements)
    p_region = cylinder_regions(
        0.5 * (cylinder_plain.surface.nodes[p_edges[:, 0]] + cylinder_plain.surface.nodes[p_edges[:, 1]])
    )
    median = {k: float(np.median(length[v])) for k, v in region.items()}
    plain = {k: float(np.median(p_length[v])) for k, v in p_region.items()}
    assert abs(median["rim"] / L_r - 1.0) <= 0.15
    assert median["cap"] == pytest.approx(plain["cap"], rel=0.05)
    assert abs(median["cap"] / 1.0 - 1.0) <= 0.15
    if lateral_refined:
        assert abs(median["lateral"] / L_r - 1.0) <= 0.15
    else:
        assert median["lateral"] == pytest.approx(plain["lateral"], rel=0.05)


def test_box_is_refined_at_its_edges_and_not_in_its_faces() -> None:
    """
    Cube of edge 20 mm, L = 2, feature_angle = 30, n = 8 (2 pi / n = 0.79): flat faces have
    kappa = 0, the edges kappa L ~ sqrt(2) L / h > 1.4. Edges reach L_r = 1, face middles keep L.
    """
    half, edge, L_r = 10.0, 2.0, 1.0
    source = make_surface(*cube_surface(half, 20))
    plain = SurfaceCleaner(edge, feature_angle=30.0).clean(source)
    cleaner = SurfaceCleaner(edge, feature_angle=30.0, elements_per_circle=8)

    # Selection on the plain result: every triangle touching a box edge, none far from the edges
    x, f = plain.surface.nodes, plain.surface.elements
    selected = np.zeros(len(f), dtype=bool)
    selected[cleaner.compute_refined_triangles(plain.surface)] = True
    node_d = distance_to_cube_edges(x, half)
    touches_edge = (node_d[f] < 1e-6).any(axis=1)
    assert touches_edge.sum() > 100 and selected[touches_edge].all()
    assert not selected[node_d[f].min(axis=1) > 4.0 / 3.0 * edge + 1e-6].any()

    result = cleaner.clean(source)
    assert_clean_and_closed(result)
    x, f = result.surface.nodes, result.surface.elements
    assert np.abs(np.abs(x).max(axis=1) - half).max() < 1e-6  # still on the cube
    edges, length = edge_lengths(x, f)
    d = distance_to_cube_edges(0.5 * (x[edges[:, 0]] + x[edges[:, 1]]), half)
    p_edges, p_length = edge_lengths(plain.surface.nodes, plain.surface.elements)
    p_d = distance_to_cube_edges(0.5 * (plain.surface.nodes[p_edges[:, 0]] + plain.surface.nodes[p_edges[:, 1]]), half)
    assert abs(np.median(length[d < 1.0]) / L_r - 1.0) <= 0.15
    assert abs(np.median(p_length[p_d < 1.0]) / edge - 1.0) <= 0.15  # without n the edges keep L
    assert np.median(length[d > 4.0]) == pytest.approx(np.median(p_length[p_d > 4.0]), rel=0.05)
    assert abs(np.median(length[d > 4.0]) / edge - 1.0) <= 0.15


def test_refinement_runs_after_local_repairs(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    The crossing sheet needs a local repair; the repair remeshes the whole surface to L, so without
    refinement after it the result would be back at L. R = 10, L = 1: kappa L = 0.1 > 2 pi / 100.
    """
    damaged = add_crossing_sheet(*sphere)
    plain = SurfaceCleaner(L).clean(make_surface(*damaged))
    result = SurfaceCleaner(L, elements_per_circle=100).clean(make_surface(*damaged))
    assert plain.n_repairs >= 1 and result.n_repairs >= 1
    assert_clean_and_closed(result)
    x, f = result.surface.nodes, result.surface.elements
    edges, length = edge_lengths(x, f)
    mid = 0.5 * (x[edges[:, 0]] + x[edges[:, 1]])
    near = np.linalg.norm(mid - SITE["sheet"], axis=1) < 3.0
    assert abs(np.median(length) / (L / 2.0) - 1.0) <= 0.15
    assert abs(np.median(length[near]) / (L / 2.0) - 1.0) <= 0.15


def test_refinement_after_local_repairs_stays_on_the_input_surface(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    The phase-2 bound of test_damaged_sphere_is_repaired_close_to_the_undamaged_one, away from the
    damage: nodes within delta_in + delta_L of the sphere. Refining to L_r = L/2 can only tighten it.
    """
    result = SurfaceCleaner(L, elements_per_circle=100).clean(make_surface(*add_crossing_sheet(*sphere)))
    assert result.n_repairs >= 1
    x = result.surface.nodes
    radial = np.abs(np.linalg.norm(x, axis=1) - R)
    far = np.linalg.norm(x - SITE["sheet"], axis=1) > 5.0
    assert radial[far].max() <= plane_depth(*sphere, R) + DELTA_L


def test_refinement_is_repeatable(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> None:
    cleaner = SurfaceCleaner(2.0, elements_per_circle=48)
    first, second = cleaner.clean(make_surface(*fine_sphere_mesh)), cleaner.clean(make_surface(*fine_sphere_mesh))
    assert surface_hash(first.surface) == surface_hash(second.surface)


def test_refinement_leaves_no_state(process_hashes: dict[str, list[str]]) -> None:
    """§5.5 / §3.1: selectedonly=True must not leak into the next plain run (compare with a fresh process)."""
    refined = SurfaceCleaner(2.0, elements_per_circle=16).clean(RAW_LESION)
    plain = SurfaceCleaner(2.0).clean(RAW_LESION)
    assert refined.surface.n_nodes > plain.surface.n_nodes  # the refined run did refine
    assert surface_hash(plain.surface) == process_hashes["plain"][0]


def test_raw_lesion_with_refinement_to_tetrahedra() -> None:
    edge = 2.0
    result = SurfaceCleaner(edge, elements_per_circle=16).clean(RAW_LESION)
    assert_clean_and_closed(result)
    selected = SurfaceCleaner(edge, elements_per_circle=16).compute_refined_triangles(result.surface)
    assert len(selected) > 0
    vmesh = GmshMesher().generate(result.surface)
    assert_positive_tets(vmesh)


# --- §5.10 rescue --------------------------------------------------------------------------------


def slit_sphere(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Three slits along meridians, ~0.8 mm wide (< alpha = L = 2) and 12 mm long (~100 border edges)."""
    centre = nodes[faces].mean(axis=1)
    slit = np.zeros(len(faces), dtype=bool)
    for azimuth in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        direction = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
        normal = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
        slit |= (np.abs(centre @ normal) < 0.4) & (centre @ direction > 0.0) & (np.abs(centre[:, 2]) < 6.0)
    return faces[~slit]


def round_holes(nodes: np.ndarray, faces: np.ndarray, radius: float, n_holes: int) -> np.ndarray:
    """Holes of the given radius (triangle centroids within it removed) at +x, +y, +z."""
    centre = nodes[faces].mean(axis=1)
    hole = np.zeros(len(faces), dtype=bool)
    for site in (np.eye(3) * R)[:n_holes]:
        hole |= np.linalg.norm(centre - site, axis=1) < radius
    return faces[~hole]


def max_distance_near(
    result: CleaningResult, nodes: np.ndarray, faces: np.ndarray, sites: np.ndarray, radius: float
) -> float:
    """
    Exact largest distance from the result nodes within `radius` of a site to the input triangles.
    Only input triangles within radius + 6 mm of the site are used; the assert below checks that
    the nearest one is well inside that window, so the filter does not change the minimum.
    """
    worst = 0.0
    centre = nodes[faces].mean(axis=1)
    for site in sites:
        x = result.surface.nodes[np.linalg.norm(result.surface.nodes - site, axis=1) < radius]
        if len(x) == 0:
            continue
        window = faces[np.linalg.norm(centre - site, axis=1) < radius + 6.0]
        d = point_triangle_distance(x, nodes, window)
        assert d.max() < 6.0 - 1.0
        worst = max(worst, float(d.max()))
    return worst


def test_wrap_rescues_narrow_slits(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = fine_sphere_mesh
    slit_faces = slit_sphere(nodes, faces)
    edge = 2.0
    offset = 0.05 * edge
    source = make_surface(nodes, slit_faces)
    with pytest.raises(SurfaceCleaningError, match="max_hole_edges=20"):
        SurfaceCleaner(edge, max_hole_edges=20).clean(source)

    result = SurfaceCleaner(edge, max_hole_edges=20, rescue="wrap").clean(source)

    assert result.rescue == "wrap"
    report = SurfaceReport.from_surface(result.surface)
    assert report.passed, report.issues
    x, f = result.surface.nodes, result.surface.elements
    parts = SurfaceParts.from_arrays(x, f)
    assert len(parts.volume) == 1 and parts.volume[0] > 0.0
    # Nodes on the wrap: at most R + offset; moved outward by about the offset
    radial = np.linalg.norm(x, axis=1) - R
    delta_in, delta_L = plane_depth(nodes, faces, R), (4.0 * edge / 3.0) ** 2 / (6.0 * R)
    assert radial.max() <= offset + 1e-3
    assert radial.min() >= -(delta_in + delta_L)
    assert np.median(radial) >= 0.5 * offset
    V_sphere = 4.0 / 3.0 * np.pi * R**3
    assert ((R - delta_in - delta_L) / R) ** 3 <= parts.volume[0] / V_sphere <= ((R + offset) / R) ** 3
    assert result.volume_change is None  # the input is open
    # Distances are measured to the original (slit) input, not to the wrap
    sites = np.array([[np.cos(a), np.sin(a), 0.0] for a in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)]) * R
    independent = max_distance_near(result, nodes, slit_faces, sites, 6.0)
    assert result.distance_max >= independent - 1e-6
    assert result.distance_max == pytest.approx(independent, rel=1e-3)
    assert independent > 0.3  # over a slit of half-width ~0.4 mm


def test_wrap_entering_a_wide_hole_raises_with_the_thickness(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> None:
    """
    One hole of radius 4 mm (8 mm >> alpha = 2): the wrap goes inside and wraps both sides of the
    shell. Its mean thickness 3|V|/A is ~2 offsets, far below L. It must not be returned as the body.
    """
    nodes, faces = fine_sphere_mesh
    edge = 2.0
    source = make_surface(nodes, round_holes(nodes, faces, 4.0, 1))
    with pytest.raises(SurfaceCleaningError) as error:
        SurfaceCleaner(edge, max_hole_edges=20, rescue="wrap").clean(source)
    message = str(error.value)
    assert "Cleaning failed (" in message and "again after the 'wrap' rescue" in message
    assert "max_hole_edges=20" in message  # the first failure
    assert "mean thickness 3|V|/A" in message and "try rescue='tetwild'" in message
    shell = error.value.surface
    x, f = shell.nodes, shell.elements
    thickness = 3.0 * abs(signed_volume(x, f)) / surface_area(x, f)
    assert thickness < edge
    assert f"{thickness:.3g}" in message
    assert abs(signed_volume(x, f)) < 0.2 * 4.0 / 3.0 * np.pi * R**3


@pytest.mark.parametrize(("hole_radius", "n_holes"), [(3.0, 3), (4.0, 3), (6.0, 1), (6.0, 3), (7.0, 1), (7.0, 3)])
def test_wrap_entering_wide_holes_never_returns(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], hole_radius: float, n_holes: int
) -> None:
    """Whatever check catches it, a wrap through holes wider than alpha is not returned as clean."""
    nodes, faces = fine_sphere_mesh
    source = make_surface(nodes, round_holes(nodes, faces, hole_radius, n_holes))
    with pytest.raises(SurfaceCleaningError) as error:
        SurfaceCleaner(2.0, max_hole_edges=20, rescue="wrap").clean(source)
    assert "again after the 'wrap' rescue" in str(error.value)


def test_tetwild_rescues_wide_holes(fine_sphere_mesh: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Three holes of radius 5 mm (120-132 border edges > max_hole_edges = 100) at +x, +y, +z.
    A flat fill of each hole removes a cap of height h = R (1 - cos a), a = 2 asin(5 / 2R), so the
    filled sphere has at least V_sphere - 3 pi h^2 (3R - h) / 3 (-3.4 %). TetWild's winding-number fill
    may dip below the flat plane; the bound used is the 10 % volume tolerance of contract §4.
    Slow (TetWild, ~6 s) and not repeatable: one test only.
    """
    nodes, faces = fine_sphere_mesh
    edge = 2.0
    holed = round_holes(nodes, faces, 5.0, 3)
    source = make_surface(nodes, holed)
    with pytest.raises(SurfaceCleaningError, match="max_hole_edges=100"):
        SurfaceCleaner(edge).clean(source)

    result = SurfaceCleaner(edge, rescue="tetwild").clean(source)

    assert result.rescue == "tetwild"
    report = SurfaceReport.from_surface(result.surface)
    assert report.passed, report.issues
    x, f = result.surface.nodes, result.surface.elements
    parts = SurfaceParts.from_arrays(x, f)
    assert len(parts.volume) == 1 and parts.volume[0] > 0.0
    V_sphere = 4.0 / 3.0 * np.pi * R**3
    assert 0.9 <= parts.volume[0] / V_sphere <= 1.0 + 3.0 * 0.25 * edge / R
    # Away from the holes the surface is the sphere, to two sagittas (TetWild's boundary at L, then the remesh)
    sites = np.eye(3) * R
    far = np.linalg.norm(x[:, None, :] - sites[None], axis=2).min(axis=1) > 7.0
    radial = np.abs(np.linalg.norm(x, axis=1) - R)
    assert radial[far].max() <= plane_depth(nodes, faces, R) + 2.0 * (4.0 * edge / 3.0) ** 2 / (6.0 * R)
    # Distances are measured to the holed input: the fills are ~4-5 mm from the hole rims
    independent = max_distance_near(result, nodes, holed, sites, 5.0)
    assert independent > 2.0
    assert result.distance_max == pytest.approx(independent, rel=1e-3)


def test_orientation_step_accepts_a_part_folded_flat(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    Two back-to-back triangles are closed but have no inside, so nesting is undefined for a sphere in
    their bounding box. A repair of a TetWild surface left such a part once in 64 runs, and the cleaner
    crashed instead of reporting it. The winding must stay as it is, and the report must fail.
    """
    nodes, faces = sphere
    fold = np.array([[-40.0, -40.0, -40.0], [40.0, 40.0, -40.0], [40.0, -40.0, 40.0]])
    x = np.vstack([nodes, fold])
    f = np.vstack([faces, np.array([[0, 1, 2], [0, 2, 1]]) + len(nodes)])
    with pytest.raises(ValueError, match="opposite normals"):
        SurfaceParts.from_arrays(x, f)  # precondition
    assert np.array_equal(_orient_outer_parts(x, f), f)
    assert not SurfaceReport.from_surface(make_surface(x, f)).passed


def replace_rescue(
    monkeypatch: pytest.MonkeyPatch, outputs: list[tuple[np.ndarray, np.ndarray]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Makes the rescue return `outputs` in turn instead of running; the returned list keeps the unused ones."""
    remaining = list(outputs)
    monkeypatch.setattr(SurfaceCleaner, "_compute_rescue", lambda self, nodes, faces: remaining.pop(0))
    return remaining


@pytest.mark.parametrize("n_bad", [0, 1, 2])
def test_tetwild_runs_again_after_a_bad_surface(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch, n_bad: int
) -> None:
    """Bad outputs (the holed sphere again) are rejected with one warning each; the first good one is used."""
    nodes, faces = fine_sphere_mesh
    holed = round_holes(nodes, faces, 5.0, 3)
    remaining = replace_rescue(monkeypatch, [(nodes, holed)] * n_bad + [(nodes, faces)] * (3 - n_bad))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = SurfaceCleaner(2.0, rescue="tetwild").clean(make_surface(nodes, holed))
    retries = [w for w in caught if "running TetWild again" in str(w.message)]
    assert [f"attempt {k} of 3" in str(w.message) for k, w in enumerate(retries, start=1)] == [True] * n_bad
    assert all(w.filename == __file__ for w in retries)
    assert len(remaining) == 3 - n_bad - 1  # stops at the first good surface
    assert result.rescue == "tetwild"
    assert SurfaceReport.from_surface(result.surface).passed


@pytest.mark.parametrize(("rescue", "attempts"), [("tetwild", 3), ("wrap", 1)])
def test_rescue_raises_when_every_attempt_is_bad(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch, rescue: str, attempts: int
) -> None:
    """TetWild gets three attempts, wrapping (repeatable) one; then the last bad surface is attached to the error."""
    nodes, faces = fine_sphere_mesh
    holed = round_holes(nodes, faces, 5.0, 3)
    remaining = replace_rescue(monkeypatch, [(nodes, holed)] * 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(SurfaceCleaningError, match=f"again after the '{rescue}' rescue") as error:
            SurfaceCleaner(2.0, rescue=rescue).clean(make_surface(nodes, holed))
    assert len(remaining) == 5 - attempts
    assert sum("running TetWild again" in str(w.message) for w in caught) == attempts - 1
    assert ("(3 attempts)" in str(error.value)) == (rescue == "tetwild")
    assert not error.value.report.passed


@pytest.mark.parametrize("rescue", ["wrap", "tetwild"])
def test_rescue_refuses_nested_parts(sphere: tuple[np.ndarray, np.ndarray], rescue: str) -> None:
    """Up front, even though the normal path would succeed (the nested parts are clean)."""
    source = nest(sphere, ["outer", "region"])
    SurfaceCleaner(L, embedded_regions=True).clean(source)  # the normal path passes
    with pytest.raises(ValueError, match="Clean each part on its own"):
        SurfaceCleaner(L, embedded_regions=True, rescue=rescue).clean(source)


@pytest.mark.parametrize("rescue", ["wrap", "tetwild"])
def test_rescue_refuses_two_separate_bodies(sphere: tuple[np.ndarray, np.ndarray], rescue: str) -> None:
    nodes, faces = sphere
    two = make_surface(np.vstack([nodes, nodes + [3.0 * R, 0.0, 0.0]]), np.vstack([faces, faces + len(nodes)]))
    with pytest.raises(ValueError, match="Clean each part on its own") as error:
        SurfaceCleaner(L, rescue=rescue).clean(two)
    assert not isinstance(error.value, SurfaceCleaningError)


def test_rescue_refuses_raw_brain_with_tumor() -> None:
    with pytest.raises(ValueError, match="Clean each part on its own"):
        SurfaceCleaner(3.5, embedded_regions=True, rescue="wrap").clean(RAW_BRAIN)


@pytest.mark.parametrize("rescue", ["wrap", "tetwild"])
def test_rescue_is_not_used_when_cleaning_succeeds(sphere: tuple[np.ndarray, np.ndarray], rescue: str) -> None:
    plain = SurfaceCleaner(L).clean(make_surface(*sphere))
    result = SurfaceCleaner(L, rescue=rescue).clean(make_surface(*sphere))
    assert result.rescue is None
    assert surface_hash(result.surface) == surface_hash(plain.surface)
    assert result.distance_max == plain.distance_max and result.n_repairs == plain.n_repairs


# --- phase 3 parameters ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"elements_per_circle": 2},
        {"elements_per_circle": 0},
        {"elements_per_circle": -8},
        {"elements_per_circle": 8.0},
        {"elements_per_circle": 8.5},
        {"elements_per_circle": True},
        {"elements_per_circle": np.nan},
        {"refined_edge_length": 0.5},  # needs elements_per_circle
        {"elements_per_circle": 8, "refined_edge_length": 2.0},  # = L
        {"elements_per_circle": 8, "refined_edge_length": 3.0},  # > L
        {"elements_per_circle": 8, "refined_edge_length": 0.0},
        {"elements_per_circle": 8, "refined_edge_length": -0.5},
        {"elements_per_circle": 8, "refined_edge_length": np.nan},
        {"elements_per_circle": 8, "refined_edge_length": np.inf},
        {"elements_per_circle": 8, "refined_edge_length": True},
        {"rescue": "Wrap"},
        {"rescue": "alpha"},
        {"rescue": ""},
        {"rescue": "triwild"},
        {"rescue": True},
        {"rescue": 1},
    ],
)
def test_invalid_phase3_parameters_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SurfaceCleaner(2.0, **kwargs)


def test_valid_phase3_parameters_are_accepted() -> None:
    assert SurfaceCleaner(2.0, elements_per_circle=3).refined_edge_length == 1.0
    assert SurfaceCleaner(2.0, elements_per_circle=np.int64(24)).elements_per_circle == 24
    assert SurfaceCleaner(2.0, elements_per_circle=8, refined_edge_length=1.999).refined_edge_length == 1.999
    assert SurfaceCleaner(2.0, elements_per_circle=8, refined_edge_length=np.float32(0.5)).refined_edge_length == 0.5
    assert SurfaceCleaner(2.0).refined_edge_length is None
    for rescue in (None, "wrap", "tetwild"):
        assert SurfaceCleaner(2.0, rescue=rescue).rescue == rescue


# --- after the fixes: refinement from the input, local repair, neck fallback, fragments ----------


def test_unselected_regions_after_refinement_stay_on_the_input(
    cylinder_input: SurfaceMesh, cylinder_plain: CleaningResult
) -> None:
    """
    n = 12 refines only the rims of the capped cylinder (R = 5, L = 1). The lateral surface is
    remeshed to L_r and coarsened back to L; the coarsening projects onto the L_r remesh, whose
    nodes lie on the input (a 120-gon prism, nodes on the cylinder, depth delta_in = R (1 - cos(pi/120))).
    So lateral nodes are within delta_in + (4 L_r / 3)^2 / (6R) of the cylinder (sagitta of an L_r
    facet across the curvature), and cap nodes exactly on their planes. The plain run keeps delta_in.
    """
    radius, edge, L_r = 5.0, 1.0, 0.5
    delta_in = radius * (1.0 - np.cos(np.pi / 120))
    result = SurfaceCleaner(edge, feature_angle=30.0, elements_per_circle=12).clean(cylinder_input)
    for surface, bound in (
        (cylinder_plain.surface, delta_in + 1e-9),
        (result.surface, delta_in + (4.0 * L_r / 3.0) ** 2 / (6.0 * radius)),
    ):
        x = surface.nodes
        r = np.hypot(x[:, 0], x[:, 1])
        lateral = (x[:, 2] > 2.0) & (x[:, 2] < 18.0)
        cap = r < 4.0
        assert np.abs(r[lateral] - radius).max() <= bound
        assert np.all(np.isclose(x[cap, 2], 0.0, atol=1e-9) | np.isclose(x[cap, 2], 20.0, atol=1e-9))
    # The unselected lateral surface is back at L
    edges, length = edge_lengths(result.surface.nodes, result.surface.elements)
    region = cylinder_regions(0.5 * (result.surface.nodes[edges[:, 0]] + result.surface.nodes[edges[:, 1]]))
    assert abs(np.median(length[region["lateral"]]) / edge - 1.0) <= 0.15


def pre_repair_state(source: SurfaceMesh, **kwargs: object) -> SurfaceCleaningError:
    """
    The surface just before the first local repair. With max_repairs = 0 the cleaner runs the same
    deterministic steps 1-4 and raises with that surface and its report (§2), so this is exactly
    the state the run with repairs starts its first repair from.
    """
    with pytest.raises(SurfaceCleaningError, match="after 0 local repair") as caught:
        SurfaceCleaner(L, max_repairs=0, **kwargs).clean(source)
    return caught.value


@pytest.mark.parametrize("n", [None, 100])
@pytest.mark.parametrize("seed", [7, 1, 2, 3])
def test_local_repair_does_not_move_the_surface_away_from_the_faults(seed: int, n: int | None) -> None:
    """
    One repair deletes the faulty triangles and the triangles sharing a node with them (reach
    <= 2 * 4L/3 from a faulty centroid), and remeshes the triangles with centroid within 2 L of a
    deleted centroid; their nodes lie within another 4L/3. Nodes farther than 2 * 4L/3 + 2L + 4L/3 = 6 L
    from every faulty triangle must be the nodes of the pre-repair surface, to round-off.
    """
    source = make_surface(*add_crossing_sheet(*make_sphere(seed)))
    before = pre_repair_state(source, elements_per_circle=n)
    cleaner = SurfaceCleaner(L, elements_per_circle=n)
    result = cleaner.clean(source)
    assert result.n_repairs == 1
    bx, bf = before.surface.nodes, before.surface.elements
    faulty = cleaner._faulty_triangles(bf, before.report)
    assert len(faulty) > 0
    fault_centres = bx[bf[faulty]].mean(axis=1)
    reach = 6.0 * L
    ax = result.surface.nodes
    far_after = cKDTree(fault_centres).query(ax)[0] > reach
    far_before = cKDTree(fault_centres).query(bx)[0] > reach
    assert far_after.sum() > 0.5 * len(ax)
    assert far_after.sum() == far_before.sum()
    d_after, _ = cKDTree(bx).query(ax[far_after])
    d_before, _ = cKDTree(ax).query(bx[far_before])
    assert d_after.max() <= 1e-12 and d_before.max() <= 1e-12


def prism_tube(n_rings: int) -> tuple[np.ndarray, np.ndarray]:
    """Closed tube with a triangular cross-section (unit edges), rings 1 apart, one triangle per cap."""
    angle = np.arange(3) * 2.0 * np.pi / 3.0
    ring = np.column_stack([np.cos(angle), np.sin(angle)]) / np.sqrt(3.0)
    nodes = np.vstack([np.column_stack([ring, np.full(3, float(z))]) for z in range(n_rings)])
    faces = []
    for j in range(n_rings - 1):
        for i in range(3):
            a, b = 3 * j + i, 3 * j + (i + 1) % 3
            faces += [[a, b, b + 3], [a, b + 3, a + 3]]
    faces += [[0, 2, 1], [3 * (n_rings - 1), 3 * (n_rings - 1) + 1, 3 * (n_rings - 1) + 2]]
    faces = np.array(faces)
    assert signed_volume(nodes, faces) > 0.0
    return nodes, faces


def test_delete_with_ring_falls_back_on_a_thin_neck() -> None:
    """
    On a tube of three triangles around, the ring of a lateral triangle cuts the tube in two (checked
    here on the faces). Then only the faulty triangle may be deleted (§1 step 5 must not split a part).
    An end-to-end case is not built: the faults are found after the remesh at L, and a fault that
    survives that remesh on a neck of a few triangles cannot be placed deterministically.
    """
    nodes, faces = prism_tube(12)
    faulty = 6 * 5 + 2  # a lateral triangle in the middle
    report = SurfaceReport.from_surface(make_surface(nodes, faces))
    report = dataclasses.replace(
        report,
        thin_triangles=np.array([faulty]),
        intersecting_triangles=np.empty(0, dtype=np.int64),
        open_edges=np.empty((0, 2), dtype=np.int64),
        nonmanifold_edges=np.empty((0, 2), dtype=np.int64),
        misoriented_edges=np.empty((0, 2), dtype=np.int64),
    )
    ring = np.isin(faces, faces[faulty]).any(axis=1)
    assert SurfaceParts.compute_labels(faces[~ring])[0].max() + 1 == 2  # the ring would cut the tube

    _, kept, deleted = SurfaceCleaner(0.5)._delete_with_ring(nodes, faces, report)

    assert len(kept) == len(faces) - 1 and len(deleted) == 1
    assert np.allclose(deleted[0], nodes[faces[faulty]].mean(axis=0))
    assert SurfaceParts.compute_labels(kept)[0].max() == 0


def test_delete_with_ring_deletes_the_ring_where_it_does_not_cut(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    faulty = 100
    report = dataclasses.replace(
        SurfaceReport.from_surface(make_surface(nodes, faces)), thin_triangles=np.array([faulty])
    )
    ring = np.isin(faces, faces[faulty]).any(axis=1)
    _, kept, deleted = SurfaceCleaner(L)._delete_with_ring(nodes, faces, report)
    assert len(kept) == len(faces) - ring.sum() and len(deleted) == ring.sum() > 6


def tetrahedron(edge: float, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Regular outward tetrahedron, area sqrt(3) edge^2."""
    nodes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) * edge / (2 * np.sqrt(2.0))
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    if signed_volume(nodes, faces) < 0.0:
        faces = faces[:, ::-1]
    return nodes + centre, faces


@pytest.mark.parametrize(("edge", "dropped"), [(0.5, True), (1.0, True), (1.2, False), (2.0, False)])
def test_fragments_below_two_L_squared_are_dropped_after_repair(
    sphere: tuple[np.ndarray, np.ndarray], edge: float, dropped: bool
) -> None:
    """
    A repair pass drops parts of area < 2 L^2 (sqrt(3) e^2: 0.43, 1.73 | 2.49, 6.9 L^2) within 2 L of
    the deleted triangles; the first pass, and a repair pass elsewhere, keep them.
    """
    nodes, faces = sphere
    t_nodes, t_faces = tetrahedron(edge, np.array([3.0 * R, 0.0, 0.0]))
    x, f = np.vstack([nodes, t_nodes]), np.vstack([faces, t_faces + len(nodes)])
    cleaner = SurfaceCleaner(L)
    _, kept_first = cleaner._clean(x, f, deleted=None)
    _, kept_repair = cleaner._clean(x, f, deleted=t_nodes.mean(axis=0, keepdims=True))
    _, kept_elsewhere = cleaner._clean(x, f, deleted=np.array([[-R, 0.0, 0.0]]))
    assert len(kept_first) == len(f)
    assert len(kept_repair) == len(f) - (4 if dropped else 0)
    assert len(kept_elsewhere) == len(f)


@pytest.mark.parametrize("edge", [0.05, 0.5])
def test_small_input_part_still_raises_with_a_repair(sphere: tuple[np.ndarray, np.ndarray], edge: float) -> None:
    """A tiny input part lost (here in a run that also needs a repair) is reported, not dropped silently."""
    nodes, faces = add_crossing_sheet(*sphere)
    t_nodes, t_faces = tetrahedron(edge, np.array([3.0 * R, 0.0, 0.0]))
    source = make_surface(np.vstack([nodes, t_nodes]), np.vstack([faces, t_faces + len(nodes)]))
    with pytest.raises(SurfaceCleaningError, match="disappeared, merged or split"):
        SurfaceCleaner(L).clean(source)


def test_a_repair_elsewhere_does_not_remove_a_part_the_plain_run_keeps(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    """
    A tetrahedron of edge 2 L beside the sphere is kept by the run without damage. A crossing sheet
    30 mm away needs a local repair; a local repair must not change parts far from the faults
    (§1 step 5), so the result must still have both parts.
    """
    t_nodes, t_faces = tetrahedron(2.0 * L, np.array([3.0 * R, 0.0, 0.0]))
    clean_nodes, clean_faces = sphere
    plain = SurfaceCleaner(L).clean(
        make_surface(np.vstack([clean_nodes, t_nodes]), np.vstack([clean_faces, t_faces + len(clean_nodes)]))
    )
    assert len(SurfaceParts.from_arrays(plain.surface.nodes, plain.surface.elements).volume) == 2
    nodes, faces = add_crossing_sheet(*sphere)
    result = SurfaceCleaner(L).clean(
        make_surface(np.vstack([nodes, t_nodes]), np.vstack([faces, t_faces + len(nodes)]))
    )
    assert result.n_repairs >= 1
    assert len(SurfaceParts.from_arrays(result.surface.nodes, result.surface.elements).volume) == 2


@pytest.mark.parametrize(
    ("hole_radius", "n_holes"), [(3.0, 3), (4.0, 1), (4.0, 3), (6.0, 1), (6.0, 3), (7.0, 1), (7.0, 3)]
)
def test_wrap_through_wide_holes_reports_the_thickness(
    fine_sphere_mesh: tuple[np.ndarray, np.ndarray], hole_radius: float, n_holes: int
) -> None:
    """The thickness check runs on the wrap itself, before cleaning can fail on the shell first."""
    nodes, faces = fine_sphere_mesh
    source = make_surface(nodes, round_holes(nodes, faces, hole_radius, n_holes))
    with pytest.raises(SurfaceCleaningError, match=r"mean thickness 3\|V\|/A = [0-9.]+, less than edge_length=2"):
        SurfaceCleaner(2.0, max_hole_edges=20, rescue="wrap").clean(source)
