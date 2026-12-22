"""SurfaceCleaner, phase 2 (contract `.claude/memory/contracts/surface_cleaning.md` §5 targets 1-6, 8, 9, 12, §4).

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

import hashlib
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial.transform import Rotation

from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import (
    CleaningResult,
    GmshMesher,
    SurfaceCleaner,
    SurfaceCleaningError,
    SurfaceParts,
    SurfaceReport,
    export_mesh,
)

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
