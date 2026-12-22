"""GmshMesher: preserved surface, volume, cavities, reproducibility, and rejected input."""

from __future__ import annotations

import subprocess
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import gmsh
import numpy as np
import pytest
import pyvista as pv
from scipy.spatial.transform import Rotation

from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import GmshMesher, SurfaceReport, export_mesh

BRAIN = Path("data/mrbraintumor1/scan/segmented/brain_remeshed.stl")  # contains the lesion surface
LESION = Path("data/mrbraintumor1/scan/segmented/lesion_remeshed.stl")


def make_surface(nodes: np.ndarray, faces: np.ndarray) -> SurfaceMesh:
    return SurfaceMesh(pv.PolyData.from_regular_faces(np.asarray(nodes, dtype=np.float64), faces))


@pytest.fixture(scope="module")
def sphere() -> tuple[np.ndarray, np.ndarray]:
    """Nodes and outward faces of a sphere of radius 10 in general position."""
    mesh = pv.Sphere(radius=10.0, theta_resolution=16, phi_resolution=16).clean()
    nodes = np.asarray(mesh.points, dtype=np.float64) @ Rotation.random(random_state=3).as_matrix().T
    return nodes, np.asarray(mesh.regular_faces)


def compute_enclosed_volume(nodes: np.ndarray, faces: np.ndarray) -> float:
    """Divergence theorem on the surface alone, independent of the tetrahedra."""
    tri = nodes[faces]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def position_set(nodes: np.ndarray, faces: np.ndarray) -> set[frozenset[tuple[float, ...]]]:
    return {frozenset(map(tuple, triangle)) for triangle in nodes[faces].tolist()}


def test_patient_surface_is_kept_and_filled() -> None:
    surface = SurfaceMesh(LESION)
    vmesh = GmshMesher().generate(LESION)
    assert vmesh.is_linear
    assert vmesh.n_nodes > surface.n_nodes  # interior nodes were added
    assert position_set(vmesh.surface.nodes, vmesh.surface.elements) == position_set(surface.nodes, surface.elements)
    assert vmesh.volume == pytest.approx(compute_enclosed_volume(surface.nodes, surface.elements), rel=1e-9)
    assert vmesh.compute_qualities("scaled_jacobian").min() > 0.0
    x = vmesh.nodes[vmesh.elements]
    assert np.all(np.linalg.det(x[:, 1:] - x[:, :1]) > 0.0)  # node order expected by the elements


def test_surface_nodes_come_first_in_input_order(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    vmesh = GmshMesher().generate(make_surface(nodes, faces))
    assert np.array_equal(vmesh.nodes[: len(nodes)], nodes)


def test_cavity_is_left_empty(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    all_nodes, all_faces = np.vstack([nodes, 0.4 * nodes]), np.vstack([faces, faces[:, ::-1] + len(nodes)])
    vmesh = GmshMesher().generate(make_surface(all_nodes, all_faces))
    assert vmesh.volume == pytest.approx(compute_enclosed_volume(nodes, faces) * (1.0 - 0.4**3), rel=1e-9)
    centroids = vmesh.nodes[vmesh.elements].mean(axis=1)
    assert np.linalg.norm(centroids, axis=1).min() > 0.4 * 9.0


def nest(sphere: tuple[np.ndarray, np.ndarray], parts: list[tuple[float, float, int]]) -> SurfaceMesh:
    """Concentric or shifted copies of the sphere: (scale, shift along x, winding +1 or -1)."""
    nodes, faces = sphere
    all_nodes = np.vstack([scale * nodes + [shift, 0.0, 0.0] for scale, shift, _ in parts])
    all_faces = np.vstack([faces[:, ::winding] + k * len(nodes) for k, (_, _, winding) in enumerate(parts)])
    return make_surface(all_nodes, all_faces)


def compute_region_volumes(vmesh: VolumetricMesh) -> np.ndarray:
    return np.bincount(vmesh["Region"], weights=vmesh.volumes)


def test_tumor_becomes_a_region_with_shared_interface() -> None:
    brain, lesion = SurfaceMesh(BRAIN), SurfaceMesh(LESION)
    vmesh = GmshMesher(embedded_regions=True).generate(BRAIN)
    total = compute_enclosed_volume(brain.nodes, brain.elements)  # counts the lesion twice
    lesion_volume = compute_enclosed_volume(lesion.nodes, lesion.elements)
    assert compute_region_volumes(vmesh) == pytest.approx([total - 2.0 * lesion_volume, lesion_volume], rel=1e-9)

    # The boundary of the tumor elements alone is the lesion surface, with the same coordinates
    tumor = VolumetricMesh(vmesh.ugrid.extract_cells(vmesh["Region"] == 1))
    assert position_set(tumor.surface.nodes, tumor.surface.elements) == position_set(lesion.nodes, lesion.elements)
    # The outer boundary does not contain the interface, and no node exists twice
    assert vmesh.surface.n_elements == brain.n_elements - lesion.n_elements
    assert len(np.unique(vmesh.nodes, axis=0)) == vmesh.n_nodes
    assert np.array_equal(vmesh.nodes[: brain.n_nodes], brain.nodes)


def test_embedded_parts_need_the_option() -> None:
    with pytest.raises(ValueError, match="embedded_regions=True"):
        GmshMesher().generate(BRAIN)


def test_regions_follow_input_order_and_nesting(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    unit = compute_enclosed_volume(*sphere)
    mesher = GmshMesher(embedded_regions=True)
    # Small region first, then the body, then a larger region
    vmesh = mesher.generate(nest(sphere, [(0.2, -5.0, 1), (1.0, 0.0, 1), (0.3, 4.0, 1)]))
    assert compute_region_volumes(vmesh) == pytest.approx([unit * (1 - 0.2**3 - 0.3**3), unit * 0.2**3, unit * 0.3**3])
    # A core inside a region, and a cavity inside the core
    vmesh = mesher.generate(nest(sphere, [(1.0, 0.0, 1), (0.7, 0.0, 1), (0.45, 0.0, 1), (0.2, 0.0, -1)]))
    expected = [unit * (1 - 0.7**3), unit * (0.7**3 - 0.45**3), unit * (0.45**3 - 0.2**3)]
    assert compute_region_volumes(vmesh) == pytest.approx(expected)
    # Without nested parts everything is region 0
    assert np.all(mesher.generate(make_surface(*sphere))["Region"] == 0)


def test_node_order_does_not_have_to_follow_the_parts(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    surface = nest(sphere, [(1.0, 0.0, 1), (0.5, 0.0, 1)])
    order = np.random.default_rng(0).permutation(surface.n_nodes)
    nodes = surface.nodes[order]
    vmesh = GmshMesher(embedded_regions=True).generate(make_surface(nodes, np.argsort(order)[surface.elements]))
    assert np.array_equal(vmesh.nodes[: len(nodes)], nodes)


def test_region_tags_survive_order_reordering_netgen_and_files(tmp_path: Path) -> None:
    volumes = compute_region_volumes(GmshMesher(embedded_regions=True).generate(BRAIN))
    for options in ({"order": 2}, {"reorder": True}, {"optimize_netgen": True, "max_edge_length": 8.0}):
        vmesh = GmshMesher(embedded_regions=True, **options).generate(BRAIN)
        assert compute_region_volumes(vmesh) == pytest.approx(volumes, rel=1e-9)
    export_mesh(vmesh, tmp_path / "brain.vtu")
    assert compute_region_volumes(VolumetricMesh(tmp_path / "brain.vtu")) == pytest.approx(volumes, rel=1e-9)


def test_embedded_mode_still_refuses_faults(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    mesher = GmshMesher(embedded_regions=True)
    with pytest.raises(ValueError, match="normals pointing into the solid"):
        mesher.generate(nest(sphere, [(1.0, 0.0, -1), (0.5, 0.0, 1)]))
    with pytest.raises(ValueError, match="normals pointing into the solid"):
        mesher.generate(nest(sphere, [(1.0, 0.0, 1), (0.7, 0.0, -1), (0.4, 0.0, -1)]))
    with pytest.raises(ValueError, match="2 separate bodies"):
        mesher.generate(nest(sphere, [(1.0, 0.0, 1), (0.7, 0.0, -1), (0.4, 0.0, 1)]))
    with pytest.raises(ValueError, match="intersecting"):
        mesher.generate(nest(sphere, [(1.0, 0.0, 1), (0.5, 7.0, 1)]))


def test_same_mesh_in_repeated_runs_and_new_processes() -> None:
    script = (
        "import hashlib, sys; from psierra.mesher import GmshMesher; "
        "m = GmshMesher().generate(sys.argv[1]); "
        "print(hashlib.sha256(m.nodes.tobytes() + m.elements.tobytes()).hexdigest())"
    )
    runs = [
        subprocess.run([sys.executable, "-c", script, str(LESION)], capture_output=True, text=True, check=True)
        for _ in range(2)
    ]
    assert runs[0].stdout.strip() and runs[0].stdout == runs[1].stdout
    first, second = GmshMesher().generate(LESION), GmshMesher().generate(LESION)
    assert np.array_equal(first.nodes, second.nodes) and np.array_equal(first.elements, second.elements)


def test_max_edge_length_refines_the_interior_only(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    surface = make_surface(*sphere)
    coarse, fine = GmshMesher().generate(surface), GmshMesher(max_edge_length=1.0).generate(surface)
    assert fine.n_elements > 2 * coarse.n_elements
    assert fine.surface.n_elements == surface.n_elements


def test_netgen_improves_mean_quality() -> None:
    plain, optimized = GmshMesher(optimize_netgen=False).generate(LESION), GmshMesher().generate(LESION)
    assert optimized.compute_qualities().mean() > plain.compute_qualities().mean()


def test_quadratic_and_reordered_meshes() -> None:
    linear = GmshMesher().generate(LESION)
    quadratic = GmshMesher(order=2).generate(LESION)
    assert quadratic.is_quadratic
    assert np.array_equal(quadratic.elements[:, :4], linear.elements)
    reordered = GmshMesher(reorder=True).generate(LESION)
    assert reordered.bandwidth < linear.bandwidth
    assert reordered.volume == pytest.approx(linear.volume, rel=1e-12)


def test_duplicate_nodes_are_merged(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    soup = make_surface(nodes[faces].reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3))
    vmesh = GmshMesher().generate(soup)
    assert vmesh.surface.n_nodes == len(nodes)


def test_faulty_surfaces_are_rejected(sphere: tuple[np.ndarray, np.ndarray]) -> None:
    nodes, faces = sphere
    n, mesher = len(nodes), GmshMesher()
    with pytest.raises(ValueError, match="open edge"):
        mesher.generate(make_surface(nodes, faces[1:]))
    with pytest.raises(ValueError, match="normals pointing into the solid"):
        mesher.generate(make_surface(nodes, faces[:, ::-1]))
    with pytest.raises(ValueError, match="nested part"):
        mesher.generate(make_surface(np.vstack([nodes, 0.4 * nodes]), np.vstack([faces, faces + n])))
    with pytest.raises(ValueError, match="intersecting"):
        mesher.generate(make_surface(np.vstack([nodes, nodes + [9.0, 0.1, 0.2]]), np.vstack([faces, faces + n])))
    with pytest.raises(ValueError, match="2 separate bodies"):
        mesher.generate(make_surface(np.vstack([nodes, nodes + [30.0, 0.0, 0.0]]), np.vstack([faces, faces + n])))
    assert not gmsh.isInitialized()


def test_volume_mesh_is_rejected(tmp_path: Path) -> None:
    vmesh = GmshMesher().generate(LESION)
    for source in (vmesh, export_mesh(vmesh, tmp_path / "volume.vtu")):
        with pytest.raises(TypeError, match="expects a surface, got a volume mesh"):
            GmshMesher().generate(source)  # type: ignore[arg-type]


def test_thin_triangles_only_warn() -> None:
    surface = VolumetricMesh(Path("data/bunny1/mesh/bunny1.vtk")).surface
    assert len(SurfaceReport.from_surface(surface).thin_triangles) == 1
    with pytest.warns(UserWarning, match="1 thin triangle"):
        vmesh = GmshMesher().generate(surface)
    assert vmesh.surface.n_elements == surface.n_elements
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        GmshMesher().generate(LESION)


def test_open_gmsh_session_is_left_as_it_was() -> None:
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add("user_model")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 7.0)
        GmshMesher(max_edge_length=3.0).generate(LESION)
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == "user_model"
        assert "psierra_surface_fill" not in gmsh.model.list()
        assert gmsh.option.getNumber("Mesh.MeshSizeMax") == 7.0
    finally:
        gmsh.finalize()


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError, match="Order must be 1"):
        GmshMesher(order=3)  # type: ignore[arg-type]
    for length in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError, match="max_edge_length"):
            GmshMesher(max_edge_length=length)


# --- Netgen default and fallback (contract surface_cleaning.md §2.1, §5 item 11) ---

REAL_OPTIMIZE = gmsh.model.mesh.optimize
REAL_GENERATE = gmsh.model.mesh.generate


def replace_netgen(monkeypatch: pytest.MonkeyPatch, after_netgen: Callable[[], None] | None) -> list[str]:
    """
    Replaces gmsh.model.mesh.optimize: "Netgen" raises if after_netgen is None, else runs and then calls
    after_netgen to corrupt the model. Other methods run unchanged. Returns the list of called methods.
    """
    calls: list[str] = []

    def optimize(method: str = "", *args: object, **kwargs: object) -> None:
        calls.append(method)
        if method == "Netgen" and after_netgen is None:
            raise Exception("forced Netgen failure")
        REAL_OPTIMIZE(method, *args, **kwargs)
        if method == "Netgen" and after_netgen is not None:
            after_netgen()

    monkeypatch.setattr(gmsh.model.mesh, "optimize", optimize)
    return calls


def move_first_surface_node() -> None:
    gmsh.model.mesh.setNode(1, [0.0, 0.0, 0.0], [])


def remove_one_tetrahedron() -> None:
    _, tags, _ = gmsh.model.mesh.getElements(3, gmsh.model.getEntities(3)[0][1])
    gmsh.model.mesh.removeElements(3, gmsh.model.getEntities(3)[0][1], [tags[0][0]])
    gmsh.model.mesh.reclassifyNodes()


def generate_with_fallback_warning(mesher: GmshMesher, source: SurfaceMesh | Path, reason: str) -> VolumetricMesh:
    with pytest.warns(UserWarning, match=f"{reason}.*regular gmsh optimization only") as record:
        vmesh = mesher.generate(source)
    fallback = [w for w in record if "regular gmsh optimization only" in str(w.message)]
    assert len(fallback) == 1
    assert fallback[0].filename == __file__  # the warning points at the caller
    return vmesh


def assert_same_mesh(first: VolumetricMesh, second: VolumetricMesh) -> None:
    assert np.array_equal(first.nodes, second.nodes)
    assert np.array_equal(first.elements, second.elements)


def test_netgen_failure_gives_the_mesh_without_netgen(
    monkeypatch: pytest.MonkeyPatch, sphere: tuple[np.ndarray, np.ndarray]
) -> None:
    surface = make_surface(*sphere)
    plain = GmshMesher(optimize_netgen=False).generate(surface)
    calls = replace_netgen(monkeypatch, None)
    vmesh = generate_with_fallback_warning(GmshMesher(), surface, "Netgen optimizer failed")
    assert calls.count("Netgen") == 1
    assert_same_mesh(vmesh, plain)
    assert np.array_equal(vmesh.nodes[: len(sphere[0])], sphere[0])
    assert not gmsh.isInitialized()


def test_netgen_failure_on_a_patient_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = GmshMesher(optimize_netgen=False).generate(LESION)
    replace_netgen(monkeypatch, None)
    assert_same_mesh(generate_with_fallback_warning(GmshMesher(), LESION, "Netgen optimizer failed"), plain)


@pytest.mark.parametrize("corrupt", [move_first_surface_node, remove_one_tetrahedron])
def test_netgen_that_changes_the_surface_gives_the_mesh_without_netgen(
    monkeypatch: pytest.MonkeyPatch, sphere: tuple[np.ndarray, np.ndarray], corrupt: Callable[[], None]
) -> None:
    surface = make_surface(*sphere)
    plain = GmshMesher(optimize_netgen=False).generate(surface)
    calls = replace_netgen(monkeypatch, corrupt)
    vmesh = generate_with_fallback_warning(GmshMesher(), surface, "changed the surface triangles")
    assert calls.count("Netgen") == 1
    assert_same_mesh(vmesh, plain)


@pytest.mark.parametrize("corrupt", [None, move_first_surface_node])
def test_fallback_keeps_the_region_tags(
    monkeypatch: pytest.MonkeyPatch, sphere: tuple[np.ndarray, np.ndarray], corrupt: Callable[[], None] | None
) -> None:
    surface = nest(sphere, [(1.0, 0.0, 1), (0.5, 0.0, 1)])
    plain = GmshMesher(embedded_regions=True, optimize_netgen=False).generate(surface)
    replace_netgen(monkeypatch, corrupt)
    reason = "Netgen optimizer failed" if corrupt is None else "changed the surface triangles"
    vmesh = generate_with_fallback_warning(GmshMesher(embedded_regions=True), surface, reason)
    assert_same_mesh(vmesh, plain)
    assert np.array_equal(vmesh["Region"], plain["Region"])
    unit = compute_enclosed_volume(*sphere)
    assert compute_region_volumes(vmesh) == pytest.approx([unit * (1.0 - 0.5**3), unit * 0.5**3], rel=1e-9)


def test_open_gmsh_session_is_left_as_it_was_after_a_fallback(
    monkeypatch: pytest.MonkeyPatch, sphere: tuple[np.ndarray, np.ndarray]
) -> None:
    surface = make_surface(*sphere)
    plain = GmshMesher(optimize_netgen=False, max_edge_length=3.0).generate(surface)
    user_options = {"Mesh.MeshSizeMax": 7.0, "Mesh.Algorithm3D": 1.0, "Mesh.Optimize": 0.0, "Mesh.RandomSeed": 5.0}
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        for name, value in user_options.items():
            gmsh.option.setNumber(name, value)
        gmsh.model.add("user_model")
        gmsh.model.occ.addBox(100.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        gmsh.model.occ.synchronize()
        models, entities = gmsh.model.list(), gmsh.model.getEntities()
        for corrupt in (None, move_first_surface_node):
            replace_netgen(monkeypatch, corrupt)
            reason = "Netgen optimizer failed" if corrupt is None else "changed the surface triangles"
            vmesh = generate_with_fallback_warning(GmshMesher(max_edge_length=3.0), surface, reason)
            assert_same_mesh(vmesh, plain)  # the session options did not leak into the mesh
            assert gmsh.isInitialized()
            assert gmsh.model.getCurrent() == "user_model"
            assert gmsh.model.list() == models
            assert gmsh.model.getEntities() == entities
            for name, value in user_options.items():
                assert gmsh.option.getNumber(name) == value, name
    finally:
        gmsh.finalize()


def test_runtime_error_when_the_mesh_without_netgen_also_changes_the_surface(
    monkeypatch: pytest.MonkeyPatch, sphere: tuple[np.ndarray, np.ndarray]
) -> None:
    def generate(dim: int = 3) -> None:
        REAL_GENERATE(dim)
        move_first_surface_node()

    monkeypatch.setattr(gmsh.model.mesh, "generate", generate)
    for optimize_netgen, corrupt in ((False, None), (True, None), (True, move_first_surface_node)):
        replace_netgen(monkeypatch, corrupt)
        with pytest.raises(RuntimeError, match="did not keep the surface triangles"):
            GmshMesher(optimize_netgen=optimize_netgen).generate(make_surface(*sphere))
        assert not gmsh.isInitialized()


def test_netgen_runs_by_default_without_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def optimize(method: str = "", *args: object, **kwargs: object) -> None:
        calls.append(method)
        REAL_OPTIMIZE(method, *args, **kwargs)

    monkeypatch.setattr(gmsh.model.mesh, "optimize", optimize)
    surface = SurfaceMesh(LESION)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        optimized = GmshMesher().generate(LESION)
    assert calls == ["Netgen"]
    plain = GmshMesher(optimize_netgen=False).generate(LESION)
    assert calls == ["Netgen"]  # optimize_netgen=False does not call it
    # Netgen changed the interior but kept the surface nodes first and the surface triangles
    assert not (np.array_equal(optimized.nodes, plain.nodes) and np.array_equal(optimized.elements, plain.elements))
    assert np.array_equal(optimized.nodes[: surface.n_nodes], surface.nodes)
    assert position_set(optimized.surface.nodes, optimized.surface.elements) == position_set(
        surface.nodes, surface.elements
    )
    assert optimized.volume == pytest.approx(compute_enclosed_volume(surface.nodes, surface.elements), rel=1e-9)
    x = optimized.nodes[optimized.elements]
    assert np.all(np.linalg.det(x[:, 1:] - x[:, :1]) > 0.0)
