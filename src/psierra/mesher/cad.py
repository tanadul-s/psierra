"""Surface triangulation of CAD boundary representations (STEP files) with gmsh."""

from __future__ import annotations

from pathlib import Path

import gmsh
import numpy as np
import pyvista as pv

_TRIANGLE = 2  # gmsh element type of the 3-node triangle


def read_step(
    filepath: Path | str,
    mesh_size: float | None = None,
    min_mesh_size: float | None = None,
    max_mesh_size: float | None = None,
    optimize: bool = True,
    elements_per_circle: int | None = None,
) -> pv.PolyData:
    """
    Reads an ISO 10303 CAD boundary representation file (*.step, *.stp) and triangulates its
    boundary with gmsh (OpenCASCADE import, Frontal-Delaunay surface algorithm).

    With `elements_per_circle` = n, gmsh sets the element size from the exact curvature κ of the
    CAD curves and faces, h = 2π / (n κ), clipped to [`min_mesh_size`, `max_mesh_size`]
    (gmsh option `Mesh.MeshSizeFromCurvature`). A hole of radius R is then resolved by about n
    edges. A flat face has κ = 0 and keeps the size given by the other options, so sharp edges
    between flat faces are not refined. `SurfaceCleaner` uses n with the same meaning for
    triangulated surfaces (`contracts/surface_cleaning.md` §1.1).

    The gmsh options are set for this call only: an open gmsh session gets its options and current
    model back.

    Parameters:
    -----------
    filepath : Path or str
        Path to the STEP/STP CAD model file.
    mesh_size : float, optional
        Target element size [L]: sets both the minimum and the maximum size.
    min_mesh_size : float, optional
        Minimum element size [L]; overrides the minimum from `mesh_size`.
    max_mesh_size : float, optional
        Maximum element size [L]; overrides the maximum from `mesh_size`.
    optimize : bool, default=True
        Whether to optimize the surface triangulation after generation.
    elements_per_circle : int, optional
        Target number of elements per 2π radians of curvature (at least 3). None: no sizing from
        curvature.

    Returns:
    --------
    pv.PolyData
        Triangulated boundary surface.

    Raises:
    -------
    FileNotFoundError
        If the given STEP file does not exist.
    ValueError
        If a size is not finite and positive, or `elements_per_circle` is below 3.
    RuntimeError
        If CAD import or surface meshing fails.

    References:
    -----------
    - Geuzaine & Remacle (2009), Gmsh: a 3-D finite element mesh generator with built-in pre- and
      post-processing facilities, International Journal for Numerical Methods in Engineering 79(11).
    - Gmsh reference manual, section "Mesh element sizes" (sizes from curvature).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CAD STEP file not found: {path}")
    for name, size in (("mesh_size", mesh_size), ("min_mesh_size", min_mesh_size), ("max_mesh_size", max_mesh_size)):
        if size is not None and not (np.isfinite(size) and size > 0.0):
            raise ValueError(f"{name} must be finite and positive, got {size}.")
    is_integer = isinstance(elements_per_circle, int | np.integer) and not isinstance(elements_per_circle, bool)
    if elements_per_circle is not None and not (is_integer and elements_per_circle >= 3):
        raise ValueError(f"elements_per_circle must be an integer of at least 3, got {elements_per_circle}.")

    # Defaults are the gmsh defaults, so an earlier call or session leaves nothing behind
    size_min = min_mesh_size if min_mesh_size is not None else (mesh_size if mesh_size is not None else 0.0)
    size_max = max_mesh_size if max_mesh_size is not None else (mesh_size if mesh_size is not None else 1e22)
    options = {
        "General.Terminal": 0,
        "Mesh.MeshSizeMin": size_min,
        "Mesh.MeshSizeMax": size_max,
        "Mesh.MeshSizeFromCurvature": elements_per_circle if elements_per_circle is not None else 0,
        "Mesh.Algorithm": 6,  # Frontal-Delaunay for surfaces
        "Mesh.Optimize": 1 if optimize else 0,
    }
    was_initialized = bool(gmsh.isInitialized())
    if not was_initialized:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    previous = {name: gmsh.option.getNumber(name) for name in options}
    previous_model = gmsh.model.getCurrent()
    model_name = f"psierra_step_import_{path.stem}"
    try:
        for name, value in options.items():
            gmsh.option.setNumber(name, value)
        gmsh.model.add(model_name)
        try:
            gmsh.model.occ.importShapes(str(path))
            gmsh.model.occ.synchronize()
            gmsh.model.mesh.generate(2)
        except Exception as error:
            raise RuntimeError(f"gmsh could not triangulate the CAD file {path}: {error}") from error

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        triangle_tags = [
            np.asarray(tags, dtype=np.int64)
            for element_type, tags in zip(*gmsh.model.mesh.getElements(dim=2)[::2], strict=True)
            if element_type == _TRIANGLE
        ]
    finally:
        if was_initialized:
            if gmsh.model.getCurrent() == model_name:
                gmsh.model.remove()
            gmsh.model.setCurrent(previous_model)
            for name, value in previous.items():
                gmsh.option.setNumber(name, value)
        else:
            gmsh.finalize()

    if not triangle_tags:
        raise RuntimeError(f"No surface triangles could be generated from the CAD file {path}.")
    # Map the 1-based gmsh node tags to 0-based indices
    order = np.argsort(node_tags)
    triangles = order[np.searchsorted(node_tags[order], np.concatenate(triangle_tags))].reshape(-1, 3)
    return pv.PolyData.from_regular_faces(coords, triangles).clean().triangulate()
