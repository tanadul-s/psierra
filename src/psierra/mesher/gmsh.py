"""Tetrahedral meshing of clean, closed surfaces with gmsh."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import gmsh
import numpy as np
import pyvista as pv

from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh
from psierra.mesher.check import SurfaceReport
from psierra.mesher.io import extract_surface
from psierra.mesher.parts import SurfaceParts

_TRIANGLE, _TETRAHEDRON = 2, 4  # gmsh element types


class GmshMesher:
    """
    Tetrahedral mesher for clean, closed surfaces, using the HXT algorithm of gmsh (a Delaunay method).

    The surface triangles become the boundary of the mesh unchanged, so contact surfaces and
    neighbouring parts keep their nodes. The surface nodes come first in the mesh, in input order
    (nodes at the same position are merged). Interior nodes are added with spacing taken from the
    surface triangles.

    gmsh runs on one thread with a fixed random seed. The same input and gmsh version then give the
    same mesh on one machine; other gmsh versions may give a different one.

    By default the Netgen optimizer runs after HXT, which raises the mean element quality at a few
    times the run time (trials on patient surfaces: `contracts/surface_cleaning.md` §3). Its result
    is checked like the HXT mesh. If Netgen raises, or the optimized mesh no longer has the surface
    triangles as its boundary, the HXT mesh from before the optimization is returned instead, with a
    `UserWarning`. That mesh is the one `optimize_netgen=False` gives.

    Limitations:
    - The surface must pass `SurfaceReport`, except that thin triangles only give a warning. They
      stay in the mesh, so they limit its quality. Use `TetWildMesher` for surfaces that cannot
      be repaired.
    - One body per surface. Cavities, wound inward, are left empty.
    - Regions are only labelled; `SolidDomain` still uses one material for the whole mesh.

    References:
    - Geuzaine & Remacle (2009), Gmsh: a 3-D finite element mesh generator with built-in pre- and
      post-processing facilities, International Journal for Numerical Methods in Engineering 79(11).
    - Marot, Pellerin, Remacle (2019), One machine, one minute, three billion tetrahedra,
      International Journal for Numerical Methods in Engineering 117(9) (HXT).
    """

    def __init__(
        self,
        order: Literal[1, 2] = 1,
        max_edge_length: float | None = None,
        embedded_regions: bool = False,
        optimize_netgen: bool = True,
        reorder: bool = False,
    ) -> None:
        """
        Parameters:
        -----------
        order : {1, 2}, default=1
            1 for linear Tet4 elements, 2 for quadratic Tet10 elements with straight edges.
        max_edge_length : float, optional
            Upper target for the interior edge length [L]. By default the spacing follows the
            surface triangles. The surface itself is never refined.
        embedded_regions : bool, default=False
            If True, nested parts wound outward (a tumor inside the brain) become regions of the
            mesh. The regions share the nodes and triangles of their interface, and the cell array
            "Region" is 0 in the body and 1, 2, ... in the embedded regions, in the order in which
            they appear in the surface. If False, such parts are refused, because they could also
            be cavities wound the wrong way.
        optimize_netgen : bool, default=True
            Also run the Netgen optimizer. It improves element quality but is slower. If it fails,
            the mesh without it is returned, with a warning.
        reorder : bool, default=False
            If True, applies Reverse Cuthill-McKee (RCM) node renumbering to reduce the matrix
            bandwidth. The surface nodes then no longer come first.
        """
        if order not in (1, 2):
            raise ValueError(f"Order must be 1 (Tet4) or 2 (Tet10), got {order}.")
        if max_edge_length is not None and not (np.isfinite(max_edge_length) and max_edge_length > 0.0):
            raise ValueError(f"max_edge_length must be finite and positive, got {max_edge_length}.")
        self.order = order
        self.max_edge_length = max_edge_length
        self.embedded_regions = embedded_regions
        self.optimize_netgen = optimize_netgen
        self.reorder = reorder

    def generate(self, source: Path | str | pv.PolyData | SurfaceMesh) -> VolumetricMesh:
        """
        Fills a closed surface with tetrahedra.

        Parameters:
        -----------
        source : Path, str, pv.PolyData, or SurfaceMesh
            Surface to mesh, as an object or a file (*.stl, *.step, *.stp, *.ply, *.obj, *.vtp).

        Returns:
        --------
        VolumetricMesh
            Tet4 mesh if order=1, Tet10 mesh if order=2.

        Raises:
        -------
        TypeError
            If source is already a volume mesh.
        ValueError
            If the surface fails a check or contains more than one body.
        RuntimeError
            If gmsh fails or does not keep the surface triangles, also without Netgen.

        Warns:
        ------
        UserWarning
            If the Netgen optimizer fails and the mesh without it is returned.
        """
        surface = SurfaceMesh(extract_surface(source))
        self._check_surface(surface)
        nodes, faces = self._merge_nodes(surface)
        vmesh = self._fill(nodes, faces, SurfaceParts.from_arrays(nodes, faces))
        if self.order == 2:
            return vmesh.to_quadratic(reorder=self.reorder)
        return vmesh.reorder_nodes("rcm") if self.reorder else vmesh

    def _check_surface(self, surface: SurfaceMesh) -> None:
        """Raises ValueError if gmsh cannot fill the surface as one body; warns about thin triangles."""
        report = SurfaceReport.from_surface(surface, embedded_regions=self.embedded_regions)
        thin_only = report.is_closed and report.is_oriented and len(report.intersecting_triangles) == 0
        if not thin_only:
            raise ValueError(
                "The surface cannot be meshed: " + "; ".join(report.issues) + ". Use SurfaceReport to locate the "
                "faults and repair them, or use TetWildMesher."
            )
        if len(report.thin_triangles):
            warnings.warn(
                f"{len(report.thin_triangles)} thin triangle(s) on the surface (smallest altitude "
                f"{report.min_altitude_ratio:.3g} h̄) stay in the mesh and limit its quality",
                UserWarning,
                stacklevel=3,
            )

    @staticmethod
    def _merge_nodes(surface: SurfaceMesh) -> tuple[np.ndarray, np.ndarray]:
        """Nodes used by the surface without duplicates, in input order, and faces indexing them."""
        corners = surface.elements[:, :3]
        used, local = np.unique(corners, return_inverse=True)
        X = surface.nodes[used]
        _, first, merged = np.unique(X, axis=0, return_index=True, return_inverse=True)
        keep = np.sort(first)
        faces = np.searchsorted(keep, first[merged.ravel()])[local.reshape(corners.shape)]
        collapsed = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
        return X[keep], faces[~collapsed]

    def _fill(self, nodes: np.ndarray, faces: np.ndarray, parts: SurfaceParts) -> VolumetricMesh:
        """Runs gmsh on the merged surface."""
        in_solid = parts.in_solid
        bodies = np.flatnonzero((parts.volume > 0.0) & ~in_solid)
        if len(bodies) != 1:
            raise ValueError(f"The surface contains {len(bodies)} separate bodies. Mesh each one on its own.")
        # Region 0 is the body; embedded regions follow in the order of their first triangle
        regions = np.concatenate([bodies, np.flatnonzero((parts.volume > 0.0) & in_solid)])
        is_interface = np.isin(parts.label, regions[1:])
        node_part = np.unique(np.column_stack([faces.ravel(), np.repeat(parts.label, 3)]), axis=0)[:, 0]
        if len(np.unique(node_part)) != len(node_part):
            raise ValueError("Two parts of the surface touch at a common node. Separate them before meshing.")

        options = {
            "General.Terminal": 0,
            "General.NumThreads": 1,
            "Mesh.RandomSeed": 1,
            "Mesh.Algorithm3D": 10,  # HXT; better worst elements than algorithm 1 on the patient surfaces
            "Mesh.ElementOrder": 1,
            "Mesh.Renumber": 0,  # keep the node tags of the input
            "Mesh.Optimize": 1,
            "Mesh.MeshSizeMax": self.max_edge_length if self.max_edge_length is not None else 1e22,
        }
        was_initialized = bool(gmsh.isInitialized())
        if not was_initialized:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        previous = {name: gmsh.option.getNumber(name) for name in options}
        previous_model = gmsh.model.getCurrent()
        try:
            for name, value in options.items():
                gmsh.option.setNumber(name, value)
            gmsh.model.add("psierra_surface_fill")
            loops, n_added = [], 0
            for part in range(len(parts.volume)):
                part_faces = faces[parts.label == part]
                part_nodes = np.unique(part_faces)
                entity = gmsh.model.addDiscreteEntity(2)
                gmsh.model.mesh.addNodes(2, entity, part_nodes + 1, nodes[part_nodes].ravel())
                tags = np.arange(n_added, n_added + len(part_faces)) + 1
                gmsh.model.mesh.addElementsByType(entity, _TRIANGLE, tags, (part_faces + 1).ravel())
                n_added += len(part_faces)
                loops.append(gmsh.model.geo.addSurfaceLoop([entity]))
            # Each region is bounded by its own part and by the parts directly inside it
            volumes = [
                gmsh.model.geo.addVolume([loops[k], *(loops[c] for c in np.flatnonzero(parts.parent == k))])
                for k in regions
            ]
            gmsh.model.geo.synchronize()
            try:
                gmsh.model.mesh.generate(3)
            except Exception as error:
                raise RuntimeError(f"gmsh could not fill the surface: {error}") from error
            # The HXT mesh is copied out first, so it stays available if Netgen fails
            points, tets, region = self._read_mesh(volumes)
            checked, netgen_failure = False, None
            if self.optimize_netgen:
                try:
                    # HXT ignores the option Mesh.OptimizeNetgen, so the optimizer is called directly
                    gmsh.model.mesh.optimize("Netgen")
                except Exception as error:
                    netgen_failure = f"the Netgen optimizer failed ({error})"
                else:
                    optimized = self._read_mesh(volumes)
                    if self._keeps_surface(nodes, faces, is_interface, *optimized):
                        (points, tets, region), checked = optimized, True
                    else:
                        netgen_failure = "the Netgen optimizer changed the surface triangles"
        finally:
            if was_initialized:
                if gmsh.model.getCurrent() == "psierra_surface_fill":
                    gmsh.model.remove()
                gmsh.model.setCurrent(previous_model)
                for name, value in previous.items():
                    gmsh.option.setNumber(name, value)
            else:
                gmsh.finalize()

        if not checked and not self._keeps_surface(nodes, faces, is_interface, points, tets, region):
            raise RuntimeError("gmsh did not keep the surface triangles as the boundaries of the regions.")
        if netgen_failure is not None:
            warnings.warn(
                f"{netgen_failure}; the mesh uses the regular gmsh optimization only",
                UserWarning,
                stacklevel=3,
            )
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, points)
        if self.embedded_regions:
            grid.cell_data["Region"] = region
        return VolumetricMesh(grid)

    @staticmethod
    def _read_mesh(volumes: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nodes, tetrahedra and region index of each tetrahedron in the current gmsh model."""
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        element_nodes = [gmsh.model.mesh.getElementsByType(_TETRAHEDRON, v)[1] for v in volumes]
        # gmsh node tags start at 1; sorting them puts the surface nodes first, in input order
        order = np.argsort(node_tags)
        points = coordinates.reshape(-1, 3)[order]
        tets = np.searchsorted(node_tags[order], np.concatenate(element_nodes)).reshape(-1, 4).astype(np.int64)
        region = np.repeat(np.arange(len(volumes)), [len(tags) // 4 for tags in element_nodes])
        return points, tets, region

    @classmethod
    def _keeps_surface(
        cls,
        nodes: np.ndarray,
        faces: np.ndarray,
        is_interface: np.ndarray,
        points: np.ndarray,
        tets: np.ndarray,
        region: np.ndarray,
    ) -> bool:
        """True if the surface nodes come first, unchanged, and the triangles bound the regions."""
        return np.array_equal(points[: len(nodes)], nodes) and cls._keeps_triangles(faces, is_interface, tets, region)

    @staticmethod
    def _keeps_triangles(faces: np.ndarray, is_interface: np.ndarray, tets: np.ndarray, region: np.ndarray) -> bool:
        """
        True if the interface triangles are exactly the tetrahedron faces between two regions, and
        the other triangles exactly the faces used by one tetrahedron.
        """
        tet_faces = np.sort(np.concatenate([np.delete(tets, k, axis=1) for k in range(4)]), axis=1)
        unique_faces, face_of, count = np.unique(tet_faces, axis=0, return_inverse=True, return_counts=True)
        lowest, highest = np.full(len(count), len(tets)), np.full(len(count), -1)
        np.minimum.at(lowest, face_of.ravel(), np.tile(region, 4))
        np.maximum.at(highest, face_of.ravel(), np.tile(region, 4))
        sorted_faces = np.sort(faces, axis=1)
        return np.array_equal(
            unique_faces[count == 1], np.unique(sorted_faces[~is_interface], axis=0)
        ) and np.array_equal(
            unique_faces[lowest != highest], np.unique(sorted_faces[is_interface], axis=0).reshape(-1, 3)
        )
