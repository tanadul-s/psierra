from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytetwild
import pyvista as pv

from psierra.mesh.surface import SurfaceMesh
from psierra.mesh.volumetric import VolumetricMesh
from psierra.mesher.io import import_mesh, read_surface

_VOLUME_CELL_TYPES = frozenset(
    {
        pv.CellType.TETRA,
        pv.CellType.PYRAMID,
        pv.CellType.WEDGE,
        pv.CellType.VOXEL,
        pv.CellType.HEXAHEDRON,
        pv.CellType.QUADRATIC_TETRA,
        pv.CellType.QUADRATIC_PYRAMID,
        pv.CellType.QUADRATIC_WEDGE,
        pv.CellType.QUADRATIC_HEXAHEDRON,
    }
)


class TetWildMesher:
    """
    Tetrahedral mesher for raw or imperfect surfaces, using fTetWild through `pytetwild`.

    fTetWild rebuilds the surface within an envelope of relative size `epsilon` and fills the
    interior with tetrahedra, improving them by minimising the AMIPS energy. This lets it accept
    surfaces with holes or self-intersections, such as raw segmentations, with little cleaning.
    Tet10 meshes are obtained by adding mid-edge nodes to the Tet4 mesh.

    Limitations:
    - The mesh is not reproducible: the same input gives a different mesh from run to run, even
      with num_threads=1. Use structured or stored meshes for benchmarks.
    - The input surface triangulation is not kept, and element sizes can be uneven.
    - The output is a single region without material tags.

    References:
    - Hu, Schneider, Wang, Zorin, Panozzo (2020), Fast Tetrahedral Meshing in the Wild,
      ACM Transactions on Graphics 39(4).
    """

    def __init__(
        self,
        order: Literal[1, 2] = 1,
        edge_length_fac: float = 0.05,
        edge_length_abs: float | None = None,
        optimize: bool = True,
        simplify: bool = True,
        epsilon: float = 0.001,
        stop_energy: float = 10.0,
        coarsen: bool = False,
        num_threads: int = 0,
        num_opt_iter: int = 80,
        quiet: bool = True,
        reorder: bool = False,
    ) -> None:
        """
        Parameters:
        -----------
        order : {1, 2}, default=1
            Interpolation order: 1 for linear Tet4 elements, 2 for quadratic Tet10 elements.
        edge_length_fac : float, default=0.05
            Target edge length as a fraction of the bounding box diagonal.
        edge_length_abs : float, optional
            Target edge length in absolute geometric coordinates (overrides edge_length_fac).
        optimize : bool, default=True
            Improve element Jacobians using AMIPS continuous energy optimization.
        simplify : bool, default=True
            Simplify input surface geometry before tetrahedralization.
        epsilon : float, default=0.001
            Envelope tolerance size relative to bounding box.
        stop_energy : float, default=10.0
            Stopping threshold for mesh optimization energy.
        coarsen : bool, default=False
            Coarsen the interior of the mesh while maintaining boundary quality.
        num_threads : int, default=0
            Number of CPU threads to use (0 = all available cores).
        num_opt_iter : int, default=80
            Maximum number of optimization iterations.
        quiet : bool, default=True
            Suppress PyTetWild console output.
        reorder : bool, default=False
            If True, applies Reverse Cuthill-McKee (RCM) node renumbering to minimize
            matrix bandwidth and profile for faster sparse solver execution.
        """
        if order not in (1, 2):
            raise ValueError(f"Order must be 1 (Tet4) or 2 (Tet10), got {order}.")

        self.order = order
        self.edge_length_fac = edge_length_fac
        self.edge_length_abs = edge_length_abs
        self.optimize = optimize
        self.simplify = simplify
        self.epsilon = epsilon
        self.stop_energy = stop_energy
        self.coarsen = coarsen
        self.num_threads = num_threads
        self.num_opt_iter = num_opt_iter
        self.quiet = quiet
        self.reorder = reorder

    def generate(self, source: Path | str | pv.PolyData | SurfaceMesh) -> VolumetricMesh:
        """
        Fills a surface with tetrahedra.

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
            If source is already a volume mesh. Use VolumetricMesh.to_quadratic() or to_linear()
            to change its element order, or pass VolumetricMesh.surface to mesh it again.
        """
        surface = self._extract_surface(source)

        ugrid_tet4 = pytetwild.tetrahedralize_pv(
            surface,
            edge_length_fac=self.edge_length_fac,
            edge_length_abs=self.edge_length_abs,
            optimize=self.optimize,
            simplify=self.simplify,
            epsilon=self.epsilon,
            stop_energy=self.stop_energy,
            coarsen=self.coarsen,
            num_threads=self.num_threads,
            num_opt_iter=self.num_opt_iter,
            quiet=self.quiet,
        )

        vmesh = VolumetricMesh(ugrid_tet4)

        # Clean up temporary file created by fTetWild in working directory
        stray_stl = Path("__tracked_surface.stl")
        if stray_stl.exists():
            try:
                stray_stl.unlink()
            except OSError:
                pass

        # Tet10: add mid-edge nodes, corner nodes are unchanged
        if self.order == 2:
            return vmesh.to_quadratic(reorder=self.reorder)

        return vmesh.reorder_nodes("rcm") if self.reorder else vmesh

    def _extract_surface(self, source: Path | str | pv.PolyData | SurfaceMesh) -> pv.PolyData:
        """Returns the source as a triangulated pv.PolyData surface and rejects volume meshes."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            # read_surface() would silently take the outer surface of a volume mesh file
            if path.exists() and path.suffix.lower() in (".vtu", ".vtk", ".msh"):
                self._reject_volume_mesh(import_mesh(path) if path.suffix.lower() == ".msh" else pv.read(str(path)))
            return read_surface(path)

        if isinstance(source, SurfaceMesh):
            return source.polydata

        if isinstance(source, pv.PolyData):
            pdata = source.copy(deep=True)
            if not pdata.is_all_triangles:
                pdata = pdata.triangulate()
            return pdata.clean()

        self._reject_volume_mesh(source)
        raise TypeError(f"Unsupported source type for tetrahedral generation: {type(source)}.")

    @staticmethod
    def _reject_volume_mesh(mesh: object) -> None:
        """Raises TypeError if mesh contains volume cells."""
        grid = mesh.ugrid if isinstance(mesh, VolumetricMesh) else mesh
        if isinstance(grid, pv.UnstructuredGrid) and _VOLUME_CELL_TYPES & set(grid.cells_dict):
            raise TypeError(
                "TetWildMesher.generate() expects a surface, got a volume mesh. Use "
                "VolumetricMesh.to_quadratic() or to_linear() to change the element order, or pass "
                "VolumetricMesh.surface to mesh it again."
            )
