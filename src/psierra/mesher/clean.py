"""Cleaning and isotropic remeshing of raw segmentation surfaces before volume meshing.

Pipeline (contract `.claude/memory/contracts/surface_cleaning.md` §1):

    raw surface ─ clean ─ remesh ─ (refine) ─ check ─┬─ passed ─────────────────> result
                                       ▲             └─ faults ─ local repair ─┐
                                       └───────────────────────────────────────┘  at most max_repairs
                                                                                   times

1. Clean: merge vertices closer than 0.01 L; remove duplicate, zero-area and folded triangles and
   T-vertices; repair non-manifold edges and vertices; close holes of at most `max_hole_edges`
   edges; orient each part coherently, outer parts outward.
2. Remesh: isotropic explicit remeshing to edge length L (Botsch & Kobbelt 2004). Edges longer
   than 4L/3 are split, edges shorter than 4L/5 collapsed, edges swapped toward valence 6, nodes
   smoothed tangentially and projected back onto the cleaned surface.
3. Refine (optional): with n = `elements_per_circle`, an area of largest curvature κ needs edge
   length 2π / (n κ). Triangles with a node where

       κ L > 2π / n,     κ = |H| + sqrt(max(H^2 - K, 0))      (`SurfaceCurvature`)

   are remeshed to `refined_edge_length` L_r. The selection is made on the remesh at L; then the
   cleaned surface is remeshed to L_r and the triangles outside the selection are coarsened back
   to L, so that refined nodes are projected onto the input and not onto the coarse facets. On a
   sharp edge the discrete κ grows like 1/L, so sharp edges are refined too.
4. Check with `SurfaceReport`.
5. Local repair: the faulty triangles and every triangle sharing a node with them are deleted
   (only the faulty ones if the ring would cut a part in two), step 1 closes the hole and drops
   parts of area below 2 L^2 within 2 L of the deleted triangles (fragments the repair broke
   off), and the patch within 2 L of the deleted triangles is remeshed with 3 iterations (to L_r
   where step 3 selects it). The rest of the surface does not move. This is the manual "delete,
   close the hole" step.
6. Rescue (optional, only if steps 1-5 fail): the input is replaced by a new closed surface and
   steps 1-5 run on it. "wrap": alpha wrapping with alpha = L and offset 0.05 L (Portaneri et al.
   2022); holes wider than alpha let the wrap enter the body. "tetwild": the boundary of a
   `TetWildMesher` mesh with edge length L; slow and not repeatable, so it runs up to 3 times
   until steps 1-5 succeed. Both lose nested parts, so a
   rescue refuses an input with more than one part. A rescued body with mean thickness
   3|V|/A < L, before or after steps 1-5, is refused: it is the shell a wrap leaves when it
   enters the body.

The surface moves. The result reports by how much, as the distance from each node of the input
to the result and from each node of the result to the input:

    d(x, S) = min_{y in S} |x - y|      [L]

Acceleration: pymeshlab (VCGlib, C++) runs the cleaning and remeshing; each step starts from
numpy arrays in a new `MeshSet`, so no filter state carries over (§3.1). Distances use VTK's
cell locator (`vtkImplicitPolyDataDistance`). Parts are matched by a k-d tree on the nodes.

References:
- Botsch & Kobbelt (2004), A Remeshing Approach to Multiresolution Modeling, Symposium on
  Geometry Processing (isotropic explicit remeshing).
- Botsch et al. (2010), Polygon Mesh Processing, ch. 6 (remeshing) and ch. 8 (repair).
- Cignoni et al. (2008), MeshLab: an Open-Source Mesh Processing Tool, Eurographics Italian
  Chapter Conference.
- Meyer, Desbrun, Schröder & Barr (2003), Discrete Differential-Geometry Operators for
  Triangulated 2-Manifolds (curvature for refinement).
- Portaneri, Rouxel-Labbé, Hemmer, Cohen-Steiner & Alliez (2022), Alpha Wrapping with an Offset,
  ACM Transactions on Graphics 41(4).
- Hu, Schneider, Wang, Zorin & Panozzo (2020), Fast Tetrahedral Meshing in the Wild, ACM
  Transactions on Graphics 39(4).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pymeshlab
import pyvista as pv
from scipy.sparse import coo_matrix, csgraph
from scipy.spatial import cKDTree

from psierra.mesh.surface import SurfaceMesh
from psierra.mesher.check import SurfaceReport
from psierra.mesher.curvature import SurfaceCurvature
from psierra.mesher.io import extract_surface
from psierra.mesher.parts import SurfaceParts

_MERGE_RATIO = 0.01  # merge distance / L
_SURFACE_DISTANCE_RATIO = 0.25  # largest distance a remeshing step may move the surface / L
_REMESH_ITERATIONS, _REPAIR_ITERATIONS = 10, 3
_VOLUME_WARNING = 0.1  # relative volume change that gives a warning
_WRAP_OFFSET_RATIO = 0.05  # alpha-wrap offset / L
_TETWILD_ATTEMPTS = 3  # TetWild runs per rescue; its output differs from run to run
_FRAGMENT_AREA_RATIO = 2.0  # parts smaller than this x L^2 after a repair pass are dropped


class SurfaceCleaningError(ValueError):
    """
    Raised when the cleaned surface still fails `SurfaceReport`.

    Attributes:
    -----------
    surface : SurfaceMesh
        Last state of the surface, to inspect (e.g. in ParaView).
    report : SurfaceReport
        Check of that surface.
    """

    def __init__(self, message: str, surface: SurfaceMesh, report: SurfaceReport) -> None:
        super().__init__(message)
        self.surface = surface
        self.report = report


@dataclass(frozen=True)
class CleaningResult:
    """
    Cleaned surface and how far it is from the input.

    Attributes:
    -----------
    surface : SurfaceMesh
        Cleaned, remeshed surface. Its parts appear in the order of the input parts.
    report : SurfaceReport
        Check of `surface`; always passed.
    n_repairs : int
        Local repairs needed.
    rescue : str or None
        Rescue that produced the result ("wrap" or "tetwild"), or None if none was needed.
    distance_median, distance_p99, distance_max : float
        Median, 99th percentile and largest distance [L] between input and result, over the nodes
        of both, each measured to the other surface.
    volume_change : float or None
        (|V_result| - |V_input|) / |V_input| [-], with V = (1/6) sum_f x0 . (x1 x x2) the signed
        volume of all parts; |V| makes an input wound inward comparable. None if the input was not
        closed and consistently wound.
    """

    surface: SurfaceMesh
    report: SurfaceReport
    n_repairs: int
    rescue: str | None
    distance_median: float
    distance_p99: float
    distance_max: float
    volume_change: float | None

    def __str__(self) -> str:
        volume = "not defined (input not closed)" if self.volume_change is None else f"{self.volume_change:+.2%}"
        return (
            f"Cleaned surface: {self.surface.n_nodes} nodes, {self.surface.n_elements} triangles, "
            f"passed all checks (smallest altitude {self.report.min_altitude_ratio:.3g} h̄)\n"
            f"  local repairs: {self.n_repairs}; rescue: {self.rescue or 'none'}\n"
            f"  moved: median {self.distance_median:.3g}, p99 {self.distance_p99:.3g}, "
            f"max {self.distance_max:.3g} (input length units)\n"
            f"  volume change: {volume}"
        )


class SurfaceCleaner:
    """
    Turns a raw segmentation surface into one that passes `SurfaceReport`, for `GmshMesher`.

        result = SurfaceCleaner(edge_length=3.5).clean("brain.stl")
        mesh = GmshMesher(embedded_regions=True).generate(result.surface)

    The same input and pymeshlab version give the same nodes on one machine. The cleaner never
    returns a faulty surface: if faults remain it raises `SurfaceCleaningError` with the last
    surface attached.

    Every length is derived from the target edge length L, so the result scales with the input:
    vertices closer than 0.01 L are merged, and a remeshing step may move the surface by at most
    0.25 of its target length (L, or L_r where refined) from the surface it is given.

    Limitations:
    - A surface with several separate bodies stays one; `GmshMesher` refuses it. A separate open
      sheet (debris) counts as a part, and its loss raises an error.
    - Sharp edges are rounded unless `feature_angle` is set.
    - The "tetwild" rescue is not repeatable. If its surface cannot be cleaned, TetWild runs again,
      up to 3 times in total, with a warning each time. Every attempt passes the same checks.
    """

    def __init__(
        self,
        edge_length: float,
        embedded_regions: bool = False,
        feature_angle: float | None = None,
        elements_per_circle: int | None = None,
        refined_edge_length: float | None = None,
        max_hole_edges: int = 100,
        max_repairs: int = 4,
        rescue: Literal["wrap", "tetwild"] | None = None,
    ) -> None:
        """
        Parameters:
        -----------
        edge_length : float
            Target edge length L [L].
        embedded_regions : bool, default=False
            Accept nested parts wound outward (a tumor inside the brain), as in `GmshMesher`.
        feature_angle : float, optional
            Edges whose faces meet at more than this angle [deg] are kept sharp. None keeps none:
            on segmented bone, kept edges also kept slivers (contract decision S1).
        elements_per_circle : int, optional
            n: refine where κ L > 2π / n, as gmsh's `Mesh.MeshSizeFromCurvature` and `read_step`
            (at least 3). None: no refinement.
        refined_edge_length : float, optional
            L_r [L] in refined areas, below `edge_length`; default L / 2. Needs
            `elements_per_circle`.
        max_hole_edges : int, default=100
            Holes with more boundary edges stay open, and the cleaning fails.
        max_repairs : int, default=4
            Local repairs before giving up.
        rescue : {"wrap", "tetwild"}, optional
            Replace the surface by a new closed one if cleaning fails (contract §1.2). Only for an
            input with one connected part.

        Raises:
        -------
        ValueError
            If a parameter is out of range.
        """
        if isinstance(edge_length, bool) or not (np.isfinite(edge_length) and edge_length > 0.0):
            raise ValueError(f"edge_length must be finite and positive, got {edge_length}.")
        if feature_angle is not None and not (0.0 < feature_angle < 180.0):
            raise ValueError(f"feature_angle must lie in (0, 180) degrees, got {feature_angle}.")
        if elements_per_circle is not None and not (_is_integer(elements_per_circle) and elements_per_circle >= 3):
            raise ValueError(f"elements_per_circle must be an integer of at least 3, got {elements_per_circle}.")
        if refined_edge_length is not None:
            if elements_per_circle is None:
                raise ValueError("refined_edge_length needs elements_per_circle.")
            if isinstance(refined_edge_length, bool) or not (
                np.isfinite(refined_edge_length) and 0.0 < refined_edge_length < edge_length
            ):
                raise ValueError(
                    f"refined_edge_length must be positive and below edge_length={edge_length}, "
                    f"got {refined_edge_length}."
                )
        if rescue not in (None, "wrap", "tetwild"):
            raise ValueError(f"rescue must be 'wrap', 'tetwild' or None, got {rescue!r}.")
        if not (_is_integer(max_hole_edges) and max_hole_edges >= 3):
            raise ValueError(f"max_hole_edges must be an integer of at least 3, got {max_hole_edges}.")
        if not (_is_integer(max_repairs) and max_repairs >= 0):
            raise ValueError(f"max_repairs must be a non-negative integer, got {max_repairs}.")
        self.edge_length = float(edge_length)
        self.embedded_regions = embedded_regions
        self.feature_angle = feature_angle
        self.elements_per_circle = None if elements_per_circle is None else int(elements_per_circle)
        if refined_edge_length is None and elements_per_circle is not None:
            refined_edge_length = edge_length / 2.0
        self.refined_edge_length = None if refined_edge_length is None else float(refined_edge_length)
        self.max_hole_edges = int(max_hole_edges)
        self.max_repairs = int(max_repairs)
        self.rescue = rescue

    def clean(self, source: Path | str | pv.PolyData | SurfaceMesh) -> CleaningResult:
        """
        Cleans, remeshes, checks and locally repairs a surface.

        Parameters:
        -----------
        source : Path, str, pv.PolyData, or SurfaceMesh
            Surface, as an object or a file (*.stl, *.ply, *.obj, *.vtp, ...).

        Returns:
        --------
        CleaningResult

        Raises:
        -------
        TypeError
            If source is a volume mesh.
        ValueError
            If no triangle has three distinct corners, or a rescue is set and the input has more
            than one connected part.
        SurfaceCleaningError
            If faults remain after `max_repairs` local repairs (and after the rescue, if set),
            nested parts are found without `embedded_regions`, or parts disappear, merge or split.

        Warns:
        ------
        UserWarning
            If the enclosed volume |V| of the input, or of one of its closed parts, changes by more
            than 10 %, or if a "tetwild" rescue has to be repeated.
        """
        surface = SurfaceMesh(extract_surface(source))
        input_nodes = np.asarray(surface.nodes, dtype=np.float64)
        input_faces = _drop_collapsed(input_nodes, np.asarray(surface.elements[:, :3], dtype=np.int64))
        if len(input_faces) == 0:
            raise ValueError("The surface has no triangles with three distinct corners.")
        input_volume = _closed_volume(input_nodes, input_faces)

        merged_nodes, merged_faces = self._merge(input_nodes, input_faces)
        reference_label = SurfaceParts.compute_labels(merged_faces)[0]
        reference_volume = [
            _closed_volume(merged_nodes, merged_faces[reference_label == k]) for k in range(reference_label.max() + 1)
        ]

        if self.rescue is not None and len(reference_volume) > 1:
            raise ValueError(
                f"A rescue loses nested parts, so it needs one connected part; the input has {len(reference_volume)}. "
                "Clean each part on its own."
            )

        reference = (merged_nodes, merged_faces, reference_label)
        rescue = None
        try:
            nodes, faces, n_repairs, report = self._clean_and_repair(merged_nodes, merged_faces, reference)
        except SurfaceCleaningError as error:
            if self.rescue is None:
                raise
            rescue = self.rescue
            attempts = _TETWILD_ATTEMPTS if rescue == "tetwild" else 1  # wrapping would only repeat itself
            for attempt in range(1, attempts + 1):
                try:
                    nodes, faces = self._compute_rescue(merged_nodes, merged_faces)
                    self._raise_if_shell(nodes, faces)  # before cleaning, which can fail on a shell first
                    nodes, faces, n_repairs, report = self._clean_and_repair(nodes, faces, reference)
                    self._raise_if_shell(nodes, faces)
                    break
                except SurfaceCleaningError as second:
                    if attempt == attempts:
                        tried = f" ({attempts} attempts)" if attempts > 1 else ""
                        raise SurfaceCleaningError(
                            f"Cleaning failed ({error}), and again after the {rescue!r} rescue{tried}: {second}",
                            second.surface,
                            second.report,
                        ) from error
                    warnings.warn(
                        f"TetWild rescue attempt {attempt} of {attempts} gave a surface that could not be "
                        f"cleaned; running TetWild again. Reason: {second}",
                        UserWarning,
                        stacklevel=2,
                    )

        distances = np.concatenate(
            [
                _distance_to(input_nodes[np.unique(input_faces)], nodes, faces),
                _distance_to(nodes, input_nodes, input_faces),
            ]
        )
        volume_change = None
        changes = []
        if input_volume is not None:
            volume_change = (abs(_signed_volume(nodes, faces)) - abs(input_volume)) / abs(input_volume)
            if abs(volume_change) > _VOLUME_WARNING:
                changes.append(f"enclosed volume {volume_change:+.1%}")
        # After _match_parts, part k of the result is part k of the input
        label = SurfaceParts.compute_labels(faces)[0]
        for k, before in enumerate(reference_volume):
            if before is not None and len(reference_volume) > 1:
                change = (abs(_signed_volume(nodes, faces[label == k])) - abs(before)) / abs(before)
                if abs(change) > _VOLUME_WARNING:
                    changes.append(f"part {k} {change:+.1%}")
        if changes:
            warnings.warn(
                "The volume changed during cleaning (" + ", ".join(changes) + "); check the result.",
                UserWarning,
                stacklevel=2,
            )
        return CleaningResult(
            surface=_to_surface(nodes, faces),
            report=report,
            n_repairs=n_repairs,
            rescue=rescue,
            distance_median=float(np.median(distances)),
            distance_p99=float(np.percentile(distances, 99.0)),
            distance_max=float(distances.max()),
            volume_change=volume_change,
        )

    def compute_refined_triangles(self, surface: SurfaceMesh) -> np.ndarray:
        """
        Indices of the triangles that refinement would remesh to L_r: those with a node where
        κ L > 2π / n (step 3). Empty without `elements_per_circle`.
        """
        nodes = np.asarray(surface.nodes, dtype=np.float64)
        faces = np.asarray(surface.elements[:, :3], dtype=np.int64)
        return np.flatnonzero(self._select_refined(nodes, faces))

    def _select_refined(self, nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Boolean mask (F,) of the triangles to refine."""
        if self.elements_per_circle is None:
            return np.zeros(len(faces), dtype=bool)
        kappa = SurfaceCurvature.from_arrays(nodes, faces).largest
        return np.any(kappa[faces] * self.edge_length > 2.0 * np.pi / self.elements_per_circle, axis=1)

    def _clean_and_repair(
        self, nodes: np.ndarray, faces: np.ndarray, reference: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, int, SurfaceReport]:
        """
        Steps 1-5 on (nodes, faces); parts are matched to `reference` (nodes, faces, part label).

        A local repair remeshes only the patch within 2 L of the deleted triangles: remeshing
        projects onto the mesh it is given, so remeshing the whole surface again would move it
        away from the input a little with every repair.
        """
        nodes, faces = self._clean(nodes, faces, deleted=None)
        nodes, faces = self._refine(nodes, faces, self._remesh(nodes, faces, _REMESH_ITERATIONS))
        n_repairs = 0
        while True:
            nodes, faces = self._match_parts(nodes, faces, *reference)
            report = SurfaceReport.from_surface(_to_surface(nodes, faces), embedded_regions=self.embedded_regions)
            if report.passed:
                return nodes, faces, n_repairs, report
            self._raise_if_unrepairable(nodes, faces, report, n_repairs)
            nodes, faces, deleted = self._delete_with_ring(nodes, faces, report)
            nodes, faces = self._clean(nodes, faces, deleted=deleted)
            nodes, faces = self._remesh(nodes, faces, _REPAIR_ITERATIONS, selected=self._near(nodes, faces, deleted))
            if self.elements_per_circle is not None:
                selected = self._select_refined(nodes, faces) & self._near(nodes, faces, deleted)
                if selected.any():
                    nodes, faces = self._remesh(
                        nodes, faces, _REPAIR_ITERATIONS, target=self.refined_edge_length, selected=selected
                    )
            n_repairs += 1

    def _near(self, nodes: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Mask (F,) of the triangles whose centroid lies within 2 L of one of `points`."""
        distance, _ = cKDTree(points).query(nodes[faces].mean(axis=1), distance_upper_bound=2.0 * self.edge_length)
        return np.isfinite(distance)

    def _raise_if_shell(self, nodes: np.ndarray, faces: np.ndarray) -> None:
        """
        Raises if the rescued body is thinner than L on average: mean thickness t = 3 |V| / A, which
        is R for a sphere and 1.5 r for a long tube. A wrap that entered through holes wider than
        alpha encloses only a thin shell around the input.
        """
        tri = nodes[faces]
        area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2.0)
        thickness = 3.0 * abs(_signed_volume(nodes, faces)) / area
        if thickness < self.edge_length:
            raise SurfaceCleaningError(
                f"The rescued surface encloses a body of mean thickness 3|V|/A = {thickness:.3g}, less than "
                f"edge_length={self.edge_length:g}: it is a thin shell around the input, not the body. "
                + (
                    "The wrap entered through holes wider than alpha = edge_length; try rescue='tetwild'."
                    if self.rescue == "wrap"
                    else ""
                ),
                _to_surface(nodes, faces),
                SurfaceReport.from_surface(_to_surface(nodes, faces), embedded_regions=self.embedded_regions),
            )

    def _compute_rescue(self, nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Step 6: a new closed surface around the input, by alpha wrapping or TetWild."""
        if self.rescue == "wrap":
            ms = _mesh_set(nodes, faces)
            ms.generate_alpha_wrap(
                alpha=pymeshlab.PureValue(self.edge_length),
                offset=pymeshlab.PureValue(_WRAP_OFFSET_RATIO * self.edge_length),
            )
            return _arrays(ms)
        from psierra.mesher.tetwild import TetWildMesher  # imported here: loading pytetwild is slow

        boundary = TetWildMesher(edge_length_abs=self.edge_length).generate(_to_surface(nodes, faces)).surface
        return np.asarray(boundary.nodes, dtype=np.float64), np.asarray(boundary.elements[:, :3], dtype=np.int64)

    def _merge(self, nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Merges vertices closer than 0.01 L and removes duplicate and collapsed triangles."""
        ms = _mesh_set(nodes, faces)
        ms.meshing_merge_close_vertices(threshold=pymeshlab.PureValue(_MERGE_RATIO * self.edge_length))
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        ms.meshing_remove_unreferenced_vertices()
        return _arrays(ms)

    def _clean(self, nodes: np.ndarray, faces: np.ndarray, deleted: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """
        Step 1: topological cleaning, hole closing and orientation. In a repair pass, `deleted` holds
        the centroids (D, 3) of the deleted triangles; None in the first pass. Raises if a hole with more than
        `max_hole_edges` edges is left. Holes are counted here, before remeshing changes their
        border: on the input at its own resolution, or after the deletion of a local repair.
        """
        ms = _mesh_set(nodes, faces)
        ms.meshing_merge_close_vertices(threshold=pymeshlab.PureValue(_MERGE_RATIO * self.edge_length))
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        ms.meshing_remove_folded_faces()
        ms.meshing_remove_t_vertices(method="Edge Collapse", threshold=40.0, repeat=True)
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_repair_non_manifold_vertices(vertdispratio=0.0)
        ms.meshing_remove_unreferenced_vertices()
        ms.meshing_close_holes(
            maxholesize=self.max_hole_edges + 1,  # pymeshlab closes holes with fewer edges than this
            selected=False,
            newfaceselected=False,
            selfintersection=True,
            refinehole=False,
        )
        ms.meshing_repair_non_manifold_edges(method="Remove Faces")
        ms.meshing_remove_unreferenced_vertices()
        ms.meshing_re_orient_faces_coherently()
        nodes, faces = _arrays(ms)
        if deleted is not None:
            # Fragments of a few triangles that this repair broke off: small parts with a triangle
            # within 2 L of the deleted ones. Parts elsewhere are left alone, and an input part this
            # small is still reported by _match_parts as disappeared
            label = SurfaceParts.compute_labels(faces)[0]
            tri = nodes[faces]
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2.0
            small = np.bincount(label, weights=area) < _FRAGMENT_AREA_RATIO * self.edge_length**2
            touched = np.zeros(len(small), dtype=bool)
            touched[label[self._near(nodes, faces, deleted)]] = True
            faces = faces[~(small & touched)[label]]
        hole_size = _hole_sizes(_open_edges(faces))
        if np.any(hole_size > self.max_hole_edges):
            surface = _to_surface(nodes, faces)
            report = SurfaceReport.from_surface(surface, embedded_regions=self.embedded_regions)
            where = "local repair opened" if deleted is not None else "the surface has"
            raise SurfaceCleaningError(
                f"After hole closing, {where} a hole with {hole_size.max()} edges, more than max_hole_edges="
                f"{self.max_hole_edges}; it stays open. Faults: " + "; ".join(report.issues) + ".",
                surface,
                report,
            )
        return nodes, _orient_outer_parts(nodes, faces)

    def _remesh(
        self,
        nodes: np.ndarray,
        faces: np.ndarray,
        iterations: int,
        target: float | None = None,
        selected: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Step 2: isotropic explicit remeshing to `target` (default L), of the `selected` triangles
        only if given. Every argument is passed, every time (§3.1: `selectedonly` stays on).
        """
        target = self.edge_length if target is None else target
        ms = _mesh_set(nodes, faces, selected)
        if selected is not None:
            ms.compute_selection_by_condition_per_face(condselect="(fq > 0.5)")
        ms.meshing_isotropic_explicit_remeshing(
            iterations=iterations,
            adaptive=False,
            selectedonly=selected is not None,
            targetlen=pymeshlab.PureValue(target),
            featuredeg=self.feature_angle if self.feature_angle is not None else 180.0,
            checksurfdist=True,
            maxsurfdist=pymeshlab.PureValue(_SURFACE_DISTANCE_RATIO * target),
            splitflag=True,
            collapseflag=True,
            swapflag=True,
            smoothflag=True,
            reprojectflag=True,
        )
        ms.meshing_remove_unreferenced_vertices()
        return _arrays(ms)

    def _refine(
        self, nodes: np.ndarray, faces: np.ndarray, coarse: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Step 3. The triangles to refine are selected on the remesh at L (`coarse`): curvature at
        the scale L, not the noise of the input. Then the cleaned input (nodes, faces) is remeshed
        to L_r, so the refined nodes are projected onto the input and not onto the coarse facets,
        and the triangles away from the selection are coarsened back to L. Returns `coarse` if
        nothing is selected.
        """
        selected = self._select_refined(*coarse)
        if not selected.any():
            return coarse
        fine_nodes, fine_faces = self._remesh(nodes, faces, _REMESH_ITERATIONS, target=self.refined_edge_length)
        coarse_nodes, coarse_faces = coarse
        _, nearest = cKDTree(coarse_nodes[coarse_faces].mean(axis=1)).query(fine_nodes[fine_faces].mean(axis=1))
        return self._remesh(fine_nodes, fine_faces, _REMESH_ITERATIONS, selected=~selected[nearest])

    def _match_parts(
        self,
        nodes: np.ndarray,
        faces: np.ndarray,
        reference_nodes: np.ndarray,
        reference_faces: np.ndarray,
        reference_label: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Matches each part to the input part that owns most of its nearest input nodes, and orders
        faces and nodes by input part. Raises if a part disappeared, two parts merged or a part split.
        """
        label = SurfaceParts.compute_labels(faces)[0]
        node_part = np.full(len(reference_nodes), -1)
        node_part[reference_faces.ravel()] = np.repeat(reference_label, 3)
        _, nearest = cKDTree(reference_nodes).query(nodes)
        n_parts, n_reference = label.max() + 1, reference_label.max() + 1
        votes = np.zeros((n_parts, n_reference), dtype=np.int64)
        face_votes = node_part[nearest[faces]]  # (F, 3) input part nearest to each corner
        np.add.at(votes, (np.repeat(label, 3), face_votes.ravel()), 1)
        match = votes.argmax(axis=1)
        if n_parts != n_reference or len(np.unique(match)) != n_parts:
            report = SurfaceReport.from_surface(_to_surface(nodes, faces), embedded_regions=self.embedded_regions)
            raise SurfaceCleaningError(
                f"The input has {n_reference} connected part(s), the cleaned surface {n_parts}, matching "
                f"{len(np.unique(match))} of them: parts disappeared, merged or split. A part much thinner than "
                "edge_length, or two parts closer than edge_length, need a smaller edge_length.",
                _to_surface(nodes, faces),
                report,
            )
        face_order = np.argsort(match[label], kind="stable")
        faces = faces[face_order]
        used, first = np.unique(faces.ravel(), return_index=True)
        node_order = used[np.argsort(first)]
        renumber = np.empty(len(nodes), dtype=np.int64)
        renumber[node_order] = np.arange(len(node_order))
        return nodes[node_order], renumber[faces]

    def _raise_if_unrepairable(
        self, nodes: np.ndarray, faces: np.ndarray, report: SurfaceReport, n_repairs: int
    ) -> None:
        """Raises SurfaceCleaningError if local repair is used up or cannot change the faults."""
        surface = _to_surface(nodes, faces)
        if not self.embedded_regions and len(report.nested_triangles) and _only_nested(report):
            raise SurfaceCleaningError(
                "The surface contains nested parts wound like outer surfaces (an embedded region such as a "
                "tumor, or a cavity with flipped normals). Set embedded_regions=True if they are regions.",
                surface,
                report,
            )
        if n_repairs >= self.max_repairs:
            raise SurfaceCleaningError(
                f"The surface still fails after {n_repairs} local repair(s): " + "; ".join(report.issues) + ".",
                surface,
                report,
            )
        if len(self._faulty_triangles(faces, report)) == 0:
            raise SurfaceCleaningError(
                "Local repair cannot fix the remaining faults: " + "; ".join(report.issues) + ".",
                surface,
                report,
            )

    def _faulty_triangles(self, faces: np.ndarray, report: SurfaceReport) -> np.ndarray:
        """
        Intersecting and thin triangles, and triangles at non-manifold, misoriented or open edges.
        An open edge borders a hole that hole closing declined; `_clean` has already refused holes
        larger than `max_hole_edges`.
        """
        bad_edges = np.concatenate([report.nonmanifold_edges, report.misoriented_edges, report.open_edges])
        bad_edges = bad_edges.reshape(-1, 2)
        at_bad_edge = np.empty(0, dtype=np.int64)
        if len(bad_edges):
            # Edge (a, b), a < b, as the key a * N + b
            n = max(int(faces.max()), int(bad_edges.max())) + 1
            edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=2)
            bad = np.sort(bad_edges, axis=1)
            hits = np.isin(edges[..., 0] * n + edges[..., 1], bad[:, 0] * n + bad[:, 1])
            at_bad_edge = np.flatnonzero(hits.any(axis=1))
        return np.unique(np.concatenate([report.intersecting_triangles, report.thin_triangles, at_bad_edge]))

    def _delete_with_ring(
        self, nodes: np.ndarray, faces: np.ndarray, report: SurfaceReport
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Deletes the faulty triangles and every triangle sharing a node with them. If deleting the
        ring would cut a part in two (a thin neck), only the faulty triangles are deleted. Returns
        the nodes, the remaining faces and the centroids (D, 3) of the deleted triangles.
        """
        faulty = self._faulty_triangles(faces, report)
        delete = np.isin(faces, np.unique(faces[faulty])).any(axis=1)
        n_parts = SurfaceParts.compute_labels(faces)[0].max() + 1
        if SurfaceParts.compute_labels(faces[~delete])[0].max() + 1 > n_parts:
            delete = np.zeros(len(faces), dtype=bool)
            delete[faulty] = True
        return nodes, faces[~delete], nodes[faces[delete]].mean(axis=1)


def _is_integer(value: object) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


def _hole_of_edge(open_edges: np.ndarray) -> np.ndarray:
    """Index of the hole (connected border loop) of each open edge (E, 2)."""
    if len(open_edges) == 0:
        return np.empty(0, dtype=np.int64)
    nodes, local = np.unique(open_edges, return_inverse=True)
    local = local.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(local)), (local[:, 0], local[:, 1])), shape=(len(nodes), len(nodes)))
    return csgraph.connected_components(graph, directed=False)[1][local[:, 0]]


def _open_edges(faces: np.ndarray) -> np.ndarray:
    """Edges (E, 2) used by exactly one triangle."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    return unique[count == 1]


def _hole_sizes(open_edges: np.ndarray) -> np.ndarray:
    """Number of edges of each hole."""
    return np.bincount(_hole_of_edge(open_edges.reshape(-1, 2)))


def _only_nested(report: SurfaceReport) -> bool:
    """True if nested parts are the only fault, so that repair cannot help."""
    return (
        report.is_closed
        and len(report.misoriented_edges) == 0
        and len(report.inward_triangles) == 0
        and len(report.intersecting_triangles) == 0
        and len(report.thin_triangles) == 0
    )


def _mesh_set(nodes: np.ndarray, faces: np.ndarray, selected: np.ndarray | None = None) -> pymeshlab.MeshSet:
    """A new MeshSet with one mesh; `selected` (F,) is stored as face quality 1 or 0."""
    ms = pymeshlab.MeshSet()
    if selected is None:
        mesh = pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(nodes), face_matrix=np.ascontiguousarray(faces))
    else:
        mesh = pymeshlab.Mesh(
            vertex_matrix=np.ascontiguousarray(nodes),
            face_matrix=np.ascontiguousarray(faces),
            f_scalar_array=np.asarray(selected, dtype=np.float64),
        )
    ms.add_mesh(mesh)
    return ms


def _arrays(ms: pymeshlab.MeshSet) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the current mesh's arrays; the mesh is invalid once its MeshSet is gone (§3.1)."""
    mesh = ms.current_mesh()
    return np.array(mesh.vertex_matrix(), dtype=np.float64), np.array(mesh.face_matrix(), dtype=np.int64)


def _to_surface(nodes: np.ndarray, faces: np.ndarray) -> SurfaceMesh:
    return SurfaceMesh(pv.PolyData.from_regular_faces(nodes, faces))


def _drop_collapsed(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Faces whose three corners are at distinct positions."""
    _, merged = np.unique(nodes, axis=0, return_inverse=True)
    f = merged.ravel()[faces]
    return faces[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def _signed_volume(nodes: np.ndarray, faces: np.ndarray) -> float:
    """V = (1/6) sum_f x0 . (x1 x x2) [L^3]."""
    tri = nodes[faces]
    return float(np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0)


def _closed_volume(nodes: np.ndarray, faces: np.ndarray) -> float | None:
    """Signed enclosed volume, or None if some edge does not have exactly two oppositely wound faces."""
    _, merged = np.unique(nodes, axis=0, return_inverse=True)
    f = merged.ravel()[faces]
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, edge_of = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    edge_of = edge_of.ravel()
    n_faces = np.bincount(edge_of)
    n_forward = np.bincount(edge_of[directed[:, 0] < directed[:, 1]], minlength=len(n_faces))
    if np.any(n_faces != 2) or np.any(n_forward != 1):
        return None
    return _signed_volume(nodes, faces)


def _orient_outer_parts(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    Flips closed parts that lie in no other part and enclose a negative volume. Nested parts keep
    their winding: the geometry cannot tell a flipped cavity from an embedded region. If nesting is
    undefined because a part is folded flat, all parts keep their winding; `SurfaceReport` reports it.
    """
    label = SurfaceParts.compute_labels(faces)[0]
    flip = np.zeros(label.max() + 1, dtype=bool)
    for part in range(len(flip)):
        part_faces = faces[label == part]
        if _closed_volume(nodes, part_faces) is not None:
            flip[part] = True
    if not flip.any():
        return faces
    closed = faces[flip[label]]
    try:
        parts = SurfaceParts.from_arrays(nodes, closed)
    except ValueError:
        return faces
    closed_ids = np.flatnonzero(flip)
    flip[:] = False
    flip[closed_ids[(parts.volume < 0.0) & (parts.depth == 0)]] = True
    faces = faces.copy()
    faces[flip[label]] = faces[flip[label]][:, ::-1]
    return faces


def _distance_to(points: np.ndarray, nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unsigned distance [L] from each point to the triangles (nodes, faces)."""
    target = pv.PolyData.from_regular_faces(nodes, faces)
    distance = pv.PolyData(points).compute_implicit_distance(target)["implicit_distance"]
    return np.abs(np.asarray(distance, dtype=np.float64))
