"""
Example 0107: Surface Cleaning before Volume Meshing.

Demonstrates:
1. Checking a raw segmentation surface (Slicer STL) with `SurfaceReport`: it cannot be meshed as is.
2. Cleaning it with `SurfaceCleaner`: merge, repair, close holes, remesh to edge length L, check,
   local repair; optionally refinement from curvature and a rescue.
3. Reading how far the surface moved (median, p99, max distance) and the volume change.
4. Filling the cleaned surface with tetrahedra with `GmshMesher` (a tumor becomes its own region).

Default cases (data/):
- MR brain with the tumor as a nested part, L = 3.5 mm, sharp edges above 30° kept, tumor as region.
- CT skull, L = 3 mm, no sharp edges kept (contract decision S1); needs local repairs.

Clean your own file:
    uv run python examples/01_basics/0107_surface_cleaning.py path/to/organ.stl --edge-length 2.0
    uv run python examples/01_basics/0107_surface_cleaning.py lesion.stl --edge-length 2 --elements-per-circle 16

Theory: docs/13_surface_cleaning_and_volume_meshing.md.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import (
    CleaningResult,
    GmshMesher,
    SurfaceCleaner,
    SurfaceCleaningError,
    SurfaceReport,
    export_mesh,
)


@dataclass(frozen=True)
class Case:
    """One surface and its cleaning settings. Lengths in mm."""

    path: Path
    edge_length: float
    embedded_regions: bool = False
    feature_angle: float | None = None
    elements_per_circle: int | None = None
    max_hole_edges: int = 100
    rescue: str | None = None


DEFAULT_CASES = [
    # The brain surface contains the tumor as a nested, outward-wound part: a region, not a cavity
    Case(Path("data/mrbraintumor1/scan/segmented/brain.stl"), 3.5, embedded_regions=True, feature_angle=30.0),
    # Segmented bone: keeping sharp edges keeps slivers there, so none are kept (contract decision S1)
    Case(Path("data/ctbrain1/scan/segmented/skull.stl"), 3.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0107: Surface Cleaning before Volume Meshing")
    parser.add_argument("surfaces", type=Path, nargs="*", help="Raw surface files (default: the two cases in data/)")
    parser.add_argument("--edge-length", type=float, default=3.0, help="Target edge length L in mm (default: 3.0)")
    parser.add_argument(
        "--embedded-regions", action="store_true", help="Nested parts wound outward are regions (e.g. a tumor)"
    )
    parser.add_argument("--feature-angle", type=float, default=None, help="Keep edges sharper than this, degrees")
    parser.add_argument(
        "--elements-per-circle", type=int, default=None, help="Refine where curvature x L > 2 pi / n (default: off)"
    )
    parser.add_argument("--max-hole-edges", type=int, default=100, help="Larger holes stay open (default: 100)")
    parser.add_argument("--rescue", choices=["wrap", "tetwild"], default=None, help="Rescue if cleaning fails")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/01_basics/0107_surface_cleaning"),
        help="Target output directory (default: results/01_basics/0107_surface_cleaning)",
    )
    return parser.parse_args()


def cases_from(args: argparse.Namespace) -> list[Case]:
    if not args.surfaces:
        return DEFAULT_CASES
    return [
        Case(
            path,
            args.edge_length,
            embedded_regions=args.embedded_regions,
            feature_angle=args.feature_angle,
            elements_per_circle=args.elements_per_circle,
            max_hole_edges=args.max_hole_edges,
            rescue=args.rescue,
        )
        for path in args.surfaces
    ]


def describe_raw(console: Console, surface: SurfaceMesh, report: SurfaceReport) -> None:
    console.print(
        f"    {surface.n_nodes} nodes, {surface.n_elements} triangles, mean edge {report.mean_edge_length:.3g} mm"
    )
    if report.passed:
        console.print("    [green]passes every check[/green]")
    for issue in report.issues:
        console.print(f"    [red]-[/red] {issue}")


def compute_region_volumes(vmesh: VolumetricMesh) -> np.ndarray:
    if "Region" not in vmesh.ugrid.cell_data:
        return np.array([vmesh.volume])
    return np.bincount(vmesh["Region"], weights=vmesh.volumes)


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0107: Surface Cleaning before Volume Meshing[/bold cyan]\n"
            "[dim]Raw segmentation → SurfaceCleaner → GmshMesher → report[/dim]",
            title="[bold blue]project-sierra — Basics[/bold blue]",
            border_style="cyan",
        )
    )
    cases = cases_from(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][1/6] Loading Raw Surfaces[/bold yellow]")
    raw = {}
    for case in cases:
        raw[case.path] = SurfaceMesh(case.path)
        console.print(f"  • [cyan]{case.path}[/cyan]")

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][2/6] Checking the Raw Surfaces[/bold yellow]")
    for case in cases:
        console.print(f"  • [cyan]{case.path.name}[/cyan]")
        report = SurfaceReport.from_surface(raw[case.path], embedded_regions=case.embedded_regions)
        describe_raw(console, raw[case.path], report)
    console.print("  GmshMesher needs a surface that passes these checks; the raw segmentation usually does not.")

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][3/6] Configuring the Cleaner and the Mesher[/bold yellow]")
    cleaners = {}
    for case in cases:
        cleaners[case.path] = SurfaceCleaner(
            edge_length=case.edge_length,
            embedded_regions=case.embedded_regions,
            feature_angle=case.feature_angle,
            elements_per_circle=case.elements_per_circle,
            max_hole_edges=case.max_hole_edges,
            rescue=case.rescue,  # type: ignore[arg-type]
        )
        refine = f"n = {case.elements_per_circle}" if case.elements_per_circle else "off"
        sharp = f"above {case.feature_angle:g}°" if case.feature_angle is not None else "none"
        console.print(
            f"  • {case.path.name}: L = {case.edge_length} mm, sharp edges kept {sharp}, "
            f"refinement {refine}, regions {'yes' if case.embedded_regions else 'no'}, rescue {case.rescue or 'none'}"
        )
    console.print("  GmshMesher: HXT + Netgen optimization, surface triangles kept unchanged.")

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][4/6] Cleaning the Surfaces[/bold yellow]")
    results: dict[Path, CleaningResult] = {}
    for index, case in enumerate(cases):
        start = time.perf_counter()
        try:
            results[case.path] = cleaners[case.path].clean(raw[case.path])
        except SurfaceCleaningError as error:
            # The last state of the surface is attached: open it in ParaView to see what is left
            failed = args.output_dir / f"{index:02d}_{case.path.stem}_failed.vtp"
            error.surface.save(failed)
            console.print(f"  • [red]{case.path.name}: cleaning failed[/red] ({time.perf_counter() - start:.1f} s)")
            console.print(f"    {error}")
            console.print(f"    last surface → [cyan]{failed}[/cyan]")
            continue
        console.print(f"  • [cyan]{case.path.name}[/cyan] ({time.perf_counter() - start:.1f} s)")
        for line in str(results[case.path]).splitlines():
            console.print(f"    {line}")

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][5/6] Meshing the Volumes[/bold yellow]")
    meshes: dict[Path, VolumetricMesh] = {}
    for case in cases:
        if case.path not in results:
            continue
        start = time.perf_counter()
        meshes[case.path] = GmshMesher(embedded_regions=case.embedded_regions).generate(results[case.path].surface)
        vmesh = meshes[case.path]
        console.print(
            f"  • [cyan]{case.path.name}[/cyan]: {vmesh.n_nodes} nodes, {vmesh.n_elements} Tet4 "
            f"({time.perf_counter() - start:.1f} s)"
        )

    # ------------------------------------------------------------------------------------------
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    table = Table(title="Raw surface → cleaned surface → tetrahedra", border_style="cyan")
    for column in (
        "Surface",
        "Triangles raw → clean",
        "Repairs",
        "Moved p99 / max (mm)",
        "Volume change",
        "Tet4",
        "Region volumes (mm³)",
        "Quality min / mean (SJ)",
        "All tets positive",
    ):
        table.add_column(column, overflow="fold")
    for index, case in enumerate(cases):
        if case.path not in meshes:
            table.add_row(case.path.name, f"{raw[case.path].n_elements} → -", "[red]failed[/red]", *["-"] * 6)
            continue
        result, vmesh = results[case.path], meshes[case.path]
        x = vmesh.nodes[vmesh.elements]
        positive = bool(np.all(np.linalg.det(x[:, 1:4] - x[:, :1]) > 0.0))
        quality = vmesh.compute_qualities("scaled_jacobian")
        volume = "-" if result.volume_change is None else f"{result.volume_change:+.2%}"
        table.add_row(
            case.path.name,
            f"{raw[case.path].n_elements} → {result.surface.n_elements}",
            f"{result.n_repairs}" + (f" + {result.rescue}" if result.rescue else ""),
            f"{result.distance_p99:.2f} / {result.distance_max:.2f}",
            volume,
            str(vmesh.n_elements),
            ", ".join(f"{v:.0f}" for v in compute_region_volumes(vmesh)),
            f"{quality.min():.3f} / {quality.mean():.3f}",
            "[green]yes[/green]" if positive else "[red]no[/red]",
        )
        stem = args.output_dir / f"{index:02d}_{case.path.stem}"
        result.surface.save(stem.with_name(f"{stem.name}_clean.stl"))
        export_mesh(vmesh, stem.with_name(f"{stem.name}_tet4.vtu"))
    console.print(table)
    console.print("  Moved: distance between raw and cleaned surface, over the nodes of both (mm).")
    console.print("  Compare p99 with L; a large max often marks a removed spike or a closed hole.")
    console.print(
        f"  Exported cleaned surfaces (.stl) and volume meshes (.vtu, cell array 'Region') to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
