"""
Example 0106: Surface Checks before Meshing and Contact.

Demonstrates:
1. Loading surface files (STL, OBJ, PLY) or the boundary of a volume mesh (VTK, VTU, MSH).
2. Checking that each surface is closed, consistently wound, and free of self-intersections and
   thin triangles.
3. Exporting the faulty edges and triangles, to find and repair them in ParaView or MeshLab.

Check your own files:
    uv run python examples/01_basics/0106_surface_check.py path/to/a.stl path/to/b.stl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import SurfaceReport

DEFAULT_SURFACES = [
    Path("data/mrbraintumor1/scan/segmented/lesion_remeshed.stl"),  # passes
    Path("data/mrbraintumor1/scan/segmented/brain_remeshed.stl"),  # contains the lesion surface
    Path("data/bunny1/mesh/bunny1.vtk"),  # one thin triangle
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0106: Surface Checks before Meshing and Contact")
    parser.add_argument("surfaces", type=Path, nargs="*", default=DEFAULT_SURFACES, help="Surface or volume mesh files")
    parser.add_argument(
        "--altitude-threshold",
        type=float,
        default=0.1,
        help="Smallest accepted triangle altitude / mean edge length (default: 0.1, the contact dhat_ratio)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/01_basics/0106_surface_check"),
        help="Target output directory (default: results/01_basics/0106_surface_check)",
    )
    return parser.parse_args()


def load_surface(path: Path) -> SurfaceMesh:
    """Loads a surface file, or the boundary surface if the file holds a tetrahedral mesh."""
    if path.suffix.lower() in (".vtk", ".vtu", ".msh"):
        try:
            return VolumetricMesh(path).surface
        except (TypeError, ValueError):
            pass  # no tetrahedra in the file: read it as a surface
    return SurfaceMesh(path)


def export_faults(surface: SurfaceMesh, report: SurfaceReport, prefix: Path) -> list[Path]:
    """Writes the faulty edges and triangles as .vtp files labelled with the `Fault` cell array."""
    edge_groups = [report.open_edges, report.nonmanifold_edges, report.misoriented_edges]
    triangle_groups = [
        report.collapsed_triangles,
        report.inward_triangles,
        report.nested_triangles,
        report.intersecting_triangles,
        report.thin_triangles,
    ]
    written = []
    prefix.parent.mkdir(parents=True, exist_ok=True)

    edges = np.concatenate(edge_groups)
    if len(edges):
        lines = np.column_stack([np.full(len(edges), 2), edges]).ravel()
        mesh = pv.PolyData(surface.nodes, lines=lines)
        mesh.cell_data["Fault"] = np.repeat([1, 2, 3], [len(g) for g in edge_groups])
        written.append(prefix.with_name(f"{prefix.name}_edges.vtp"))
        mesh.save(str(written[-1]))

    triangles = np.concatenate(triangle_groups)
    if len(triangles):
        mesh = pv.PolyData.from_regular_faces(surface.nodes, surface.elements[triangles][:, :3])
        mesh.cell_data["Fault"] = np.repeat([1, 2, 3, 4, 5], [len(g) for g in triangle_groups])
        written.append(prefix.with_name(f"{prefix.name}_triangles.vtp"))
        mesh.save(str(written[-1]))
    return written


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0106: Surface Checks before Meshing and Contact[/bold cyan]\n"
            "[dim]Closed, consistently wound, no self-intersections, no thin triangles[/dim]",
            title="[bold blue]project-sierra — Basics[/bold blue]",
            border_style="cyan",
        )
    )

    console.print("\n[bold yellow][1/3] Loading Surfaces[/bold yellow]")
    surfaces = {path: load_surface(path) for path in args.surfaces}
    for path, surface in surfaces.items():
        console.print(f"  • [cyan]{path}[/cyan]: {surface.n_nodes} nodes, {surface.n_elements} triangles")

    console.print("\n[bold yellow][2/3] Checking Surfaces[/bold yellow]")
    table = Table(title="Surface Checks", border_style="cyan")
    for column in (
        "Surface",
        "Closed",
        "Oriented",
        "Crossing triangles",
        "Mean edge h̄ (mm)",
        "Min altitude / h̄",
        "Result",
    ):
        table.add_column(column, overflow="fold")
    reports = {}
    for path, surface in surfaces.items():
        report = reports[path] = SurfaceReport.from_surface(surface, altitude_threshold=args.altitude_threshold)
        table.add_row(
            path.name,
            "yes" if report.is_closed else "[red]no[/red]",
            "yes" if report.is_oriented else "[red]no[/red]",
            str(len(report.intersecting_triangles)),
            f"{report.mean_edge_length:.3g}",
            f"{report.min_altitude_ratio:.3g}",
            "[green]pass[/green]" if report.passed else "[red]fail[/red]",
        )
    console.print(table)
    console.print("  Contact needs dhat_ratio below 'Min altitude / h̄'.")
    console.print("  Not checked: the clearance between surfaces.")

    console.print("\n[bold yellow][3/3] Problems Found[/bold yellow]")
    for index, (path, report) in enumerate(reports.items()):
        if report.passed:
            continue
        console.print(f"  • [cyan]{path}[/cyan]")
        for issue in report.issues:
            console.print(f"      - {issue}")
        for written in export_faults(surfaces[path], report, args.output_dir / f"{index:02d}_{path.stem}"):
            console.print(f"      → [cyan]{written}[/cyan]")
    if all(report.passed for report in reports.values()):
        console.print("  None.")
    else:
        console.print("  Fault labels, edges     : 1 open, 2 more than two triangles, 3 opposite winding")
        console.print("  Fault labels, triangles : 1 collapsed, 2 normals inward, 3 nested, 4 crossing, 5 thin")


if __name__ == "__main__":
    main()
