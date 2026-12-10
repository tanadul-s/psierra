"""
Example 0806: Two-Body Ironing — Deformable Cylinder Sliding on a Deformable Slab.

A stiffer NeoHookean half-cylinder slider (E = 5 MPa) is pressed into a softer
NeoHookean slab (E = 1 MPa) and then dragged across it, with Coulomb
friction μ between the two deformable surfaces. Quasi-static,
displacement-controlled (``NonlinearStaticAnalysis``), one load step per
call so that every step is reported.

Setup:
- Slab [0, 30] × [−4, 4] × [−5, 0] mm, bottom clamped.
- Slider: cylinder of radius R = 3.5 mm and length 5 mm with axis along y,
  starting ``--gap`` above the slab. Its top nodes are driven:
  phase 1 down by gap + δz, phase 2 along x by ``--sliding-distance``.
- ``SurfaceContact`` (barrier, improved max approximator) with
  lagged smoothed Coulomb friction (contract §1.6), default parameters.

Verification (printed per step and summarised):
- Coulomb law in full slip: the resultant contact force on the slider has
  |F_x| / F_z ≈ μ. It is not exactly μ: the contact normals are tilted on the
  curved, deformed interface (ploughing). Measured at the defaults: mean
  0.238 for μ = 0.25, single sliding steps 0.19–0.28 (structured meshes, so
  the result is the same on every run). ``ContactDiagnostics.total_friction_force /
  total_normal_force`` is not used: for ``SurfaceContact`` the normal total is
  a signed sum (improved-max correction terms count negatively), while the
  friction total sums magnitudes, so their ratio is not a Coulomb check.
- Dissipation: friction work on the slider W = Σ F_x Δu_x < 0 in every
  sliding step.
- Barrier: minimum distance > 0 at every step (no interpenetration).

Example parameters (project rule 4):
- ``--gap`` > 0: the barrier needs a positive start distance.

Where to read further:
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020, §5 (friction).
- M. Li et al., *Convergent Incremental Potential Contact*, 2023, §4 (improved max approximator).
- K.A. Fischer & P. Wriggers, *Frictionless 2D contact formulations for finite
  deformations based on the mortar method*, Comput. Mech. 36, 2005 (ironing benchmark family).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyvista as pv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.analysis.nonlinear_static import NonlinearStaticAnalysis
from psierra.boundary.dirichlet import DirichletManager
from psierra.contact.model import SurfaceContact
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.exchange.writer import SimulationWriter
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.multibody import MultiBodySystem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0806: two-body ironing with Coulomb friction")
    parser.add_argument("--friction", type=float, default=0.25, help="Coulomb coefficient μ (default: 0.25)")
    parser.add_argument(
        "--indentation", type=float, default=0.15, help="Indentation δz after first touch [mm] (default: 0.15)"
    )
    parser.add_argument("--sliding-distance", type=float, default=3.0, help="Sliding distance [mm] (default: 3)")
    parser.add_argument("--gap", type=float, default=0.1, help="Start gap slider–slab [mm], > 0 (default: 0.1)")
    parser.add_argument("--indent-steps", type=int, default=3, help="Indentation steps (default: 3)")
    parser.add_argument("--slide-steps", type=int, default=8, help="Sliding steps (default: 8)")
    parser.add_argument("--output-dir", default="results/08_contact/0806_ironing_large_strain", help="Output directory")
    return parser.parse_args()


def box_mesh(bounds: tuple[float, float, float, float, float, float], cells: tuple[int, int, int]) -> VolumetricMesh:
    """Tet4 mesh of an axis-aligned box: structured hexahedra split into tetrahedra."""
    x0, x1, y0, y1, z0, z1 = bounds
    spacing = ((x1 - x0) / cells[0], (y1 - y0) / cells[1], (z1 - z0) / cells[2])
    grid = pv.ImageData(dimensions=tuple(c + 1 for c in cells), spacing=spacing, origin=(x0, y0, z0))
    ugrid = pv.UnstructuredGrid(grid.triangulate())
    ugrid.points = np.asarray(ugrid.points, dtype=np.float64)
    return VolumetricMesh(ugrid)


def cylinder_mesh(
    center: tuple[float, float, float], radius: float, length: float, cross_cells: int, length_cells: int
) -> VolumetricMesh:
    """Tet4 mesh of a cylinder with axis along y: a structured square grid mapped onto the disc.

    The elliptical square-to-disc map x = u √(1 − v²/2), z = v √(1 − u²/2) for
    (u, v) ∈ [−1, 1]² is smooth and has no degenerate cells at the axis.
    """
    box = box_mesh((-1.0, 1.0, -0.5, 0.5, -1.0, 1.0), (cross_cells, length_cells, cross_cells))
    u, y, v = box.nodes[:, 0], box.nodes[:, 1], box.nodes[:, 2]
    pts = np.column_stack(
        [
            center[0] + radius * u * np.sqrt(1.0 - 0.5 * v**2),
            center[1] + length * y,
            center[2] + radius * v * np.sqrt(1.0 - 0.5 * u**2),
        ]
    )
    ugrid = box.ugrid.copy()
    ugrid.points = pts
    return VolumetricMesh(ugrid)


def make_solid(mesh: VolumetricMesh, youngs_modulus: float) -> SolidDomain:
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(
        youngs_modulus=youngs_modulus, poissons_ratio=0.35, mass_density=1100e-6
    )  # g/mm³ (unused: static)
    material = NeoHookean(params)
    return SolidDomain(mesh, material, Tet4TotalLagrangian(material))


def main() -> None:
    args = parse_args()
    console = Console()
    if args.gap <= 0.0:
        raise ValueError("--gap must be > 0: the barrier requires a positive distance at the start")
    mu = args.friction
    console.print(
        Panel.fit(
            "[bold cyan]Example 0806: Two-Body Ironing with Coulomb Friction[/bold cyan]\n"
            f"[dim]μ = {mu} | δz = {args.indentation} mm | slide {args.sliding_distance} mm | "
            f"{args.indent_steps}+{args.slide_steps} steps | default contact parameters[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Meshes
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    R, E_slab, E_slider = 3.5, 1.0e6, 5.0e6  # [mm], [Pa], [Pa] (units mm–g–s: force µN, work nJ)
    # Structured, deterministic meshes (fTetWild / TetrahedralMesher gives a different mesh every
    # run, which made convergence of this example run-dependent).
    slab_mesh = box_mesh((0.0, 30.0, -4.0, 4.0, -5.0, 0.0), cells=(24, 6, 4))
    slider_mesh = cylinder_mesh(center=(6.0, 0.0, R + args.gap), radius=R, length=5.0, cross_cells=8, length_cells=4)
    console.print(f"  • Slab   : {slab_mesh.n_nodes} nodes, {slab_mesh.n_elements} Tet4")
    console.print(f"  • Slider : {slider_mesh.n_nodes} nodes, {slider_mesh.n_elements} Tet4, start gap {args.gap} mm")

    # 2–3. Materials, domains, contact
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    slider, slab = make_solid(slider_mesh, E_slider), make_solid(slab_mesh, E_slab)
    console.print(f"  • NeoHookean slider E = {E_slider:g} Pa, slab E = {E_slab:g} Pa, ν = 0.35, Tet4TotalLagrangian")
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    system = MultiBodySystem({"Slider": slider, "Slab": slab})
    o_slider = system.get_body_dof_slice("Slider").start
    o_slab = system.get_body_dof_slice("Slab").start
    surfaces = [
        ContactSurface.from_domain(slider, body_index=0, dof_offset=o_slider, node_offset=o_slider // 3),
        ContactSurface.from_domain(slab, body_index=1, dof_offset=o_slab, node_offset=o_slab // 3),
    ]
    contact = SurfaceContact(
        surfaces, self_contact=False, youngs_modulus=max(E_slab, E_slider), n_dofs=system.n_dofs, friction=mu
    )
    console.print(
        f"  • SurfaceContact: d̂ = {contact.activation_distance:.3g} mm (0.1 h̄), κ = {contact.stiffness:.3g}, μ = {mu}"
    )

    # 4. Boundary conditions (built per step)
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    bottom = np.flatnonzero(slab_mesh.nodes[:, 2] <= -5.0 + 1e-6)
    top = np.flatnonzero(slider_mesh.nodes[:, 2] >= R + args.gap + R - 0.2)
    console.print(f"  • Slab bottom clamped: {len(bottom)} nodes; slider driven at {len(top)} top nodes")
    dz_total = args.gap + args.indentation

    def boundary(ux: float, uz: float) -> DirichletManager:
        mgr = DirichletManager(system.n_dofs)
        mgr.prescribe_dofs((o_slab + 3 * bottom[:, None] + np.arange(3)).ravel(), 0.0)
        mgr.prescribe_dofs(o_slider + 3 * top, ux)
        mgr.prescribe_dofs(o_slider + 3 * top + 1, 0.0)
        mgr.prescribe_dofs(o_slider + 3 * top + 2, uz)
        return mgr

    schedule = [(0.0, -dz_total * (k + 1) / args.indent_steps) for k in range(args.indent_steps)]
    schedule += [(args.sliding_distance * (k + 1) / args.slide_steps, -dz_total) for k in range(args.slide_steps)]

    # 5. Solve step by step
    console.print("\n[bold yellow][5/6] Executing Nonlinear Static Solver[/bold yellow]")
    analysis = NonlinearStaticAnalysis(system)
    writer = SimulationWriter(output_path=out_dir / "ironing.xdmf", mesh=system.mesh, format="xdmf")
    body_id = np.asarray(system.mesh.ugrid.cell_data["Body ID"])  # 0 = slider, 1 = slab
    slider_dofs = slice(o_slider, o_slider + slider.n_dofs)
    table = Table(title="Ironing: per-step contact response (forces on the slider)", border_style="cyan")
    for col in (
        "Step",
        "u_x [mm]",
        "u_z [mm]",
        "F_z [µN]",
        "F_x [µN]",
        "|F_x|/F_z",
        "W_fric [nJ]",
        "Min dist [mm]",
        "Newton",
    ):
        table.add_column(col.replace("[", "\\["), justify="right")
    records, prev_ux, work, converged = [], 0.0, 0.0, True
    t0 = time.perf_counter()
    for k, (ux, uz) in enumerate(schedule, start=1):
        res = analysis.solve(
            boundary(ux, uz), contact=[contact], n_steps=1, nr_iterations=60, verbose=False, save_history=False
        )
        if not res.converged:
            converged = False
            console.print(
                f"  [bold red]✗ Step {k} (u_x = {ux:.3g}, u_z = {uz:.3g}) did not converge: {res.failure_reason}[/bold red]"
            )
            break
        x = system.current_nodes
        contact.update_candidates(x)
        f = -contact.compute_gradient(x)[slider_dofs]
        diag = contact.compute_diagnostics(x)
        Fx, Fz = float(f[0::3].sum()), float(f[2::3].sum())
        dW = Fx * (ux - prev_ux)
        work += dW
        prev_ux = ux
        ratio = abs(Fx) / Fz if Fz > 0.0 else 0.0
        records.append(dict(sliding=ux > 0.0, ratio=ratio, dW=dW, min_d=diag.min_distance))
        table.add_row(
            str(k),
            f"{ux:.3f}",
            f"{uz:.3f}",
            f"{Fz:.4g}",
            f"{Fx:.4g}",
            f"{ratio:.4f}",
            f"{work:.4g}",
            f"{diag.min_distance:.3g}",
            str(sum(res.iteration_history)),
        )
        writer.add_timestep(
            time=float(k),
            step_index=k,
            displacement=system.displacement,
            point_data={"ContactForce": (-contact.compute_gradient(x)).reshape(-1, 3)},
            cell_data={"BodyID": body_id},
        )
    writer.close()
    runtime = time.perf_counter() - t0
    console.print(table)

    # 6. Verification summary
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    sliding = [r for r in records if r["sliding"]]
    steady = sliding[1:] if len(sliding) > 2 else sliding  # skip the stick-to-slip transition step
    summary = Table(title="Ironing verification", border_style="green")
    summary.add_column("Check", style="bold white")
    summary.add_column("Value", justify="right", style="cyan")
    summary.add_column("Expected", justify="right")
    summary.add_row("All steps converged", f"{converged} ({len(records)}/{len(schedule)})", "True")
    if steady:
        c = np.array([r["ratio"] for r in steady])
        summary.add_row(
            "|F_x| / F_z while sliding (mean, min–max)", f"{c.mean():.4f} ({c.min():.4f}–{c.max():.4f})", f"≈ μ = {mu}"
        )
    summary.add_row("Friction work every sliding step < 0", f"{all(r['dW'] < 0 for r in sliding)}", "True")
    summary.add_row("Total friction work on slider \\[nJ]", f"{work:.4g}", "< 0")
    summary.add_row(
        "Min distance over all steps \\[mm]", f"{min(r['min_d'] for r in records):.3g}" if records else "-", "> 0"
    )
    summary.add_row("Wall time \\[s]", f"{runtime:.1f}", "")
    console.print(summary)
    console.print(f"  • Exported: [cyan]{out_dir / 'ironing.xdmf'}[/cyan]")


if __name__ == "__main__":
    main()
