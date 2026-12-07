"""
Example 0801: Barrier Contact — Flexible Cantilever Beam on a Floor.

A soft silicone cantilever (E = 21 kPa, NeoHookean, total Lagrangian Tet4)
is clamped at its root and sags under its own weight onto a floor block
under its tip region. Contact uses the contact barrier potential (Li et al., IPC 2020):
surfaces never interpenetrate, every Newton step is limited by continuous
collision detection, and the line search decreases the total potential.

Floor modes:
- ``--floor rigid``: the floor is a rigid ``MeshObstacle`` built from the
  floor block's boundary surface (signed distance to a closed triangle mesh).
  Only the beam is a finite element body.
- ``--floor deformable``: the floor is a second NeoHookean body clamped at its
  bottom, and ``SurfaceContact`` couples the two surfaces in a
  ``MultiBodySystem``.

Analysis modes:
- ``--analysis static``: gravity ramped over the load steps (``NonlinearStaticAnalysis``);
  the final state is the equilibrium of the beam resting on the floor.
- ``--analysis dynamic``: the beam falls under gravity onto the floor
  (``NonlinearDynamicAnalysis``; with contact each step minimizes the
  backward Euler incremental potential, contract §3.3).

All contact parameters are the library defaults (ρ_d = 0.1, κ̂ = 1,
E_ref = the larger Young's modulus). The barrier needs a positive start gap,
so ``--gap`` must be > 0.

Where to read further:
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020.
- M. Li et al., *Convergent Incremental Potential Contact*, 2023 (§4, improved max approximator).
- J. Bonet & R.D. Wood, *Nonlinear Continuum Mechanics for FEA*, 2nd ed., Ch. 6 (NeoHookean, TL).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.analysis import NonlinearDynamicAnalysis, NonlinearStaticAnalysis
from psierra.boundary import DirichletConstraint, DirichletManager, GravityLoad, select_nodes_by_bounds
from psierra.contact.model import ObstacleContact, SurfaceContact
from psierra.contact.obstacle import MeshObstacle
from psierra.contact.surface import ContactSurface
from psierra.damping import RayleighDamping
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.multibody import MultiBodySystem

E_SILICONE = 21000.0  # [Pa = g/(mm·s²)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0801: Barrier contact, cantilever beam on a floor")
    parser.add_argument(
        "--floor", choices=["rigid", "deformable"], default="rigid", help="Floor model (default: rigid)"
    )
    parser.add_argument(
        "--analysis", choices=["static", "dynamic"], default="static", help="Analysis (default: static)"
    )
    parser.add_argument(
        "--steps", type=int, default=50, help="Load steps (static) or time steps (dynamic) (default: 50)"
    )
    parser.add_argument("--dt", type=float, default=0.01, help="Time step [s] for dynamic analysis (default: 0.01)")
    parser.add_argument(
        "--gap",
        type=float,
        default=30.0,
        help="Initial gap span bottom to floor top [mm], > 0 (default: 30, larger than d̂ ≈ 2.3 mm so the barrier is inactive at the start)",
    )
    parser.add_argument("--output-dir", default="results/08_contact/0801_beam_floor", help="Output directory")
    parser.add_argument("--all", action="store_true", help="Run all four floor/analysis combinations")
    return parser.parse_args()


def make_solid(mesh: VolumetricMesh, youngs_modulus: float) -> SolidDomain:
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=youngs_modulus, poissons_ratio=0.35, mass_density=1100e-6)
    material = NeoHookean(params)
    return SolidDomain(mesh, material, Tet4TotalLagrangian(material))


def run_case(floor_mode: str, analysis_mode: str, args: argparse.Namespace, console: Console) -> dict[str, object]:
    if args.gap <= 0.0:
        raise ValueError("--gap must be > 0: the barrier requires a positive distance at the start")
    tag = f"{analysis_mode}_{floor_mode}_floor"
    out_dir = Path(args.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    console.rule(f"[bold cyan]{tag}[/bold cyan]")

    # 1. Mesh
    console.print("[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    beam_mesh = VolumetricMesh(Path("data/beam1/mesh/beam1.vtk"))
    floor_mesh = VolumetricMesh(Path("data/floor1/mesh/floor1.vtk"))
    bb, fb = beam_mesh.bounds, floor_mesh.bounds
    # The mesh has a 120 × 120 mm root block (z < 0) and a 50 × 50 mm span (z > 0).
    # Floor top at (span bottom − gap), floor shifted under the tip half of the span.
    span_bottom = float(beam_mesh.nodes[beam_mesh.nodes[:, 2] > 0.0, 1].min())
    floor_mesh.transform(translation=(0.0, (span_bottom - args.gap) - fb[3], 150.0))
    console.print(f"  • Beam  : {beam_mesh.n_nodes} nodes, {beam_mesh.n_elements} Tet4, z ∈ [{bb[4]:g}, {bb[5]:g}] mm")
    console.print(f"  • Floor : {floor_mesh.n_nodes} nodes, {floor_mesh.n_elements} Tet4, gap {args.gap:g} mm")

    # 2–3. Material, element, domain
    console.print("[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    beam = make_solid(beam_mesh, E_SILICONE)
    console.print(f"  • Beam  : NeoHookean, E = {E_SILICONE:g} Pa, ν = 0.35, Tet4TotalLagrangian")
    console.print("[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    if floor_mode == "rigid":
        domain = beam
        beam_offset = 0
        floor_surface = floor_mesh.surface
        obstacle = MeshObstacle(floor_surface.nodes, floor_surface.elements)
        contact = ObstacleContact(
            ContactSurface.from_domain(beam), [obstacle], youngs_modulus=E_SILICONE, n_dofs=domain.n_dofs
        )
        console.print("  • Floor : rigid MeshObstacle (floor boundary surface)")
    else:
        floor = make_solid(floor_mesh, E_SILICONE)
        domain = MultiBodySystem({"Beam": beam, "Floor": floor})
        beam_offset = domain.get_body_dof_slice("Beam").start
        floor_offset = domain.get_body_dof_slice("Floor").start
        surfaces = [
            ContactSurface.from_domain(beam, body_index=0, dof_offset=beam_offset, node_offset=beam_offset // 3),
            ContactSurface.from_domain(floor, body_index=1, dof_offset=floor_offset, node_offset=floor_offset // 3),
        ]
        contact = SurfaceContact(surfaces, self_contact=False, youngs_modulus=E_SILICONE, n_dofs=domain.n_dofs)
        console.print(f"  • Floor : deformable NeoHookean body, E = {E_SILICONE:g} Pa; SurfaceContact beam ↔ floor")
    console.print(
        f"  • Barrier: d̂ = {contact.activation_distance:.3g} mm (ρ_d = 0.1 × h̄ = {contact.mean_edge_length:.3g} mm), "
        f"κ = {contact.stiffness:.3g}"
    )

    # 4. Boundary conditions and loads
    console.print("[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    root = select_nodes_by_bounds(beam_mesh, bounds=(-1e3, 1e3, -1e3, 1e3, bb[4] - 1.0, bb[4] + 5.0))
    dirichlet = DirichletManager(domain.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(root, components=(0, 1, 2), value=0.0, dof_offset=beam_offset))
    console.print(f"  • Beam root clamped: {len(root)} nodes")
    if floor_mode == "deformable":
        fb = floor_mesh.bounds
        floor_bottom = select_nodes_by_bounds(floor_mesh, bounds=(-1e3, 1e3, fb[2] - 1.0, fb[2] + 1.0, -1e3, 1e3))
        dirichlet.add_constraint(
            DirichletConstraint(floor_bottom, components=(0, 1, 2), value=0.0, dof_offset=floor_offset)
        )
        console.print(f"  • Floor bottom clamped: {len(floor_bottom)} nodes")

    # Gravity on the beam only (both analyses); static ramps it over the load steps.
    M = domain.assemble_mass_matrix()
    f_ext = GravityLoad(acceleration=(0.0, -9810.0, 0.0)).compute_force_vector(M)
    if floor_mode == "deformable":
        f_ext[floor_offset:] = 0.0  # the floor is supported at its bottom; only the beam is loaded
    console.print("  • Gravity: 9810 mm/s² along −y on the beam")

    # 5. Solve
    console.print("[bold yellow][5/6] Executing Simulation Solver[/bold yellow]")
    t0 = time.perf_counter()
    if analysis_mode == "static":
        res = NonlinearStaticAnalysis(domain).solve(
            dirichlet,
            f_ext=f_ext,
            contact=[contact],
            n_steps=args.steps,
            nr_iterations=40,
            save_directory=out_dir,
            output_name="result",
            verbose=False,
        )
    else:
        res = NonlinearDynamicAnalysis(domain, damping=RayleighDamping(alpha=1.0, beta=0.002)).solve(
            dirichlet,
            f_ext=f_ext,
            dt=args.dt,
            n_steps=args.steps,
            contact=[contact],
            nr_iterations=40,
            save_directory=out_dir,
            output_name="result",
            verbose=False,
        )
    runtime = time.perf_counter() - t0

    # 6. Verification
    console.print("[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    x = domain.current_nodes
    contact.update_candidates(x)
    diag = contact.compute_diagnostics(x)
    f_c = -contact.compute_gradient(x)
    beam_dofs = slice(beam_offset, beam_offset + beam.n_dofs)
    iterations = list(getattr(res, "iteration_history", []))
    return {
        "case": tag,
        "converged": bool(res.converged),
        "steps": f"{res.steps_completed}/{args.steps}",
        "reason": getattr(res, "failure_reason", ""),
        "min_distance": diag.min_distance,
        "dhat": contact.activation_distance,
        "n_active": diag.n_active,
        "contact_force_on_beam_y": float(f_c[beam_dofs][1::3].sum()),
        "applied_y": float(f_ext[beam_dofs][1::3].sum()),
        "max_beam_disp": float(np.linalg.norm(beam.displacement, axis=1).max()),
        "newton_total": int(sum(iterations)),
        "newton_max": int(max(iterations)) if iterations else 0,
        "runtime": runtime,
        "output": str(out_dir),
    }


def print_summary(results: list[dict[str, object]], console: Console) -> None:
    table = Table(title="Example 0801: barrier contact summary", border_style="cyan")
    table.add_column("Quantity", style="bold white")
    for r in results:
        table.add_column(str(r["case"]), justify="right", style="cyan")
    rows = [
        ("Converged", lambda r: "[green]yes[/green]" if r["converged"] else "[red]no[/red]"),
        ("Steps completed", lambda r: str(r["steps"])),
        ("Min distance \\[mm] (> 0)", lambda r: f"{r['min_distance']:.3g}"),
        ("Activation distance d̂ \\[mm]", lambda r: f"{r['dhat']:.3g}"),
        ("Active contact pairs", lambda r: str(r["n_active"])),
        ("Contact force on beam, y \\[µN]", lambda r: f"{r['contact_force_on_beam_y']:.4g}"),
        ("Applied load on beam, y \\[µN]", lambda r: f"{r['applied_y']:.4g}"),
        ("Max beam |u| \\[mm]", lambda r: f"{r['max_beam_disp']:.3f}"),
        ("Newton iterations total / max per step", lambda r: f"{r['newton_total']} / {r['newton_max']}"),
        ("Wall time \\[s]", lambda r: f"{r['runtime']:.1f}"),
    ]
    for label, fmt in rows:
        table.add_row(label, *(fmt(r) for r in results))
    console.print(table)
    for r in results:
        if not r["converged"]:
            console.print(f"[bold red]✗ {r['case']}: {r['reason']}[/bold red]")
    analyses = {str(r["case"]).split("_")[0] for r in results}
    if "static" in analyses:
        console.print(
            "[dim]Static: at equilibrium the floor contact force carries part of the beam weight; "
            "the clamp carries the rest.[/dim]"
        )
    if "dynamic" in analyses:
        console.print(
            "[dim]Dynamic: values are at the final time step; the contact force includes inertia and "
            "need not balance the weight.[/dim]"
        )
    console.print("[dim]Min distance must stay > 0 (barrier), usually below d̂ when in contact.[/dim]")
    console.print(f"[dim]ParaView output (result.xdmf) in: {Path(str(results[0]['output'])).parent}[/dim]")


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0801: Barrier Contact — Cantilever Beam on a Floor[/bold cyan]\n"
            f"[dim]Floor: {args.floor} | Analysis: {args.analysis} | gap {args.gap:g} mm | default contact parameters[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    cases = (
        [("rigid", "static"), ("deformable", "static"), ("rigid", "dynamic"), ("deformable", "dynamic")]
        if args.all
        else [(args.floor, args.analysis)]
    )
    print_summary([run_case(fl, an, args, console) for fl, an in cases], console)


if __name__ == "__main__":
    main()
