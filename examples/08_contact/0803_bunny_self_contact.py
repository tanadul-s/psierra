"""
Example 0803: Self-Contact — Soft Stanford Bunny Sagging Under Gravity.

A very soft NeoHookean bunny (E = 2 kPa) is clamped below ``--clamp-height``
and released under gravity, optionally tilted (pitch / roll), so the ears and
head sag and can fold onto the body. The whole boundary surface is one
self-contact surface.

``SurfaceContact(self_contact=True)``: barrier on the improved
max approximator (Li et al. 2023), topological pair
exclusion only. No candidate node lists, exclusion rings, normal thresholds,
orientation filters, smoothed normals, or thickness buffers (all removed in
the contact rewrite). Dynamics use the backward Euler incremental potential
(contract §3.3): stable and never adds energy, numerically dissipative.

Example parameter (project rule 4): ``--dhat-ratio`` defaults to 0.08, not
the library default 0.1. The improved max approximator needs an "acceptable"
d̂ (Li et al. 2023, Def. 1). This bunny mesh has a sliver face whose altitude
is 0.87 × (0.1 h̄), so with ρ_d = 0.1 the library warns and the undeformed
bunny already has a spurious self-contact pair. 0.08 is below the smallest
face altitude / h̄ of this mesh. Other meshes need their own check (the
library warns when d̂ exceeds a candidate face altitude).

Printed per step: Newton iterations, minimum self-contact distance (must stay
> 0), active pairs, maximum displacement, and kinetic energy.

Where to read further:
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020.
- M. Li et al., *Convergent Incremental Potential Contact*, 2023, §4.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.analysis import NonlinearDynamicAnalysis
from psierra.boundary import DirichletConstraint, DirichletManager, GravityLoad
from psierra.contact.model import SurfaceContact
from psierra.contact.surface import ContactSurface
from psierra.damping import RayleighDamping
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.exchange.writer import SimulationWriter
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0803: bunny self-contact under gravity")
    parser.add_argument("--mesh", default="data/bunny1/mesh/bunny1.vtk", help="Volumetric bunny mesh")
    parser.add_argument("--steps", type=int, default=25, help="Time steps (default: 25)")
    parser.add_argument("--dt", type=float, default=0.02, help="Time step [s] (default: 0.02)")
    parser.add_argument("--youngs-modulus", type=float, default=2000.0, help="E [Pa] (default: 2000)")
    parser.add_argument("--poisson", type=float, default=0.35, help="ν (default: 0.35)")
    parser.add_argument("--density", type=float, default=1000e-6, help="ρ [g/mm³] (default: 1e-3)")
    parser.add_argument("--gravity", type=float, default=9810.0, help="|g| [mm/s²] (default: 9810)")
    parser.add_argument("--pitch", type=float, default=20.0, help="Pitch [deg], + tilts nose up (default: 20)")
    parser.add_argument("--roll", type=float, default=15.0, help="Roll [deg], + banks right (default: 15)")
    parser.add_argument(
        "--clamp-height", type=float, default=34.0, help="Clamp nodes with z below this [mm] (default: 34)"
    )
    parser.add_argument(
        "--dhat-ratio",
        type=float,
        default=0.08,
        help="ρ_d = d̂ / h̄ (default 0.08: below the smallest face altitude / h̄ of this mesh, see docstring)",
    )
    parser.add_argument("--damping-beta", type=float, default=0.002, help="Rayleigh β (stiffness) (default: 0.002)")
    parser.add_argument("--output-dir", default="results/08_contact/0803_bunny_self_contact", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0803: Self-Contact — Soft Bunny Under Gravity[/bold cyan]\n"
            f"[dim]E = {args.youngs_modulus:g} Pa | pitch {args.pitch}° roll {args.roll}° | "
            f"{args.steps} × {args.dt} s | ρ_d = {args.dhat_ratio}[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mesh (seated on z = 0)
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    mesh = VolumetricMesh(Path(args.mesh))
    mesh.transform(translation=(0.0, 0.0, -float(mesh.bounds[4])))
    console.print(f"  • {mesh.n_nodes} nodes, {mesh.n_elements} Tet4, height {mesh.bounds[5]:.1f} mm")

    # 2. Material & element
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(
        youngs_modulus=args.youngs_modulus, poissons_ratio=args.poisson, mass_density=args.density
    )
    material = NeoHookean(params)
    element = Tet4TotalLagrangian(material)
    console.print(
        f"  • NeoHookean E = {args.youngs_modulus:g} Pa, ν = {args.poisson}, ρ = {args.density:g}; Tet4TotalLagrangian"
    )

    # 3. Domain and self-contact
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    domain = SolidDomain(mesh, material, element)
    surface = ContactSurface.from_domain(domain)
    contact = SurfaceContact(
        [surface],
        self_contact=True,
        youngs_modulus=args.youngs_modulus,
        n_dofs=domain.n_dofs,
        dhat_ratio=args.dhat_ratio,  # see module docstring (acceptable d̂ on this mesh)
    )
    contact.update_candidates(domain.current_nodes)
    console.print(
        f"  • Self-contact surface: {surface.n_vertices} vertices; d̂ = {contact.activation_distance:.3g} mm, "
        f"start min distance {contact.compute_min_distance(domain.current_nodes):.3g} mm"
    )

    # 4. Boundary conditions and tilted gravity
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    base = np.flatnonzero(mesh.nodes[:, 2] <= args.clamp_height)
    dirichlet = DirichletManager(domain.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(base, components=(0, 1, 2), value=0.0))
    p, r = np.radians(args.pitch), np.radians(args.roll)
    g_vec = args.gravity * np.array([np.sin(r), np.sin(p), -np.cos(p) * np.cos(r)])
    M = domain.assemble_mass_matrix()
    f_ext = GravityLoad(acceleration=tuple(g_vec)).compute_force_vector(M)
    console.print(
        f"  • Clamped below z = {args.clamp_height} mm: {len(base)} nodes; g = {np.round(g_vec, 1).tolist()} mm/s²"
    )

    # 5. Time stepping
    console.print("\n[bold yellow][5/6] Executing Simulation Solver[/bold yellow]")
    analysis = NonlinearDynamicAnalysis(domain, damping=RayleighDamping(alpha=0.0, beta=args.damping_beta))
    writer = SimulationWriter(output_path=out_dir / "bunny_self_contact.xdmf", mesh=mesh, format="xdmf")
    table = Table(title="Bunny self-contact time history", border_style="cyan")
    for col in ("Step", "t [s]", "Newton", "Min dist [mm]", "Active", "Max |u| [mm]", "Kinetic E"):
        table.add_column(col.replace("[", "\\["), justify="right")
    converged, min_seen, iters = True, np.inf, []
    t0 = time.perf_counter()
    for k in range(args.steps):
        res = analysis.solve(
            dirichlet,
            f_ext,
            dt=args.dt,
            n_steps=1,
            contact=[contact],
            nr_iterations=60,
            verbose=False,
            writer=writer,
            initial_step=k,
            initial_time=k * args.dt,
        )
        if not res.converged:
            converged = False
            console.print(f"  [bold red]✗ Step {k + 1} did not converge[/bold red]")
            break
        iters.append(sum(res.iteration_history))
        x = domain.current_nodes
        contact.update_candidates(x)
        diag = contact.compute_diagnostics(x)
        min_seen = min(min_seen, diag.min_distance)
        table.add_row(
            str(k + 1),
            f"{(k + 1) * args.dt:.2f}",
            str(iters[-1]),
            f"{diag.min_distance:.3g}",
            str(diag.n_active),
            f"{np.linalg.norm(domain.displacement, axis=1).max():.2f}",
            f"{0.5 * float(domain.v @ (M @ domain.v)):.4g}",
        )
    writer.close()
    runtime = time.perf_counter() - t0
    console.print(table)

    # 6. Summary
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    summary = Table(title="Self-contact verification", border_style="green")
    summary.add_column("Check", style="bold white")
    summary.add_column("Value", justify="right", style="cyan")
    summary.add_column("Expected", justify="right")
    summary.add_row("All steps converged", f"{converged} ({len(iters)}/{args.steps})", "True")
    summary.add_row("Min self-contact distance, all steps \\[mm]", f"{min_seen:.3g}", "> 0")
    summary.add_row("Newton iterations total / max per step", f"{sum(iters)} / {max(iters) if iters else 0}", "")
    summary.add_row("Wall time \\[s]", f"{runtime:.1f}", "")
    console.print(summary)
    console.print(f"  • Exported: [cyan]{out_dir / 'bunny_self_contact.xdmf'}[/cyan]")


if __name__ == "__main__":
    main()
