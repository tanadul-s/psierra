"""
Example 0802: Self-Contact — Closing the Slit of a Slotted Silicone Cuboid.

The cuboid (50 × 150 × 50 mm, data/cuboid1) has a horizontal slit 5 mm high
(z ∈ [35, 40], |y| ≤ 65) through its full width. The base is clamped and the
top face is pressed down in displacement control, so the slab above the slit
moves down until the upper slit face touches the lower one. The two faces
belong to the same body, so this needs self-contact.

``SurfaceContact(self_contact=True)`` with default parameters:
barrier on the improved max approximator (Li et al. 2023), topological pair
exclusion only (a point is never paired with its own faces, edges, or
vertices). No exclusion rings, normal thresholds, candidate node lists, or
thickness buffers are used.

Why displacement control instead of gravity (the old version of this
example): at E = 21 kPa the 10 mm slab over a 130 mm span sags about
q L⁴ / (384 E I) ≈ 0.05 mm under its own weight, far from closing a 5 mm slit.

Verification printed per step:
- top reaction force F_z (the slope rises once the slit closes and the slab
  is supported by the lower part);
- minimum self-contact distance (> 0: no interpenetration) and active pairs;
- remaining slit gap at the slit centre.

Where to read further:
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020 (self-contact by barrier).
- M. Li et al., *Convergent Incremental Potential Contact*, 2023, §4 (improved max approximator).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from psierra.analysis import NonlinearStaticAnalysis
from psierra.boundary import DirichletManager
from psierra.contact.model import SurfaceContact
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.exchange.writer import SimulationWriter
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0802: self-contact closing the slit of a slotted cuboid")
    parser.add_argument("--mesh", default="data/cuboid1/mesh/cuboid1.vtk", help="Slotted cuboid mesh")
    parser.add_argument(
        "--press", type=float, default=8.0, help="Downward top displacement [mm] (default: 8; slit is 5 mm)"
    )
    parser.add_argument("--steps", type=int, default=16, help="Load steps (default: 16)")
    parser.add_argument("--youngs-modulus", type=float, default=21000.0, help="E [Pa] (default: 21000, silicone)")
    parser.add_argument("--poisson", type=float, default=0.35, help="ν (default: 0.35)")
    parser.add_argument("--output-dir", default="results/08_contact/0802_cuboid_self_contact", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0802: Self-Contact — Closing the Slit of a Slotted Cuboid[/bold cyan]\n"
            f"[dim]top pressed {args.press} mm in {args.steps} steps | E = {args.youngs_modulus:g} Pa | "
            "default contact parameters[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mesh
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    mesh = VolumetricMesh(Path(args.mesh))
    X = mesh.nodes
    console.print(f"  • {mesh.n_nodes} nodes, {mesh.n_elements} Tet4, bounds {np.round(mesh.bounds, 1).tolist()} mm")
    # Slit-centre probe nodes: on the upper and lower slit faces near y = 0.
    upper = np.flatnonzero((np.abs(X[:, 2] - 40.0) < 1e-6) & (np.abs(X[:, 1]) < 10.0))
    lower = np.flatnonzero((np.abs(X[:, 2] - 35.0) < 1e-6) & (np.abs(X[:, 1]) < 10.0))
    console.print(f"  • Slit z ∈ [35, 40] mm; centre probes: {len(upper)} upper / {len(lower)} lower face nodes")

    # 2. Material & element
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(
        youngs_modulus=args.youngs_modulus, poissons_ratio=args.poisson, mass_density=1100e-6
    )
    material = NeoHookean(params)
    element = Tet4TotalLagrangian(material)
    console.print(f"  • NeoHookean E = {args.youngs_modulus:g} Pa, ν = {args.poisson}; Tet4TotalLagrangian")

    # 3. Domain and self-contact
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    domain = SolidDomain(mesh, material, element)
    surface = ContactSurface.from_domain(domain)
    contact = SurfaceContact([surface], self_contact=True, youngs_modulus=args.youngs_modulus, n_dofs=domain.n_dofs)
    console.print(
        f"  • Self-contact surface: {surface.n_vertices} vertices, {len(surface.faces)} faces; "
        f"d̂ = {contact.activation_distance:.3g} mm (0.1 h̄), κ = {contact.stiffness:.3g}"
    )

    # 4. Boundary conditions
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    base = np.flatnonzero(X[:, 2] <= 1e-6)
    top = np.flatnonzero(X[:, 2] >= mesh.bounds[5] - 1e-6)
    top_z_dofs = 3 * top + 2
    console.print(f"  • Base (z = 0) clamped: {len(base)} nodes; top (z = 50) driven: {len(top)} nodes (u_x = u_y = 0)")

    def boundary(uz: float) -> DirichletManager:
        mgr = DirichletManager(domain.n_dofs)
        mgr.prescribe_dofs((3 * base[:, None] + np.arange(3)).ravel(), 0.0)
        mgr.prescribe_dofs(3 * top, 0.0)
        mgr.prescribe_dofs(3 * top + 1, 0.0)
        mgr.prescribe_dofs(top_z_dofs, uz)
        return mgr

    # 5. Solve, one step per call to report every step
    console.print("\n[bold yellow][5/6] Executing Nonlinear Static Solver[/bold yellow]")
    analysis = NonlinearStaticAnalysis(domain)
    writer = SimulationWriter(output_path=out_dir / "cuboid_self_contact.xdmf", mesh=mesh, format="xdmf")
    table = Table(title="Slit closure under top displacement", border_style="cyan")
    for col in ("Step", "Top u_z [mm]", "Reaction F_z [µN]", "Slit gap [mm]", "Min dist [mm]", "Active", "Newton"):
        table.add_column(col.replace("[", "\\["), justify="right")
    converged, min_seen = True, np.inf
    t0 = time.perf_counter()
    for k in range(1, args.steps + 1):
        uz = -args.press * k / args.steps
        res = analysis.solve(
            boundary(uz), contact=[contact], n_steps=1, nr_iterations=60, verbose=False, save_history=False
        )
        if not res.converged:
            converged = False
            console.print(
                f"  [bold red]✗ Step {k} (u_z = {uz:.3g} mm) did not converge: {res.failure_reason}[/bold red]"
            )
            break
        x = domain.current_nodes
        contact.update_candidates(x)
        diag = contact.compute_diagnostics(x)
        min_seen = min(min_seen, diag.min_distance)
        gap = float(x[upper, 2].mean() - x[lower, 2].mean())
        reaction = -float(res.reactions[top_z_dofs].sum())  # force needed to hold the top down
        table.add_row(
            str(k),
            f"{uz:.2f}",
            f"{reaction:.4g}",
            f"{gap:.3f}",
            f"{diag.min_distance:.3g}",
            str(diag.n_active),
            str(sum(res.iteration_history)),
        )
        writer.add_timestep(time=float(k), step_index=k, displacement=domain.u)
    writer.close()
    runtime = time.perf_counter() - t0
    console.print(table)

    # 6. Summary
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    summary = Table(title="Self-contact verification", border_style="green")
    summary.add_column("Check", style="bold white")
    summary.add_column("Value", justify="right", style="cyan")
    summary.add_column("Expected", justify="right")
    summary.add_row("All steps converged", str(converged), "True")
    summary.add_row("Min self-contact distance, all steps \\[mm]", f"{min_seen:.3g}", "> 0")
    summary.add_row("Activation distance d̂ \\[mm]", f"{contact.activation_distance:.3g}", "")
    summary.add_row("Wall time \\[s]", f"{runtime:.1f}", "")
    console.print(summary)
    console.print(f"  • Exported: [cyan]{out_dir / 'cuboid_self_contact.xdmf'}[/cyan]")


if __name__ == "__main__":
    main()
