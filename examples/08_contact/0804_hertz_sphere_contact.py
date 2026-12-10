"""
Example 0804: Hertzian Contact of a Rigid Sphere on an Elastic Block.

A rigid sphere of radius R is pressed into a linear-elastic block. The
frictionless contact is modelled by the barrier obstacle potential
(``ObstacleContact``), and the result is compared with the closed-form
Hertz solution (Johnson, *Contact Mechanics*, 1985, §4.2):

    E*  = E / (1 − ν²)                       (rigid indenter)
    a   = √(R δ)                             contact radius for approach δ
    F   = (4/3) E* √R δ^{3/2}                total normal force
    a³  = 3 F R / (4 E*)                     radius from the measured force
    p0  = 3 F / (2 π a²),  p(r) = p0 √(1 − r²/a²)

Setup (quarter model, symmetry planes x = 0 and y = 0):
- Block [0, H] × [0, H] × [−H, 0], H = 10 a, graded mesh (finest h0 at the
  contact, growth ratio 1.4 for Tet10, 1.35 for Tet4).
- Sphere centre fixed at (0, 0, R): it touches the top surface at the origin.
- The block bottom is pushed up by c_geo δ. A finite block is not a
  half-space: the surface-to-bottom approach is c_geo δ with c_geo < 1,
  because the half-space displacement at depth H is missing. c_geo = 0.966 was
  measured by solving this Tet10 block under the exact Hertz pressure
  (``tests/test_contact_solver_benchmarks.py``).

What to expect (Tet10, default parameters, ~20k DOFs, a few minutes):
F about +5 % and a about +1 % above Hertz. About +3.8 % of the force error is
the discretization error of this mesh (exact-contact penalty limit on the
same mesh). The rest is the barrier gap, which shrinks linearly with d̂.
Tet4 (``--order 1``) at this resolution is about 25 % stiff in F.

Contact parameters (project rule 4: example-specific values stated here):
- ``--dhat-ratio`` defaults to 0.001, not the library default 0.1. The
  barrier keeps a gap of order d̂ between the bodies, and Hertz theory
  assumes zero gap. With the library default, d̂ = 0.1 h̄ ≈ 0.66 δ here (h̄ is
  the mean surface edge length of the whole graded surface), so the measured
  force would be far below Hertz. At 0.001 d̂ ≈ 0.007 δ.

Where to read further:
- K.L. Johnson, *Contact Mechanics*, Cambridge 1985, §4.2 (Hertz theory).
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020 (barrier).
- docs/12 (contact theory).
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
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4Linear, Tet10Linear
from psierra.exchange.writer import SimulationWriter
from psierra.material import Hookean, IsotropicElasticParameters
from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher.order import upgrade_tet4_to_tet10
from psierra.verification import HertzSphereContact

# Surface-to-bottom approach of this block per unit Hertz approach (see module docstring).
C_GEO_TET10 = 0.966


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0804: Hertz sphere-on-block contact (contact barrier)")
    parser.add_argument("--radius", type=float, default=10.0, help="Sphere radius R \\[mm] (default: 10)")
    parser.add_argument(
        "--modulus",
        type=float,
        default=21000.0,
        help="Young's modulus E \\[Pa] (default: 21000 = 21 kPa; units mm–g–s)",
    )
    parser.add_argument("--poisson", type=float, default=0.3, help="Poisson's ratio ν (default: 0.3)")
    parser.add_argument(
        "--order", type=int, choices=[1, 2], default=2, help="1 = Tet4 (fast, ~25%% stiff), 2 = Tet10 (default)"
    )
    parser.add_argument(
        "--dhat-ratio",
        type=float,
        default=1e-3,
        help="Barrier activation ratio ρ_d = d̂ / h̄ (default 0.001; see module docstring for why not 0.1)",
    )
    parser.add_argument("--steps", type=int, default=3, help="Load steps (default: 3)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/08_contact/0804_hertz_sphere_contact",
        help="Output directory (default: results/08_contact/0804_hertz_sphere_contact)",
    )
    return parser.parse_args()


def graded_coordinates(h0: float, ratio: float, length: float) -> np.ndarray:
    """Coordinates 0 = c_0 < c_1 < ... = length with spacing h0, h0·ratio, h0·ratio², ..."""
    c, h = [0.0], h0
    while c[-1] < length - 1e-12 * length:
        c.append(min(length, c[-1] + h))
        h *= ratio
    return np.array(c)


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0804: Hertz Contact — Rigid Sphere on Elastic Block[/bold cyan]\n"
            f"[dim]R = {args.radius} mm | E = {args.modulus:g} Pa | ν = {args.poisson} | "
            f"{'Tet10' if args.order == 2 else 'Tet4'} | ρ_d = {args.dhat_ratio}[/dim]",
            title="[bold blue]project-sierra — Contact Verification[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir) / f"tet{4 if args.order == 1 else 10}_rho{args.dhat_ratio:g}"
    out_dir.mkdir(parents=True, exist_ok=True)

    R, E, nu = args.radius, args.modulus, args.poisson
    a_target = 0.1 * R  # target contact radius
    H = 10.0 * a_target  # block size
    delta = a_target**2 / R  # Hertz approach for a_target
    hertz = HertzSphereContact(radius=R, E_1=E, nu_1=nu)

    # 1. Mesh
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    h0, ratio = (a_target / 4.0, 1.4) if args.order == 2 else (a_target / 6.0, 1.35)
    xs = graded_coordinates(h0, ratio, H)
    grid = pv.RectilinearGrid(xs, xs, -xs[::-1]).cast_to_unstructured_grid().triangulate()
    grid = pv.UnstructuredGrid(grid)
    if args.order == 2:
        grid = upgrade_tet4_to_tet10(grid)
    mesh = VolumetricMesh(grid)
    console.print(
        f"  • Block (quarter model) : [0, {H:g}]² × [−{H:g}, 0] mm, finest h0 = {h0:g} mm = a/{a_target / h0:g}"
    )
    console.print(f"  • Nodes / DOFs          : [green]{mesh.n_nodes}[/green] ({3 * mesh.n_nodes} DOFs)")
    console.print(
        f"  • Elements              : [green]{mesh.n_elements}[/green] {'Tet10' if args.order == 2 else 'Tet4'}"
    )

    # 2. Material & element (small strain: Hertz theory is linear elastic)
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(
        youngs_modulus=E, poissons_ratio=nu, mass_density=1100e-6
    )  # silicone, g/mm³ (unused: static)
    material = Hookean(params)
    element = Tet10Linear(material) if args.order == 2 else Tet4Linear(material)
    console.print(f"  • Material : [cyan]Hookean[/cyan] (E = {E:g} Pa, ν = {nu:g})")
    console.print(f"  • Element  : [cyan]{type(element).__name__}[/cyan]")

    # 3. Domain and contact
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    domain = SolidDomain(mesh, material, element)
    surface = ContactSurface.from_domain(domain)
    # Centre 1e-4 a above touching, so the barrier starts at φ > 0 everywhere.
    sphere = SphereObstacle([0.0, 0.0, R + 1e-4 * a_target], R)
    contact = ObstacleContact(surface, [sphere], youngs_modulus=E, n_dofs=domain.n_dofs, dhat_ratio=args.dhat_ratio)
    console.print(
        f"  • Contact surface : {surface.n_vertices} vertices, mean edge h̄ = {surface.mean_edge_length:.4g} mm"
    )
    console.print(
        f"  • Barrier         : d̂ = {contact.activation_distance:.3g} mm "
        f"(= {contact.activation_distance / delta:.3g} δ), κ = {contact.stiffness:.3g} µN/mm³"
    )

    # 4. Boundary conditions: bottom pushed up, symmetry planes
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    X = mesh.nodes
    approach = C_GEO_TET10 * delta
    dirichlet = DirichletManager(domain.n_dofs)
    bottom = np.flatnonzero(np.isclose(X[:, 2], -H))
    dirichlet.prescribe_dofs(3 * bottom + 2, approach)
    dirichlet.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 0], 0.0)), 0.0)
    dirichlet.prescribe_dofs(3 * np.flatnonzero(np.isclose(X[:, 1], 0.0)) + 1, 0.0)
    console.print(
        f"  • Bottom (z = −H)  : u_z = c_geo δ = {C_GEO_TET10} × {delta:g} = {approach:.4g} mm ({len(bottom)} nodes)"
    )
    console.print("  • Symmetry planes  : u_x = 0 on x = 0, u_y = 0 on y = 0")

    # 5. Solve
    console.print("\n[bold yellow][5/6] Executing Nonlinear Static Solver[/bold yellow]")
    t0 = time.perf_counter()
    result = NonlinearStaticAnalysis(domain).solve(
        dirichlet, contact=[contact], n_steps=args.steps, nr_iterations=80, verbose=False, save_history=False
    )
    runtime = time.perf_counter() - t0
    if not result.converged:
        console.print(
            f"  [bold red]✗ Not converged after {result.steps_completed} steps: {result.failure_reason}[/bold red]"
        )
    else:
        console.print(
            f"  [green]✓ Converged[/green] in {runtime:.1f} s; Newton iterations per step: {result.iteration_history}"
        )

    # 6. Verification and export
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    x = domain.current_nodes
    contact.update_candidates(x)
    f_contact = -contact.compute_gradient(x).reshape(-1, 3)  # force on the block
    diag = contact.compute_diagnostics(x)
    fz = f_contact[:, 2]  # ≤ 0: the sphere pushes the block down
    F_fe = -4.0 * float(fz.sum())  # quarter model → full force
    r2 = x[:, 0] ** 2 + x[:, 1] ** 2
    # Second moment of the nodal forces: exact for p0 √(1 − r²/a²), Σ f r² / Σ f = (2/5) a².
    a_fe = float(np.sqrt(2.5 * (fz * r2).sum() / fz.sum())) if F_fe > 0.0 else 0.0

    # Visualization only: nodal pressure p_i = |f_z,i| / A_i with A_i = 1/3 of the incident top-face (z = 0)
    # triangle areas. ContactSurface.vertex_areas also counts the symmetry-plane faces.
    Xs = surface.reference_positions
    top = surface.faces[np.all(np.isclose(Xs[surface.faces, 2], 0.0), axis=1)]
    e1, e2 = Xs[top[:, 1]] - Xs[top[:, 0]], Xs[top[:, 2]] - Xs[top[:, 0]]
    face_area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    top_area = np.zeros(surface.n_vertices)
    np.add.at(top_area, top.ravel(), np.repeat(face_area / 3.0, 3))
    on_top = top_area > 0.0
    pressure = np.zeros(mesh.n_nodes)
    top_nodes = surface.vertex_nodes[on_top]
    pressure[top_nodes] = -fz[top_nodes] / top_area[on_top]

    F_h = hertz.force_from_penetration(delta)
    a_h = hertz.contact_radius_from_penetration(delta)
    a_of_F = hertz.contact_radius(F_fe)

    def rel(v: float, ref: float) -> str:
        return f"{100.0 * (v / ref - 1.0):+.2f} %"

    table = Table(title="Hertz contact: FE (barrier) vs analytical", border_style="cyan")
    table.add_column("Quantity", style="bold white")
    table.add_column("FE", justify="right", style="cyan")
    table.add_column("Hertz", justify="right")
    table.add_column("Error", justify="right", style="bold yellow")
    table.add_row("Force F \\[µN] (from δ)", f"{F_fe:.5g}", f"{F_h:.5g}", rel(F_fe, F_h))
    table.add_row("Contact radius a \\[mm] (from δ)", f"{a_fe:.5g}", f"{a_h:.5g}", rel(a_fe, a_h))
    table.add_row("Contact radius a \\[mm] (from F_FE)", f"{a_fe:.5g}", f"{a_of_F:.5g}", rel(a_fe, a_of_F))
    table.add_section()
    table.add_row(
        "Min distance sphere–surface \\[mm]",
        f"{diag.min_distance:.3g}",
        f"d̂ = {contact.activation_distance:.3g}",
        "> 0 required",
    )
    table.add_row("Active contact vertices", f"{diag.n_active}", "", "")
    table.add_row("Newton iterations (total)", f"{sum(result.iteration_history)}", "", "")
    table.add_row("Converged", f"{result.converged}", "", "")
    console.print(table)
    console.print(
        "[dim]F and a are the verified quantities (tests/test_contact_solver_benchmarks.py). The exported "
        "ContactPressure = nodal force / lumped area is for visualization only: barrier forces are lumped at "
        "surface vertices (with Tet10, at the vertices of the split quadratic faces), so they do not give a "
        "pointwise pressure; measured p0 is +7 % (Tet4) and +33 % (Tet10) off Hertz.[/dim]"
    )

    xdmf_file = out_dir / "hertz_sphere_contact.xdmf"
    with SimulationWriter(output_path=xdmf_file, mesh=mesh, format="xdmf") as writer:
        writer.add_timestep(
            time=0.0,
            displacement=domain.displacement,
            point_data={"ContactForce": f_contact, "ContactPressure": pressure},
        )
    sphere_surface = SurfaceMesh(pv.Sphere(radius=R, center=sphere.center, theta_resolution=96, phi_resolution=96))
    with SimulationWriter(output_path=out_dir / "rigid_sphere.xdmf", mesh=sphere_surface, format="xdmf") as writer:
        writer.add_timestep(time=0.0)  # geometry only
    console.print(f"  • Exported: [cyan]{xdmf_file}[/cyan] and rigid_sphere.xdmf")


if __name__ == "__main__":
    main()
