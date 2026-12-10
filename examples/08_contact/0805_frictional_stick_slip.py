"""
Example 0805: Coulomb Friction — Block Sliding to a Stop on a Rigid Floor.

An elastic block rests on a rigid plane under gravity and is given an initial
horizontal velocity v0. Coulomb friction decelerates it until it sticks.
Analytical solution for a rigid block (constant normal force N = m g):

    sliding:  a = −μ g,   v(t) = v0 − μ g t,   x(t) = v0 t − ½ μ g t²
    stop:     t* = v0 / (μ g),   x* = v0² / (2 μ g)
    after t*: stick, v = 0 (static friction needs only |f_T| ≤ μ N = 0 here)

Contact model (contract §1.6): lagged, smoothed Coulomb friction on the
barrier obstacle contact. The friction potential is
E_f = μ Σ_k λ_k f₀(‖T_kᵀ(x − x^n)‖), with λ_k and T_k frozen at the start of
each lagging iteration and f₀ the C² smoothed Coulomb integral with slip
threshold ε_u = ε_v Δt. Dynamics use the backward Euler incremental
potential (contract §3.3): stable, never adds energy, and numerically
dissipative for the elastic vibration of the block. It integrates the rigid
sliding motion under a constant force exactly.

Expected deviations from the rigid-block solution:
- Stopping distance about v0 Δt / 2 short (−1.4 % at the defaults): backward
  Euler advances x by v_{n+1} Δt.
- After the stop the block oscillates about a fixed position (measured: range
  ~0.03 mm, peak speed ~5 mm/s, decaying). This is elastic recoil: friction
  shears the block while it slides, and the shear is released when it
  sticks. Stick-phase creep from the smoothing (order ε_v) is much smaller.
- Normal force within ~1 % of the weight on average (elastic vibration, lagged λ).

Example parameters (project rule 4):
- ``friction_smoothing_velocity`` ε_v is required for frictional dynamics
  (no library default). Here ε_v = 1e-3 v0: small compared with the sliding
  speed, so the block is in full slip (f₁ = 1) until it is almost stopped
  (IPC recommends ~1e-3 of the speed scale).
- The block starts at 0.999 d̂ above the plane, just inside the barrier
  activation distance, so the run starts without an impact.
- Rayleigh damping is stiffness-proportional only (β): mass-proportional
  damping would also brake the rigid sliding motion.

Where to read further:
- M. Li et al., *Incremental Potential Contact*, ACM TOG 39(4), 2020, §5 (lagged friction).
- P. Wriggers, *Computational Contact Mechanics*, 2nd ed., Springer 2006, Ch. 5 (Coulomb law).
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

from psierra.analysis import NonlinearDynamicAnalysis
from psierra.boundary import DirichletManager, GravityLoad
from psierra.contact.model import ObstacleContact
from psierra.contact.obstacle import PlaneObstacle
from psierra.contact.surface import ContactSurface
from psierra.damping import RayleighDamping
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.exchange.writer import SimulationWriter
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh

G = 9810.0  # gravity [mm/s²]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0805: Coulomb friction, block sliding to a stop")
    parser.add_argument("--friction", type=float, default=0.35, help="Coulomb coefficient μ (default: 0.35)")
    parser.add_argument("--v-init", type=float, default=250.0, help="Initial sliding speed v0 [mm/s] (default: 250)")
    parser.add_argument("--dt", type=float, default=1e-3, help="Time step [s] (default: 1e-3)")
    parser.add_argument(
        "--duration-factor", type=float, default=1.5, help="Simulated time as a multiple of t* (default: 1.5)"
    )
    parser.add_argument(
        "--output-dir", default="results/08_contact/0805_frictional_stick_slip", help="Output directory"
    )
    return parser.parse_args()


def block_mesh(size: tuple[float, float, float], cells: tuple[int, int, int], z0: float) -> VolumetricMesh:
    spacing = tuple(s / c for s, c in zip(size, cells))
    grid = pv.ImageData(dimensions=tuple(c + 1 for c in cells), spacing=spacing, origin=(0.0, 0.0, z0))
    return VolumetricMesh(pv.UnstructuredGrid(grid.triangulate()))


def main() -> None:
    args = parse_args()
    console = Console()
    mu, v0, dt = args.friction, args.v_init, args.dt
    t_stop, x_stop = v0 / (mu * G), v0**2 / (2.0 * mu * G)
    n_steps = int(np.ceil(args.duration_factor * t_stop / dt))
    console.print(
        Panel.fit(
            "[bold cyan]Example 0805: Coulomb Friction — Block Sliding to a Stop[/bold cyan]\n"
            f"[dim]μ = {mu} | v0 = {v0:g} mm/s | dt = {dt:g} s | {n_steps} steps | "
            f"analytical t* = {t_stop:.4f} s, x* = {x_stop:.3f} mm[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    E, nu, rho = 5.0e4, 0.25, 2700e-6  # [Pa], [-], [g/mm³]
    size, cells = (20.0, 20.0, 10.0), (4, 4, 2)

    # 1. Mesh: the start height needs d̂ = ρ_d h̄, so measure h̄ on a probe surface first.
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    h_bar = ContactSurface.from_arrays(*_surface_arrays(block_mesh(size, cells, 0.0))).mean_edge_length
    z0 = 0.999 * 0.1 * h_bar  # 0.999 d̂ with the default ρ_d = 0.1
    mesh = block_mesh(size, cells, z0)
    console.print(
        f"  • Block {size} mm, {cells} cells → {mesh.n_nodes} nodes, {mesh.n_elements} Tet4; bottom at z = {z0:.4g} mm"
    )

    # 2. Material & element
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=rho)
    material = NeoHookean(params)
    element = Tet4TotalLagrangian(material)
    console.print(f"  • NeoHookean, E = {E:g} Pa, ν = {nu}, ρ = {rho:g} g/mm³; Tet4TotalLagrangian")

    # 3. Domain and contact
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    domain = SolidDomain(mesh, material, element)
    contact = ObstacleContact(
        ContactSurface.from_domain(domain),
        [PlaneObstacle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])],
        youngs_modulus=E,
        n_dofs=domain.n_dofs,
        friction=mu,
        friction_smoothing_velocity=1e-3 * v0,  # ε_v: see module docstring
    )
    console.print(
        f"  • Rigid plane z = 0, barrier d̂ = {contact.activation_distance:.4g} mm, μ = {mu}, ε_v = {1e-3 * v0:g} mm/s"
    )

    # 4. Loads and initial state
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    M = domain.assemble_mass_matrix()
    f_ext = GravityLoad(acceleration=(0.0, 0.0, -G)).compute_force_vector(M)
    dirichlet = DirichletManager(domain.n_dofs)  # free body
    domain.update_state(v=np.tile([v0, 0.0, 0.0], mesh.n_nodes))
    weight = -float(f_ext[2::3].sum())
    console.print(f"  • Gravity {G:g} mm/s² along −z (weight {weight:.4g} µN); initial v = ({v0:g}, 0, 0) mm/s")

    # 5. Time stepping, one step per call to record the history
    console.print("\n[bold yellow][5/6] Executing Simulation Solver[/bold yellow]")
    analysis = NonlinearDynamicAnalysis(domain, damping=RayleighDamping(alpha=0.0, beta=1e-4))
    writer = SimulationWriter(output_path=out_dir / "sliding_block.xdmf", mesh=mesh, format="xdmf")
    times, xs, vs, fts, fns, iters = [0.0], [0.0], [v0], [0.0], [0.0], []
    converged = True
    t0 = time.perf_counter()
    for k in range(n_steps):
        res = analysis.solve(
            dirichlet,
            f_ext,
            dt=dt,
            n_steps=1,
            contact=[contact],
            nr_iterations=40,
            verbose=False,
            writer=writer,
            initial_step=k,
            initial_time=k * dt,
        )
        if not res.converged:
            converged = False
            console.print(f"  [bold red]✗ Step {k + 1} did not converge[/bold red]")
            break
        iters.append(sum(res.iteration_history))
        x = domain.current_nodes
        contact.update_candidates(x)
        f_c = -contact.compute_gradient(x)
        times.append((k + 1) * dt)
        xs.append(float(domain.displacement[:, 0].mean()))
        vs.append(float(domain.v[0::3].mean()))
        fts.append(float(f_c[0::3].sum()))
        fns.append(float(f_c[2::3].sum()))
    writer.close()
    runtime = time.perf_counter() - t0
    times, xs, vs = np.array(times), np.array(xs), np.array(vs)

    # 6. Verification against the rigid-block solution
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    v_ana = np.maximum(v0 - mu * G * times, 0.0)
    sliding = (times > 0.1 * t_stop) & (times < 0.8 * t_stop)
    decel = -np.polyfit(times[sliding], vs[sliding], 1)[0]
    i_stop = int(np.argmax(vs <= 0.01 * v0)) if np.any(vs <= 0.01 * v0) else len(vs) - 1
    ratio_ft_fn = np.abs(np.array(fts)[1:]) / np.maximum(np.array(fns)[1:], 1e-300)
    mid = sliding[1:]

    table = Table(title="Block sliding to a stop: FE vs rigid-block Coulomb solution", border_style="cyan")
    table.add_column("Quantity", style="bold white")
    table.add_column("FE", justify="right", style="cyan")
    table.add_column("Analytical", justify="right")
    table.add_column("Error", justify="right", style="bold yellow")
    table.add_row(
        "Deceleration (fit, 0.1–0.8 t*) \\[mm/s²]",
        f"{decel:.5g}",
        f"{mu * G:.5g}",
        f"{100 * (decel / (mu * G) - 1):+.2f} %",
    )
    table.add_row(
        "Stop time (v < 1 % v0) \\[s]",
        f"{times[i_stop]:.4f}",
        f"{t_stop:.4f}",
        f"{100 * (times[i_stop] / t_stop - 1):+.2f} %",
    )
    table.add_row(
        "Displacement at end \\[mm]", f"{xs[-1]:.4f}", f"{x_stop:.4f}", f"{100 * (xs[-1] / x_stop - 1):+.2f} %"
    )
    table.add_row(
        "Mean |f_T| / f_N while sliding",
        f"{ratio_ft_fn[mid].mean():.4f}",
        f"{mu}",
        f"{100 * (ratio_ft_fn[mid].mean() / mu - 1):+.2f} %",
    )
    table.add_row("Mean f_N / weight while sliding", f"{np.mean(np.array(fns)[1:][mid]) / weight:.4f}", "1", "")
    after = times >= times[i_stop]
    table.add_row(
        "Position range after the stop \\[mm] (stick)",
        f"{np.ptp(xs[after]):.3g}",
        "0",
        f"max |v| {np.abs(vs[after]).max():.3g} mm/s",
    )
    table.add_section()
    table.add_row("Max |v − v_ana| \\[mm/s]", f"{np.abs(vs - v_ana).max():.3g}", "", "")
    table.add_row(
        "Min distance to floor \\[mm] (> 0)", f"{contact.compute_min_distance(domain.current_nodes):.3g}", "", ""
    )
    table.add_row("Newton iterations total / max per step", f"{sum(iters)} / {max(iters) if iters else 0}", "", "")
    table.add_row("Completed / converged", f"{len(times) - 1}/{n_steps} / {converged}", "", "")
    table.add_row("Wall time \\[s]", f"{runtime:.1f}", "", "")
    console.print(table)

    np.savetxt(
        out_dir / "history.csv",
        np.column_stack([times, xs, vs, v_ana]),
        delimiter=",",
        header="t_s,mean_ux_mm,mean_vx_mm_s,v_analytical_mm_s",
        comments="",
    )
    console.print(f"  • Exported: [cyan]{out_dir / 'sliding_block.xdmf'}[/cyan] and history.csv")


def _surface_arrays(mesh: VolumetricMesh) -> tuple[np.ndarray, np.ndarray]:
    """Boundary vertices and triangles of a volume mesh (compact numbering)."""
    surface = mesh.surface
    return np.asarray(surface.nodes), np.asarray(surface.elements)


if __name__ == "__main__":
    main()
