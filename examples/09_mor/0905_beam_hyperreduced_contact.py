"""
Example 0905: Hyper-Reduced Probe Contact on a Soft Cantilever.

A rigid spherical probe indents the top of a soft NeoHookean cantilever
(E = 21 kPa). The reduced model is trained only on physical contact states,
full-order penalty contact solves at a grid of probe positions, and is then
checked against full-order solves at probe positions it has not seen.

Pipeline:
1. Offline training (full order): for every training probe position the probe
   is pushed in by δ in a few increments with ``NonlinearStaticAnalysis`` and
   the penalty ``ObstacleContact`` (contract §1.4). Every converged increment
   gives a displacement snapshot u_k and its contact force f_c,k = −∇E.
   No single-node point loads are used (contract §3.5).
2. Basis: ``EnrichedPODBasis`` from the displacement snapshots plus contact
   compliance modes K₀⁻¹ f_c of the physical contact forces.
3. Cubature: contact-aware ECSW (``ContactAwareECSWTrainingMatrix``,
   ``ContactAwareECSWOptimizer``) on the same snapshots and forces.
4. Online: ``HyperReducedStaticSolver`` with ``ReducedObstacleContact``:
   x_s = X_s + Φ_s u_r, f_r,c = −Φ_sᵀ∇E(x_s), K_r,c = Φ_sᵀ∇²E Φ_s, with the
   same penalty potential as the full-order model.

Gate (contract Phase 5), printed at the end:
- Basis: no mode has a surface amplitude peak / 99th percentile > 5 caused
  by a single node (peak > 2× its largest surface neighbour). A mode
  localized to a contact patch of several nodes is physical and passes.
- At 3 untrained probe positions: peak displacement and total contact force
  within 10 % of the full-order solution.

Contact parameters: library defaults (penalty k_n = κ̂ E / h̄, κ̂ = 1).

Where to read further:
- S. Volkwein, *Proper Orthogonal Decomposition: Theory and Reduced-Order Modelling*, Ch. 1–2.
- C. Farhat, T. Chapman, P. Avery, IJNME 102 (2015) (ECSW for nonlinear structural dynamics).
- P. Wriggers, *Computational Contact Mechanics*, 2nd ed., §6.2 (penalty method).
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

from psierra.analysis import NonlinearStaticAnalysis
from psierra.boundary import DirichletConstraint, DirichletManager
from psierra.contact import ContactSurface, ObstacleContact, SphereObstacle
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.hyperreduction.contact import ReducedObstacleContact
from psierra.hyperreduction.contact_ecsw import (
    ContactAwareECSWOptimizer,
    ContactAwareECSWTrainingMatrix,
    ContactAwareHyperReducedModel,
)
from psierra.hyperreduction.static import HyperReducedStaticSolver
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.reduction.basis import EnrichedPODBasis

# Beam: x ∈ [−W/2, W/2], y ∈ [−W/2, W/2], z ∈ [0, L]; clamped at z = 0; probe on the top face y = W/2.
W, L = 40.0, 200.0
TEST_POSITIONS = [(5.0, 85.0), (-7.0, 145.0), (3.0, 175.0)]  # (x, z) of untrained probe positions [mm]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0905: hyper-reduced probe contact on a cantilever")
    parser.add_argument(
        "--cells", type=int, nargs=3, default=(6, 6, 30), help="Hex cells (x y z) before tetrahedralization"
    )
    parser.add_argument("--probe-radius", type=float, default=15.0, help="Probe sphere radius [mm] (default: 15)")
    parser.add_argument(
        "--indentation", type=float, default=6.0, help="Probe travel into the top face [mm] (default: 6)"
    )
    parser.add_argument("--increments", type=int, default=3, help="Probe increments per position (default: 3)")
    parser.add_argument(
        "--train-z",
        type=float,
        nargs="+",
        default=[float(z) for z in range(30, 191, 10)],
        help="Training probe z positions [mm] (default: every 10 mm, below the ~13 mm contact patch radius)",
    )
    parser.add_argument(
        "--train-x", type=float, nargs="+", default=[-10.0, 0.0, 10.0], help="Training probe x positions [mm]"
    )
    parser.add_argument("--max-bulk-modes", type=int, default=20, help="Max POD modes from snapshots (default: 20)")
    parser.add_argument(
        "--max-contact-modes",
        type=int,
        default=6,
        help="Max contact compliance modes K₀⁻¹f_c (default: 6; with 10 the last ones are single-node spikes, "
        "see the mode check)",
    )
    parser.add_argument("--ecsw-tol", type=float, default=0.01, help="ECSW relative tolerance (default: 0.01)")
    parser.add_argument(
        "--output-dir", default="results/09_mor/0905_beam_hyperreduced_contact", help="Output directory"
    )
    return parser.parse_args()


def beam_mesh(cells: tuple[int, int, int]) -> VolumetricMesh:
    spacing = (W / cells[0], W / cells[1], L / cells[2])
    grid = pv.ImageData(dimensions=tuple(c + 1 for c in cells), spacing=spacing, origin=(-W / 2, -W / 2, 0.0))
    ugrid = pv.UnstructuredGrid(grid.triangulate())
    ugrid.points = np.asarray(ugrid.points, dtype=np.float64)
    return VolumetricMesh(ugrid)


def probe_center(x: float, z: float, depth: float, radius: float) -> np.ndarray:
    """Sphere centre for probe tip at depth `depth` below the undeformed top face."""
    return np.array([x, W / 2 + radius - depth, z])


def main() -> None:
    args = parse_args()
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]Example 0905: Hyper-Reduced Probe Contact on a Soft Cantilever[/bold cyan]\n"
            f"[dim]probe R = {args.probe_radius} mm, δ = {args.indentation} mm | "
            f"{len(args.train_x) * len(args.train_z)} training positions | penalty contact, default parameters[/dim]",
            title="[bold blue]project-sierra — Contact[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mesh
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    mesh = beam_mesh(tuple(args.cells))
    console.print(
        f"  • Beam {W:g} × {W:g} × {L:g} mm: {mesh.n_nodes} nodes, {mesh.n_elements} Tet4, {3 * mesh.n_nodes} DOFs"
    )

    # 2. Material & element
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=21000.0, poissons_ratio=0.35, mass_density=1100e-6)
    material = NeoHookean(params)
    element = Tet4TotalLagrangian(material)
    console.print("  • NeoHookean E = 21 kPa, ν = 0.35; Tet4TotalLagrangian")

    # 3. Domain and full-order penalty probe contact
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain & Contact[/bold yellow]")
    domain = SolidDomain(mesh, material, element)
    probe = SphereObstacle([0.0, 0.0, 0.0], args.probe_radius)
    contact = ObstacleContact(
        ContactSurface.from_domain(domain), [probe], youngs_modulus=21000.0, n_dofs=domain.n_dofs, potential="penalty"
    )
    console.print(
        f"  • Penalty probe contact: k_n = {contact.stiffness:.4g} (κ̂ E / h̄, h̄ = {contact.mean_edge_length:.3g} mm)"
    )

    # 4. Boundary conditions
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    root = np.flatnonzero(mesh.nodes[:, 2] <= 1e-9)
    dirichlet = DirichletManager(domain.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(root, components=(0, 1, 2), value=0.0))
    console.print(f"  • Root (z = 0) clamped: {len(root)} nodes; load = probe displacement only")
    depths = [args.indentation * (k + 1) / args.increments for k in range(args.increments)]
    analysis = NonlinearStaticAnalysis(domain)

    def full_order(x: float, z: float) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
        """Full-order probe indentation; returns per-increment displacements and contact forces."""
        domain.reset_state()
        us, fs = [], []
        for d in depths:
            probe.set_pose(probe_center(x, z, d, args.probe_radius))
            res = analysis.solve(
                dirichlet, contact=[contact], n_steps=1, nr_iterations=40, verbose=False, save_history=False
            )
            if not res.converged:
                return us, fs, False
            xc = domain.current_nodes
            contact.update_candidates(xc)
            us.append(domain.u.copy())
            fs.append(-contact.compute_gradient(xc))
        return us, fs, True

    # 5. Offline training, reduced model, online solves
    console.print("\n[bold yellow][5/6] Offline Training → Reduced Model → Online Solves[/bold yellow]")
    # Training snapshots are cached (keyed by everything that changes them); delete the file to retrain.
    key = np.array(
        [*args.cells, args.probe_radius, args.indentation, args.increments, *args.train_z, -1.0, *args.train_x]
    )
    cache = out_dir / "training_snapshots.npz"
    if cache.exists() and np.array_equal(np.load(cache)["key"], key):
        data = np.load(cache)
        S, F = data["S"], data["F"]
        console.print(f"  • Training: {S.shape[1]} physical contact snapshots loaded from [cyan]{cache}[/cyan]")
    else:
        t0 = time.perf_counter()
        S, F = [], []
        for z in args.train_z:
            for x in args.train_x:
                us, fs, ok = full_order(x, z)
                if not ok:
                    raise RuntimeError(f"Full-order training solve did not converge at probe (x, z) = ({x}, {z})")
                S += us
                F += fs
        S, F = np.column_stack(S), np.column_stack(F)
        np.savez(cache, key=key, S=S, F=F)
        console.print(
            f"  • Training: {S.shape[1]} physical contact snapshots from full-order solves in "
            f"{time.perf_counter() - t0:.1f} s (cached to {cache})"
        )

    domain.reset_state()
    K0 = domain.assemble_tangent_stiffness_matrix()
    free = dirichlet.free_dofs
    basis = EnrichedPODBasis.from_snapshots_and_contact(
        bulk_snapshots=S,
        contact_forces=F,
        K_0=_with_clamp(K0, free),
        energy_threshold_bulk=0.99999,
        max_bulk_modes=args.max_bulk_modes,
        energy_threshold_contact=0.999,
        max_contact_modes=args.max_contact_modes,
    )
    console.print(
        f"  • Basis: {basis.n_modes} modes ({basis.n_bulk_modes} POD + {basis.n_contact_modes} contact compliance), "
        f"orthonormality error {basis.orthonormality_error():.1e}"
    )

    probe_zone = np.flatnonzero(
        (mesh.nodes[:, 1] >= W / 2 - 1e-9) & (mesh.nodes[:, 2] >= min(args.train_z) - args.probe_radius)
    )
    A, b, info = ContactAwareECSWTrainingMatrix.build_joint(
        domain=domain, basis=basis, snapshots=S, contact_forces=F, contact_nodes=probe_zone, include_stiffness=True
    )
    rid = ContactAwareECSWOptimizer(tolerance=args.ecsw_tol, verbose=False).optimize(
        A=A, b=b, contact_elements=info["contact_elements"]
    )
    domain.reset_state()
    model = ContactAwareHyperReducedModel(
        domain=domain, basis=basis, rid=rid, dirichlet=dirichlet, surface_nodes=mesh.surface.node_indices
    )
    reduced_contact = ReducedObstacleContact(model, contact)
    model.contact = reduced_contact
    console.print(
        f"  • ECSW: {len(rid.element_indices)} of {mesh.n_elements} elements "
        f"({len(rid.element_indices) / mesh.n_elements:.1%})"
    )

    solver = HyperReducedStaticSolver(model, max_iter=40, tol=1e-6, contact=reduced_contact)

    def reduced(x: float, z: float) -> tuple[np.ndarray, np.ndarray, float]:
        solver.u_r[:] = 0.0
        t = time.perf_counter()
        for d in depths:
            probe.set_pose(probe_center(x, z, d, args.probe_radius))
            solver.solve(f_ext_r=np.zeros(model.r), n_increments=1)
        dt = time.perf_counter() - t
        u = model.reconstruct_displacement(solver.u_r)
        f_s = reduced_contact.compute_surface_forces(solver.u_r)
        return u, f_s, dt

    rows = []
    for x, z in TEST_POSITIONS:
        us, fs, ok = full_order(x, z)
        u_full = us[-1] if ok else None
        F_full = float(fs[-1][1::3].sum()) if ok else np.nan
        u_red, f_s, t_red = reduced(x, z)
        F_red = float(f_s[:, 1].sum())
        peak_full = float(np.linalg.norm(u_full.reshape(-1, 3), axis=1).max()) if ok else np.nan
        peak_red = float(np.linalg.norm(u_red.reshape(-1, 3), axis=1).max())
        rows.append(
            dict(x=x, z=z, ok=ok, peak_full=peak_full, peak_red=peak_red, F_full=F_full, F_red=F_red, t_red=t_red)
        )

    # 6. Verification
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    surf = mesh.surface.node_indices
    Phi = basis.basis_matrix
    # Mode check (contract Phase 5): a mode fails if its surface amplitude peak exceeds 5× the 99th
    # percentile AND the peak is a single-node spike (more than 2× the largest amplitude of the peak
    # node's surface neighbours). Modes localized to a contact patch of several nodes are physical.
    faces = mesh.surface.elements
    local_of = {int(n): i for i, n in enumerate(surf)}
    neighbours: list[set[int]] = [set() for _ in surf]
    for f in faces:
        for a in f:
            neighbours[a].update(int(b) for b in f if b != a)
    worst = (0.0, 0.0, -1)
    spikes = []
    for i in range(basis.n_modes):
        amp = np.linalg.norm(Phi[(3 * surf[:, None] + np.arange(3)).ravel(), i].reshape(-1, 3), axis=1)
        k = int(np.argmax(amp))
        ratio = float(amp[k] / max(np.percentile(amp, 99), 1e-300))
        spike = float(amp[k] / max(amp[list(neighbours[k])].max(), 1e-300))
        if ratio > worst[0]:
            worst = (ratio, spike, i)
        if ratio > 5.0 and spike > 2.0:
            spikes.append(i)
    del local_of
    console.print(
        f"  • Mode check: largest peak / p99 = {worst[0]:.2f} (mode {worst[2]}, peak / max neighbour "
        f"{worst[1]:.2f}); single-node spikes: {spikes or 'none'} → "
        + ("[green]pass[/green]" if not spikes else "[red]FAIL[/red]")
    )

    table = Table(title="Untrained probe positions: reduced vs full order", border_style="cyan")
    for col in (
        "Probe (x, z) [mm]",
        "Peak |u| full [mm]",
        "Peak |u| reduced",
        "Error",
        "Contact F_y full [µN]",
        "F_y reduced",
        "Error",
        "Reduced solve [ms]",
    ):
        table.add_column(col.replace("[", "\\["), justify="right")
    gate = True
    for r in rows:
        e_u = r["peak_red"] / r["peak_full"] - 1.0
        e_f = r["F_red"] / r["F_full"] - 1.0
        gate &= bool(r["ok"]) and abs(e_u) <= 0.10 and abs(e_f) <= 0.10
        table.add_row(
            f"({r['x']:g}, {r['z']:g})",
            f"{r['peak_full']:.4g}",
            f"{r['peak_red']:.4g}",
            f"{100 * e_u:+.2f} %",
            f"{r['F_full']:.4g}",
            f"{r['F_red']:.4g}",
            f"{100 * e_f:+.2f} %",
            f"{1e3 * r['t_red']:.1f}",
        )
    console.print(table)
    console.print(
        "  • Gate (|error| ≤ 10 % in peak displacement and force at all 3 positions): "
        + ("[bold green]pass[/bold green]" if gate else "[bold red]FAIL[/bold red]")
    )

    grid = mesh.ugrid.copy()
    u_last = model.reconstruct_displacement(solver.u_r).reshape(-1, 3)
    grid.point_data["Displacement"] = u_last
    grid.save(str(out_dir / "reduced_last_probe.vtu"))
    x_last, z_last = TEST_POSITIONS[-1]
    pv.Sphere(
        radius=args.probe_radius,
        center=probe_center(x_last, z_last, args.indentation, args.probe_radius),
        theta_resolution=48,
        phi_resolution=48,
    ).save(str(out_dir / "probe.vtp"))
    console.print(f"  • Exported: [cyan]{out_dir / 'reduced_last_probe.vtu'}[/cyan] and probe.vtp")


def _with_clamp(K: object, free: np.ndarray) -> object:
    """K with clamped rows/columns replaced by identity, so K⁻¹ f is the clamped compliance response."""
    import scipy.sparse as spsp

    n = K.shape[0]
    fixed = np.setdiff1d(np.arange(n), free)
    mask = np.ones(n)
    mask[fixed] = 0.0
    D = spsp.diags(mask)
    return (D @ K @ D + spsp.diags(1.0 - mask)).tocsc()


if __name__ == "__main__":
    main()
