"""
Example 0403: Static Brain Shift with a Tumor (One Material per Region).

Demonstrates:
1. Meshing a segmented brain surface that contains the tumor as a nested part
   (`SurfaceCleaner` and `GmshMesher` with `embedded_regions=True`; cell array `Region`: 0 brain, 1 tumor).
2. Giving each region its own material: `SolidDomain(mesh, material={0: ..., 1: ...}, element={0: ..., 1: ...})`.
3. Solving the brain with a stiffer tumor and a homogeneous brain on the same mesh, under gravity.
4. Comparing both: displacement, mean strain inside each region, and Eshelby's estimate for a stiff sphere.

Theory: docs/05_system_assembly_boundaries_and_domain_coupling.md, section 1.3.

Tumor properties
----------------
Stiffness: E_tumor = 3 E_brain (option `--stiffness-ratio`), the usual assumption in finite element models of
brain shift: SlicerCBM (Int J CARS 2023, doi:10.1007/s11548-023-02881-7) gives the tumor three times the shear
modulus of healthy brain. Both regions have the same Poisson's ratio here, so the ratio of Young's moduli equals
the ratio of shear moduli. Measured ratios scatter with tumor type and method: intraoperative shear wave
elastography by Chauvet et al. (Ultraschall Med 2016, 37(6):584-590) found 11.4-33.1 kPa for brain tumors against
7.3 kPa for normal brain, a ratio of 1.6 to 4.5. Only the ratio is taken from there; the brain modulus stays
3.0 kPa, as in example 0402. The type of the tumor in this data set is not known.

Density: 1040 kg/m^3, equal to the brain. This is the value used for a brain tumor in a published model
(arXiv:2102.09742, section on tumor forces); no measured value was found for this tumor.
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
from psierra.boundary import DirichletConstraint, DirichletManager, GravityLoad
from psierra.domain import SolidDomain
from psierra.element import Tet4TotalLagrangian
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import SurfaceMesh, VolumetricMesh
from psierra.mesher import GmshMesher, SurfaceCleaner

BRAIN, TUMOR = 0, 1  # region tags written by GmshMesher: 0 is the enclosing body, 1 the nested part

SURGICAL_POSTURES = {
    "supine": (0.0, -9810.0, 0.0, "Supine (Posterior sag along -Y)"),
    "prone": (0.0, 9810.0, 0.0, "Prone (Anterior sag along +Y)"),
    "left_lateral": (-9810.0, 0.0, 0.0, "Left Lateral (Sag along -X)"),
    "right_lateral": (9810.0, 0.0, 0.0, "Right Lateral (Sag along +X)"),
    "upright": (0.0, 0.0, -9810.0, "Sitting / Upright (Caudal sag along -Z)"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Example 0403: Static Brain Shift with a Tumor")
    parser.add_argument(
        "--posture",
        type=str,
        choices=list(SURGICAL_POSTURES.keys()),
        default="supine",
        help="Surgical patient posture controlling gravity vector direction (default: supine)",
    )
    parser.add_argument(
        "--stiffness-ratio",
        type=float,
        default=3.0,
        help="Young's modulus of the tumor divided by that of the brain (default: 3.0, see the module docstring)",
    )
    parser.add_argument("--edge-length", type=float, default=5.0, help="Target edge length in mm (default: 5.0)")
    parser.add_argument("--steps", type=int, default=2, help="Number of incremental load steps (default: 2)")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/04_nonlinear_static/0403_brain_tumor",
        help="Base output directory (default: results/04_nonlinear_static/0403_brain_tumor)",
    )
    return parser.parse_args()


def create_tissue(youngs_modulus: float) -> NeoHookean:
    """Neo-Hookean tissue; Poisson's ratio and density are those of the brain in example 0402."""
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(
        youngs_modulus=youngs_modulus,  # Pa = g/(mm·s²) (mm–g–s)
        poissons_ratio=0.45,
        mass_density=1040e-6,  # 1040 kg/m³ in g/mm³
    )
    return NeoHookean(params)


def compute_mean_displacement(domain: SolidDomain, ids: np.ndarray) -> np.ndarray:
    """Volume-weighted mean displacement of the elements in the mask `ids` in mm, shape (3,)."""
    u_e = domain.displacement[domain.mesh.elements[ids]].mean(axis=1)
    return np.average(u_e, axis=0, weights=domain.mesh.volumes[ids])


def compute_equivalent_strains(domain: SolidDomain) -> np.ndarray:
    """Equivalent strain sqrt(2/3 E':E') per element, E' the deviator of the Green-Lagrange strain (Tet4)."""
    X = domain.mesh.nodes[domain.mesh.elements]
    x = domain.current_nodes[domain.mesh.elements]
    dX = np.swapaxes(X[:, 1:] - X[:, :1], 1, 2)  # edge vectors as columns, reference configuration
    dx = np.swapaxes(x[:, 1:] - x[:, :1], 1, 2)  # and current configuration
    F = dx @ np.linalg.inv(dX)
    E = 0.5 * (np.swapaxes(F, 1, 2) @ F - np.eye(3))
    E_dev = E - np.trace(E, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)
    return np.sqrt(2.0 / 3.0 * np.sum(E_dev**2, axis=(1, 2)))


def compute_inclusion_strain_ratio(stiffness_ratio: float, poissons_ratio: float) -> float:
    """
    Shear strain in a stiffer sphere divided by the strain far away: 1 / (1 + beta (r - 1)),
    beta = 2 (4 - 5 nu) / (15 (1 - nu)); Eshelby, Proc. R. Soc. A 241 (1957) 376-396.

    Holds for a sphere in an infinite linear elastic body under uniform strain. The tumor is none of these exactly,
    so this is only an estimate of the size of the effect.
    """
    beta = 2.0 * (4.0 - 5.0 * poissons_ratio) / (15.0 * (1.0 - poissons_ratio))
    return 1.0 / (1.0 + beta * (stiffness_ratio - 1.0))


def main() -> None:
    args = parse_args()
    console = Console()
    gx, gy, gz, posture_desc = SURGICAL_POSTURES[args.posture]

    console.print(
        Panel.fit(
            f"[bold cyan]Example 0403: Brain Shift with a Tumor ({args.posture.upper()})[/bold cyan]\n"
            f"[white]{posture_desc}[/white]\n"
            "[dim]One Material per Region, compared with a Homogeneous Brain[/dim]",
            title="[bold blue]project-sierra — Nonlinear Static[/bold blue]",
            border_style="cyan",
        )
    )
    out_dir = Path(args.output_dir) / f"{args.posture}_ratio{args.stiffness_ratio:g}"

    # 1. Mesh with regions
    console.print("\n[bold yellow][1/6] Loading Mesh Geometry[/bold yellow]")
    surface_path = Path("data/mrbraintumor1/scan/segmented/brain.stl")
    # The feature angle keeps the edges of the segmented brain, as in example 0107
    cleaner = SurfaceCleaner(edge_length=args.edge_length, embedded_regions=True, feature_angle=30.0)
    surface = cleaner.clean(SurfaceMesh(surface_path)).surface
    mesh: VolumetricMesh = GmshMesher(embedded_regions=True).generate(surface)
    volumes = np.bincount(mesh.regions, weights=mesh.volumes)
    if len(volumes) != 2:
        raise RuntimeError(f"Expected two regions (brain, tumor), found {len(volumes)}")
    console.print(f"  • Source Surface    : [cyan]{surface_path}[/cyan] (brain with nested tumor)")
    console.print(
        f"  • Nodes / Elements  : [green]{mesh.n_nodes}[/green] nodes | [green]{mesh.n_elements}[/green] Tet4 elements"
    )
    for tag, name in ((BRAIN, "Brain"), (TUMOR, "Tumor")):
        console.print(
            f"  • Region {tag} ({name})  : [green]{np.count_nonzero(mesh.regions == tag)}[/green] elements, "
            f"[green]{volumes[tag] * 1e-3:.1f}[/green] cm³"
        )

    # 2. One material and one element object per region
    console.print("\n[bold yellow][2/6] Configuring Material & Element Formulation[/bold yellow]")
    E_brain = 3000.0  # Pa, as in example 0402
    E_tumor = args.stiffness_ratio * E_brain
    brain, tumor = create_tissue(E_brain), create_tissue(E_tumor)
    console.print(f"  • Brain   : [cyan]Neo-Hookean[/cyan], E = {E_brain:.0f} Pa, nu = 0.45, rho = 1040e-6 g/mm³")
    console.print(f"  • Tumor   : [cyan]Neo-Hookean[/cyan], E = {E_tumor:.0f} Pa, nu = 0.45, rho = 1040e-6 g/mm³")
    console.print("  • Element : [cyan]Tet4TotalLagrangian[/cyan] in both regions")

    # 3. Domains: the same mesh with two materials and with one
    console.print("\n[bold yellow][3/6] Setting Up Physical Domain[/bold yellow]")
    domains = {
        "with_tumor": SolidDomain(
            mesh,
            material={BRAIN: brain, TUMOR: tumor},
            element={BRAIN: Tet4TotalLagrangian(brain), TUMOR: Tet4TotalLagrangian(tumor)},
        ),
        "homogeneous": SolidDomain(mesh, brain, Tet4TotalLagrangian(brain)),
    }
    console.print(domains["with_tumor"])

    # 4. Boundary conditions and gravity
    console.print("\n[bold yellow][4/6] Applying Boundary Conditions & External Loads[/bold yellow]")
    clamped_nodes = np.where(mesh.nodes[:, 1] < -20.0)[0]  # cranial base and posterior support, as in 0402
    dirichlet = DirichletManager(mesh.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(clamped_nodes, components=(0, 1, 2), value=0.0))
    gravity = GravityLoad(acceleration=(gx, gy, gz))
    console.print(f"  • Cranial Base Fixed Nodes : [green]{len(clamped_nodes)}[/green]")
    console.print(f"  • Posture Gravity Vector   : gx={gx:.0f}, gy={gy:.0f}, gz={gz:.0f} mm/s²")

    # 5. Solve both
    console.print("\n[bold yellow][5/6] Executing Simulation Solver[/bold yellow]")
    for name, domain in domains.items():
        t0 = time.perf_counter()
        result = NonlinearStaticAnalysis(domain).solve(
            dirichlet=dirichlet,
            f_ext=gravity.compute_force_vector(domain.assemble_mass_matrix()),  # each region's own density
            n_steps=args.steps,
            nr_iterations=20,
            nr_tol=1e-6,  # tighter than 0402: the two results are subtracted below
            verbose=False,
        )
        if not result.converged:
            raise RuntimeError(f"{name}: stopped after {result.steps_completed} steps: {result.failure_reason}")
        console.print(
            f"  [green]✓ {name}: equilibrium reached in {time.perf_counter() - t0:.1f} s[/green] "
            f"(Newton iterations per step: {result.iteration_history})"
        )

    # 6. Comparison
    console.print("\n[bold yellow][6/6] Verifying Results & State Export[/bold yellow]")
    strains = {name: compute_equivalent_strains(domain) for name, domain in domains.items()}

    def compute_mean_strain(name: str, tag: int) -> float:
        ids = mesh.regions == tag
        return float(np.average(strains[name][ids], weights=mesh.volumes[ids]))

    g_unit = np.array([gx, gy, gz]) / np.linalg.norm([gx, gy, gz])
    rows = {
        "Peak displacement (mm)": lambda name: float(np.linalg.norm(domains[name].displacement, axis=1).max()),
        "Mean displacement along gravity (mm)": lambda name: float(
            compute_mean_displacement(domains[name], np.full(mesh.n_elements, True)) @ g_unit
        ),
        "Mean tumor displacement (mm)": lambda name: float(
            np.linalg.norm(compute_mean_displacement(domains[name], mesh.regions == TUMOR))
        ),
        "Mean equivalent strain, tumor (%)": lambda name: 100.0 * compute_mean_strain(name, TUMOR),
        "Mean equivalent strain, brain (%)": lambda name: 100.0 * compute_mean_strain(name, BRAIN),
    }
    table = Table(title=f"Tumor {args.stiffness_ratio:g}x as stiff as the brain, {args.posture}", border_style="cyan")
    table.add_column("Quantity", style="bold white")
    table.add_column("With tumor", style="cyan", justify="right")
    table.add_column("Homogeneous", style="cyan", justify="right")
    table.add_column("Change", style="cyan", justify="right")
    for label, compute in rows.items():
        a, b = compute("with_tumor"), compute("homogeneous")
        table.add_row(label, f"{a:.3f}", f"{b:.3f}", f"{100.0 * (a - b) / b:+.1f} %")
    console.print(table)

    strain_ratio = compute_mean_strain("with_tumor", TUMOR) / compute_mean_strain("homogeneous", TUMOR)
    console.print(
        f"  • Tumor strain, with tumor / homogeneous: [green]{strain_ratio:.2f}[/green] "
        f"(Eshelby estimate for a sphere: {compute_inclusion_strain_ratio(args.stiffness_ratio, 0.45):.2f})"
    )
    difference = np.linalg.norm(domains["with_tumor"].displacement - domains["homogeneous"].displacement, axis=1)
    i_max = int(difference.argmax())
    tumor_centroid = np.average(
        mesh.centroids[mesh.regions == TUMOR], axis=0, weights=mesh.volumes[mesh.regions == TUMOR]
    )
    console.print(
        f"  • Largest difference between the two: [green]{difference[i_max]:.3f}[/green] mm, "
        f"{np.linalg.norm(mesh.nodes[i_max] - tumor_centroid):.0f} mm from the tumor centroid"
    )

    for name, domain in domains.items():
        path = out_dir / f"{name}.vtu"
        domain.save_state(path, cell_data={"Equivalent Strain": strains[name]})  # Region is exported with the mesh
        console.print(f"[bold green]✓ State saved to:[/bold green] [cyan]{path}[/cyan]")


if __name__ == "__main__":
    main()
