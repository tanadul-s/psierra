"""
Lesson 00: one hanging bar, from continuum physics to a file on disk.

Prints every computed number quoted in ``00_the_whole_journey.md``. Units: mm, g, s (stress in Pa).

    uv run python course/00_the_whole_journey.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyvista as pv
import scipy.sparse.linalg as spla

from psierra.analysis import LinearStaticAnalysis
from psierra.boundary import DirichletConstraint, DirichletManager, GravityLoad, select_nodes_by_plane
from psierra.domain import SolidDomain
from psierra.element import Tet4Linear, Tet4TotalLagrangian
from psierra.material import Hookean, IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.reduction import SnapshotManager

LENGTH = 100.0  # L [mm]
WIDTH = 20.0  # side of the square cross-section [mm]
GRAVITY = 9810.0  # g [mm/s²]
SILICONE = (21000.0, 1100e-6)  # E [Pa], rho [g/mm³]
BRAIN = (2500.0, 1040e-6)
OUTPUT = Path("results/course/00")


# --- Building blocks ---------------------------------------------------------------------------


def make_bar(nx: int, nz: int) -> VolumetricMesh:
    """Bar of nx * nx * nz boxes, each cut into tetrahedra. It hangs from the plane z = LENGTH."""
    grid = pv.ImageData(dimensions=(nx + 1, nx + 1, nz + 1), spacing=(WIDTH / nx, WIDTH / nx, LENGTH / nz))
    return VolumetricMesh(grid.triangulate())


def make_domain(mesh: VolumetricMesh, constants: tuple[float, float], linear: bool) -> SolidDomain:
    """Poisson's ratio is 0, so that the linear 3D bar has the 1D solution of the lesson."""
    params = IsotropicElasticParameters()
    params.set_from_youngs_poisson(youngs_modulus=constants[0], poissons_ratio=0.0, mass_density=constants[1])
    material = Hookean(params) if linear else NeoHookean(params)
    return SolidDomain(mesh, material, Tet4Linear(material) if linear else Tet4TotalLagrangian(material))


def make_boundary(domain: SolidDomain) -> DirichletManager:
    dirichlet = DirichletManager(domain.n_dofs)
    dirichlet.add_constraint(DirichletConstraint(select_nodes_by_plane(domain.mesh, plane="xy", bound="max")))
    return dirichlet


def make_weight(domain: SolidDomain, direction: tuple[float, float, float] = (0.0, 0.0, -1.0)) -> np.ndarray:
    gravity = GravityLoad(acceleration=tuple(GRAVITY * d for d in direction))
    return gravity.compute_force_vector(domain.assemble_mass_matrix())


def compute_tip_drop(domain: SolidDomain) -> float:
    """Mean downward displacement of the free end [mm]."""
    tip = select_nodes_by_plane(domain.mesh, plane="xy", bound="min")
    return -float(domain.displacement[tip, 2].mean())


def compute_largest(domain: SolidDomain) -> float:
    """Largest nodal displacement [mm]."""
    return float(np.linalg.norm(domain.displacement, axis=1).max())


def solve_newton(
    domain: SolidDomain, f_ext: np.ndarray, free: np.ndarray, basis: np.ndarray | None = None, verbose: bool = False
) -> int:
    """
    Newton's method for f_int(u) = f_ext, starting from the undeformed bar. Returns the iterations.

    With ``basis`` (Phi, one column per mode) it solves Phi^T (f_ext - f_int(Phi u_r)) = 0 instead.
    A teaching version: no line search, no load steps. Use NonlinearStaticAnalysis for real work.
    """
    domain.reset_state()
    for iteration in range(26):
        residual = (f_ext - domain.assemble_internal_force_vector())[free]
        if basis is not None:
            residual = basis[free].T @ residual
        # Relative to the full load: the projected load Phi^T f_ext can be zero up to round-off
        error = np.linalg.norm(residual) / np.linalg.norm(f_ext[free])
        if verbose:
            print(
                f"    iteration {iteration}: relative residual {error:.1e}, tip drop {compute_tip_drop(domain):.4f} mm"
            )
        if error < 1e-9:
            return iteration
        K = domain.assemble_tangent_stiffness_matrix()[free][:, free]
        if basis is None:
            domain.u[free] += spla.spsolve(K.tocsc(), residual)
        else:
            domain.u[free] += basis[free] @ np.linalg.solve(basis[free].T @ (K @ basis[free]), residual)
    raise RuntimeError(f"Newton did not converge: relative residual {error:.1e}")


# --- Levels ------------------------------------------------------------------------------------


def level_1_continuum() -> None:
    print("\nLevel 1. Continuum physics: exact solution of the small-strain equation")
    for name, (E, rho) in (("silicone", SILICONE), ("brain", BRAIN)):
        stress = rho * GRAVITY * LENGTH
        print(
            f"  {name:8s}: stress at the top {stress:7.1f} Pa, strain there {stress / E:6.1%}, "
            f"tip drop {rho * GRAVITY * LENGTH**2 / (2 * E):.3f} mm"
        )


def level_2_discrete() -> None:
    print("\nLevel 2. Discretized physics: silicone bar")
    E, rho = SILICONE
    exact_tip, exact_stress = rho * GRAVITY * LENGTH**2 / (2 * E), rho * GRAVITY * LENGTH
    print("  1D line elements")
    for n in (1, 2, 4, 8):
        h = LENGTH / n
        K = (E / h) * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))  # per unit area
        K[-1, -1] = E / h
        f = np.full(n, rho * GRAVITY * h)
        f[-1] /= 2
        u = np.linalg.solve(K, f)
        top = E * u[0] / h
        print(
            f"    {n} elements: u = {np.round(u, 4)} mm, tip error {abs(u[-1] / exact_tip - 1):.0e}, "
            f"stress in the top element {top:6.1f} Pa ({top / exact_stress - 1:+.1%})"
        )
    print("  3D bar with psierra (Tet4Linear)")
    for nx, nz in ((1, 5), (2, 10), (4, 20)):
        domain = make_domain(make_bar(nx, nz), SILICONE, linear=True)
        LinearStaticAnalysis(domain).solve(make_boundary(domain), make_weight(domain), verbose=False)
        tip = compute_tip_drop(domain)
        print(f"    {domain.mesh.n_elements:5d} tetrahedra: tip drop {tip:.4f} mm ({tip / exact_tip - 1:+.2%})")


def level_3_computed(domain: SolidDomain, linear_tip: float) -> None:
    print("\nLevel 3. Computed physics: the same bar, as soft as brain, large deformation")
    print(f"  linear answer: {linear_tip:.3f} mm")
    print("  Newton's method, the whole weight at once")
    solve_newton(domain, make_weight(domain), make_boundary(domain).free_dofs, verbose=True)


def level_4_accelerated(domain: SolidDomain) -> SnapshotManager:
    print("\nLevel 4. Accelerated physics: reduced model (POD)")
    free, weight = make_boundary(domain).free_dofs, make_weight(domain)
    snapshots = SnapshotManager(domain.n_dofs)
    for factor in (0.25, 0.5, 0.75, 1.0):
        solve_newton(domain, factor * weight, free)
        snapshots.add_snapshot(domain.u)
    print(f"  4 training solves with 25, 50, 75 and 100 % of the weight; unknowns: {len(free)}")

    cases = (("60 % of the weight, downwards", 0.6 * weight), ("5 % of the weight, sideways", None))
    for name, load in cases:
        if load is None:
            load = 0.05 * make_weight(domain, (1.0, 0.0, 0.0))
        start = time.perf_counter()
        solve_newton(domain, load, free)
        elapsed = time.perf_counter() - start
        reference = domain.u.copy()
        print(f"  test: {name}, largest displacement {compute_largest(domain):.3f} mm, {elapsed * 1e3:.0f} ms")
        for r in (1, 2, 3):
            basis = snapshots.compute_basis(energy_threshold=1.0, max_modes=r).basis
            start = time.perf_counter()
            solve_newton(domain, load, free, basis)
            elapsed = time.perf_counter() - start
            error = np.linalg.norm(domain.u - reference) / np.linalg.norm(reference)
            print(
                f"    {basis.shape[1]} unknowns: displacement error {error:.3%}, largest {compute_largest(domain):.3f} mm, {elapsed * 1e3:.0f} ms"
            )
    return snapshots


def level_5_computer(domain: SolidDomain) -> None:
    print("\nLevel 5. Computer techniques: same numbers, different work")
    free = make_boundary(domain).free_dofs
    domain.reset_state()
    mesh, element = domain.mesh, domain.element

    def measure(function) -> tuple[float, object]:  # best of 3, to ignore disturbances
        times = []
        for _ in range(3):
            start = time.perf_counter()
            result = function()
            times.append(time.perf_counter() - start)
        return min(times), result

    def assemble_one_by_one() -> None:
        for nodes in mesh.elements:
            element.compute_nonlinear_force_and_tangent_stiffness(mesh.nodes[nodes], domain.displacement[nodes])

    t_loop, _ = measure(assemble_one_by_one)
    t_batch, K = measure(domain.assemble_tangent_stiffness_matrix)
    print(f"  element matrices, {mesh.n_elements} elements one by one: {t_loop * 1e3:8.1f} ms")
    print(f"  the same in blocks, including assembly:     {t_batch * 1e3:8.1f} ms")

    K_sparse = K[free][:, free].tocsc()
    K_dense, f = K_sparse.toarray(), make_weight(domain)[free]
    sparse_bytes = K_sparse.data.nbytes + K_sparse.indices.nbytes + K_sparse.indptr.nbytes
    print(f"  K has {len(free)} rows; {K_sparse.nnz / len(free):.0f} of the entries in a row are stored on average")
    print(f"  memory: dense {K_dense.nbytes / 1e6:.1f} MB, sparse {sparse_bytes / 1e6:.1f} MB")
    t_dense, u_dense = measure(lambda: np.linalg.solve(K_dense, f))
    t_sparse, u_sparse = measure(lambda: spla.spsolve(K_sparse, f))
    difference = np.linalg.norm(u_dense - u_sparse) / np.linalg.norm(u_dense)
    print(f"  solve: dense {t_dense * 1e3:.1f} ms, sparse {t_sparse * 1e3:.1f} ms, difference {difference:.0e}")


def level_6_data(domain: SolidDomain, snapshots: SnapshotManager) -> None:
    print("\nLevel 6. Data handling")
    solve_newton(domain, make_weight(domain), make_boundary(domain).free_dofs)
    domain.save_state(OUTPUT / "bar.vtu", include_stresses=True)
    draw_bars(domain)
    path = snapshots.save(OUTPUT / "snapshots.npz", youngs_modulus=BRAIN[0], mass_density=BRAIN[1])
    loaded = SnapshotManager.load(path)
    same = np.array_equal(loaded.get_snapshot_matrix(), snapshots.get_snapshot_matrix())
    print(f"  {OUTPUT / 'bar.vtu'}: open in ParaView, filter 'Warp By Vector'")
    print(f"  {path}: {loaded.n_snapshots} snapshots, read back bit for bit: {same}")
    print(f"  stored with them: {sorted(loaded.metadata)}")


def draw_bars(domain: SolidDomain) -> None:
    """Undeformed bar, linear answer and large-deformation answer side by side."""
    linear = make_domain(domain.mesh, BRAIN, linear=True)
    LinearStaticAnalysis(linear).solve(make_boundary(linear), make_weight(linear), verbose=False)
    plotter = pv.Plotter(off_screen=True, window_size=(900, 900))
    states = (("undeformed", np.zeros((domain.mesh.n_nodes, 3))), ("linear", linear.displacement))
    for i, (name, u) in enumerate((*states, ("large deformation", domain.displacement))):
        bar = domain.mesh.ugrid.copy()
        bar.points = domain.mesh.nodes + u + [45.0 * i, 0.0, 0.0]
        bar["displacement [mm]"] = np.linalg.norm(u, axis=1)
        plotter.add_mesh(bar, scalars="displacement [mm]", clim=(0, 34), show_edges=True)
        plotter.add_point_labels([[45.0 * i + 10, 0, 108.0]], [name], shape=None, show_points=False, font_size=20)
    plotter.enable_parallel_projection()
    plotter.view_xz()
    plotter.screenshot(OUTPUT / "bars.png")


def main() -> None:
    level_1_continuum()
    level_2_discrete()
    domain = make_domain(make_bar(6, 30), BRAIN, linear=False)
    level_3_computed(domain, BRAIN[1] * GRAVITY * LENGTH**2 / (2 * BRAIN[0]))
    snapshots = level_4_accelerated(domain)
    level_5_computer(domain)
    level_6_data(domain, snapshots)


if __name__ == "__main__":
    main()
