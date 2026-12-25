"""
Unit Tests for MultiBodySystem Architecture.

Verifies:
1. Multi-body aggregation of independent physical domains.
2. Global DOF offset indexing and kinematic state propagation.
3. Block-diagonal mass, stiffness, and tangent matrix assembly.
4. Internal force vector concatenation.
5. End-to-end multi-body solving via NonlinearStaticAnalysis.
6. PyVista multi-domain visualization with Body ID labeling and Displacement scalar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from psierra.analysis import NonlinearStaticAnalysis
from psierra.boundary import DirichletConstraint, DirichletManager, GravityLoad
from psierra.domain import SolidDomain
from psierra.element import Tet4Linear, Tet4TotalLagrangian
from psierra.exchange.writer import SimulationWriter
from psierra.material import Hookean, IsotropicElasticParameters
from psierra.mesh import VolumetricMesh
from psierra.multibody import MultiBodySystem


class TestMultiBodySystemBasics:
    """Tests basic aggregation, slicing, and state management of MultiBodySystem."""

    @pytest.fixture
    def two_cube_system(self, five_tet_cube_mesh: VolumetricMesh) -> tuple[MultiBodySystem, SolidDomain, SolidDomain]:
        params = IsotropicElasticParameters()
        params.set_from_youngs_poisson(1000.0, 0.3, 1.0)
        mat = Hookean(params)
        elem = Tet4TotalLagrangian(mat)

        body_a = SolidDomain(five_tet_cube_mesh, mat, elem)
        body_b = SolidDomain(five_tet_cube_mesh, mat, elem)

        system = MultiBodySystem([body_a, body_b], names=["CubeA", "CubeB"])
        return system, body_a, body_b

    def test_dof_indexing_and_slices(self, two_cube_system: tuple[MultiBodySystem, SolidDomain, SolidDomain]) -> None:
        system, body_a, body_b = two_cube_system
        assert system.n_bodies == 2
        assert system.n_dofs == body_a.n_dofs + body_b.n_dofs

        # Check slices
        sl_a = system.get_body_dof_slice(0)
        sl_b = system.get_body_dof_slice(1)
        assert sl_a == slice(0, body_a.n_dofs)
        assert sl_b == slice(body_a.n_dofs, body_a.n_dofs + body_b.n_dofs)

    def test_state_propagation(self, two_cube_system: tuple[MultiBodySystem, SolidDomain, SolidDomain]) -> None:
        system, body_a, body_b = two_cube_system
        u_rand = np.random.randn(system.n_dofs)
        v_rand = np.random.randn(system.n_dofs)
        a_rand = np.random.randn(system.n_dofs)

        system.update_state(u=u_rand, v=v_rand, a=a_rand)

        # Verify slices propagated down to constituent domains
        assert np.allclose(body_a.u, u_rand[system.get_body_dof_slice(0)])
        assert np.allclose(body_b.u, u_rand[system.get_body_dof_slice(1)])
        assert np.allclose(body_a.v, v_rand[system.get_body_dof_slice(0)])
        assert np.allclose(body_b.v, v_rand[system.get_body_dof_slice(1)])

    def test_block_matrix_assembly(self, two_cube_system: tuple[MultiBodySystem, SolidDomain, SolidDomain]) -> None:
        system, body_a, body_b = two_cube_system

        # Mass matrix: M = diag(M_a, M_b)
        M_sys = system.assemble_mass_matrix()
        M_a = body_a.assemble_mass_matrix()
        M_b = body_b.assemble_mass_matrix()

        assert M_sys.shape == (system.n_dofs, system.n_dofs)
        sl_a = system.get_body_dof_slice(0)
        sl_b = system.get_body_dof_slice(1)

        assert np.allclose(M_sys[sl_a, sl_a].toarray(), M_a.toarray())
        assert np.allclose(M_sys[sl_b, sl_b].toarray(), M_b.toarray())
        # Off-diagonal blocks must be zero
        assert np.allclose(M_sys[sl_a, sl_b].toarray(), 0.0)
        assert np.allclose(M_sys[sl_b, sl_a].toarray(), 0.0)

        # Stiffness matrix: K = diag(K_a, K_b)
        K_sys = system.assemble_tangent_stiffness_matrix()
        K_a = body_a.assemble_tangent_stiffness_matrix()
        K_b = body_b.assemble_tangent_stiffness_matrix()
        assert np.allclose(K_sys[sl_a, sl_a].toarray(), K_a.toarray())
        assert np.allclose(K_sys[sl_b, sl_b].toarray(), K_b.toarray())

    def test_internal_forces_assembly(self, two_cube_system: tuple[MultiBodySystem, SolidDomain, SolidDomain]) -> None:
        system, body_a, body_b = two_cube_system
        u_rand = np.random.randn(system.n_dofs) * 0.01
        system.update_state(u=u_rand)

        f_int = system.assemble_internal_force_vector()
        sl_a = system.get_body_dof_slice(0)
        sl_b = system.get_body_dof_slice(1)

        assert np.allclose(f_int[sl_a], body_a.assemble_internal_force_vector())
        assert np.allclose(f_int[sl_b], body_b.assemble_internal_force_vector())


class TestMultiBodySolverIntegration:
    """Verifies that standard solvers seamlessly solve a MultiBodySystem."""

    def test_multi_body_static_solve(self, five_tet_cube_mesh: VolumetricMesh) -> None:
        params = IsotropicElasticParameters()
        params.set_from_youngs_poisson(1000.0, 0.3, 1.0)
        mat = Hookean(params)
        elem = Tet4Linear(mat)

        body_1 = SolidDomain(five_tet_cube_mesh, mat, elem)
        body_2 = SolidDomain(five_tet_cube_mesh, mat, elem)
        system = MultiBodySystem([body_1, body_2], names=["Body1", "Body2"])

        # Clamp base face of Body 1 and Body 2
        n_nodes_1 = body_1.n_dofs // 3  # 8 nodes
        base_nodes_1 = np.array([0, 1, 2, 3])
        base_nodes_2 = base_nodes_1 + n_nodes_1

        dirichlet = DirichletManager(system.n_dofs)
        dirichlet.add_constraint(DirichletConstraint(node_indices=base_nodes_1, components=(0, 1, 2), value=0.0))
        dirichlet.add_constraint(
            DirichletConstraint(
                node_indices=base_nodes_2,
                components=(0, 1, 2),
                value=0.0,
            )
        )

        gravity = GravityLoad(acceleration=(0.0, -9.81, 0.0))
        M = system.assemble_mass_matrix()
        f_ext = gravity.compute_force_vector(M)

        analysis = NonlinearStaticAnalysis(system)
        result = analysis.solve(
            dirichlet=dirichlet,
            f_ext=f_ext,
            n_steps=2,
            nr_iterations=10,
            nr_tol=1e-3,
            verbose=False,
        )

        assert result.converged
        # Both bodies must exhibit downward displacement
        u_body1 = system.get_body_displacement(0)
        u_body2 = system.get_body_displacement(1)
        assert u_body1[:, 1].min() < 0.0
        assert u_body2[:, 1].min() < 0.0

    def test_multi_body_pyvista_export(self, five_tet_cube_mesh: VolumetricMesh, tmp_path) -> None:
        params = IsotropicElasticParameters()
        params.set_from_youngs_poisson(1000.0, 0.3, 1.0)
        mat = Hookean(params)
        elem = Tet4Linear(mat)

        body_1 = SolidDomain(five_tet_cube_mesh, mat, elem)
        body_2 = SolidDomain(five_tet_cube_mesh, mat, elem)
        system = MultiBodySystem([body_1, body_2], names=["Left", "Right"])

        grid = system.to_pyvista()
        assert "Body ID" in grid.cell_data
        assert set(np.unique(grid.cell_data["Body ID"])) == {0, 1}
        assert "Displacement" in grid.point_data

        # Test save state
        vtu_file = tmp_path / "system.vtu"
        system.save_state(vtu_file)
        assert vtu_file.exists()

    @pytest.fixture
    def touching_system(self, five_tet_cube_mesh: VolumetricMesh) -> MultiBodySystem:
        """Three cubes in a row that share faces (8 coincident node pairs), each moving on its own."""
        params = IsotropicElasticParameters()
        params.set_from_youngs_poisson(1000.0, 0.3, 1.0)
        width = np.ptp(five_tet_cube_mesh.nodes[:, 0])
        bodies = []
        for i in range(3):
            mesh = five_tet_cube_mesh.copy()
            mesh.nodes = mesh.nodes + np.array([i * width, 0.0, 0.0])
            mat = Hookean(params)
            bodies.append(SolidDomain(mesh, mat, Tet4Linear(mat)))
        system = MultiBodySystem(bodies)
        rng = np.random.default_rng(1)
        system.update_state(*(0.01 * rng.normal(size=system.n_dofs) for _ in range(3)))
        assert len(np.unique(system.nodes.round(9), axis=0)) == system.n_nodes - 8
        return system

    def test_touching_bodies_keep_their_own_nodes(self, touching_system: MultiBodySystem, tmp_path: Path) -> None:
        """Nodes, displacements and elements are those of the bodies, stacked in their order."""
        system = touching_system
        offsets = np.cumsum([0] + [body.mesh.n_nodes for body in system.bodies])
        elements = np.vstack([b.mesh.elements + o for b, o in zip(system.bodies, offsets, strict=False)])
        system.save_state(tmp_path / "system.vtu")
        for grid in (system.to_pyvista(), pv.read(tmp_path / "system.vtu")):
            np.testing.assert_array_equal(grid.points, system.nodes)
            np.testing.assert_array_equal(grid.point_data["Displacement"], system.u.reshape(-1, 3))
            np.testing.assert_array_equal(grid.cells_dict[pv.CellType.TETRA], elements)
            np.testing.assert_array_equal(grid.cell_data["Body ID"], np.repeat([0, 1, 2], len(elements) // 3))
        np.testing.assert_array_equal(system.mesh.nodes, system.nodes)
        np.testing.assert_array_equal(system.mesh.elements, elements)

    @pytest.mark.parametrize("file_format", ["pvd", "xdmf"])
    def test_time_series_of_touching_bodies(
        self, touching_system: MultiBodySystem, file_format: str, tmp_path: Path
    ) -> None:
        """The writers put the stacked velocity and displacement on the nodes of the combined mesh."""
        system = touching_system
        with SimulationWriter(tmp_path / f"run.{file_format}", mesh=system.mesh, format=file_format) as writer:
            writer.add_timestep(time=0.0, domain=system, step_index=0)
        if file_format == "pvd":
            grid = pv.read(next(tmp_path.rglob("*.vtu")))
            fields = {"Displacement": grid.point_data["Displacement"], "Velocity": grid.point_data["Velocity"]}
            points = grid.points
        else:
            mesh = pv.read(tmp_path / "run.xdmf")
            grid = mesh[0] if isinstance(mesh, pv.MultiBlock) else mesh
            fields, points = {"Displacement": grid.point_data["Displacement"]}, grid.points
        np.testing.assert_allclose(points, system.nodes, atol=1e-6)
        np.testing.assert_allclose(fields["Displacement"], system.u.reshape(-1, 3), rtol=1e-6)
        if "Velocity" in fields:
            np.testing.assert_allclose(fields["Velocity"], system.v.reshape(-1, 3), rtol=1e-6)

    def test_multi_body_dict_init_and_add_contact(self, five_tet_cube_mesh: VolumetricMesh) -> None:
        from psierra.contact import ContactSurface, ObstacleContact, PlaneObstacle

        params = IsotropicElasticParameters()
        params.set_from_youngs_poisson(1000.0, 0.3, 1.0)
        mat = Hookean(params)
        elem = Tet4Linear(mat)

        body_1 = SolidDomain(five_tet_cube_mesh, mat, elem)
        body_2 = SolidDomain(five_tet_cube_mesh, mat, elem)

        # 1. Dict initialization
        system = MultiBodySystem({"Cube1": body_1, "Cube2": body_2})
        assert system.names == ["Cube1", "Cube2"]
        assert system["Cube1"] is body_1
        assert system["Cube2"] is body_2
        assert "Cube1" in system
        assert system.get_body_dof_slice("Cube1") == slice(0, body_1.n_dofs)
        assert system.get_body_dof_slice("Cube2") == slice(body_1.n_dofs, system.n_dofs)

        # 2. Contact registration on the system's global numbering (second body, offset DOFs)
        off = system.get_body_dof_slice("Cube2").start
        surface = ContactSurface.from_domain(body_2, body_index=1, dof_offset=off, node_offset=off // 3)
        assert surface.vertex_dofs.min() >= off
        floor = PlaneObstacle([0.0, -1.0, 0.0], [0.0, 1.0, 0.0])
        contact = ObstacleContact(surface, [floor], youngs_modulus=1000.0, n_dofs=system.n_dofs)
        system.add_contact(contact)
        assert len(system.contacts) == 1
        assert system.contacts[0] is contact

        # 3. A contact built for a different DOF count is rejected
        wrong = ObstacleContact(
            ContactSurface.from_domain(body_1), [floor], youngs_modulus=1000.0, n_dofs=body_1.n_dofs
        )
        with pytest.raises(ValueError):
            system.add_contact(wrong)
