"""Shared builders and instrumentation for the contact solver tests.

``LineSearchRecorder`` wraps ``IncrementalPotentialSolver._line_search`` (tests
only) and records, for every accepted step, whether it was a prescribed
predictor step, the step length, ‖g_f‖ and Π before and after, and the
start state and direction (for path checks such as CCD safety).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

from psierra.analysis.newton import IncrementalPotentialSolver
from psierra.boundary.dirichlet import DirichletManager
from psierra.contact.model import ObstacleContact, SurfaceContact
from psierra.contact.obstacle import PlaneObstacle, SphereObstacle
from psierra.contact.surface import ContactSurface
from psierra.domain import SolidDomain
from psierra.element import Tet4Fbar, Tet4TotalLagrangian
from psierra.material import IsotropicElasticParameters, NeoHookean
from psierra.mesh import VolumetricMesh
from psierra.multibody.system import MultiBodySystem


def iso(E: float = 1.0e3, nu: float = 0.3, rho: float = 1.0) -> IsotropicElasticParameters:
    p = IsotropicElasticParameters()
    p.set_from_youngs_poisson(youngs_modulus=E, poissons_ratio=nu, mass_density=rho)
    return p


def block_mesh(
    cells: tuple[int, int, int] = (2, 2, 2),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VolumetricMesh:
    spacing = tuple(s / c for s, c in zip(size, cells))
    grid = pv.ImageData(dimensions=tuple(c + 1 for c in cells), spacing=spacing, origin=origin).triangulate()
    return VolumetricMesh(pv.UnstructuredGrid(grid))


class NoEnergyDomain(SolidDomain):
    """SolidDomain whose strain energy is unavailable (forces the residual-backtracking path)."""

    def compute_strain_energy(self) -> float:
        raise NotImplementedError("strain energy hidden for the residual-backtracking test")


def neohookean_block(
    cells: tuple[int, int, int] = (2, 2, 2),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    E: float = 1.0e3,
    nu: float = 0.3,
    rho: float = 1.0,
    element: type = Tet4TotalLagrangian,
    domain_cls: type = SolidDomain,
) -> SolidDomain:
    mat = NeoHookean(iso(E, nu, rho))
    return domain_cls(block_mesh(cells, size, origin), mat, element(mat))


@dataclass
class StepRecord:
    predictor: bool
    alpha: float
    residual_before: float
    residual_after: float
    energy_before: float
    energy_after: float
    energy_mode: bool
    u: np.ndarray
    d: np.ndarray
    free: np.ndarray


@dataclass
class LineSearchRecorder:
    """Install with ``recorder.install(monkeypatch)``; ``records`` lists the accepted steps."""

    records: list[StepRecord] = field(default_factory=list)
    keep_states: bool = False

    def install(self, monkeypatch) -> LineSearchRecorder:  # noqa: ANN001
        original = IncrementalPotentialSolver._line_search
        recorder = self

        def wrapped(solver, potential, u, d, free, g_f, r_norm, predictor, use_energy, full_step_only=False):  # noqa: ANN001
            alpha = original(
                solver, potential, u, d, free, g_f, r_norm, predictor, use_energy, full_step_only=full_step_only
            )
            if alpha is not None:
                trial = u + alpha * d
                g1, _ = potential.compute_gradient(trial)
                e0 = potential.compute_energy(u) if use_energy else np.nan
                e1 = potential.compute_energy(trial) if use_energy else np.nan
                recorder.records.append(
                    StepRecord(
                        predictor=bool(predictor),
                        alpha=float(alpha),
                        residual_before=float(r_norm),
                        residual_after=float(np.linalg.norm(g1[free])),
                        energy_before=float(e0),
                        energy_after=float(e1),
                        energy_mode=bool(use_energy),
                        u=u.copy() if recorder.keep_states else np.zeros(0),
                        d=d.copy() if recorder.keep_states else np.zeros(0),
                        free=np.asarray(free).copy() if recorder.keep_states else np.zeros(0, dtype=int),
                    )
                )
                potential.set_state(u)
            return alpha

        monkeypatch.setattr(IncrementalPotentialSolver, "_line_search", wrapped)
        return self

    def residual_growth(self, include_predictor: bool = False, rtol: float = 0.0) -> list[StepRecord]:
        """Accepted steps whose ‖g_f‖ grew (by more than rtol relative)."""
        return [
            r
            for r in self.records
            if (include_predictor or not r.predictor) and r.residual_after > (1.0 + rtol) * r.residual_before
        ]

    def summary(self) -> str:
        grow = self.residual_growth()
        n = sum(not r.predictor for r in self.records)
        worst = max((r.residual_after / r.residual_before for r in grow), default=1.0)
        return f"{len(grow)} of {n} accepted non-predictor steps with residual growth (worst ratio {worst:.3g})"


def top_bottom(X):
    return np.flatnonzero(np.isclose(X[:, 2], X[:, 2].max())), np.flatnonzero(np.isclose(X[:, 2], X[:, 2].min()))


SCENARIOS = ["plane_force", "plane_force_in_contact", "plane_displacement", "sphere_indent", "two_blocks"]


def scenario(name: str):  # noqa: ANN201
    """Static contact benchmarks: (domain, contacts, DirichletManager, f_ext, n_steps).

    plane_force            NeoHookean block 0.08 above a rigid plane (d̂ ≈ 0.057, so
                           no contact at the start: K_ff is singular in z), top
                           x/y fixed, downward load 300 on the top face.
    plane_force_in_contact same, block starting at 0.03 (inside d̂, well posed).
    plane_displacement     same block, top face pushed down by 0.25 (prescribed).
    sphere_indent          rigid sphere R = 0.6 indenting a 1.5×1.5×1 block by 0.15
                           (bottom pushed up).
    two_blocks             small block pressed onto a larger one (SurfaceContact,
                           offset so edges and faces of both meet).
    """
    if name in (
        "plane_force",
        "plane_force_fbar",
        "plane_force_in_contact",
        "plane_force_in_contact_fbar",
        "plane_force_in_contact_no_energy",
    ):
        el = Tet4Fbar if name.endswith("fbar") else Tet4TotalLagrangian
        z0 = 0.03 if "in_contact" in name else 0.08
        dcls = NoEnergyDomain if name.endswith("no_energy") else SolidDomain
        dom = neohookean_block((2, 2, 2), origin=(0, 0, z0), element=el, domain_cls=dcls)
        X = dom.mesh.nodes
        top, _ = top_bottom(X)
        oc = ObstacleContact(
            ContactSurface.from_domain(dom),
            [PlaneObstacle([0, 0, 0], [0, 0, 1])],
            youngs_modulus=1e3,
            n_dofs=dom.n_dofs,
        )
        m = DirichletManager(dom.n_dofs)
        m.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
        f = np.zeros(dom.n_dofs)
        f[3 * top + 2] = -300.0 / len(top)
        return dom, [oc], m, f, 3
    if name == "plane_displacement":
        dom = neohookean_block((2, 2, 2), origin=(0, 0, 0.08))
        X = dom.mesh.nodes
        top, _ = top_bottom(X)
        oc = ObstacleContact(
            ContactSurface.from_domain(dom),
            [PlaneObstacle([0, 0, 0], [0, 0, 1])],
            youngs_modulus=1e3,
            n_dofs=dom.n_dofs,
        )
        m = DirichletManager(dom.n_dofs)
        m.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
        m.prescribe_dofs(3 * top + 2, -0.25)
        return dom, [oc], m, np.zeros(dom.n_dofs), 3
    if name == "sphere_indent":
        dom = neohookean_block((4, 4, 2), size=(1.5, 1.5, 1.0), origin=(-0.75, -0.75, -1.0))
        X = dom.mesh.nodes
        _, bot = top_bottom(X)
        sph = SphereObstacle([0, 0, 0.6 + 0.02], 0.6)  # 0.02 above the top-centre node (d̂ ≈ 0.04)
        oc = ObstacleContact(ContactSurface.from_domain(dom), [sph], youngs_modulus=1e3, n_dofs=dom.n_dofs)
        m = DirichletManager(dom.n_dofs)
        m.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1]), 0.0)
        m.prescribe_dofs(3 * bot + 2, 0.15)
        return dom, [oc], m, np.zeros(dom.n_dofs), 3
    if name == "two_blocks":
        b1 = neohookean_block((2, 2, 1), size=(1, 1, 0.5), origin=(0, 0, 0))
        b2 = neohookean_block((2, 2, 1), size=(0.8, 0.8, 0.5), origin=(0.13, 0.07, 0.53))
        sysm = MultiBodySystem([b1, b2])
        s1 = ContactSurface.from_domain(b1, body_index=0)
        s2 = ContactSurface.from_domain(b2, body_index=1, dof_offset=b1.n_dofs, node_offset=b1.mesh.n_nodes)
        sc = SurfaceContact([s1, s2], self_contact=False, youngs_modulus=1e3, n_dofs=sysm.n_dofs)
        X1 = b1.mesh.nodes
        X2 = b2.mesh.nodes
        _, bot = top_bottom(X1)
        top, _ = top_bottom(X2)
        top = top + b1.mesh.n_nodes
        m = DirichletManager(sysm.n_dofs)
        m.prescribe_dofs(np.concatenate([3 * bot, 3 * bot + 1, 3 * bot + 2]), 0.0)
        m.prescribe_dofs(np.concatenate([3 * top, 3 * top + 1]), 0.0)
        m.prescribe_dofs(3 * top + 2, -0.08)
        return sysm, [sc], m, np.zeros(sysm.n_dofs), 3
    raise KeyError(name)
