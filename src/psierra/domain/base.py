from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import scipy.sparse as spsp

from psierra.material.base import Material


def check_history_names(given: Iterable[str], expected: Iterable[str]) -> None:
    """Raises ValueError unless a checkpoint holds exactly the history variables that a domain expects."""
    given, expected = set(given), set(expected)
    missing, unknown = sorted(expected - given), sorted(given - expected)
    if missing or unknown:
        raise ValueError(
            f"The history does not fit the materials of this domain: missing {missing}, unknown {unknown}. "
            "To start from the displacement only, without history, use reset_state() and update_state()."
        )


class Domain(ABC):
    """
    Abstract Base Class for Finite Element Domains in psierra.

    Binds geometric mesh, constitutive material, and element kinematics,
    and manages assembly of global sparse system matrices (K, M) and state vectors.
    """

    @property
    @abstractmethod
    def n_dofs(self) -> int:
        """Total degrees of freedom in the domain."""
        ...

    @abstractmethod
    def assemble_stiffness_matrix(self) -> spsp.csr_matrix:
        """Assembles and returns the global sparse stiffness matrix K."""
        ...

    @abstractmethod
    def assemble_mass_matrix(self) -> spsp.csr_matrix:
        """Assembles and returns the global sparse consistent mass matrix M."""
        ...

    @abstractmethod
    def update_state(
        self,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
    ) -> None:
        """Updates kinematic state vectors (displacement, velocity, acceleration)."""
        ...

    @property
    def history_materials(self) -> list[Material]:
        """The material objects of this domain that keep a history (e.g. viscoelastic), each once."""
        return []

    @property
    def has_material_history(self) -> bool:
        """Whether the internal force depends on the material history, not only on u."""
        return bool(self.history_materials)

    def get_history_variables(self) -> dict[str, np.ndarray]:
        """Material history variables for checkpoints; empty for materials without history."""
        return {}

    def set_history_variables(self, vars: dict[str, np.ndarray]) -> None:
        """
        Restores the variables of ``get_history_variables``; ValueError if the names differ.

        This default has nothing to restore, so it only refuses the history of another domain.
        """
        check_history_names(vars, self.get_history_variables())

    def compute_strain_energy(self) -> float:
        """
        Internal (strain) energy Pi_int(u) [F*L] with grad Pi_int = f_int.

        Raises NotImplementedError when an element or material has no energy
        (analyses then use residual-norm backtracking, contact contract §3.1).
        """
        raise NotImplementedError(f"{type(self).__name__} has no strain energy.")

    @abstractmethod
    def save_state(self, filepath: Path, **kwargs) -> None:
        """Exports the current deformed state to disk as a VTK/VTU unstructured mesh."""
        ...
