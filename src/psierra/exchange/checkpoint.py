from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from psierra.domain.base import Domain


@dataclass
class SimulationCheckpoint:
    """
    Complete state representation of a continuum simulation for checkpointing and restart.

    Stores displacement, velocity, acceleration, internal history variables
    (e.g. viscoelastic non-equilibrium stress tensors), and solver telemetry.
    """

    step: int
    time: float
    dt: float
    u: np.ndarray
    v: np.ndarray
    a: np.ndarray
    history_variables: dict[str, np.ndarray] = field(default_factory=dict)
    f_ext: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_hdf5(self, group: h5py.Group) -> None:
        """
        Serializes this checkpoint into an HDF5 group.

        Parameters:
        -----------
        group : h5py.Group
            Target HDF5 group (e.g. h5file['/checkpoints/latest']).
        """
        group.attrs["step"] = int(self.step)
        group.attrs["time"] = float(self.time)
        group.attrs["dt"] = float(self.dt)
        group.attrs["metadata_json"] = json.dumps(self.metadata)

        # Datasets
        if "u" in group:
            group["u"][:] = self.u
        else:
            group.create_dataset("u", data=self.u, compression="gzip")

        if "v" in group:
            group["v"][:] = self.v
        else:
            group.create_dataset("v", data=self.v, compression="gzip")

        if "a" in group:
            group["a"][:] = self.a
        else:
            group.create_dataset("a", data=self.a, compression="gzip")

        if self.f_ext is not None:
            if "f_ext" in group:
                group["f_ext"][:] = self.f_ext
            else:
                group.create_dataset("f_ext", data=self.f_ext, compression="gzip")
        elif "f_ext" in group:
            del group["f_ext"]  # belongs to the checkpoint that is overwritten

        # History variables sub-group
        hist_group = group.require_group("history_variables")
        for k in set(hist_group) - set(self.history_variables):
            del hist_group[k]  # belongs to the checkpoint that is overwritten, e.g. of other regions
        for k, v in self.history_variables.items():
            if k in hist_group:
                hist_group[k][:] = v
            else:
                hist_group.create_dataset(k, data=v, compression="gzip")

    @classmethod
    def from_hdf5(cls, group: h5py.Group) -> SimulationCheckpoint:
        """
        Deserializes a SimulationCheckpoint from an HDF5 group.

        Parameters:
        -----------
        group : h5py.Group
            HDF5 group containing serialized checkpoint datasets and attributes.

        Returns:
        --------
        checkpoint : SimulationCheckpoint
        """
        step = int(group.attrs["step"])
        time_val = float(group.attrs["time"])
        dt_val = float(group.attrs["dt"])
        metadata_str = group.attrs.get("metadata_json", "{}")
        metadata = json.loads(metadata_str)

        u = np.array(group["u"], dtype=np.float64)
        v = np.array(group["v"], dtype=np.float64)
        a = np.array(group["a"], dtype=np.float64)

        f_ext = np.array(group["f_ext"], dtype=np.float64) if "f_ext" in group else None

        hist_vars: dict[str, np.ndarray] = {}
        if "history_variables" in group:
            for k in group["history_variables"].keys():
                hist_vars[k] = np.array(group["history_variables"][k], dtype=np.float64)

        return cls(
            step=step,
            time=time_val,
            dt=dt_val,
            u=u,
            v=v,
            a=a,
            history_variables=hist_vars,
            f_ext=f_ext,
            metadata=metadata,
        )

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        step: int | None = None,
    ) -> SimulationCheckpoint:
        """
        Reads a simulation checkpoint from an HDF5 archive, XDMF file, or output directory,
        without opening a writer.

        Parameters:
        -----------
        path : Path or str
            Path to .h5 file, .xdmf file, or output directory.
        step : int, optional
            Specific step index to load. If None, loads the latest checkpoint.
        """
        p = Path(path)
        candidate_h5: Path | None = None

        if p.with_suffix(".h5").exists():
            candidate_h5 = p.with_suffix(".h5")
        elif p.is_file():
            if p.suffix.lower() in (".h5", ".hdf5"):
                candidate_h5 = p
            elif p.suffix.lower() == ".xdmf":
                candidate_h5 = p.with_suffix(".h5")
        elif p.is_dir():
            # Check for result.h5, checkpoints.h5, or any .h5
            if (p / "checkpoints.h5").exists():
                candidate_h5 = p / "checkpoints.h5"
            else:
                h5_files = list(p.glob("*.h5"))
                if h5_files:
                    candidate_h5 = h5_files[0]

        if candidate_h5 is None or not candidate_h5.exists():
            raise FileNotFoundError(f"Could not locate an HDF5 checkpoint archive at '{path}'.")

        with h5py.File(candidate_h5, "r") as h5f:
            return cls.from_archive(h5f, step=step)

    @classmethod
    def from_archive(cls, h5: h5py.File | h5py.Group, step: int | None = None) -> SimulationCheckpoint:
        """
        Reads a checkpoint from the ``checkpoints`` group of an open HDF5 archive.

        Layout (written by ``to_archive``): ``checkpoints/latest`` and ``checkpoints/checkpoint_{step:06d}``.

        Parameters:
        -----------
        h5 : h5py.File or h5py.Group
            Open archive (or group) holding the ``checkpoints`` group.
        step : int, optional
            Step index to read. If None, reads the latest checkpoint.
        """
        source = getattr(getattr(h5, "file", None), "filename", "<hdf5>")
        if "checkpoints" not in h5:
            raise KeyError(f"No 'checkpoints' group found in '{source}'.")
        ckpt_grp = h5["checkpoints"]
        key = "latest" if step is None else f"checkpoint_{step:06d}"
        if key not in ckpt_grp:
            which = "latest checkpoint" if step is None else f"checkpoint for step {step}"
            raise KeyError(f"No {which} found in '{source}'.")
        return cls.from_hdf5(ckpt_grp[key])

    def to_archive(self, h5: h5py.File | h5py.Group) -> None:
        """
        Writes this checkpoint into the ``checkpoints`` group of an open HDF5 archive,
        both as ``latest`` and as ``checkpoint_{step:06d}`` (read back by ``from_archive``).
        """
        ckpt_grp = h5.require_group("checkpoints")
        self.to_hdf5(ckpt_grp.require_group("latest"))
        self.to_hdf5(ckpt_grp.require_group(f"checkpoint_{self.step:06d}"))

    @classmethod
    def from_state(
        cls,
        step: int,
        time: float,
        dt: float,
        domain: Domain | None = None,
        u: np.ndarray | None = None,
        v: np.ndarray | None = None,
        a: np.ndarray | None = None,
        history_variables: dict[str, np.ndarray] | None = None,
        f_ext: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SimulationCheckpoint:
        """
        Builds a checkpoint from a domain (``from_domain``) or, without a domain, from explicit u, v, a arrays.
        """
        if domain is not None:
            return cls.from_domain(domain=domain, step=step, time=time, dt=dt, f_ext=f_ext, metadata=metadata)
        if u is None or v is None or a is None:
            raise ValueError("Must provide either 'domain' or 'u', 'v', 'a' explicitly.")
        return cls(
            step=step,
            time=time,
            dt=dt,
            u=np.asarray(u, dtype=np.float64),
            v=np.asarray(v, dtype=np.float64),
            a=np.asarray(a, dtype=np.float64),
            history_variables=history_variables if history_variables is not None else {},
            f_ext=f_ext,
            metadata=metadata if metadata is not None else {},
        )

    @classmethod
    def from_domain(
        cls,
        domain: Domain,
        step: int,
        time: float,
        dt: float,
        f_ext: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SimulationCheckpoint:
        """
        Constructs a checkpoint by snapshotting the current kinematic and material state of a Domain.
        """
        u = domain.u.copy()
        v = domain.v.copy()
        a = domain.a.copy()
        hist_vars = domain.get_history_variables()
        return cls(
            step=step,
            time=time,
            dt=dt,
            u=u,
            v=v,
            a=a,
            history_variables=hist_vars,
            f_ext=f_ext.copy() if f_ext is not None else None,
            metadata=metadata if metadata is not None else {},
        )

    def apply_to_domain(self, domain: Domain) -> None:
        """
        Applies this checkpoint's state (displacements, velocities, accelerations, and internal history)
        to a physical Domain. Raises ValueError, and leaves the domain unchanged, if the number of DOFs
        differs or the history does not fit the materials, e.g. a checkpoint of an elastic run for a
        viscoelastic domain.
        """
        for name, values in (("u", self.u), ("v", self.v), ("a", self.a)):
            if np.shape(values) != (domain.n_dofs,):
                raise ValueError(
                    f"The checkpoint is from another domain: '{name}' has shape {np.shape(values)}, "
                    f"expected ({domain.n_dofs},)."
                )
        domain.set_history_variables(self.history_variables)  # raises, without changes, if it does not fit
        domain.update_state(u=self.u, v=self.v, a=self.a)

        if hasattr(domain, "set_time_step"):
            domain.set_time_step(self.dt)
