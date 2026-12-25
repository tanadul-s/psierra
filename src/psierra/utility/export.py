from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pyvista as pv


def missing_values(like: np.ndarray, n: int) -> np.ndarray:
    """
    ``n`` rows that mean "no value here" in an exported array: NaN for floats, -1 for integers, "" for text.

    Integers become int64, so that -1 can be stored next to unsigned and boolean values. A tag can be -1
    as well, so tell the parts of a mesh apart by 'Domain ID' or 'Body ID', not by this value.
    """
    if like.dtype.kind == "f":
        return np.full((n, *like.shape[1:]), np.nan, dtype=like.dtype)
    if like.dtype.kind in "biu":
        return np.full((n, *like.shape[1:]), -1, dtype=np.int64)
    return np.full((n, *like.shape[1:]), "", dtype=like.dtype)


def fill_missing_arrays(grids: Sequence[pv.UnstructuredGrid]) -> None:
    """
    Gives all grids the same point and cell arrays, in place, because merging keeps only the common ones.

    Grids without an array get ``missing_values``. An array whose number of components, or kind (text or
    number), differs between grids cannot be merged: it is removed, with a warning.
    """
    for attributes in ("point_data", "cell_data"):
        fields = [getattr(grid, attributes) for grid in grids]
        for name in dict.fromkeys(name for field in fields for name in field.keys()):  # noqa: SIM118
            arrays = [np.asarray(field[name]) if name in field else None for field in fields]
            present = [array for array in arrays if array is not None]
            if len({(array.shape[1:], array.dtype.kind in "biuf") for array in present}) > 1:
                warnings.warn(
                    f"The array '{name}' differs in shape or type between bodies: not exported.", stacklevel=2
                )
                for field in fields:
                    if name in field:
                        del field[name]
                continue
            dtypes = {array.dtype for array in present}
            if len(present) == len(fields) and len(dtypes) == 1:
                continue
            dtype = np.result_type(*dtypes)
            if dtype.kind in "biu":
                dtype = np.dtype(np.int64)
            for grid, field, array in zip(grids, fields, arrays, strict=True):
                if array is None:
                    n = grid.n_points if attributes == "point_data" else grid.n_cells
                    array = missing_values(np.empty((0, *present[0].shape[1:]), dtype=dtype), n)
                field[name] = array.astype(dtype)
