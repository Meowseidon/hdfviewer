"""Read SN handoff metadata for the placeholder summary view.

Only dataset metadata (dtype/rank/shape) and the small control arrays are read;
the large cross-section and flux arrays are never loaded. The summary is built
from the file as stored on disk, so unsaved structural edits are not reflected.
"""

from __future__ import annotations

import math

import h5py
import numpy as np

from i18n import msg

REQUIRED_PATHS = (
    "Angle/QuadSets",
    "CrossSection/ScatterInfo/ScatterXS",
    "Geometry/MeshNum",
    "Geometry/MeshSize",
    "Input/General/FCMethod",
    "Input/General/MaterialNum",
    "Input/TransportControls/NeuGroupNum",
    "Input/TransportControls/PhoGroupNum",
)
MESH_COORD_COLUMNS = slice(3, 9)  # xmin, xmax, ymin, ymax, zmin, zmax
_CHUNK_ROWS = 1 << 16
_ENABLED_WORDS = frozenset({"y", "yes", "true", "1"})


def _scalar(h5: h5py.File, path: str) -> int:
    return int(np.asarray(h5[path][()]).ravel()[0])


def _text(value) -> str:
    raw = np.asarray(value).ravel()[0]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace").strip()
    return str(raw).strip()


def _iter_coord_chunks(dataset: h5py.Dataset):
    for start in range(0, dataset.shape[0], _CHUNK_ROWS):
        yield np.asarray(dataset[start : start + _CHUNK_ROWS, MESH_COORD_COLUMNS])


def _mesh_geometry(dataset: h5py.Dataset) -> dict:
    """Stream the coordinate columns to get bounds and verify x-fastest order."""
    result = {
        "bounds": None,
        "x_fastest": None,
        "axis_counts": None,
    }
    if dataset.ndim != 2 or dataset.shape[1] < MESH_COORD_COLUMNS.stop:
        return result

    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    uniques = [np.empty(0)] * 3
    for block in _iter_coord_chunks(dataset):
        if block.size == 0:
            continue
        lo = np.minimum(lo, block[:, 0::2].min(axis=0))
        hi = np.maximum(hi, block[:, 1::2].max(axis=0))
        for axis in range(3):
            values = np.unique(np.round(block[:, axis * 2], 9))
            uniques[axis] = np.union1d(uniques[axis], values)

    result["bounds"] = {
        "xmin": float(lo[0]),
        "xmax": float(hi[0]),
        "ymin": float(lo[1]),
        "ymax": float(hi[1]),
        "zmin": float(lo[2]),
        "zmax": float(hi[2]),
    }
    result["axis_counts"] = tuple(len(values) for values in uniques)
    if min(result["axis_counts"]) == 0:
        return result

    linear = np.empty(dataset.shape[0], dtype=np.int64)
    position = 0
    for block in _iter_coord_chunks(dataset):
        size = block.shape[0]
        indices = [
            np.searchsorted(uniques[axis], np.round(block[:, axis * 2], 9))
            for axis in range(3)
        ]
        linear[position : position + size] = indices[0] + indices[1] * len(uniques[0]) + indices[2] * (
            len(uniques[0]) * len(uniques[1])
        )
        position += size
    result["x_fastest"] = bool(np.array_equal(linear, np.arange(dataset.shape[0])))
    return result


def read_handoff_info(h5: h5py.File) -> dict | None:
    """Return the SN handoff summary, or None when the file is not a handoff."""
    if not all(path in h5 for path in REQUIRED_PATHS):
        return None

    info: dict = {}
    neu = _scalar(h5, "Input/TransportControls/NeuGroupNum")
    pho = _scalar(h5, "Input/TransportControls/PhoGroupNum")
    info["neu_group_num"] = neu
    info["pho_group_num"] = pho
    info["total_group_num"] = neu + pho

    quad = h5["Angle/QuadSets"]
    direction_num = quad.shape[0]
    info["quad_sets_shape"] = tuple(quad.shape)
    info["direction_num"] = direction_num
    info["sn_order"] = direction_num * (direction_num + 2)

    xs = h5["CrossSection/ScatterInfo/ScatterXS"]
    info["scatter_xs_dtype"] = str(xs.dtype)
    info["scatter_xs_rank"] = xs.ndim
    info["scatter_xs_shape"] = tuple(xs.shape)
    mat_num = _scalar(h5, "Input/General/MaterialNum")
    info["material_num"] = mat_num
    if xs.ndim == 3 and mat_num > 0 and xs.shape[2] % mat_num == 0:
        info["p_order"] = xs.shape[2] // mat_num - 1
        info["p_moment_num"] = (info["p_order"] + 1) ** 2
    else:
        info["p_order"] = None
        info["p_moment_num"] = None
    if "Input/TransportControls/ScatterDegree" in h5:
        info["declared_p_order"] = _scalar(h5, "Input/TransportControls/ScatterDegree")
    else:
        info["declared_p_order"] = None

    mesh_num = [int(value) for value in np.asarray(h5["Geometry/MeshNum"][()]).ravel()]
    info["mesh_num"] = mesh_num
    info["grid_shape"] = mesh_num[:3]
    mesh_size = h5["Geometry/MeshSize"]
    info["mesh_size_dtype"] = str(mesh_size.dtype)
    info["mesh_size_rank"] = mesh_size.ndim
    info["mesh_size_shape"] = tuple(mesh_size.shape)
    geometry = _mesh_geometry(mesh_size)
    info["bounds"] = geometry["bounds"]
    info["x_fastest"] = geometry["x_fastest"]
    info["axis_counts"] = geometry["axis_counts"]
    info["cell_counts_match"] = (
        geometry["axis_counts"] is not None and list(geometry["axis_counts"]) == info["grid_shape"]
    )

    fc_method = _text(h5["Input/General/FCMethod"][()])
    info["fc_method"] = fc_method
    info["fc_enabled"] = fc_method.casefold() in _ENABLED_WORDS

    sources = sorted(h5["Sources"].keys()) if "Sources" in h5 else []
    info["sources_datasets"] = sources
    info["sources_has_five"] = len(sources) == 5

    processor_num = (
        [int(value) for value in np.asarray(h5["Input/Acceleration/ProcessorNum"][()]).ravel()]
        if "Input/Acceleration/ProcessorNum" in h5
        else None
    )
    info["processor_num"] = processor_num
    info["thread_count"] = (
        math.prod(processor_num) if processor_num and all(v > 0 for v in processor_num) else None
    )
    return info


def _number(value) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def summary_rows(info: dict | None, file_name: str) -> list[tuple]:
    """Build (label, value) rows; a None label marks a heading or free text."""
    if info is None:
        rows: list[tuple] = [
            (None, msg("This file has no SN handoff metadata.")),
            (msg("File:"), file_name),
        ]
        return rows

    rows = [(None, msg("SN handoff summary")), (msg("File:"), file_name)]
    rows.append(
        (
            msg("Total groups (neutron + photon):"),
            msg(
                "{0}  (neutron {1} + photon {2})",
                _number(info["total_group_num"]),
                _number(info["neu_group_num"]),
                _number(info["pho_group_num"]),
            ),
        )
    )
    quad_shape = info["quad_sets_shape"]
    rows.append(
        (
            msg("SN order:"),
            msg(
                "{0}  (directions {1}, QuadSets {2}×{3})",
                _number(info["sn_order"]),
                _number(info["direction_num"]),
                quad_shape[0],
                quad_shape[1] if len(quad_shape) > 1 else 1,
            ),
        )
    )
    if info["p_order"] is None:
        p_value = msg("unknown (ScatterXS shape {0})", info["scatter_xs_shape"])
    else:
        p_value = msg(
            "{0}  ({1} moments; ScatterXS shape {2})",
            info["p_order"],
            info["p_moment_num"],
            "×".join(str(size) for size in info["scatter_xs_shape"]),
        )
    rows.append((msg("P order:"), p_value))

    mesh_num = info["mesh_num"]
    mesh_value = msg(
        "{0}  (nx={1}, ny={2}, nz={3}; x-fastest = {4})",
        _number(mesh_num[3]) if len(mesh_num) > 3 else "?",
        mesh_num[0],
        mesh_num[1] if len(mesh_num) > 1 else "?",
        mesh_num[2] if len(mesh_num) > 2 else "?",
        msg("Yes") if info["x_fastest"] else msg("No"),
    )
    rows.append((msg("Mesh cells:"), mesh_value))
    bounds = info["bounds"]
    if bounds is not None:
        rows.append(
            (
                msg("Mesh bounds:"),
                f"x[{bounds['xmin']:g}, {bounds['xmax']:g}]  "
                f"y[{bounds['ymin']:g}, {bounds['ymax']:g}]  "
                f"z[{bounds['zmin']:g}, {bounds['zmax']:g}]",
            )
        )
    rows.append(
        (
            msg("First-collision source switch (FCMethod):"),
            msg(
                "'{0}' → {1}", info["fc_method"], msg("Enabled") if info["fc_enabled"] else msg("Disabled")
            ),
        )
    )
    rows.append(
        (
            msg("First-collision source arrays:"),
            msg(
                "{0} datasets under /Sources ({1})",
                len(info["sources_datasets"]),
                ", ".join(info["sources_datasets"]) or msg("none"),
            ),
        )
    )
    rows.append((msg("Material count:"), _number(info["material_num"])))
    if info.get("processor_num") is not None:
        dims = ", ".join(str(value) for value in info["processor_num"])
        if info["thread_count"] is not None:
            rows.append(
                (msg("Thread count:"), msg("{0}  ({1})", _number(info["thread_count"]), dims))
            )
        else:
            rows.append((msg("Thread count:"), msg("unknown ({0})", dims)))
    return rows
