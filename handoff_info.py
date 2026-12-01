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
    quad_rows = quad.shape[0]
    info["quad_sets_shape"] = tuple(quad.shape)
    info["direction_num"] = quad_rows
    declared_sn = (
        _scalar(h5, "Input/TransportControls/SnOrder")
        if "Input/TransportControls/SnOrder" in h5
        else None
    )
    direction_declared = (
        _scalar(h5, "Angle/DirectionNum") if "Angle/DirectionNum" in h5 else None
    )
    info["declared_sn_order"] = declared_sn
    info["declared_direction_num"] = direction_declared

    # Three sources describe the SN order: SnOrder (the order N), DirectionNum
    # (a direction count D), and QuadSets rows (a direction count D). The order
    # satisfies N·(N+2) = D, so derive N from every source and compare.
    def _order_from_directions(count):
        if count is None or count <= 0:
            return None
        root = math.isqrt(count + 1)
        # N·(N+2) = D  ⇔  (N+1)² = D+1
        return root - 1 if root * root == count + 1 else None

    order_sources = [
        ("SnOrder", declared_sn),
        ("DirectionNum", _order_from_directions(direction_declared)),
        ("QuadSets", _order_from_directions(quad_rows)),
    ]
    info["sn_order_sources"] = order_sources
    derived = [order for _, order in order_sources if order is not None]
    if derived and all(order == derived[0] for order in derived):
        info["sn_order"] = derived[0]
        info["sn_order_consistent"] = True
    else:
        info["sn_order"] = derived[0] if derived else None
        info["sn_order_consistent"] = False
    info["sn_order_matches_directions"] = (
        info["sn_order"] is not None
        and info["sn_order"] * (info["sn_order"] + 2) == quad_rows
    )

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

    info["material_evidence"] = _material_evidence(h5, mat_num, info["p_order"])
    return info


MATERIAL_SOURCES = (
    ("CrossSection/AbsorptionXS", "last"),
    ("CrossSection/Heat", "last"),
    ("CrossSection/NuFissionXS", "last"),
    ("CrossSection/TotalXS", "last"),
    ("CrossSection/ScatterInfo/ScatterGroupMax", "last"),
    ("CrossSection/ScatterInfo/ScatterGroupMin", "last"),
    ("CrossSection/ScatterInfo/ScatterXS", "moments"),
)
MESH_MATERIAL_PATH = "Geometry/MeshMaterial"


def _material_count(dataset: h5py.Dataset, kind: str, p_order: int | None) -> int | None:
    """Material count implied by a cross-section dataset's shape."""
    if dataset.ndim == 0:
        return None
    last = dataset.shape[-1]
    if kind == "moments":
        if not p_order or p_order < 0:
            return None
        return last // (p_order + 1) if last % (p_order + 1) == 0 else None
    return last


def _material_evidence(h5: h5py.File, declared: int, p_order: int | None) -> dict:
    """Collect the material count each dataset reports and find disagreements."""
    entries: list[dict] = []
    for path, kind in MATERIAL_SOURCES:
        if path not in h5:
            continue
        count = _material_count(h5[path], kind, p_order)
        if count is not None:
            entries.append({"path": path.rsplit("/", 1)[-1], "count": count})

    if MESH_MATERIAL_PATH in h5:
        mesh = h5[MESH_MATERIAL_PATH]
        try:
            peak = 0
            for start in range(0, mesh.shape[0], _CHUNK_ROWS):
                block = np.asarray(mesh[start : start + _CHUNK_ROWS])
                if block.size:
                    peak = max(peak, int(block.max()))
            if peak > 0:
                entries.append({"path": MESH_MATERIAL_PATH.rsplit("/", 1)[-1], "count": peak})
        except (ValueError, TypeError):
            pass

    counts = [entry["count"] for entry in entries]
    majority = None
    if counts:
        values, tallies = np.unique(counts, return_counts=True)
        majority = int(values[int(np.argmax(tallies))])
    return {
        "declared": declared,
        "entries": entries,
        "majority": majority,
        "agrees": bool(counts) and all(count == counts[0] for count in counts),
    }


def _number(value) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def summary_rows(info: dict | None, file_name: str) -> list[tuple]:
    """Build (label, value[, style]) rows; a None label marks a heading."""
    if info is None:
        return [
            (None, msg("This file has no SN handoff metadata.")),
            (msg("File:"), file_name),
        ]

    rows: list[tuple] = [(None, msg("SN handoff summary")), (msg("File:"), file_name)]
    rows.append((msg("Total groups (neutron + photon):"), _number(info["total_group_num"])))
    rows.extend(_sn_order_rows(info))
    rows.append(
        (
            msg("P order:"),
            msg("unknown") if info["p_order"] is None else _number(info["p_order"]),
        )
    )
    mesh_num = info["mesh_num"]
    rows.append(
        (msg("Mesh cells:"), _number(mesh_num[3]) if len(mesh_num) > 3 else "?")
    )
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
            msg("Enabled") if info["fc_enabled"] else msg("Disabled"),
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
    rows.extend(_material_rows(info["material_evidence"]))
    if info.get("processor_num") is not None:
        dims = ", ".join(str(value) for value in info["processor_num"])
        if info["thread_count"] is not None:
            rows.append(
                (msg("Thread count:"), msg("{0}  ({1})", _number(info["thread_count"]), dims))
            )
        else:
            rows.append((msg("Thread count:"), msg("unknown ({0})", dims)))
    return rows


def _sn_order_rows(info: dict) -> list[tuple]:
    """One row when SnOrder, DirectionNum and QuadSets agree, else each source."""
    if info["sn_order_consistent"]:
        return [(msg("SN order:"), _number(info["sn_order"]))]
    rows: list[tuple] = [(msg("SN order:"), msg("inconsistent"))]
    for name, order in info["sn_order_sources"]:
        value = msg("unknown") if order is None else _number(order)
        if order == info["sn_order"]:
            rows.append((name, value))
        else:
            rows.append((name, value, "error"))
    return rows


def _material_rows(evidence: dict) -> list[tuple]:
    entries = evidence["entries"]
    if not entries:
        return [(msg("Material count:"), msg("unknown"))]
    if evidence["agrees"]:
        return [(msg("Material count:"), _number(entries[0]["count"]))]
    majority = evidence["majority"]
    rows: list[tuple] = [(msg("Material count:"), _number(majority))]
    for entry in entries:
        if entry["count"] == majority:
            rows.append((entry["path"], _number(entry["count"])))
        else:
            rows.append((entry["path"], _number(entry["count"]), "error"))
    return rows
