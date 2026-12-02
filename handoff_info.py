"""Read SN handoff metadata for the placeholder summary view.

Only dataset metadata (dtype/rank/shape) and the small control arrays are read;
the large cross-section and flux arrays are never loaded. The summary is built
from the file as stored on disk, so unsaved structural edits are not reflected.
"""

from __future__ import annotations

import math
from threading import Event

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
INPUT_FILE_GROUP = "InputFile"
POST_RISK_COLUMNS = 1000
_CHUNK_ROWS = 1 << 16
_ENABLED_WORDS = frozenset({"y", "yes", "true", "1"})


class HandoffCancelled(Exception):
    """The summary's source was closed, replaced, or explicitly cancelled."""


def _check_cancelled(cancel_event: Event | None):
    if cancel_event is not None and cancel_event.is_set():
        raise HandoffCancelled()


def _scalar(h5: h5py.File, path: str) -> int:
    return int(np.asarray(h5[path][()]).ravel()[0])


def _text(value) -> str:
    raw = np.asarray(value).ravel()[0]
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace").strip()
    return str(raw).strip()


def _iter_coord_chunks(dataset: h5py.Dataset, cancel_event: Event | None = None):
    for start in range(0, dataset.shape[0], _CHUNK_ROWS):
        _check_cancelled(cancel_event)
        yield np.asarray(dataset[start : start + _CHUNK_ROWS, MESH_COORD_COLUMNS])


def _mesh_geometry(dataset: h5py.Dataset, cancel_event: Event | None = None) -> dict:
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
    for block in _iter_coord_chunks(dataset, cancel_event):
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

    # Compare each block against its expected positions instead of building a
    # full-length index array, so large meshes stay within one chunk of memory.
    nx, ny = len(uniques[0]), len(uniques[1])
    x_fastest = True
    position = 0
    for block in _iter_coord_chunks(dataset, cancel_event):
        size = block.shape[0]
        if size == 0:
            continue
        indices = [
            np.searchsorted(uniques[axis], np.round(block[:, axis * 2], 9))
            for axis in range(3)
        ]
        actual = indices[0] + indices[1] * nx + indices[2] * (nx * ny)
        expected = np.arange(position, position + size, dtype=actual.dtype)
        if not np.array_equal(actual, expected):
            x_fastest = False
            break
        position += size
    result["x_fastest"] = bool(x_fastest and position == dataset.shape[0])
    return result


def read_handoff_info(h5: h5py.File, *, cancel_event: Event | None = None) -> dict | None:
    """Return the SN handoff summary, or None when the file is not a handoff."""
    _check_cancelled(cancel_event)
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
    raw_sources = {
        "SnOrder": declared_sn,
        "DirectionNum": direction_declared,
        "QuadSets": quad_rows,
    }
    # A source that is present but cannot be parsed still makes the order
    # inconsistent; dropping it silently would let bad metadata pass.
    present = [order for name, order in order_sources if raw_sources[name] is not None]
    derived = [order for order in present if order is not None]
    info["sn_order"] = derived[0] if derived else None
    info["sn_order_consistent"] = (
        bool(present)
        and len(derived) == len(present)
        and all(order == derived[0] for order in derived)
    )

    xs = h5["CrossSection/ScatterInfo/ScatterXS"]
    info["scatter_xs_dtype"] = str(xs.dtype)
    info["scatter_xs_rank"] = xs.ndim
    info["scatter_xs_shape"] = tuple(xs.shape)
    mat_num = _scalar(h5, "Input/General/MaterialNum")
    info["material_num"] = mat_num
    if "Input/TransportControls/ScatterDegree" in h5:
        info["declared_p_order"] = _scalar(h5, "Input/TransportControls/ScatterDegree")
    else:
        info["declared_p_order"] = None
    # Infer P only from independent cross-section material dimensions. Using
    # MaterialNum here and then deriving a ScatterXS material count from that P
    # would count the same declaration twice as supposedly independent evidence.
    p_sources = _p_order_sources(h5, xs, info["declared_p_order"])
    orders = [order for _name, order in p_sources]
    info["p_order_sources"] = p_sources
    info["p_order_consistent"] = (
        bool(orders) and orders[0] is not None and all(order == orders[0] for order in orders)
    )
    info["p_order"] = orders[0] if info["p_order_consistent"] else None
    info["p_moment_num"] = (info["p_order"] + 1) ** 2 if info["p_order"] is not None else None

    mesh_num = [int(value) for value in np.asarray(h5["Geometry/MeshNum"][()]).ravel()]
    info["mesh_num"] = mesh_num
    info["grid_shape"] = mesh_num[:3]
    mesh_size = h5["Geometry/MeshSize"]
    info["mesh_size_dtype"] = str(mesh_size.dtype)
    info["mesh_size_rank"] = mesh_size.ndim
    info["mesh_size_shape"] = tuple(mesh_size.shape)
    geometry = _mesh_geometry(mesh_size, cancel_event)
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

    info["material_evidence"] = _material_evidence(
        h5, mat_num, info["declared_p_order"], cancel_event
    )
    info["post_risk_lines"] = _post_risk_lines(h5, cancel_event)
    _check_cancelled(cancel_event)
    return info


def _post_risk_lines(h5: h5py.File, cancel_event: Event | None = None) -> list[dict]:
    """Return InputFile lines whose second dimension exceeds POST_RISK_COLUMNS."""
    if INPUT_FILE_GROUP not in h5 or not isinstance(h5[INPUT_FILE_GROUP], h5py.Group):
        return []
    group = h5[INPUT_FILE_GROUP]
    lines: list[dict] = []
    for name in group:
        _check_cancelled(cancel_event)
        try:
            dataset = group.get(name)
            if (
                isinstance(dataset, h5py.Dataset)
                and dataset.ndim >= 2
                and dataset.shape[1] > POST_RISK_COLUMNS
            ):
                lines.append(
                    {
                        "name": name,
                        "path": f"{INPUT_FILE_GROUP}/{name}",
                        "columns": int(dataset.shape[1]),
                    }
                )
        except Exception:
            continue
    lines.sort(key=lambda entry: entry["name"])
    return lines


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


def _p_order_sources(
    h5: h5py.File, scatter: h5py.Dataset, declared: int | None
) -> list[tuple[str, int | None]]:
    sources = []
    if declared is not None:
        sources.append(("ScatterDegree", declared if declared >= 0 else None))
    counts = {
        _material_count(h5[path], kind, None)
        for path, kind in MATERIAL_SOURCES
        if kind == "last" and path in h5
    }
    if counts:
        order = None
        if len(counts) == 1:
            count = next(iter(counts))
            if count and count > 0 and scatter.ndim == 3 and scatter.shape[-1] % count == 0:
                candidate = scatter.shape[-1] // count - 1
                order = candidate if candidate >= 0 else None
        sources.append(("ScatterXS", order))
    return sources


def _material_count(dataset: h5py.Dataset, kind: str, p_order: int | None) -> int | None:
    """Material count implied by a cross-section dataset's shape."""
    if dataset.ndim == 0:
        return None
    last = dataset.shape[-1]
    if kind == "moments":
        if p_order is None or p_order < 0:
            return None
        return last // (p_order + 1) if last % (p_order + 1) == 0 else None
    return last


def _material_evidence(
    h5: h5py.File, declared: int, p_order: int | None, cancel_event: Event | None = None
) -> dict:
    """Collect the material count each source reports and find disagreements."""
    entries: list[dict] = [{"path": "MaterialNum", "count": declared}]
    for path, kind in MATERIAL_SOURCES:
        _check_cancelled(cancel_event)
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
                _check_cancelled(cancel_event)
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


def _size_note(size: int | None):
    """File size in whole MB with a thousands separator, for the File row note."""
    if size is None:
        return None
    return msg("{0} {1}", f"{size / (1024 * 1024):,.0f}", msg("MB"))


def summary_rows(info: dict | None, file_name: str, file_size: int | None = None) -> list[tuple]:
    """Build summary rows.

    A heading is ``(None, text)``. A data row is
    ``(label, value, note, style, indent, target)`` where ``note`` (the
    right-aligned parenthetical) and ``style`` may be None and ``target`` is
    the Dataset path opened by double-clicking the row.
    """
    if info is None:
        return [
            (None, msg("This file has no SN handoff metadata.")),
            (msg("File:"), file_name, _size_note(file_size), None),
        ]

    rows: list[tuple] = [
        (None, msg("SN handoff summary")),
        (msg("File:"), file_name, _size_note(file_size), None),
    ]
    rows.append(
        (
            msg("Total groups:"),
            _number(info["total_group_num"]),
            msg("(neutron {0} + photon {1})", _number(info["neu_group_num"]), _number(info["pho_group_num"])),
            None,
        )
    )
    rows.extend(_sn_order_rows(info))
    rows.extend(_p_order_rows(info))
    mesh_num = info["mesh_num"]
    rows.append(
        (msg("Mesh cells:"), _number(mesh_num[3]) if len(mesh_num) > 3 else "?", None, None)
    )
    bounds = info["bounds"]
    if bounds is not None:
        rows.append(
            (
                msg("Mesh bounds:"),
                f"x[{bounds['xmin']:g}, {bounds['xmax']:g}]  "
                f"y[{bounds['ymin']:g}, {bounds['ymax']:g}]  "
                f"z[{bounds['zmin']:g}, {bounds['zmax']:g}]",
                None,
                None,
            )
        )
    rows.append(
        (
            msg("First-collision source switch:"),
            msg("Enabled") if info["fc_enabled"] else msg("Disabled"),
            None,
            None,
            False,
            "Input/General/FCMethod",
        )
    )
    sources = info["sources_datasets"]
    rows.append(
        (
            msg("First-collision source arrays:"),
            _sources_value(len(sources)),
            None,
            None,
        )
    )
    rows.extend(_material_rows(info["material_evidence"]))
    if info.get("processor_num") is not None:
        dims = ", ".join(str(value) for value in info["processor_num"])
        target = "Input/Acceleration/ProcessorNum"
        if info["thread_count"] is not None:
            rows.append(
                (
                    msg("Thread count:"),
                    _number(info["thread_count"]),
                    msg("({0})", dims),
                    None,
                    False,
                    target,
                )
            )
        else:
            rows.append(
                (msg("Thread count:"), msg("unknown"), msg("({0})", dims), None, False, target)
            )
    rows.extend(_post_risk_rows(info.get("post_risk_lines", ())))
    return rows


def _post_risk_rows(lines) -> list[tuple]:
    """One risk row per InputFile line wider than the safe column count."""
    if not lines:
        return []
    rows: list[tuple] = [(msg("Post risk:"), msg("Present"), None, "error")]
    for line in lines:
        rows.append(
            (
                msg("{0}:", line["name"]),
                msg("{0} columns", _number(line["columns"])),
                None,
                "error",
                True,
                line["path"],
            )
        )
    return rows


def _sources_value(count: int):
    """Map the number of /Sources datasets to its presence label or the raw count."""
    if count == 5:
        return msg("Present")
    if count == 2:
        return msg("Absent")
    return _number(count)


def _sn_order_rows(info: dict) -> list[tuple]:
    """One row when SnOrder, DirectionNum and QuadSets agree, else each source."""
    if info["sn_order_consistent"]:
        return [
            (
                msg("SN order:"),
                _number(info["sn_order"]),
                msg("(directions {0})", info["direction_num"]),
                None,
            )
        ]
    raw_counts = {
        "SnOrder": info["declared_sn_order"],
        "DirectionNum": info["declared_direction_num"],
        "QuadSets": info["direction_num"],
    }
    rows: list[tuple] = [(msg("SN order:"), msg("inconsistent"), None, None)]
    for name, order in info["sn_order_sources"]:
        value = msg("unknown") if order is None else _number(order)
        style = None if order == info["sn_order"] else "error"
        note = None
        if order is None and raw_counts.get(name) is not None:
            note = msg("(declared {0})", _number(raw_counts[name]))
        rows.append((f"{name}:", value, note, style, True))
    return rows


def _p_order_rows(info: dict) -> list[tuple]:
    if info["p_order_consistent"]:
        return [
            (
                msg("P order:"),
                _number(info["p_order"]),
                msg("({0} moments)", info["p_moment_num"]),
                None,
            )
        ]
    if not info["p_order_sources"]:
        return [(msg("P order:"), msg("unknown"), None, None)]
    rows = [(msg("P order:"), msg("inconsistent"), None, "error")]
    for name, order in info["p_order_sources"]:
        rows.append(
            (f"{name}:", msg("unknown") if order is None else _number(order), None, "error", True)
        )
    return rows


def _material_rows(evidence: dict) -> list[tuple]:
    entries = evidence["entries"]
    if not entries:
        return [(msg("Material count:"), msg("unknown"), None, None)]
    if evidence["agrees"]:
        return [(msg("Material count:"), _number(entries[0]["count"]), None, None)]
    majority = evidence["majority"]
    rows: list[tuple] = [(msg("Material count:"), _number(majority), None, None)]
    for entry in entries:
        style = None if entry["count"] == majority else "error"
        rows.append((f"{entry['path']}:", _number(entry["count"]), None, style, True))
    return rows
