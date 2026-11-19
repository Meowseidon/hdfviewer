"""Copy HDF5 objects into memory so they can be pasted into another file.

A clipboard entry has to outlive the file it came from: the user copies from
one HDF file, opens another one, and pastes there. Captured objects therefore
hold link names, values, attributes, and creation properties only; they never
keep handles or identifiers from the source file.

Object and region references cannot travel between files, and virtual or
external-storage Datasets have no portable content. Subtrees that contain them
are rejected instead of being pasted with dangling semantics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np

from i18n import msg


class ClipboardError(ValueError):
    """An object cannot be represented outside its source file."""


@dataclass(frozen=True)
class ClipboardAttribute:
    name: str
    value: Any
    dtype: np.dtype


@dataclass(frozen=True)
class ClipboardGroup:
    name: str
    attributes: tuple[ClipboardAttribute, ...]
    track_order: bool
    children: tuple[ClipboardObject, ...]


@dataclass(frozen=True)
class ClipboardDataset:
    name: str
    attributes: tuple[ClipboardAttribute, ...]
    dtype: np.dtype
    data: np.ndarray | None
    options: dict[str, Any]


@dataclass(frozen=True)
class ClipboardLink:
    """A hard link to an object captured earlier in the same clipboard."""

    name: str
    target: str


ClipboardObject = ClipboardGroup | ClipboardDataset | ClipboardLink


def has_reference_dtype(dtype: Any) -> bool:
    dtype = np.dtype(dtype)
    if h5py.check_dtype(ref=dtype) is not None:
        return True
    if dtype.fields:
        return any(has_reference_dtype(field[0]) for field in dtype.fields.values())
    if dtype.subdtype:
        return has_reference_dtype(dtype.subdtype[0])
    vlen = h5py.check_dtype(vlen=dtype)
    return vlen not in (None, str, bytes) and has_reference_dtype(np.dtype(vlen))


def _reference_free(dtype: Any, where: str) -> None:
    if has_reference_dtype(dtype):
        raise ClipboardError(
            msg(
                "{0} contains object or region references, which cannot be copied between files",
                where,
            )
        )


def _capture_attributes(
    obj: h5py.Group | h5py.Dataset, path: str
) -> tuple[ClipboardAttribute, ...]:
    attributes = []
    for name in obj.attrs:
        identifier = obj.attrs.get_id(name)
        _reference_free(identifier.dtype, msg("/{0} attribute '{1}'", path, name))
        attributes.append(ClipboardAttribute(name, obj.attrs[name], identifier.dtype))
    return tuple(attributes)


def _capture_options(dataset: h5py.Dataset, shape: tuple[int, ...]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if dataset.chunks is not None:
        options.update(
            chunks=dataset.chunks,
            maxshape=tuple(
                None if limit is None else max(limit, size)
                for limit, size in zip(dataset.maxshape, shape)
            ),
            compression=dataset.compression,
            compression_opts=dataset.compression_opts,
            shuffle=dataset.shuffle,
            fletcher32=dataset.fletcher32,
            scaleoffset=dataset.scaleoffset,
        )
    try:
        fillvalue = dataset.fillvalue
    except Exception:
        fillvalue = None
    if fillvalue is not None:
        options["fillvalue"] = fillvalue
    return options


def _tracks_order(group: h5py.Group) -> bool:
    creation_order = group.id.get_create_plist().get_link_creation_order()
    return bool(creation_order & h5py.h5p.CRT_ORDER_TRACKED)


def capture_object(
    root: h5py.Group | h5py.Dataset,
    path: str,
    read_data: Callable[[str], np.ndarray],
    *,
    actual_path: str | None = None,
    to_display: Callable[[str], str] | None = None,
    is_visible: Callable[[str], bool] | None = None,
    validate_group: Callable[[h5py.Group], None] | None = None,
) -> ClipboardObject:
    """Snapshot one object and, for a Group, every hard-linked object below it.

    ``path`` is the path shown in the viewer. ``actual_path`` and ``to_display``
    bridge any unsaved renames; ``is_visible`` hides staged deletions so a copy
    matches what the structure tree currently shows.
    """
    display_root = path.strip("/")
    actual_root = (actual_path if actual_path is not None else path).strip("/")
    display_of = to_display or (lambda value: value)
    visible = is_visible or (lambda _value: True)
    name = display_root.rsplit("/", 1)[-1]
    seen: dict[int, str] = {}

    def walk(
        obj: h5py.Group | h5py.Dataset,
        node_name: str,
        actual: str,
        display: str,
        relative: str,
    ):
        if isinstance(obj, h5py.Dataset):
            if obj.is_virtual or obj.external:
                raise ClipboardError(
                    msg(
                        "/{0} is a virtual or external-storage Dataset and cannot be copied between files",
                        display,
                    )
                )
            _reference_free(obj.dtype, msg("/{0}", display))
            address = h5py.h5o.get_info(obj.id).addr
            if address in seen:
                return ClipboardLink(node_name, seen[address])
            seen[address] = relative
            attributes = _capture_attributes(obj, display)
            if obj.shape is None:
                return ClipboardDataset(node_name, attributes, obj.dtype, None, {})
            data = read_data(display).copy()
            return ClipboardDataset(
                node_name,
                attributes,
                obj.dtype,
                # Keep the clipboard independent from later edits in the source.
                data,
                _capture_options(obj, data.shape),
            )

        if not isinstance(obj, h5py.Group):
            raise ClipboardError(
                msg("/{0} is a named datatype; only Groups and Datasets can be copied", display)
            )
        if validate_group is not None:
            validate_group(obj)
        address = h5py.h5o.get_info(obj.id).addr
        if address in seen:
            return ClipboardLink(node_name, seen[address])
        seen[address] = relative

        children = []
        for child_name in obj:
            child_actual = f"{actual}/{child_name}"
            child_display = display_of(child_actual)
            if not visible(child_display):
                continue
            display_name = child_display.rsplit("/", 1)[-1]
            link = obj.get(child_name, getlink=True)
            if not isinstance(link, h5py.HardLink):
                kind = (
                    "soft"
                    if isinstance(link, h5py.SoftLink)
                    else "external"
                    if isinstance(link, h5py.ExternalLink)
                    else "unsupported"
                )
                raise ClipboardError(
                    msg("/{0} is a {1} link; only hard links can be copied", child_display, kind)
                )
            try:
                child = obj[child_name]
            except Exception as exc:
                raise ClipboardError(msg("/{0} cannot be read: {1}", child_display, exc)) from exc
            child_relative = f"{relative}/{display_name}" if relative else display_name
            children.append(walk(child, display_name, child_actual, child_display, child_relative))
        return ClipboardGroup(
            node_name,
            _capture_attributes(obj, display),
            _tracks_order(obj),
            tuple(children),
        )

    return walk(root, name, actual_root, display_root, "")


def estimate_size(root: h5py.Group | h5py.Dataset) -> int:
    """Approximate the bytes read by copying root, using metadata only."""
    seen: set[int] = set()
    total = 0
    stack = [root]
    while stack:
        obj = stack.pop()
        address = h5py.h5o.get_info(obj.id).addr
        if address in seen:
            continue
        seen.add(address)
        if isinstance(obj, h5py.Group):
            for name in obj:
                if isinstance(obj.get(name, getlink=True), h5py.HardLink):
                    stack.append(obj[name])
        elif isinstance(obj, h5py.Dataset) and obj.shape is not None:
            total += int(obj.size) * int(obj.dtype.itemsize)
    return total
