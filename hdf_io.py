import os
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock
from typing import Any
from uuid import uuid4

import h5py
import numpy as np

from handoff_info import HandoffCancelled, read_handoff_info
from hdf_clipboard import (
    ClipboardAttribute,
    ClipboardError,
    ClipboardGroup,
    ClipboardLink,
    ClipboardObject,
    capture_object,
    estimate_size,
    has_reference_dtype,
)
from i18n import error_text, msg

HDF_IO_LOCK = RLock()


@dataclass(frozen=True)
class _StagedGroup:
    order: int
    attributes: tuple[ClipboardAttribute, ...]
    track_order: bool


@dataclass(frozen=True)
class _StagedDataset:
    order: int
    attributes: tuple[ClipboardAttribute, ...]
    dtype: np.dtype
    data: np.ndarray | None
    options: dict[str, Any]


@dataclass(frozen=True)
class _StagedLink:
    order: int
    target: str


_StagedObject = _StagedGroup | _StagedDataset | _StagedLink


class HdfManager:
    def __init__(self):
        self._file: h5py.File | None = None
        self._path: str | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._dirty: set[str] = set()
        self._deleted: set[str] = set()
        self._staged: dict[str, _StagedObject] = {}
        self._staged_counter = 0
        # Actual file path -> current tree path, for unsaved renames.
        self._renamed: dict[str, str] = {}
        self._handoff_cache_key: tuple[str | None, int, int] | None = None
        self._handoff_cache: dict | None = None

    def _clear_handoff_cache(self):
        self._handoff_cache_key = None
        self._handoff_cache = None

    def open(self, path: str):
        with HDF_IO_LOCK:
            replacement = h5py.File(path, "r")
            try:
                self.close()
            except Exception:
                replacement.close()
                raise
            self._file = replacement
            self._path = path
            self._cache.clear()
            self._dirty.clear()
            self._deleted.clear()
            self._staged.clear()
            self._staged_counter = 0
            self._renamed.clear()
            self._clear_handoff_cache()

    def close(self):
        with HDF_IO_LOCK:
            if self._file is not None:
                self._file.close()
                self._file = None
                self._path = None
                self._cache.clear()
                self._dirty.clear()
                self._deleted.clear()
                self._staged.clear()
                self._staged_counter = 0
                self._renamed.clear()
            self._clear_handoff_cache()

    @property
    def is_open(self) -> bool:
        return self._file is not None

    @property
    def filepath(self) -> str | None:
        return self._path

    def _ensure(self):
        if self._file is None:
            raise RuntimeError(msg("No file open"))

    def _is_deleted(self, path: str) -> bool:
        path = path.strip("/")
        return any(path == deleted or path.startswith(deleted + "/") for deleted in self._deleted)

    def _actual_path(self, path: str) -> str:
        """Map a tree path back to the path still stored in the file."""
        path = path.strip("/")
        best_source = None
        best_target = None
        for source, target in self._renamed.items():
            if path == target or path.startswith(target + "/"):
                if best_target is None or len(target) > len(best_target):
                    best_source, best_target = source, target
        if best_target is None:
            return path
        return best_source + path[len(best_target) :]

    def _display_path(self, path: str) -> str:
        """Map a path stored in the file to the name shown in the structure tree."""
        path = path.strip("/")
        best_source = None
        best_target = None
        for source, target in self._renamed.items():
            if path == source or path.startswith(source + "/"):
                if best_source is None or len(source) > len(best_source):
                    best_source, best_target = source, target
        if best_source is None:
            return path
        return best_target + path[len(best_source) :]

    def _is_visible_path(self, path: str) -> bool:
        """False for a path hidden by an unsaved rename."""
        path = path.strip("/")
        return self._display_path(self._actual_path(path)) == path

    def _link_exists(self, path: str) -> bool:
        try:
            # Test link existence, so a dangling soft link still blocks the name.
            return bool(path) and path in self._file
        except Exception:
            return False

    def _rekey_state(self, old: str, new: str):
        """Move unsaved state that is addressed by tree path to a renamed path."""
        old = old.strip("/")
        new = new.strip("/")
        if old == new:
            return

        def move(path: str) -> str:
            if path == old:
                return new
            if path.startswith(old + "/"):
                return new + path[len(old) :]
            return path

        self._cache = {move(path): data for path, data in self._cache.items()}
        self._dirty = {move(path) for path in self._dirty}
        self._deleted = {move(path) for path in self._deleted}
        self._staged = {
            move(path): (
                _StagedLink(node.order, move(node.target))
                if isinstance(node, _StagedLink)
                else node
            )
            for path, node in self._staged.items()
        }
        self._renamed = {source: move(target) for source, target in self._renamed.items()}

    @staticmethod
    def _validate_object_name(name: str) -> str:
        normalized = name.strip()
        if not normalized:
            raise ClipboardError(msg("The name cannot be empty"))
        if "/" in normalized or normalized in (".", ".."):
            raise ClipboardError(msg("The name cannot contain '/' or be '.' or '..'"))
        return normalized

    def _check_name_available(self, path: str, ignore_actual: str | None = None):
        if self._is_deleted(path):
            raise ClipboardError(
                msg("/{0} is marked for deletion; save or reopen the file first", path)
            )
        if self._staged_resolve(path) is not None:
            raise ClipboardError(msg("/{0} already exists in this file", path))
        if any(path == target for target in self._renamed.values()):
            raise ClipboardError(msg("/{0} already exists in this file", path))
        actual = self._actual_path(path)
        if ignore_actual is not None and actual == ignore_actual:
            # Renaming an object back to the name it had before an unsaved rename.
            return
        if self._link_exists(actual):
            if self._is_visible_path(path):
                raise ClipboardError(msg("/{0} already exists in this file", path))
            raise ClipboardError(
                msg("/{0} is still used by an unsaved rename; save or reopen the file first", path)
            )

    def _staged_resolve(self, path: str) -> tuple[str, _StagedObject] | None:
        """Resolve a tree path, following staged hard links, to a staged node."""
        if not path or not self._staged:
            return None
        current = ""
        node: _StagedObject | None = None
        started = False
        parts = path.strip("/").split("/")
        for index, part in enumerate(parts):
            candidate = f"{current}/{part}" if current else part
            found = self._staged.get(candidate)
            if found is None:
                # The staged tree may live below an existing file Group.
                if started:
                    return None
                current = candidate
                continue
            started = True
            node = found
            steps = 0
            while isinstance(node, _StagedLink):
                candidate = node.target
                node = self._staged.get(candidate)
                steps += 1
                if node is None or steps > len(self._staged):
                    return None
            if index < len(parts) - 1 and not isinstance(node, _StagedGroup):
                return None
            current = candidate
        if not started or node is None:
            return None
        return current, node

    def _staged_entry(self, path: str) -> tuple[str, _StagedObject] | None:
        """Resolve the link entry named by path without following that final link."""
        normalized = path.strip("/")
        if not normalized or not self._staged:
            return None
        parent, _, name = normalized.rpartition("/")
        if parent:
            resolved = self._staged_resolve(parent)
            if resolved is not None:
                parent = resolved[0]
        entry = f"{parent}/{name}" if parent else name
        node = self._staged.get(entry)
        return (entry, node) if node is not None else None

    def _canonical_path(self, path: str) -> str:
        resolved = self._staged_resolve(path)
        return resolved[0] if resolved is not None else path.strip("/")

    def _remove_staged(self, path: str):
        removed = {item for item in self._staged if item == path or item.startswith(path + "/")}
        external = [
            item
            for item, node in self._staged.items()
            if item not in removed
            and isinstance(node, _StagedLink)
            and (node.target == path or node.target.startswith(path + "/"))
        ]
        if external:
            raise ValueError(
                msg(
                    "Unsaved object '{0}' is still linked as {1}; delete those links before saving or reopen the file",
                    path,
                    ", ".join("'" + item + "'" for item in sorted(external)),
                )
            )
        for item in removed:
            del self._staged[item]
            self._cache.pop(item, None)
            self._dirty.discard(item)
        self._prune_staged_links()

    def _discard_staged(self, path: str):
        """Drop staged objects below path without the link-reference guard."""
        removed = {item for item in self._staged if item == path or item.startswith(path + "/")}
        for item in removed:
            del self._staged[item]
            self._cache.pop(item, None)
            self._dirty.discard(item)
        self._prune_staged_links()

    def _prune_staged_links(self):
        changed = True
        while changed:
            changed = False
            for item, node in list(self._staged.items()):
                if isinstance(node, _StagedLink) and node.target not in self._staged:
                    del self._staged[item]
                    changed = True

    def delete_object(self, path: str):
        """Stage removal of one link (and a Group's contents) until Save."""
        with HDF_IO_LOCK:
            self._ensure()
            path = path.strip("/")
            if not path or path == ".":
                raise ValueError(msg("The root Group cannot be deleted"))
            staged = self._staged_entry(path)
            if staged is not None:
                self._remove_staged(staged[0])
                return
            if self._is_deleted(path) or not self._is_visible_path(path):
                raise KeyError(path)
            self._file[self._actual_path(path)]  # Validate before staging the removal.
            self._deleted = {item for item in self._deleted if not item.startswith(path + "/")}
            self._deleted.add(path)
            self._discard_staged(path)
            for cached_path in list(self._cache):
                if self._is_deleted(cached_path):
                    del self._cache[cached_path]
                    self._dirty.discard(cached_path)

    def delete_columns(self, path: str, columns: list[int]):
        self.delete_entries(path, 1, columns)

    def delete_entries(self, path: str, axis: int, positions: list[int]):
        with HDF_IO_LOCK:
            self.validate_structure_edit(path, axis)
            data = self.read_data(path)
            if not positions or any(index < 0 or index >= data.shape[axis] for index in positions):
                raise ValueError(msg("Invalid row/column selection"))
            self._cache[path] = np.delete(data, sorted(set(positions)), axis=axis)
            self._dirty.add(path)

    def validate_column_deletion(self, path: str):
        self.validate_structure_edit(path, 1)

    def insert_entries(self, path: str, axis: int, positions: list[int]):
        """Insert empty rows/columns across every page, using final table indices."""
        with HDF_IO_LOCK:
            self.validate_structure_edit(path, axis)
            data = self.read_data(path)
            for position in sorted(set(positions)):
                if position < 0 or position > data.shape[axis]:
                    raise ValueError(msg("Invalid insertion position"))
                shape = list(data.shape)
                shape[axis] = 1
                empty = np.zeros(shape, dtype=data.dtype)
                if h5py.check_string_dtype(data.dtype) is not None:
                    empty.fill(b"")
                data = np.concatenate(
                    (
                        np.take(data, range(position), axis=axis),
                        empty,
                        np.take(data, range(position, data.shape[axis]), axis=axis),
                    ),
                    axis=axis,
                    dtype=data.dtype,
                )
            self._cache[path] = data
            self._dirty.add(path)

    def validate_structure_edit(self, path: str, axis: int):
        with HDF_IO_LOCK:
            info = self.get_dataset_info(path)
            if axis not in (0, 1) or info["ndim"] <= axis:
                raise ValueError(msg("This Dataset does not have the requested row/column axis"))
            if self._staged_resolve(path) is not None:
                raise ValueError(
                    msg("Structural editing is unsupported for unsaved pasted Datasets")
                )
            ds = self._file[self._actual_path(path)]
            if ds.is_virtual or ds.external or h5py.h5o.get_info(ds.id).rc > 1:
                raise ValueError(
                    msg(
                        "Structural editing is unsupported for virtual, external, or multiply linked Datasets"
                    )
                )
            self._validate_reference_free_structure()

    def _validate_reference_free_structure(self):
        # HDF5 does not expose an index of incoming references. Metadata-only
        # rejection also covers region selections and dimension-scale attributes.
        def check(path, obj):
            if isinstance(obj, h5py.Dataset) and has_reference_dtype(obj.dtype):
                raise ValueError(msg("Structural editing is blocked by references in /{0}", path))
            for key in obj.attrs:
                if has_reference_dtype(obj.attrs.get_id(key).dtype):
                    raise ValueError(
                        msg(
                            "Structural editing is blocked by references in /{0} attribute '{1}'",
                            path,
                            key,
                        )
                    )

        check("", self._file)
        self._file.visititems(check)

    @property
    def deleted_paths(self) -> frozenset[str]:
        return frozenset(self._deleted)

    def get_children(self, group_path: str) -> list[dict[str, Any]]:
        with HDF_IO_LOCK:
            self._ensure()
            group_path = group_path.strip("/")
            if group_path and not self._is_visible_path(group_path):
                raise KeyError(group_path)
            items: list[dict[str, Any]] = []
            resolved = self._staged_resolve(group_path)
            if resolved is None:
                actual_group = self._actual_path(group_path)
                grp = self._file[actual_group] if actual_group else self._file
                for name in grp:
                    actual_child = f"{actual_group}/{name}" if actual_group else name
                    child_path = self._display_path(actual_child)
                    if self._is_deleted(child_path):
                        continue
                    display_name = child_path.rsplit("/", 1)[-1]
                    obj = grp[name]
                    if isinstance(obj, h5py.Group):
                        items.append({"name": display_name, "path": child_path, "type": "group"})
                    elif isinstance(obj, h5py.Dataset):
                        items.append(
                            {
                                "path": child_path,
                                "shape": (
                                    self._cache[child_path].shape
                                    if child_path in self._cache
                                    else obj.shape
                                ),
                                "name": display_name,
                                "type": "dataset",
                            }
                        )
                concrete = group_path
            elif isinstance(resolved[1], _StagedGroup):
                concrete = resolved[0]
            else:
                raise TypeError(msg("/{0} is not a Group", group_path))
            items.extend(self._staged_children(concrete, group_path))
            items.sort(key=lambda x: (x["type"] != "group", x["name"].lower()))
            return items

    def _staged_children(self, concrete_parent: str, display_parent: str) -> list[dict[str, Any]]:
        items = []
        for path in self._staged:
            parent, _, name = path.rpartition("/")
            if parent != concrete_parent:
                continue
            display_path = f"{display_parent}/{name}" if display_parent else name
            resolved = self._staged_resolve(display_path)
            if resolved is None:
                continue
            _, node = resolved
            if isinstance(node, _StagedGroup):
                items.append({"name": name, "path": display_path, "type": "group"})
            else:
                items.append(
                    {
                        **self._staged_dataset_info(display_path, node),
                        "name": name,
                        "type": "dataset",
                    }
                )
        return items

    @staticmethod
    def _staged_dataset_info(path: str, node: _StagedDataset) -> dict[str, Any]:
        data = node.data
        if data is None:
            return {
                "path": path,
                "shape": None,
                "dtype": str(node.dtype),
                "dtype_obj": node.dtype,
                "ndim": 0,
                "size": 1,
                "is_null": True,
            }
        return {
            "path": path,
            "shape": tuple(data.shape),
            "dtype": str(node.dtype),
            "dtype_obj": node.dtype,
            "ndim": data.ndim,
            "size": int(data.size),
            "is_null": False,
        }

    def _staged_dataset_data(self, concrete: str, node: _StagedDataset) -> np.ndarray:
        return self._cache.get(concrete, node.data)

    def iter_objects(self) -> list[dict[str, Any]]:
        """Return metadata for every Group and Dataset without reading Dataset data."""
        with HDF_IO_LOCK:
            self._ensure()
            objects: list[dict[str, Any]] = []

            def visit(actual: str, obj):
                path = self._display_path(actual)
                if self._is_deleted(path):
                    return
                name = path.rsplit("/", 1)[-1]
                if isinstance(obj, h5py.Group):
                    objects.append({"name": name, "path": path, "type": "group"})
                elif isinstance(obj, h5py.Dataset):
                    cache = self._cache.get(path)
                    shape = tuple(cache.shape) if cache is not None else obj.shape
                    objects.append(
                        {
                            "path": path,
                            "shape": shape,
                            "dtype": str(obj.dtype),
                            "dtype_obj": obj.dtype,
                            "ndim": obj.ndim,
                            "size": cache.size if cache is not None else obj.size,
                            "is_null": obj.shape is None,
                            "name": name,
                            "type": "dataset",
                        }
                    )

            self._file.visititems(visit)
            for path in self._staged:
                resolved = self._staged_resolve(path)
                if resolved is None:
                    continue
                name = path.rsplit("/", 1)[-1]
                _, node = resolved
                if isinstance(node, _StagedGroup):
                    objects.append({"name": name, "path": path, "type": "group"})
                else:
                    objects.append(
                        {
                            **self._staged_dataset_info(path, node),
                            "name": name,
                            "type": "dataset",
                        }
                    )
            return objects

    def iter_dataset_metadata(self) -> list[dict[str, Any]]:
        return [
            item
            for item in self.iter_objects()
            if item["type"] == "dataset" and not item["is_null"]
        ]

    def estimate_object_size(self, path: str) -> int:
        """Approximate the bytes copied by capture_object, from metadata only."""
        with HDF_IO_LOCK:
            self._ensure()
            path = path.strip("/")
            if self._staged_resolve(path) is not None:
                raise ClipboardError(msg("Save the file before copying an unsaved pasted object"))
            if self._is_deleted(path) or not self._is_visible_path(path):
                raise KeyError(path)
            return estimate_size(self._file[self._actual_path(path)])

    def capture_object(self, path: str, *, dirty_paths: set[str] | None = None) -> ClipboardObject:
        """Snapshot a Group or Dataset so it no longer depends on this file."""
        with HDF_IO_LOCK:
            self._ensure()
            path = path.strip("/")
            if self._staged_resolve(path) is not None:
                raise ClipboardError(msg("Save the file before copying an unsaved pasted object"))
            if self._is_deleted(path) or not self._is_visible_path(path):
                raise KeyError(path)
            actual = self._actual_path(path)
            obj = self._file[actual]
            if not isinstance(obj, (h5py.Group, h5py.Dataset)):
                raise ClipboardError(msg("/{0} is not a Group or Dataset", path))
            # A disk-only walk must not silently drop new children, including
            # children reached through a different hard link to the same Group.
            pending_parents = set()
            for staged_path in self._staged:
                parent = staged_path.rpartition("/")[0]
                if self._staged_resolve(parent) is None:
                    group = self._file[self._actual_path(parent) or "/"]
                    pending_parents.add(h5py.h5o.get_info(group.id).addr)

            def validate_group(group):
                if h5py.h5o.get_info(group.id).addr in pending_parents:
                    raise ClipboardError(
                        msg("Save the file before copying a Group containing unsaved new objects")
                    )

            # An edited Dataset can be encountered first under another hard-link
            # name. Prefer its dirty data by object identity, not traversal order.
            dirty_data = {}
            for dirty in self._dirty | (dirty_paths or set()):
                if dirty in self._staged or dirty not in self._cache:
                    continue
                dataset = self._file[self._actual_path(dirty)]
                address = h5py.h5o.get_info(dataset.id).addr
                data = self._cache[dirty]
                if address in dirty_data and dirty_data[address] is not data:
                    raise ClipboardError(
                        msg(
                            "Save the file before copying Datasets edited through multiple hard links"
                        )
                    )
                dirty_data[address] = data

            def read_snapshot(display):
                dataset = self._file[self._actual_path(display)]
                address = h5py.h5o.get_info(dataset.id).addr
                if address in dirty_data:
                    return dirty_data[address]
                raw = dataset[()] if dataset.ndim == 0 else dataset[:]
                return np.asarray(raw, dtype=dataset.dtype)

            return capture_object(
                obj,
                path,
                read_snapshot,
                actual_path=actual,
                to_display=self._display_path,
                is_visible=lambda item: not self._is_deleted(item),
                validate_group=validate_group,
            )

    def paste_object(self, target_group: str, item: ClipboardObject) -> str:
        """Stage a clipboard object below target_group; returns its tree path."""
        with HDF_IO_LOCK:
            self._ensure()
            display_parent = target_group.strip("/")
            canonical_parent = self._canonical_path(display_parent)
            self._validate_paste_parent(display_parent, canonical_parent)
            display_path = f"{display_parent}/{item.name}" if display_parent else item.name
            self._check_name_available(display_path)

            staged: dict[str, _StagedObject] = {}
            arrays: dict[str, np.ndarray] = {}
            relative_paths: dict[str, str] = {}
            order = self._staged_counter

            def flatten(node: ClipboardObject, node_parent: str, relative: str):
                nonlocal order
                path = f"{node_parent}/{node.name}" if node_parent else node.name
                relative_paths[relative] = path
                if isinstance(node, ClipboardLink):
                    staged[path] = _StagedLink(order, relative_paths[node.target])
                    order += 1
                elif isinstance(node, ClipboardGroup):
                    staged[path] = _StagedGroup(order, node.attributes, node.track_order)
                    order += 1
                    for child in node.children:
                        child_relative = f"{relative}/{child.name}" if relative else child.name
                        flatten(child, path, child_relative)
                else:
                    # Each paste is an independent object: editing one copy must
                    # not change the clipboard or another pasted copy.
                    data = node.data.copy() if node.data is not None else None
                    staged[path] = _StagedDataset(
                        order, node.attributes, node.dtype, data, node.options
                    )
                    order += 1
                    if data is not None:
                        arrays[path] = data

            flatten(item, canonical_parent, "")
            self._staged.update(staged)
            self._cache.update(arrays)
            self._staged_counter = order
            return display_path

    def _validate_paste_parent(self, display_parent: str, canonical_parent: str):
        if not canonical_parent:
            return
        if self._is_deleted(canonical_parent):
            raise ClipboardError(
                msg("/{0} is marked for deletion; save or reopen the file first", display_parent)
            )
        if not self._is_visible_path(canonical_parent):
            raise ClipboardError(msg("/{0} does not exist in this file", display_parent))
        resolved = self._staged_resolve(canonical_parent)
        if resolved is not None:
            if not isinstance(resolved[1], _StagedGroup):
                raise ClipboardError(msg("/{0} is not a Group", display_parent))
            return
        actual = self._actual_path(canonical_parent)
        try:
            parent = self._file[actual]
        except KeyError as exc:
            raise ClipboardError(msg("/{0} does not exist in this file", display_parent)) from exc
        if not isinstance(parent, h5py.Group):
            raise ClipboardError(msg("/{0} is not a Group", display_parent))

    def create_group(self, parent_path: str, name: str) -> str:
        """Stage an empty Group below parent_path; returns its tree path."""
        with HDF_IO_LOCK:
            self._ensure()
            display_parent = parent_path.strip("/")
            canonical_parent = self._canonical_path(display_parent)
            self._validate_paste_parent(display_parent, canonical_parent)
            name = self._validate_object_name(name)
            display_path = f"{display_parent}/{name}" if display_parent else name
            canonical_path = f"{canonical_parent}/{name}" if canonical_parent else name
            self._check_name_available(display_path)
            self._staged[canonical_path] = _StagedGroup(self._staged_counter, (), False)
            self._staged_counter += 1
            return display_path

    def rename_object(self, path: str, name: str) -> str:
        """Stage a leaf rename; returns the new tree path."""
        with HDF_IO_LOCK:
            self._ensure()
            path = path.strip("/")
            if not path or path == ".":
                raise ClipboardError(msg("The root Group cannot be renamed"))
            name = self._validate_object_name(name)
            parent, _, _ = path.rpartition("/")
            new_display = f"{parent}/{name}" if parent else name
            if new_display == path:
                return path

            staged = self._staged_entry(path)
            if staged is not None:
                entry_path, _ = staged
                if entry_path != path:
                    raise ClipboardError(
                        msg("Renaming inside a hard-linked pasted Group is unsupported; save first")
                    )
                self._check_name_available(new_display)
                canonical_parent = self._canonical_path(parent)
                target_entry = f"{canonical_parent}/{name}" if canonical_parent else name
                self._rekey_state(entry_path, target_entry)
                return new_display

            if self._is_deleted(path) or not self._is_visible_path(path):
                raise KeyError(path)
            actual = self._actual_path(path)
            if not self._link_exists(actual):
                raise KeyError(path)
            # A rename inside a multiply linked on-disk Group changes every
            # alias. The path overlay cannot represent those aliases safely.
            ancestor = actual.rpartition("/")[0]
            while ancestor:
                if h5py.h5o.get_info(self._file[ancestor].id).rc > 1:
                    raise ClipboardError(msg("Renaming inside a hard-linked Group is unsupported"))
                ancestor = ancestor.rpartition("/")[0]
            self._check_name_available(new_display, ignore_actual=actual)
            self._rekey_state(path, new_display)
            if new_display == actual:
                self._renamed.pop(actual, None)
            else:
                self._renamed[actual] = new_display
            return new_display

    @property
    def staged_dataset_paths(self) -> set[str]:
        """Tree paths of unsaved Dataset copies whose data is already in memory."""
        paths = set()
        for path in self._staged:
            resolved = self._staged_resolve(path)
            if resolved is None:
                continue
            concrete, node = resolved
            if (
                isinstance(node, _StagedDataset)
                and self._staged_dataset_data(concrete, node) is not None
            ):
                paths.add(path)
        return paths

    @property
    def stored_dataset_paths(self) -> dict[str, str]:
        """Tree paths of renamed Datasets mapped to their on-disk paths."""
        if not self._renamed:
            return {}
        paths = {}
        for item in self.iter_objects():
            path = item["path"]
            if item["type"] != "dataset" or self._staged_resolve(path) is not None:
                continue
            actual = self._actual_path(path)
            if actual != path:
                paths[path] = actual
        return paths

    def get_dataset_info(self, ds_path: str) -> dict[str, Any]:
        with HDF_IO_LOCK:
            self._ensure()
            if self._is_deleted(ds_path) or not self._is_visible_path(ds_path):
                raise KeyError(ds_path)
            staged = self._staged_resolve(ds_path)
            if staged is not None:
                if not isinstance(staged[1], _StagedDataset):
                    raise TypeError(msg("{0} is not a dataset", ds_path))
                return self._staged_dataset_info(ds_path.strip("/"), staged[1])
            display_path = ds_path.strip("/")
            ds = self._file[self._actual_path(display_path)]
            if not isinstance(ds, h5py.Dataset):
                raise TypeError(msg("{0} is not a dataset", ds_path))
            data = self._cache.get(display_path)
            shape = tuple(data.shape) if data is not None else ds.shape
            return {
                "path": ds_path,
                "shape": shape,
                "dtype": str(ds.dtype),
                "dtype_obj": ds.dtype,
                "ndim": ds.ndim,
                "size": data.size if data is not None else ds.size,
                "is_null": ds.shape is None,
            }

    def _handoff_file_key(self) -> tuple[str, int, int] | None:
        """Path, mtime and size of the open file, for the summary cache."""
        path = self._path
        if not path:
            return None
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return (path, stat.st_mtime_ns, stat.st_size)

    def cached_handoff_info(self) -> tuple[bool, dict | None]:
        """Return a valid cached summary without scanning Dataset contents."""
        with HDF_IO_LOCK:
            key = self._handoff_file_key()
            hit = self._file is not None and key is not None and key == self._handoff_cache_key
            return hit, self._handoff_cache if hit else None

    def read_handoff_info(self, *, cancel_event: Event | None = None) -> dict | None:
        """Read a cancellable snapshot without holding the application I/O lock.

        h5py serializes its individual HDF calls. The managed read handle is
        shared rather than reopened, so saving/closing can invalidate it without
        an extra reader retaining a lock on the source file. Publish the cache
        only if that same handle and file signature are still current.
        """
        with HDF_IO_LOCK:
            if cancel_event is not None and cancel_event.is_set():
                raise HandoffCancelled()
            if self._file is None:
                return None
            source = self._file
            key = self._handoff_file_key()
            if key is not None and key == self._handoff_cache_key:
                return self._handoff_cache
        try:
            info = read_handoff_info(source, cancel_event=cancel_event)
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise HandoffCancelled() from None
            raise
        with HDF_IO_LOCK:
            if (
                (cancel_event is not None and cancel_event.is_set())
                or source is not self._file
                or key != self._handoff_file_key()
            ):
                raise HandoffCancelled()
            if key is not None:
                self._handoff_cache_key = key
                self._handoff_cache = info
            return info

    def read_data(self, ds_path: str) -> np.ndarray:
        with HDF_IO_LOCK:
            self._ensure()
            if self._is_deleted(ds_path) or not self._is_visible_path(ds_path):
                raise KeyError(ds_path)
            staged = self._staged_resolve(ds_path)
            if staged is not None:
                concrete, node = staged
                if not isinstance(node, _StagedDataset):
                    raise TypeError(msg("{0} is not a dataset", ds_path))
                data = self._staged_dataset_data(concrete, node)
                if data is None:
                    raise ValueError(msg("Null Datasets have no data values"))
                return data
            display_path = ds_path.strip("/")
            if display_path in self._cache:
                return self._cache[display_path]
            ds = self._file[self._actual_path(display_path)]
            if ds.shape is None:
                raise ValueError(msg("Null Datasets have no data values"))
            raw_data = ds[()] if ds.ndim == 0 else ds[:]
            data = np.asarray(raw_data, dtype=ds.dtype)
            self._cache[display_path] = data
            return data

    def get_cached_data(self, ds_path: str) -> np.ndarray | None:
        return self._cache.get(self._canonical_path(ds_path))

    def extract_2d_slice(
        self,
        ds_path: str,
        dim_indices: tuple[int, ...],
        *,
        rows: slice = slice(None),
        columns: slice = slice(None),
    ) -> np.ndarray:
        """Read just the requested page/window; browsing never fills the edit cache."""
        with HDF_IO_LOCK:
            info = self.get_dataset_info(ds_path)
            if info["is_null"]:
                raise ValueError(msg("Null Datasets have no data values"))
            ndim, shape = info["ndim"], info["shape"]
            page_indices = tuple(dim_indices[: max(0, ndim - 2)])
            page_indices += (0,) * max(0, ndim - 2 - len(page_indices))
            if ndim > 2 and any(size == 0 for size in shape[2:]):
                return np.empty((0, 0), dtype=info["dtype_obj"])
            selection = (rows, columns, *page_indices) if ndim >= 2 else (rows,) if ndim else ()
            staged = self._staged_resolve(ds_path)
            if staged is not None:
                source = self._staged_dataset_data(*staged)
            else:
                source = self.get_cached_data(ds_path)
                if source is None:
                    source = self._file[self._actual_path(ds_path)]
            return np.asarray(source[selection], dtype=info["dtype_obj"])

    def compute_statistics(self, ds_path: str, page_indices=None, cancel_event=None):
        """Reduce bounded blocks, including unsaved edits, without caching a Dataset."""
        from dataset_statistics import (
            StatisticsCancelled,
            compute_statistics,
            validate_statistics_dtype,
        )
        from search import iter_block_slices

        with HDF_IO_LOCK:
            if cancel_event is not None and cancel_event.is_set():
                raise StatisticsCancelled
            info = self.get_dataset_info(ds_path)
            validate_statistics_dtype(info["dtype_obj"])
        shape = info["shape"]
        if shape is None:
            raise ValueError(msg("Null Datasets have no data values"))
        totals = dict.fromkeys(
            (
                "Total",
                "Zero",
                "Non-zero",
                "Positive",
                "Negative",
                "Non-negative",
            ),
            0,
        )
        if page_indices is not None and any(size == 0 for size in shape[2:]):
            return totals
        block_shape = shape if page_indices is None else shape[:2]
        for block in iter_block_slices(block_shape):
            if cancel_event is not None and cancel_event.is_set():
                raise StatisticsCancelled
            selection = block if page_indices is None else (*block, *page_indices)
            with HDF_IO_LOCK:
                if cancel_event is not None and cancel_event.is_set():
                    raise StatisticsCancelled
                self._ensure()
                staged = self._staged_resolve(ds_path)
                source = self._staged_dataset_data(*staged) if staged is not None else None
                if source is None:
                    source = self.get_cached_data(ds_path)
                if source is None:
                    source = self._file[self._actual_path(ds_path)]
                data = np.asarray(source[selection], dtype=info["dtype_obj"])
            for key, value in compute_statistics(data, cancel_event).items():
                totals[key] += value
        if cancel_event is not None and cancel_event.is_set():
            raise StatisticsCancelled
        return totals

    def write_cell(self, ds_path: str, row: int, col: int, value: Any):
        with HDF_IO_LOCK:
            data = self.read_data(ds_path)
            if data.ndim == 1:
                data[row] = value
            elif data.ndim >= 2:
                data[row, col] = value
            self._dirty.add(self._canonical_path(ds_path))

    def write_region(self, ds_path: str, row_start: int, col_start: int, values: list[list[Any]]):
        with HDF_IO_LOCK:
            data = self.read_data(ds_path)
            for r, row in enumerate(values):
                for c, val in enumerate(row):
                    if data.ndim == 1:
                        data[row_start + r] = val
                    elif data.ndim >= 2:
                        data[row_start + r, col_start + c] = val
            self._dirty.add(self._canonical_path(ds_path))

    @property
    def has_dirty_data(self) -> bool:
        return bool(self._dirty or self._deleted or self._staged or self._renamed)

    @property
    def has_staged_renames(self) -> bool:
        return bool(self._renamed)

    @property
    def dirty_datasets(self) -> set[str]:
        return self._dirty.copy()

    def mark_dirty(self, ds_path: str):
        with HDF_IO_LOCK:
            self._dirty.add(self._canonical_path(ds_path))

    def mark_clean(self, ds_path: str | None = None):
        with HDF_IO_LOCK:
            if ds_path:
                self._dirty.discard(ds_path)
            else:
                self._dirty.clear()

    def save(self, target_path: str | None = None, datasets: set[str] | None = None):
        with HDF_IO_LOCK:
            self._ensure()
            requested = self._dirty if datasets is None else datasets
            to_save = {self._canonical_path(path) for path in requested}
            # Recheck before any write or Save As copy: reference metadata may
            # have changed after the structural edit was staged.
            for path in to_save:
                if path in self._staged or self._is_deleted(path):
                    continue
                actual = self._actual_path(path)
                if path in self._cache and self._file[actual].shape != self._cache[path].shape:
                    self._validate_reference_free_structure()
            if target_path and target_path != self._path:
                self._save_as_new(target_path, to_save)
                return

            if not to_save and not self._deleted and not self._staged and not self._renamed:
                return

            with self._writable_file():
                self._write_changes(to_save)
                self._dirty.difference_update(to_save)
                self._deleted.clear()
            self._drop_clean_cache()

    def _drop_clean_cache(self):
        # Release full arrays after Save and invalidate hard-link alias snapshots.
        self._cache = {path: data for path, data in self._cache.items() if path in self._dirty}
        self._clear_handoff_cache()

    @contextmanager
    def _writable_file(self):
        """Acquire write access only for Save; keep staged edits on open failure."""
        self._file.close()
        try:
            self._file = h5py.File(self._path, "r+")
        except Exception as exc:
            self._file = h5py.File(self._path, "r")
            raise OSError(
                msg(
                    "Cannot obtain write access. Close other applications using this HDF or use Save As. Unsaved edits are retained.\n\n{0}",
                    error_text(exc),
                )
            ) from exc
        try:
            yield
        finally:
            self._file.close()
            self._file = h5py.File(self._path, "r")

    def _write_changes(self, to_save: set[str]):
        # Renames run first so every later step can use the tree's paths as-is.
        applied = self._apply_renames()
        created: list[str] = []
        try:
            # Check deletion targets before writing any edits: recursively deleting
            # a damaged Group can otherwise fail after modifying the source file.
            for path in sorted(self._deleted):
                try:
                    obj = self._file[path]
                    if isinstance(obj, h5py.Group):
                        obj.visititems(lambda _name, _child: None)
                except Exception as exc:
                    raise RuntimeError(
                        msg(
                            "Cannot delete /{0}: its structure is unreadable.\nUse File > Repair / Rebuild HDF and exclude this path.\nNo edits were written by this save attempt.\n\n{1}",
                            path,
                            exc,
                        )
                    ) from exc
            created = self._create_staged()
            for ds_path in sorted(to_save):
                if (
                    ds_path in self._staged
                    or ds_path not in self._cache
                    or self._is_deleted(ds_path)
                ):
                    continue
                try:
                    self._write_dataset(ds_path, self._cache[ds_path])
                except Exception as e:
                    raise RuntimeError(msg("Failed to save {0}: {1}", ds_path, e)) from e
            for path in sorted(self._deleted):
                if path in self._file:
                    del self._file[path]
            self._file.flush()
        except Exception:
            self._discard_created(created)
            self._revert_renames(applied)
            raise
        # Staged data was written while the objects were created.
        self._dirty.difference_update(created)
        self._staged.clear()
        self._staged_counter = 0
        self._renamed.clear()

    def _apply_renames(self) -> list[tuple[str, str]]:
        applied: list[tuple[str, str]] = []
        try:
            for source, target in sorted(
                self._renamed.items(), key=lambda item: item[0].count("/")
            ):
                current = source
                for old, new in applied:
                    if current == old or current.startswith(old + "/"):
                        current = new + current[len(old) :]
                if not self._link_exists(current):
                    raise RuntimeError(
                        msg("Cannot rename to /{0}: /{1} no longer exists", target, current)
                    )
                if current == target:
                    # An ancestor move already placed this object at the target.
                    continue
                if self._link_exists(target):
                    raise RuntimeError(
                        msg("Cannot rename to /{0}: the name already exists", target)
                    )
                self._file.move(current, target)
                applied.append((current, target))
        except Exception:
            self._revert_renames(applied)
            raise
        return applied

    def _revert_renames(self, applied: list[tuple[str, str]]):
        for old, new in reversed(applied):
            try:
                if self._link_exists(new):
                    self._file.move(new, old)
            except Exception:
                pass
        try:
            self._file.flush()
        except Exception:
            pass

    def _create_staged(self) -> list[str]:
        created: list[str] = []
        try:
            for path in sorted(self._staged, key=lambda item: self._staged[item].order):
                node = self._staged[path]
                parent_path, _, name = path.rpartition("/")
                parent = self._file[parent_path] if parent_path else self._file
                if not isinstance(parent, h5py.Group):
                    raise RuntimeError(msg("the parent of /{0} is not a Group", path))
                if isinstance(node, _StagedLink):
                    parent[name] = self._file[node.target]
                    created.append(path)
                    continue
                if isinstance(node, _StagedGroup):
                    obj = parent.create_group(name, track_order=node.track_order)
                else:
                    data = self._staged_dataset_data(path, node)
                    if data is None:
                        obj = parent.create_dataset(name, data=h5py.Empty(node.dtype))
                    else:
                        obj = parent.create_dataset(
                            name, data=data, dtype=node.dtype, **node.options
                        )
                created.append(path)
                for attribute in node.attributes:
                    obj.attrs.create(attribute.name, attribute.value, dtype=attribute.dtype)
        except Exception as exc:
            self._discard_created(created)
            raise RuntimeError(msg("Failed to create pasted object /{0}: {1}", path, exc)) from exc
        return created

    def _discard_created(self, created: list[str]):
        for path in reversed(created):
            try:
                if path in self._file:
                    del self._file[path]
            except Exception:
                pass
        try:
            self._file.flush()
        except Exception:
            pass

    @staticmethod
    def _write_array(dataset, data: np.ndarray):
        # HDF5 truncates full-width values of NULLTERM fixed strings when it
        # converts through a default memory type. Writing with the file type
        # as the memory type preserves the bytes already held in the array.
        type_id = dataset.id.get_type()
        if (
            type_id.get_class() == h5py.h5t.STRING
            and not type_id.is_variable_str()
            and type_id.get_strpad() == h5py.h5t.STR_NULLTERM
        ):
            dataset.id.write(h5py.h5s.ALL, h5py.h5s.ALL, np.ascontiguousarray(data), mtype=type_id)
        else:
            dataset[()] = data

    def _write_dataset(self, path: str, data: np.ndarray):
        ds = self._file[path]
        if ds.shape == data.shape:
            self._write_array(ds, data)
            return
        if ds.chunks is not None and all(
            limit is None or size <= limit for size, limit in zip(data.shape, ds.maxshape)
        ):
            ds.resize(data.shape)
            self._write_array(ds, data)
            return

        # Fixed-size HDF5 Datasets must be replaced to change their shape.
        # Create the replacement first so a creation failure leaves the original intact.
        parent = ds.parent
        name = path.rsplit("/", 1)[-1]
        temporary_name = f".__hdfviewer_{uuid4().hex}"
        options = {}
        if ds.chunks is not None:
            options.update(
                chunks=tuple(
                    min(chunk, max(1, size)) for chunk, size in zip(ds.chunks, data.shape)
                ),
                # A bounded chunked Dataset also needs replacement when an
                # insertion exceeds its old capacity; the new bounds must fit.
                maxshape=tuple(
                    None if limit is None else max(limit, size)
                    for limit, size in zip(ds.maxshape, data.shape)
                ),
                compression=ds.compression,
                compression_opts=ds.compression_opts,
                shuffle=ds.shuffle,
                fletcher32=ds.fletcher32,
                scaleoffset=ds.scaleoffset,
            )
        if ds.fillvalue is not None:
            options["fillvalue"] = ds.fillvalue
        try:
            replacement = parent.create_dataset(
                temporary_name, data=data, dtype=ds.dtype, **options
            )
            for key, value in ds.attrs.items():
                replacement.attrs.create(key, value, dtype=ds.attrs.get_id(key).dtype)
            del parent[name]
            parent.move(temporary_name, name)
        finally:
            if temporary_name in parent:
                del parent[temporary_name]

    def _save_as_new(self, target_path: str, to_save: set[str]):
        old_path = self._path
        # The source remains read-only, including when copying a protected file.
        try:
            shutil.copyfile(old_path, target_path)
            self._file.close()
            self._file = h5py.File(target_path, "r+")
            self._path = target_path
            self._write_changes(to_save)
            self._dirty.difference_update(to_save)
            self._deleted.clear()
        except Exception:
            self._file.close()
            self._file = h5py.File(old_path, "r")
            self._path = old_path
            raise
        else:
            self._file.close()
            self._file = h5py.File(target_path, "r")
            self._drop_clean_cache()

    def save_rebuilt(self, target_path: str | None = None, *, on_progress=lambda _text: None):
        """Stream the visible tree and pending edits into a new, verified HDF.

        The caller must prevent edits/navigation until this operation finishes.
        Failures before publication leave this manager and both original files intact.
        """
        from hdf_compact import write_rebuilt

        def signature(path):
            if not path.exists():
                return None
            info = path.stat()
            return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)

        with HDF_IO_LOCK:
            self._ensure()
            source = Path(self._path).resolve(strict=True)
            target = Path(target_path).resolve() if target_path else source
            source_signature = signature(source)
            target_signature = signature(target)

        with tempfile.TemporaryDirectory(prefix=".hdfviewer-save-", dir=target.parent) as directory:
            rebuilt = Path(directory) / "rebuilt.h5"
            total = source_signature[2]
            on_progress(msg("Writing retained objects into an empty HDF file..."))
            with HDF_IO_LOCK:
                report = write_rebuilt(self, rebuilt, on_progress)

            # Durably flush the verified file before publishing it. The source
            # read handle stays open until this short final replacement step.
            with rebuilt.open("r+b") as stream:
                os.fsync(stream.fileno())
            with HDF_IO_LOCK:
                if signature(source) != source_signature or signature(target) != target_signature:
                    raise RuntimeError(
                        msg(
                            "Source or destination changed during saving; the result was discarded."
                        )
                    )
                on_progress(msg("Replacing the destination with the verified file..."))
                self._file.close()
                try:
                    os.replace(rebuilt, target)
                except Exception:
                    self._file = h5py.File(self._path, "r")
                    raise
                self._path = str(target)
                self._file = h5py.File(self._path, "r")
                self._cache.clear()
                self._dirty.clear()
                self._deleted.clear()
                self._staged.clear()
                self._renamed.clear()
                self._staged_counter = 0
                self._clear_handoff_cache()
            return {
                "path": str(target),
                "before_bytes": total,
                "after_bytes": report["output_bytes"],
                "dataset_count": report["dataset_count"],
            }
