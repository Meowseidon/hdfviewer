import shutil
from threading import RLock
from typing import Any
from uuid import uuid4

import h5py
import numpy as np

from dataset_statistics import current_page

HDF_IO_LOCK = RLock()


def _has_reference_dtype(dtype: np.dtype) -> bool:
    dtype = np.dtype(dtype)
    if h5py.check_dtype(ref=dtype) is not None:
        return True
    if dtype.fields:
        return any(_has_reference_dtype(field[0]) for field in dtype.fields.values())
    if dtype.subdtype:
        return _has_reference_dtype(dtype.subdtype[0])
    vlen = h5py.check_dtype(vlen=dtype)
    return vlen not in (None, str, bytes) and _has_reference_dtype(np.dtype(vlen))


class HdfManager:
    def __init__(self):
        self._file: h5py.File | None = None
        self._path: str | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._dirty: set[str] = set()
        self._deleted: set[str] = set()

    def open(self, path: str):
        with HDF_IO_LOCK:
            replacement = h5py.File(path, "r+")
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

    def close(self):
        with HDF_IO_LOCK:
            if self._file is not None:
                self._file.close()
                self._file = None
                self._path = None
                self._cache.clear()
                self._dirty.clear()
                self._deleted.clear()

    @property
    def is_open(self) -> bool:
        return self._file is not None

    @property
    def filepath(self) -> str | None:
        return self._path

    def _ensure(self):
        if self._file is None:
            raise RuntimeError("No file open")

    def _is_deleted(self, path: str) -> bool:
        path = path.strip("/")
        return any(path == deleted or path.startswith(deleted + "/") for deleted in self._deleted)

    def delete_object(self, path: str):
        """Stage removal of one link (and a Group's contents) until Save."""
        with HDF_IO_LOCK:
            self._ensure()
            path = path.strip("/")
            if not path or path == ".":
                raise ValueError("The root Group cannot be deleted")
            if self._is_deleted(path):
                raise KeyError(path)
            self._file[path]  # Validate before changing the staged state.
            self._deleted = {item for item in self._deleted if not item.startswith(path + "/")}
            self._deleted.add(path)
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
                raise ValueError("Invalid row/column selection")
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
                    raise ValueError("Invalid insertion position")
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
                raise ValueError("This Dataset does not have the requested row/column axis")
            ds = self._file[path]
            if ds.is_virtual or ds.external or h5py.h5o.get_info(ds.id).rc > 1:
                raise ValueError(
                    "Structural editing is unsupported for virtual, external, or multiply linked Datasets"
                )
            self._validate_reference_free_structure()

    def _validate_reference_free_structure(self):
        # HDF5 does not expose an index of incoming references. Metadata-only
        # rejection also covers region selections and dimension-scale attributes.
        def check(path, obj):
            if isinstance(obj, h5py.Dataset) and _has_reference_dtype(obj.dtype):
                raise ValueError(f"Structural editing is blocked by references in /{path}")
            for key in obj.attrs:
                if _has_reference_dtype(obj.attrs.get_id(key).dtype):
                    raise ValueError(
                        f"Structural editing is blocked by references in /{path} attribute '{key}'"
                    )

        check("", self._file)
        self._file.visititems(check)

    @property
    def deleted_paths(self) -> frozenset[str]:
        return frozenset(self._deleted)

    def get_children(self, group_path: str) -> list[dict[str, Any]]:
        with HDF_IO_LOCK:
            self._ensure()
            grp = self._file[group_path] if group_path else self._file
            items = []
            for name in grp:
                obj = grp[name]
                full_path = f"{group_path}/{name}" if group_path else name
                if self._is_deleted(full_path):
                    continue
                if isinstance(obj, h5py.Group):
                    items.append({"name": name, "path": full_path, "type": "group"})
                elif isinstance(obj, h5py.Dataset):
                    items.append(
                        {
                            **self.get_dataset_info(full_path),
                            "name": name,
                            "type": "dataset",
                        }
                    )
            items.sort(key=lambda x: (x["type"] != "group", x["name"].lower()))
            return items

    def iter_objects(self) -> list[dict[str, Any]]:
        """Return metadata for every Group and Dataset without reading Dataset data."""
        with HDF_IO_LOCK:
            self._ensure()
            objects: list[dict[str, Any]] = []

            def visit(path: str, obj):
                if self._is_deleted(path):
                    return
                name = path.rsplit("/", 1)[-1]
                if isinstance(obj, h5py.Group):
                    objects.append({"name": name, "path": path, "type": "group"})
                elif isinstance(obj, h5py.Dataset):
                    objects.append(
                        {
                            **self.get_dataset_info(path),
                            "name": name,
                            "type": "dataset",
                        }
                    )

            self._file.visititems(visit)
            return objects

    def iter_dataset_metadata(self) -> list[dict[str, Any]]:
        return [
            item
            for item in self.iter_objects()
            if item["type"] == "dataset" and not item["is_null"]
        ]

    def get_dataset_info(self, ds_path: str) -> dict[str, Any]:
        with HDF_IO_LOCK:
            self._ensure()
            if self._is_deleted(ds_path):
                raise KeyError(ds_path)
            ds = self._file[ds_path]
            if not isinstance(ds, h5py.Dataset):
                raise TypeError(f"{ds_path} is not a dataset")
            data = self._cache.get(ds_path)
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

    def read_data(self, ds_path: str) -> np.ndarray:
        with HDF_IO_LOCK:
            self._ensure()
            if self._is_deleted(ds_path):
                raise KeyError(ds_path)
            if ds_path in self._cache:
                return self._cache[ds_path]
            ds = self._file[ds_path]
            if ds.shape is None:
                raise ValueError("Null Datasets have no data values")
            raw_data = ds[()] if ds.ndim == 0 else ds[:]
            data = np.asarray(raw_data, dtype=ds.dtype)
            self._cache[ds_path] = data
            return data

    def get_cached_data(self, ds_path: str) -> np.ndarray | None:
        return self._cache.get(ds_path)

    def extract_2d_slice(self, ds_path: str, dim_indices: tuple[int, ...]) -> np.ndarray:
        data = self.read_data(ds_path)
        if data.ndim <= 2:
            return data
        page_indices = tuple(dim_indices[: data.ndim - 2])
        page_indices += (0,) * (data.ndim - 2 - len(page_indices))
        return current_page(data, page_indices)

    def write_cell(self, ds_path: str, row: int, col: int, value: Any):
        with HDF_IO_LOCK:
            data = self.read_data(ds_path)
            if data.ndim == 1:
                data[row] = value
            elif data.ndim >= 2:
                data[row, col] = value
            self._dirty.add(ds_path)

    def write_region(self, ds_path: str, row_start: int, col_start: int, values: list[list[Any]]):
        with HDF_IO_LOCK:
            data = self.read_data(ds_path)
            for r, row in enumerate(values):
                for c, val in enumerate(row):
                    if data.ndim == 1:
                        data[row_start + r] = val
                    elif data.ndim >= 2:
                        data[row_start + r, col_start + c] = val
            self._dirty.add(ds_path)

    @property
    def has_dirty_data(self) -> bool:
        return bool(self._dirty or self._deleted)

    @property
    def dirty_datasets(self) -> set[str]:
        return self._dirty.copy()

    def mark_clean(self, ds_path: str | None = None):
        with HDF_IO_LOCK:
            if ds_path:
                self._dirty.discard(ds_path)
            else:
                self._dirty.clear()

    def save(self, target_path: str | None = None, datasets: set[str] | None = None):
        with HDF_IO_LOCK:
            self._ensure()
            to_save = set(datasets) if datasets is not None else set(self._dirty)
            # Recheck before any write or Save As copy: reference metadata may
            # have changed after the structural edit was staged.
            for path in to_save:
                if path in self._cache and not self._is_deleted(path):
                    if self._file[path].shape != self._cache[path].shape:
                        self._validate_reference_free_structure()
            if target_path and target_path != self._path:
                self._save_as_new(target_path, to_save)
                return

            if not to_save and not self._deleted:
                return

            self._write_changes(to_save)
            self._dirty.difference_update(to_save)
            self._deleted.clear()

    def _write_changes(self, to_save: set[str]):
        # Check deletion targets before writing any edits: recursively deleting
        # a damaged Group can otherwise fail after modifying the source file.
        for path in sorted(self._deleted):
            try:
                obj = self._file[path]
                if isinstance(obj, h5py.Group):
                    obj.visititems(lambda _name, _child: None)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot delete /{path}: its structure is unreadable.\n"
                    "Use File > Repair / Rebuild HDF and exclude this path.\n"
                    f"No edits were written by this save attempt.\n\n{exc}"
                ) from exc
        for ds_path in sorted(to_save):
            if ds_path not in self._cache or self._is_deleted(ds_path):
                continue
            try:
                self._write_dataset(ds_path, self._cache[ds_path])
            except Exception as e:
                raise RuntimeError(f"Failed to save {ds_path}: {e}") from e
        for path in sorted(self._deleted):
            if path in self._file:
                del self._file[path]
        self._file.flush()

    def _write_dataset(self, path: str, data: np.ndarray):
        ds = self._file[path]
        if ds.shape == data.shape:
            ds[()] = data
            return
        if ds.chunks is not None and all(
            limit is None or size <= limit for size, limit in zip(data.shape, ds.maxshape)
        ):
            ds.resize(data.shape)
            ds[()] = data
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
        self._file.close()

        try:
            shutil.copy2(old_path, target_path)
            self._file = h5py.File(target_path, "r+")
            self._path = target_path
            self._write_changes(to_save)
            self._dirty.difference_update(to_save)
            self._deleted.clear()
        except Exception:
            self._file.close()
            self._file = h5py.File(old_path, "r+")
            self._path = old_path
            raise
