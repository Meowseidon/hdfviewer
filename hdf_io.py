import shutil
from threading import RLock
from typing import Any

import h5py
import numpy as np

from dataset_statistics import current_page

HDF_IO_LOCK = RLock()


class HdfManager:
    def __init__(self):
        self._file: h5py.File | None = None
        self._path: str | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._dirty: set[str] = set()

    def open(self, path: str):
        with HDF_IO_LOCK:
            self.close()
            self._file = h5py.File(path, "r+")
            self._path = path
            self._cache.clear()
            self._dirty.clear()

    def close(self):
        with HDF_IO_LOCK:
            if self._file is not None:
                self._file.close()
                self._file = None
                self._path = None
                self._cache.clear()
                self._dirty.clear()

    @property
    def is_open(self) -> bool:
        return self._file is not None

    @property
    def filepath(self) -> str | None:
        return self._path

    def _ensure(self):
        if self._file is None:
            raise RuntimeError("No file open")

    def get_children(self, group_path: str) -> list[dict[str, Any]]:
        with HDF_IO_LOCK:
            self._ensure()
            grp = self._file[group_path] if group_path else self._file
            items = []
            for name in grp:
                obj = grp[name]
                full_path = f"{group_path}/{name}" if group_path else name
                if isinstance(obj, h5py.Group):
                    items.append({"name": name, "path": full_path, "type": "group"})
                elif isinstance(obj, h5py.Dataset):
                    items.append(
                        {
                            "name": name,
                            "path": full_path,
                            "type": "dataset",
                            "shape": tuple(obj.shape),
                            "dtype": str(obj.dtype),
                            "dtype_obj": obj.dtype,
                            "ndim": obj.ndim,
                            "size": obj.size,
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
                name = path.rsplit("/", 1)[-1]
                if isinstance(obj, h5py.Group):
                    objects.append({"name": name, "path": path, "type": "group"})
                elif isinstance(obj, h5py.Dataset):
                    objects.append(
                        {
                            "name": name,
                            "path": path,
                            "type": "dataset",
                            "shape": tuple(obj.shape),
                            "dtype": str(obj.dtype),
                            "dtype_obj": obj.dtype,
                            "ndim": obj.ndim,
                            "size": obj.size,
                        }
                    )

            self._file.visititems(visit)
            return objects

    def iter_dataset_metadata(self) -> list[dict[str, Any]]:
        return [item for item in self.iter_objects() if item["type"] == "dataset"]

    def get_dataset_info(self, ds_path: str) -> dict[str, Any]:
        with HDF_IO_LOCK:
            self._ensure()
            ds = self._file[ds_path]
            if not isinstance(ds, h5py.Dataset):
                raise TypeError(f"{ds_path} is not a dataset")
            return {
                "path": ds_path,
                "shape": tuple(ds.shape),
                "dtype": str(ds.dtype),
                "dtype_obj": ds.dtype,
                "ndim": ds.ndim,
                "size": ds.size,
            }

    def read_data(self, ds_path: str) -> np.ndarray:
        with HDF_IO_LOCK:
            self._ensure()
            if ds_path in self._cache:
                return self._cache[ds_path]
            ds = self._file[ds_path]
            raw_data = ds[()] if ds.ndim == 0 else ds[:]
            data = np.asarray(raw_data)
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
        return bool(self._dirty)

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
            if target_path and target_path != self._path:
                self._save_as_new(target_path, to_save)
                return

            if not to_save:
                return

            for ds_path in to_save:
                if ds_path not in self._cache:
                    continue
                try:
                    ds = self._file[ds_path]
                    ds[:] = self._cache[ds_path]
                except Exception as e:
                    raise RuntimeError(f"Failed to save {ds_path}: {e}")
            self._file.flush()
            self._dirty.difference_update(to_save)

    def _save_as_new(self, target_path: str, to_save: set[str]):
        old_path = self._path
        self._file.close()

        try:
            shutil.copy2(old_path, target_path)
            self._file = h5py.File(target_path, "r+")
            self._path = target_path
            for ds_path in to_save:
                if ds_path not in self._cache:
                    continue
                try:
                    ds = self._file[ds_path]
                    ds[:] = self._cache[ds_path]
                except KeyError:
                    pass
            self._file.flush()
            self._dirty.difference_update(to_save)
        except Exception:
            self._file = h5py.File(old_path, "r+")
            self._path = old_path
            raise
