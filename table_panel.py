import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import messagebox, ttk

import h5py
import numpy as np
import tksheet

from dataset_statistics import STATISTICS_HIGHLIGHT_KINDS, statistics_mask
from virtual_scroll import VirtualScroll

EDITING_BLOCK_BINDINGS = (
    "edit_cell",
    "edit_header",
    "edit_index",
    "cut",
    "paste",
    "delete",
    "undo",
    "redo",
    "delete_columns",
    "delete_rows",
    "insert_columns",
    "insert_rows",
    "column_drag_and_drop",
    "row_drag_and_drop",
)

HIGHLIGHT_BACKGROUND = "#fff0a6"
HIGHLIGHT_FOREGROUND = "#1f2937"
TABLE_WINDOW_ROWS = 1000
TABLE_WINDOW_COLUMNS = 100


@dataclass(frozen=True)
class TableLocation:
    row: int | None
    column: int | None
    page_indices: tuple[int, ...]


def map_full_index_to_table(full_index: tuple[int, ...]) -> TableLocation:
    index = tuple(int(value) for value in full_index)
    if len(index) >= 2:
        return TableLocation(index[0], index[1], index[2:])
    if len(index) == 1:
        return TableLocation(index[0], 0, ())
    return TableLocation(None, None, ())


def table_cells_for_statistics(data: np.ndarray, kind: str) -> list[tuple[int, int]]:
    """Map one statistics mask to the displayed table's row and column cells."""
    mask = statistics_mask(data, kind)
    if mask.ndim == 0:
        return [(0, 0)] if bool(mask.item()) else []
    if mask.ndim == 1:
        return [(int(row), 0) for row in np.flatnonzero(mask)]
    if mask.ndim == 2:
        return [(int(row), int(column)) for row, column in np.argwhere(mask)]
    raise ValueError("Table highlighting requires a scalar, 1D, or 2D page")


class TablePanel(ttk.Frame):
    def __init__(
        self,
        parent,
        on_data_modified: Callable[[str], None] | None = None,
        on_structure_modified: Callable[[str], None] | None = None,
    ):
        super().__init__(parent)
        self._on_data_modified = on_data_modified
        self._on_structure_modified = on_structure_modified
        self._hdf = None
        self._current_ds_path: str | None = None
        self._current_info: dict | None = None
        self._dim_indices: list[int] = []
        self._dim_label_refs: list[tuple[tk.StringVar, int]] = []
        self._modifications_enabled: bool = False
        self._editing_blocked: bool = False
        self._dirty: bool = False
        self._highlight_kind: str | None = None
        self._window_offsets = [0, 0]

        self._build_ui()

    def _build_ui(self):
        self._info_bar = ttk.Label(self, anchor="w", padding=(6, 2))
        self._info_bar.pack(fill="x")

        self._dims_frame = ttk.Frame(self)
        self._dims_frame.pack(fill="x", padx=4, pady=(0, 4))

        table_frame = ttk.Frame(self)
        table_frame.pack(fill="both", expand=True)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        self._sheet = tksheet.Sheet(
            table_frame,
            data=[],
            show_x_scrollbar=False,
            show_y_scrollbar=False,
            empty_horizontal=0,
            empty_vertical=0,
            show_row_index=True,
            show_header=True,
            header_height="3",
            default_column_width=100,
            align="center",
            theme="light_blue",
        )
        self._sheet.enable_bindings("all")
        self._sheet.bind("<<SheetModified>>", self._on_sheet_modified)
        self._sheet.extra_bindings("begin_delete_columns", self._prepare_column_deletion)
        self._sheet.extra_bindings("begin_delete_rows", lambda e: self._prepare_structure_edit(0))
        self._sheet.extra_bindings("begin_insert_rows", lambda e: self._prepare_insertion(0))
        self._sheet.extra_bindings("begin_insert_columns", lambda e: self._prepare_insertion(1))
        self._sheet.grid(row=0, column=0, sticky="nsew")
        self._virtual_scroll = VirtualScroll(
            table_frame,
            self._sheet,
            self._table_shape,
            lambda: self._window_offsets,
            lambda: (TABLE_WINDOW_ROWS, TABLE_WINDOW_COLUMNS),
            self._load_scroll_buffer,
        )

        self._status_bar = ttk.Label(self, anchor="w", padding=(6, 2))
        self._status_bar.pack(fill="x")

    def load_hdf(self, hdf_manager):
        self.discard_pending_edits()
        self._hdf = hdf_manager
        self.clear()

    def clear(self):
        self.sync_to_cache()
        self.clear_highlight()
        self._modifications_enabled = False
        self._sheet.set_sheet_data([])
        self._current_ds_path = None
        self._current_info = None
        self._dim_indices = []
        self._window_offsets = [0, 0]
        self._dirty = False
        self._editing_blocked = False
        self._sheet.enable_bindings("all")
        self._clear_dim_controls()
        self._info_bar.config(text="")
        self._status_bar.config(text="")
        self._virtual_scroll.update()
        self.event_generate("<<GraphViewChanged>>")

    def show_dataset(self, ds_path: str):
        if self._hdf is None or not self._hdf.is_open:
            return

        normalized_path = ds_path.strip("/")
        if not self._try_sync_to_cache():
            return
        if self._current_ds_path != normalized_path:
            self.clear_highlight()
        self._modifications_enabled = False

        self._current_ds_path = normalized_path
        info = self._hdf.get_dataset_info(normalized_path)
        self._current_info = info
        self._window_offsets = [0, 0]
        ndim = info["ndim"]
        shape = info["shape"]

        if info.get("is_null"):
            self._dim_indices = []
            self._clear_dim_controls()
            self._display_data(np.empty((0, 0), dtype=info["dtype_obj"]), info)
        elif ndim <= 2:
            self._dim_indices = []
            self._clear_dim_controls()
            data = self._read_window()
            self._display_data(data, info)
        else:
            self._dim_indices = [0] * (ndim - 2)
            self._build_dim_controls(shape)
            data = self._read_window()
            self._display_data(data, info)

        self._dirty = False
        self._apply_editing_state()
        self._sheet.MT.set_yviews("moveto", 0)
        self._sheet.MT.set_xviews("moveto", 0)
        self._sheet.deselect("all")
        self._update_status()

    def _display_data(self, data: np.ndarray, info: dict, *, notify_graph: bool = True):
        self._clear_sheet_highlight(redraw=False)
        if data.ndim == 0:
            rows = [[self._fmt(data.item())]]
        elif data.ndim == 1:
            if self._is_str_dtype(data.dtype):
                rows = [[self._fmt(v)] for v in data]
            else:
                rows = [[v] for v in data]
        elif data.ndim >= 2:
            if self._is_str_dtype(data.dtype):
                rows = [[self._fmt(v) for v in row] for row in data]
            else:
                rows = data.tolist()

        self._sheet.set_sheet_data(rows, redraw=False)

        nrows = data.shape[0] if data.ndim else 1
        ncols = data.shape[1] if data.ndim >= 2 else 1
        self._sheet.row_index(list(range(self._window_offsets[0], self._window_offsets[0] + nrows)))
        self._sheet.headers(list(range(self._window_offsets[1], self._window_offsets[1] + ncols)))
        self._sheet.reset_undos()
        self._refresh_highlight(data)

        shape_str = "null" if info["shape"] is None else "×".join(str(s) for s in info["shape"])
        self._info_bar.config(
            text=f" {info['path']}   shape: ({shape_str})   dtype: {info['dtype']}"
        )
        if notify_graph:
            self.event_generate("<<GraphViewChanged>>")

    def _is_str_dtype(self, dtype) -> bool:
        return np.issubdtype(dtype, np.str_) or h5py.check_string_dtype(dtype) is not None

    @staticmethod
    def _fmt(v):
        if isinstance(v, bytes):
            return v.decode("utf-8", errors="replace")
        return str(v)

    def set_highlight_kind(self, kind: str):
        if kind not in STATISTICS_HIGHLIGHT_KINDS:
            raise ValueError(f"Unsupported table highlight kind: {kind}")
        self._highlight_kind = kind
        self._refresh_current_highlight()

    def clear_highlight(self):
        self._highlight_kind = None
        self._clear_sheet_highlight()

    def _refresh_current_highlight(self):
        if (
            self._hdf is None
            or not self._hdf.is_open
            or self._current_ds_path is None
            or self._current_info is None
            or self._current_info.get("is_null")
        ):
            self._clear_sheet_highlight()
            return
        data = self._read_window()
        if self._dirty:
            try:
                data = self._data_with_current_sheet_values(data)
            except (ValueError, TypeError, OverflowError):
                self._clear_sheet_highlight()
                return
        self._refresh_highlight(data)

    def _data_with_current_sheet_values(self, data: np.ndarray) -> np.ndarray:
        sheet_rows = self._sheet.get_sheet_data()
        if not sheet_rows:
            return data

        display_data = np.array(data, copy=True)
        if display_data.ndim == 0:
            value = sheet_rows[0][0] if sheet_rows[0] else 0
            display_data[()] = self._highlight_value(value, display_data.dtype)
        elif display_data.ndim == 1:
            for row_index, row in enumerate(sheet_rows[: display_data.shape[0]]):
                if row:
                    display_data[row_index] = self._highlight_value(row[0], display_data.dtype)
        else:
            for row_index, row in enumerate(sheet_rows[: display_data.shape[0]]):
                for column_index, value in enumerate(row[: display_data.shape[1]]):
                    display_data[row_index, column_index] = self._highlight_value(
                        value, display_data.dtype
                    )
        return display_data

    def _highlight_value(self, value, dtype):
        if isinstance(value, (str, bytes)) or value is None:
            return self._to_native(value, dtype)
        return value

    def _clear_sheet_highlight(self, redraw: bool = True):
        self._sheet.dehighlight_all(
            cells=True,
            rows=False,
            columns=False,
            header=False,
            index=False,
            redraw=redraw,
        )

    def _refresh_highlight(self, data: np.ndarray):
        self._clear_sheet_highlight()
        if self._highlight_kind is None:
            return
        cells = table_cells_for_statistics(data, self._highlight_kind)
        if cells:
            self._sheet.highlight_cells(
                cells=cells,
                bg=HIGHLIGHT_BACKGROUND,
                fg=HIGHLIGHT_FOREGROUND,
            )

    def _clear_dim_controls(self):
        for child in self._dims_frame.winfo_children():
            child.destroy()
        self._dim_label_refs = []

    def _window_selection(self):
        row, column = self._window_offsets
        return slice(row, row + TABLE_WINDOW_ROWS), slice(column, column + TABLE_WINDOW_COLUMNS)

    def _read_window(self):
        rows, columns = self._window_selection()
        return self._hdf.extract_2d_slice(
            self._current_ds_path, self.page_indices, rows=rows, columns=columns
        )

    def _table_shape(self):
        info = self._current_info
        if not info or info.get("is_null"):
            return (0, 0)
        shape = info["shape"]
        if any(size == 0 for size in shape):
            return (0, 0)
        return (shape[0] if shape else 1, shape[1] if len(shape) > 1 else 1)

    def _load_scroll_buffer(self, offsets):
        if not self._try_sync_to_cache():
            return False
        old_offsets = self._window_offsets
        selected = self._sheet.get_currently_selected()
        boxes = self._sheet.get_all_selection_boxes_with_types()
        self._window_offsets = list(offsets)
        try:
            self._reload_current_slice(notify_graph=False)
        except Exception as exc:
            self._window_offsets = old_offsets
            messagebox.showerror("Read Dataset", str(exc), parent=self)
            return False
        self._sheet.deselect("all")
        nrows = len(self._sheet.MT.row_positions) - 1
        ncols = len(self._sheet.MT.col_positions) - 1
        dr, dc = (old_offsets[i] - offsets[i] for i in range(2))
        for (r1, c1, r2, c2), kind in boxes:
            r1, c1, r2, c2 = (
                max(0, r1 + dr),
                max(0, c1 + dc),
                min(nrows, r2 + dr),
                min(ncols, c2 + dc),
            )
            if r1 < r2 and c1 < c2:
                self._sheet.create_selection_box(r1, c1, r2, c2, type_=kind)
        if selected and 0 <= selected.row + dr < nrows and 0 <= selected.column + dc < ncols:
            self._sheet.set_currently_selected(selected.row + dr, selected.column + dc)
        self._update_status()
        return True

    def _set_window_start(self, axis, start):
        if not self._current_info:
            return
        size = self._current_info["shape"][axis]
        if start < 0 or start >= size:
            raise ValueError("Table position is outside the Dataset")
        if not self._try_sync_to_cache():
            return
        limit = (TABLE_WINDOW_ROWS, TABLE_WINDOW_COLUMNS)[axis]
        self._window_offsets[axis] = start // limit * limit
        self._reload_current_slice(notify_graph=False)
        self._update_status()

    def _build_dim_controls(self, shape: tuple):
        self._clear_dim_controls()

        ndim = len(shape)
        for dim_idx in range(2, ndim):
            dim_size = shape[dim_idx]

            sub = ttk.Frame(self._dims_frame)
            sub.pack(side="left", padx=6)

            ttk.Label(sub, text=f"Dim {dim_idx} (size {dim_size}):").pack(side="left")

            btn_prev = ttk.Button(
                sub, text="◀", width=3, command=lambda d=dim_idx: self._dim_step(d, -1)
            )
            btn_prev.pack(side="left", padx=1)

            sv = tk.StringVar(value=str(self._dim_indices[dim_idx - 2]) if dim_size else "—")
            lbl = ttk.Label(
                sub, textvariable=sv, width=5, anchor="center", font=("TkDefaultFont", 10, "bold")
            )
            lbl.pack(side="left", padx=2)

            btn_next = ttk.Button(
                sub, text="▶", width=3, command=lambda d=dim_idx: self._dim_step(d, 1)
            )
            btn_next.pack(side="left", padx=1)
            if any(size == 0 for size in shape[2:]):
                btn_prev.configure(state="disabled")
                btn_next.configure(state="disabled")

            self._dim_label_refs.append((sv, dim_idx))

    def _dim_step(self, dim_idx: int, delta: int):
        if not self._current_info:
            return
        if any(size == 0 for size in self._current_info["shape"][2:]):
            return
        arr_idx = dim_idx - 2
        max_val = self._current_info["shape"][dim_idx] - 1
        new_val = self._dim_indices[arr_idx] + delta
        if new_val < 0 or new_val > max_val:
            return
        if not self._try_sync_to_cache():
            return
        self._dim_indices[arr_idx] = new_val
        self._refresh_dim_labels()
        self._reload_current_slice()

    def _refresh_dim_labels(self):
        for sv, dim_idx in self._dim_label_refs:
            arr_idx = dim_idx - 2
            sv.set(str(self._dim_indices[arr_idx]))

    def _reload_current_slice(self, *, notify_graph: bool = True):
        if not self._current_ds_path or not self._current_info:
            return
        self.sync_to_cache()
        self._modifications_enabled = False
        try:
            data = self._read_window()
            self._display_data(data, self._current_info, notify_graph=notify_graph)
        finally:
            self._apply_editing_state()

    def _on_sheet_modified(self, event=None):
        if not self._modifications_enabled:
            return
        columns = (event or {}).get("deleted", {}).get("columns", {})
        rows_deleted = (event or {}).get("deleted", {}).get("rows", {})
        added = (event or {}).get("added", {})
        rows_added = added.get("rows", {}).get("table", {})
        columns_added = added.get("columns", {}).get("table", {})
        if columns or rows_deleted or rows_added or columns_added:
            if columns:
                self._hdf.delete_columns(
                    self._current_ds_path, [c + self._window_offsets[1] for c in columns]
                )
            if rows_deleted:
                self._hdf.delete_entries(
                    self._current_ds_path, 0, [r + self._window_offsets[0] for r in rows_deleted]
                )
            if rows_added:
                self._hdf.insert_entries(
                    self._current_ds_path, 0, [r + self._window_offsets[0] for r in rows_added]
                )
            if columns_added:
                self._hdf.insert_entries(
                    self._current_ds_path, 1, [c + self._window_offsets[1] for c in columns_added]
                )
            self._current_info = self._hdf.get_dataset_info(self._current_ds_path)
            self._dirty = True
            self._sync_to_cache()
            for axis, limit in enumerate((TABLE_WINDOW_ROWS, TABLE_WINDOW_COLUMNS)):
                shape = self._current_info["shape"]
                if axis < len(shape):
                    self._window_offsets[axis] = min(
                        self._window_offsets[axis], max(0, (shape[axis] - 1) // limit * limit)
                    )
            self._modifications_enabled = False
            try:
                data = self._read_window()
                self._display_data(data, self._current_info)
                # A structural edit affects every page; the sheet's page-only
                # undo records cannot restore that Dataset operation safely.
                self._sheet.reset_undos()
            finally:
                self._modifications_enabled = not self._editing_blocked
            if self._on_structure_modified:
                self._on_structure_modified(self._current_ds_path)
        self._dirty = True
        self._update_status()
        if self._highlight_kind is not None:
            self._refresh_current_highlight()
        if self._on_data_modified and self._current_ds_path:
            self._on_data_modified(self._current_ds_path)
        self.event_generate("<<GraphViewChanged>>")

    def _prepare_column_deletion(self, event=None):
        if not self._modifications_enabled or not self._current_ds_path:
            raise RuntimeError("Dataset editing is disabled")
        try:
            self.sync_to_cache()
            self._hdf.validate_column_deletion(self._current_ds_path)
        except Exception as exc:
            messagebox.showerror("Delete Columns", str(exc), parent=self)
            # tksheet cancels its operation when a begin binding raises.
            raise

    def _prepare_insertion(self, axis: int):
        self._prepare_structure_edit(axis)

    def _prepare_structure_edit(self, axis: int):
        if not self._modifications_enabled or not self._current_ds_path:
            raise RuntimeError("Dataset editing is disabled")
        try:
            self.sync_to_cache()
            self._hdf.validate_structure_edit(self._current_ds_path, axis)
        except Exception as exc:
            messagebox.showerror("Edit Dataset Structure", str(exc), parent=self)
            raise

    def set_editing_blocked(self, blocked: bool):
        if bool(blocked) != self._editing_blocked:
            self._editing_blocked = bool(blocked)
            self._apply_editing_state()

    def _apply_editing_state(self):
        info = getattr(self, "_current_info", None) or {}
        editable = (
            bool(self._current_ds_path)
            and not info.get("is_null")
            and all(size > 0 for size in (info.get("shape") or ())[2:])
        )
        if self._editing_blocked or not editable:
            self._modifications_enabled = False
            self._sheet.disable_bindings(*EDITING_BLOCK_BINDINGS)
        else:
            self._sheet.enable_bindings("all")
            self._modifications_enabled = True

    def sync_to_cache(self):
        self._sheet.close_text_editor(set_data=True)
        self._sync_to_cache()

    def discard_pending_edits(self):
        self._dirty = False

    def _try_sync_to_cache(self) -> bool:
        try:
            self.sync_to_cache()
        except (ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror("Invalid Cell Value", str(exc), parent=self)
            return False
        return True

    def navigate_to_index(self, ds_path: str, full_index: tuple[int, ...]) -> bool:
        if self._hdf is None or not self._hdf.is_open:
            return False
        normalized_path = ds_path.strip("/")
        if self._current_ds_path != normalized_path:
            self.show_dataset(normalized_path)
        if self._current_ds_path != normalized_path or self._current_info is None:
            return False

        index = tuple(int(value) for value in full_index)
        info = self._current_info
        if info.get("is_null"):
            return False
        if len(index) != info["ndim"] or any(
            value < 0 or value >= size for value, size in zip(index, info["shape"])
        ):
            return False

        location = map_full_index_to_table(index)
        if not self._try_sync_to_cache():
            return False
        self._window_offsets = [
            (location.row or 0) // TABLE_WINDOW_ROWS * TABLE_WINDOW_ROWS,
            (location.column or 0) // TABLE_WINDOW_COLUMNS * TABLE_WINDOW_COLUMNS,
        ]
        if info["ndim"] >= 3:
            self._dim_indices = list(location.page_indices)
            self._build_dim_controls(info["shape"])
        self._reload_current_slice()
        self._update_status()

        if location.row is not None and location.column is not None:
            row = location.row - self._window_offsets[0]
            column = location.column - self._window_offsets[1]
            self._sheet.select_cell(row, column)
            self._sheet.see(row, column)
        return True

    def _sync_to_cache(self):
        if not self._current_ds_path or not self._hdf or not self._dirty:
            return
        if not self._hdf.is_open:
            return
        sheet_data = self._sheet.get_sheet_data()
        if not sheet_data:
            return

        info = self._current_info
        ndim = info["ndim"]
        full_data = self._hdf.read_data(info["path"])

        if ndim <= 2:
            rows, columns = self._window_selection()
            target = (
                full_data[rows, columns] if ndim == 2 else full_data[rows] if ndim else full_data
            )
        else:
            idx = list(self._window_selection())
            for d in range(2, ndim):
                idx.append(self._dim_indices[d - 2])
            target = full_data[tuple(idx)]

        # Validate the entire displayed page before changing any cached values.
        candidate = target.copy()
        self._paste_2d_into(candidate, sheet_data, candidate.shape)
        target[...] = candidate
        self._hdf.mark_dirty(info["path"])

        self._dirty = False

    def _paste_2d_into(self, target: np.ndarray, sheet_rows: list, target_shape: tuple):
        if target.ndim == 0:
            target[()] = self._cell_to_native(sheet_rows[0][0], target[()], target.dtype)
        elif target.ndim >= 2:
            nrows = min(len(sheet_rows), target_shape[0])
            for r in range(nrows):
                row = sheet_rows[r]
                ncols = min(len(row), target_shape[1])
                for c in range(ncols):
                    val = self._cell_to_native(row[c], target[r, c], target.dtype)
                    target[r, c] = val
        elif target.ndim == 1:
            n = min(len(sheet_rows), target_shape[0])
            for r in range(n):
                row = sheet_rows[r]
                val = self._cell_to_native(row[0] if row else 0, target[r], target.dtype)
                target[r] = val

    def _cell_to_native(self, value, original, dtype):
        # Display may replace invalid UTF-8 bytes. An untouched display string
        # must retain its original bytes rather than saving that replacement.
        if self._is_str_dtype(dtype) and value == self._fmt(original):
            return original
        return self._to_native(value, dtype)

    def _to_native(self, val, dtype):
        if np.issubdtype(dtype, np.bool_):
            if isinstance(val, str):
                text = val.strip().casefold()
                if text in ("true", "1"):
                    return True
                if text in ("false", "0", ""):
                    return False
            elif val is None or val == 0 or val == 1:
                return bool(val)
            raise ValueError("Boolean cells accept True, False, 1, or 0")
        string_info = h5py.check_string_dtype(dtype)
        if string_info is not None and dtype.kind == "O":
            if val is None:
                return b""
            encoded = val if isinstance(val, bytes) else str(val).encode(string_info.encoding)
            encoded.decode(string_info.encoding)
            if b"\x00" in encoded:
                raise ValueError("Variable-length HDF strings cannot contain NUL characters")
            return encoded
        if np.issubdtype(dtype, np.bytes_):
            encoded = val if isinstance(val, bytes) else str(val).encode("utf-8")
            if len(encoded) > dtype.itemsize:
                raise ValueError(
                    f"String exceeds the Dataset's {dtype.itemsize}-byte cell capacity"
                )
            return encoded
        if np.issubdtype(dtype, np.str_):
            text = str(val)
            if len(text) > dtype.itemsize // 4:
                raise ValueError("String exceeds the Dataset's cell capacity")
            return text
        if val is None or (isinstance(val, str) and not val.strip()):
            return 0
        if dtype.kind in "iu":
            value = int(val)
            if not isinstance(val, str) and val != value:
                raise ValueError("Integer cells require a whole number")
            bounds = np.iinfo(dtype)
            if not bounds.min <= value <= bounds.max:
                raise ValueError(f"Value {value} is outside the range of {dtype}")
            return value
        if dtype.kind in "fc":
            try:
                with np.errstate(over="raise", invalid="raise"):
                    value = dtype.type(val)
            except FloatingPointError as exc:
                raise ValueError(f"Value is outside the range of {dtype}") from exc
            if isinstance(val, str) and np.isinf(value) and "inf" not in val.casefold():
                raise ValueError(f"Value is outside the range of {dtype}")
            return value
        raise ValueError(f"Editing cells with dtype {dtype} is unsupported")

    def _update_status(self):
        if not self._current_info:
            return
        info = self._current_info
        shape = info["shape"]
        status = f"  shape: {shape}"
        if self._dim_indices:
            status += f"  |  slice: {self._dim_indices}"
        if self._dirty:
            status += "  [modified]"
            self._status_bar.config(text=status, foreground="red")
        else:
            self._status_bar.config(text=status, foreground="")

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def current_dataset(self) -> str | None:
        return self._current_ds_path

    @property
    def current_info(self) -> dict | None:
        return self._current_info

    @property
    def page_indices(self) -> tuple[int, ...]:
        return tuple(self._dim_indices)
