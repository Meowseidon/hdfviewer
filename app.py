import os
import threading
from dataclasses import dataclass
from math import prod
from pathlib import Path
from queue import Empty, Queue

import tkinterdnd2
from tkinterdnd2 import TkinterDnD

import clipboard_transport
import system_clipboard
import theme
from association_window import AssociationWindow
from dataset_statistics import StatisticsCancelled, compute_statistics, validate_statistics_dtype
from edit_state import EditState
from find_window import FindWindow
from handoff_info import HandoffCancelled, summary_rows
from hdf_clipboard import ClipboardDataset, ClipboardObject
from hdf_io import HdfManager
from i18n import error_text, get_language, msg, set_language, subscribe
from localized_ui import TitleMixin, filedialog, messagebox, simpledialog, tk, ttk
from menu_bar import MenuBar
from repair_window import RepairWindow
from search import (
    MAX_SEARCH_RESULTS,
    NAME_SEARCH,
    RESULT_BATCH_SIZE,
    DatasetMeta,
    SearchResult,
    SearchSummary,
    iter_name_matches,
    load_dataset_metadata,
    scan_datasets,
)
from statistics_window import StatisticsWindow
from table_panel import TablePanel
from tree_panel import TreePanel


@dataclass
class _SearchJob:
    generation: int
    file_generation: int
    file_path: str
    mode: str
    query: str
    objects: tuple[dict[str, object], ...]
    datasets: tuple[DatasetMeta, ...] | None
    dirty_data: dict[str, object]
    cancel_event: threading.Event
    deleted_paths: frozenset[str] = frozenset()
    staged_datasets: tuple[DatasetMeta, ...] = ()
    stored_paths: dict[str, str] | None = None


@dataclass
class _StatisticsJob:
    generation: int
    file_generation: int
    dataset_path: str
    scope: str
    page_indices: tuple[int, ...]
    data: object
    cancel_event: threading.Event


@dataclass
class _HandoffJob:
    file_generation: int
    file_path: str
    cancel_event: threading.Event


COPY_CONFIRM_BYTES = 128 * 1024 * 1024


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return (
                msg("{0:.0f} {1}", value, msg(unit))
                if unit == "bytes"
                else msg("{0:.1f} {1}", value, unit)
            )
        value /= 1024
    return msg("{0} bytes", size)


class ViewerRoot(TitleMixin, TkinterDnD.Tk):
    pass


class App:
    def __init__(self):
        self.root = ViewerRoot()
        theme.init(self.root)
        self.root.title(msg("HDF Viewer/Editor"))
        self.root.geometry("1200x750")
        self.root.minsize(800, 500)
        try:
            clipboard_text = system_clipboard.get_payload(self.root)
            clipboard_transport.cleanup_spool(clipboard_transport.token_path(clipboard_text))
        except Exception:
            pass

        self.hdf = HdfManager()
        self.state = EditState()

        self._current_ds_path: str | None = None
        self._clipboard: ClipboardObject | None = None
        self._clipboard_token: str | None = None
        self._local_clipboard_only = False
        self._file_generation = 0
        self._closing = False
        self._find_window: FindWindow | None = None
        self._statistics_window: StatisticsWindow | None = None
        self._graph_window = None
        self._search_queue = Queue()
        self._search_generation = 0
        self._search_active: _SearchJob | None = None
        self._search_pending: _SearchJob | None = None
        self._search_thread: threading.Thread | None = None
        self._statistics_queue = Queue()
        self._statistics_generation = 0
        self._statistics_active: _StatisticsJob | None = None
        self._statistics_thread: threading.Thread | None = None
        self._summary_queue = Queue()
        self._summary_active: _HandoffJob | None = None
        self._summary_thread: threading.Thread | None = None
        self._background_editing_blocked = False
        self._background_poll_id = None
        self._save_active = False
        self._save_queue = Queue()
        self._save_progress = None
        self._save_thread = None
        self._build_menu()
        subscribe(self._language_changed)
        theme.subscribe_theme(self._theme_changed)
        self._build_main_area()
        self._show_initial_summary()
        self._update_statistics_menu_state()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Control-s>", lambda e: self._save())
        self.root.bind("<Control-S>", lambda e: self._save_as())
        self.root.bind("<Control-o>", lambda e: self._open_file())
        self.root.bind("<Control-O>", lambda e: self._open_file())

        self.root.drop_target_register(tkinterdnd2.DND_FILES)
        self.root.dnd_bind("<<Drop>>", self._on_file_drop)

    def _build_menu(self):
        menubar = self._menubar = MenuBar(self.root)
        menubar.pack(fill="x", side="top")
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label=msg("Open"), accelerator="Ctrl+O", command=self._open_file)
        file_menu.add_command(label=msg("Save"), accelerator="Ctrl+S", command=self._save)
        file_menu.add_command(
            label=msg("Save As..."), accelerator="Ctrl+Shift+S", command=self._save_as
        )
        file_menu.add_command(label=msg("Save and Rebuild"), command=self._save_rebuilt)
        file_menu.add_command(label=msg("Save As and Rebuild..."), command=self._save_as_rebuilt)
        self._file_menu = file_menu
        file_menu.add_separator()
        file_menu.add_command(label=msg("Repair / Rebuild HDF..."), command=self._show_repair)
        file_menu.add_command(
            label=msg(".hdf Default Application..."), command=self._show_association
        )
        file_menu.add_separator()
        file_menu.add_command(label=msg("Exit"), accelerator="Alt+F4", command=self._on_close)
        menubar.add_cascade(label=msg("File"), menu=file_menu, underline=0)

        search_menu = tk.Menu(menubar, tearoff=False)
        search_menu.add_command(label=msg("Find..."), command=self._show_find)
        menubar.add_cascade(label=msg("Search"), menu=search_menu, underline=0)

        self._statistics_menu = tk.Menu(menubar, tearoff=False)
        self._statistics_menu.add_command(
            label=msg("Current Page"), command=lambda: self._start_statistics("Current Page")
        )
        self._current_page_menu_index = self._statistics_menu.index("end")
        self._statistics_menu.add_command(
            label=msg("Entire Dataset"),
            command=lambda: self._start_statistics("Entire Dataset"),
        )
        self._entire_dataset_menu_index = self._statistics_menu.index("end")
        self._statistics_menu.add_separator()
        self._statistics_menu.add_command(label=msg("Graph..."), command=self._show_graph)
        self._graph_menu_index = self._statistics_menu.index("end")
        menubar.add_cascade(label=msg("Statistics"), menu=self._statistics_menu, underline=1)

        language_menu = tk.Menu(menubar, tearoff=False)
        self._language_var = tk.StringVar(self.root, value=get_language())
        for label, language in (("简体中文", "zh_CN"), ("English", "en")):
            language_menu.add_radiobutton(
                label=label,
                variable=self._language_var,
                value=language,
                command=lambda code=language: self._change_language(code),
            )
        menubar.add_cascade(label=msg("Language"), menu=language_menu, underline=0)

        appearance_menu = tk.Menu(menubar, tearoff=False)
        self._theme_var = tk.StringVar(self.root, value=theme.get_mode())
        for label, mode in (
            ("Follow System", "system"),
            ("Light", "light"),
            ("Dark", "dark"),
        ):
            appearance_menu.add_radiobutton(
                label=label,
                variable=self._theme_var,
                value=mode,
                command=lambda value=mode: self._change_theme(value),
            )
        menubar.add_cascade(label=msg("Appearance"), menu=appearance_menu, underline=0)

    def _change_language(self, language):
        try:
            set_language(language, persist=True)
        except OSError as exc:
            set_language(language)
            messagebox.showerror(
                msg("Language"),
                msg(
                    "Language changed, but the preference could not be saved:\n{0}", error_text(exc)
                ),
                parent=self.root,
            )

    def _language_changed(self):
        if self.root.winfo_exists():
            self._language_var.set(get_language())
            self._menubar._refresh()

    def _change_theme(self, mode):
        try:
            theme.set_mode(mode, persist=True)
        except OSError as exc:
            theme.set_mode(mode)
            messagebox.showerror(
                msg("Appearance"),
                msg(
                    "Appearance changed, but the preference could not be saved:\n{0}",
                    error_text(exc),
                ),
                parent=self.root,
            )

    def _theme_changed(self):
        if self.root.winfo_exists() and hasattr(self, "_theme_var"):
            self._theme_var.set(theme.get_mode())
            self._menubar._refresh()

    def _show_association(self):
        try:
            AssociationWindow(self.root)
        except OSError as error:
            messagebox.showerror(
                msg(".hdf Default Application"), error_text(error), parent=self.root
            )

    def _build_main_area(self):
        main_pw = ttk.PanedWindow(self.root, orient="horizontal")
        main_pw.pack(fill="both", expand=True)

        left_frame = ttk.Frame(main_pw, width=300)
        left_label = ttk.Label(left_frame, text=msg("HDF Structure"), anchor="w", padding=(6, 2))
        left_label.pack(fill="x")
        self.tree_panel = TreePanel(
            left_frame,
            on_dataset_select=self._on_dataset_selected,
            on_delete=self._delete_object,
            on_copy=self._copy_object,
            on_paste=self._paste_object,
            on_new_group=self._new_group,
            on_rename=self._rename_object,
            can_paste=self._has_clipboard,
            on_group_select=self._on_group_selected,
            on_blank_double_click=self._show_handoff_summary,
            on_copy_path=self._copy_relative_path,
        )
        self.tree_panel.pack(fill="both", expand=True)
        main_pw.add(left_frame, weight=1)

        right_frame = ttk.Frame(main_pw)
        self.table_panel = TablePanel(
            right_frame,
            on_data_modified=self._on_data_modified,
            on_structure_modified=self._on_structure_modified,
            on_summary_activate=self._on_summary_activate,
        )
        self.table_panel.pack(fill="both", expand=True)
        self.table_panel.bind("<<GraphViewChanged>>", lambda _: self._graph_source_changed())
        main_pw.add(right_frame, weight=3)

        status_bar = ttk.Frame(self.root, relief="sunken")
        status_bar.pack(fill="x", side="bottom")
        self.status_label = ttk.Label(status_bar, anchor="w", padding=(4, 2), width=1)
        self.status_label.pack(fill="x", side="left", expand=True)
        self.save_progress = ttk.Progressbar(status_bar, mode="indeterminate", length=180)

    def _update_statistics_menu_state(self):
        if not hasattr(self, "_statistics_menu") or not hasattr(self, "table_panel"):
            return
        current_info = self.table_panel.current_info
        has_dataset = (
            self.hdf.is_open and current_info is not None and not current_info.get("is_null")
        )
        busy = self._has_background_task()
        self._statistics_menu.entryconfigure(
            self._current_page_menu_index,
            state="normal"
            if has_dataset
            and current_info["ndim"] >= 3
            and all(size > 0 for size in current_info["shape"][2:])
            and not busy
            else "disabled",
        )
        self._statistics_menu.entryconfigure(
            self._entire_dataset_menu_index,
            state="normal" if has_dataset and not busy else "disabled",
        )
        self._statistics_menu.entryconfigure(
            self._graph_menu_index,
            state="normal" if has_dataset and not busy else "disabled",
        )
        self._graph_source_changed()

    def _show_graph(self):
        try:
            from graph_window import GraphWindow

            if self._graph_window is None or not self._graph_window.window.winfo_exists():
                self._graph_window = GraphWindow(
                    self.root, self._graph_snapshot, self._graph_page_shape, self._graph_select_page
                )
            else:
                self._graph_window.window.deiconify()
                self._graph_window.window.lift()
                self._graph_window.refresh()
        except Exception as exc:
            messagebox.showerror(msg("Graph"), error_text(exc), parent=self.root)

    def _graph_source_changed(self):
        graph = getattr(self, "_graph_window", None)
        if graph is not None and graph.window.winfo_exists():
            graph.source_changed()

    def _graph_snapshot(self):
        if self._has_background_task():
            raise ValueError(msg("Wait for search or statistics to finish, then refresh."))
        info = self.table_panel.current_info
        path = self.table_panel.current_dataset
        if not self.hdf.is_open or not path or not info or info.get("is_null"):
            raise ValueError(msg("Select a numeric Dataset first."))
        return self._graph_snapshot_for(path, self.table_panel.page_indices)

    def _graph_page_shape(self, snapshot):
        if getattr(self, "_save_active", False):
            raise ValueError(msg("Saving is in progress; please wait."))
        if not self.hdf.is_open or snapshot[0] != self._file_generation:
            raise ValueError(msg("The graph's source file is no longer open. Refresh the graph."))
        info = self.hdf.get_dataset_info(snapshot[1])
        if info.get("is_null"):
            raise ValueError(msg("This Dataset has no slices."))
        return info["shape"][2:]

    def _graph_select_page(self, snapshot, page, follow):
        if self._has_background_task():
            raise ValueError(msg("Wait for search or statistics to finish, then change slices."))
        shape = self._graph_page_shape(snapshot)
        if len(page) != len(shape) or any(
            index < 0 or index >= size for index, size in zip(page, shape)
        ):
            raise ValueError(msg("Slice index is outside the Dataset."))
        if follow:
            if snapshot[1] != self.table_panel.current_dataset:
                raise ValueError(msg("The current Dataset changed. Refresh the graph first."))
            if not self.table_panel.set_page_indices(page):
                return None
            return self._graph_snapshot()
        return self._graph_snapshot_for(snapshot[1], page)

    def _graph_snapshot_for(self, path, page):
        info = self.hdf.get_dataset_info(path)
        from graph_rendering import MAX_GRAPH_CELLS, matrix_data

        if prod(info["shape"][:2]) > MAX_GRAPH_CELLS:
            raise ValueError(msg("Graph supports up to {0:,} cells per page.", MAX_GRAPH_CELLS))

        self.table_panel.sync_to_cache()
        data = self.hdf.extract_2d_slice(path, page)
        matrix_data(data)
        return (self._file_generation, path, page, data.copy(), Path(self.hdf.filepath).name)

    def _has_background_task(self) -> bool:
        return (
            getattr(self, "_save_active", False)
            or self._search_active is not None
            or self._search_pending is not None
            or self._statistics_active is not None
        )

    def _open_file(self, filepath: str | None = None):
        if getattr(self, "_save_active", False):
            return
        if self._check_dirty_before_action() == "cancel":
            return
        if filepath is None:
            filepath = filedialog.askopenfilename(
                title=msg("Open HDF File"),
                filetypes=[(msg("HDF5 files"), "*.hdf *.h5 *.hdf5"), (msg("All files"), "*.*")],
            )
        if not filepath:
            return
        self._cancel_background_tasks()
        self._file_generation += 1
        try:
            self.hdf.open(filepath)
            self.state.open(filepath)
            self._current_ds_path = None
            self.table_panel.load_hdf(self.hdf)
            self.tree_panel.load_hdf(self.hdf)
            self._show_initial_summary()
            self._update_statistics_menu_state()
            if self._find_window is not None:
                self._find_window.clear_results(msg("File changed; run a new search."))
            if self._statistics_window is not None:
                self._statistics_window.show_stale()
            self._update_title()
            self.status_label.config(text=msg("Opened: {0}", filepath))
        except Exception as e:
            messagebox.showerror(msg("Error"), msg("Failed to open file:\n{0}", e))
            self._show_initial_summary()

    def _on_dataset_selected(self, ds_path: str):
        if getattr(self, "_save_active", False):
            return
        previous_dataset = self.table_panel.current_dataset
        self.table_panel.show_dataset(ds_path)
        self._current_ds_path = self.table_panel.current_dataset
        self._mark_statistics_stale_if_dataset_changed(previous_dataset)
        self._update_statistics_menu_state()

    def _on_group_selected(self, group_path: str):
        if getattr(self, "_save_active", False):
            return
        if not self.table_panel.current_dataset:
            return
        previous_dataset = self.table_panel.current_dataset
        self.table_panel.clear()
        self._current_ds_path = None
        self._show_handoff_summary()
        self._mark_statistics_stale_if_dataset_changed(previous_dataset)
        self._update_statistics_menu_state()

    def _show_initial_summary(self):
        if not getattr(self.hdf, "is_open", False):
            return  # The table panel already shows its neutral placeholder.
        if not self.table_panel.current_dataset:
            self._show_handoff_summary()

    def _show_handoff_summary(self):
        if getattr(self, "_save_active", False):
            return
        filepath = self.hdf.filepath if self.hdf.is_open else None
        if not filepath:
            return
        cached, info = self.hdf.cached_handoff_info()
        if cached:
            self._display_handoff_summary(filepath, info)
            return
        self._display_handoff_summary(filepath, None, loading=True)
        if self._summary_active is not None:
            return
        job = _HandoffJob(self._file_generation, filepath, threading.Event())
        self._summary_active = job
        self._summary_thread = threading.Thread(
            target=self._run_handoff_worker,
            args=(job,),
            name="hdfviewer-summary",
            daemon=True,
        )
        try:
            self._summary_thread.start()
        except Exception as exc:
            self._summary_queue.put((job, "error", error_text(exc)))
        self._ensure_background_poll()

    def _display_handoff_summary(self, filepath, info, *, loading=False, error=None):
        file_name = Path(filepath).name if filepath else ""
        try:
            file_size = os.path.getsize(filepath) if filepath else None
        except OSError:
            file_size = None
        rows = summary_rows(info, file_name, file_size)
        if loading:
            rows[0] = (None, msg("Reading SN handoff summary..."))
        elif error is not None:
            rows[0] = (None, msg("Cannot read SN handoff summary: {0}", error))
        hint = msg("Double-click blank space in the HDF structure tree to show this summary again.")
        self.table_panel.show_handoff_summary(rows, hint)
        self._current_ds_path = None

    def _run_handoff_worker(self, job):
        try:
            info = self.hdf.read_handoff_info(cancel_event=job.cancel_event)
            event = (job, "complete", info)
        except HandoffCancelled:
            event = (job, "cancelled", None)
        except Exception as exc:
            event = (job, "error", error_text(exc))
        self._summary_queue.put(event)

    def _handle_handoff_event(self, event):
        job, kind, result = event
        if job is not self._summary_active:
            return
        self._summary_active = None
        self._summary_thread = None
        if (
            self._closing
            or job.cancel_event.is_set()
            or job.file_generation != self._file_generation
            or job.file_path != self.hdf.filepath
            or self.table_panel.current_dataset is not None
            or self._save_active
        ):
            return
        if kind == "cancelled":
            # A signature change during the scan invalidates the snapshot even
            # when no UI action cancelled it. Retry the current source instead
            # of mistaking a discarded result for missing SN metadata.
            self._show_handoff_summary()
        else:
            self._display_handoff_summary(
                job.file_path, result if kind == "complete" else None,
                error=result if kind == "error" else None,
            )

    def _cancel_handoff_summary(self):
        job = getattr(self, "_summary_active", None)
        if job is not None:
            job.cancel_event.set()
        self._summary_active = None
        self._summary_thread = None

    def _on_summary_activate(self, ds_path: str):
        """Open the Dataset a summary row points at, as a structure-tree click would."""
        if getattr(self, "_save_active", False) or not self.hdf.is_open:
            return
        if not self.tree_panel.select_path(ds_path, notify=False):
            self.status_label.config(text=msg("Cannot locate: {0}", ds_path))
            return
        self._on_dataset_selected(ds_path)
        self.status_label.config(text=msg("Located: {0}", ds_path))

    def _show_repair(self):
        if self._has_background_task():
            messagebox.showinfo(
                msg("Repair / Rebuild"),
                msg("Wait for search or statistics to finish first."),
                parent=self.root,
            )
            return
        if self._check_dirty_before_action() == "cancel":
            return
        source = self.hdf.filepath or ""
        self.table_panel.discard_pending_edits()
        self.table_panel.clear()
        self._cancel_background_tasks()
        self.hdf.close()
        self.state = EditState()
        self._current_ds_path = None
        self._file_generation += 1
        self.tree_panel.load_hdf(self.hdf)
        if self._find_window is not None:
            self._find_window.clear_results(msg("File closed for repair; run a new search."))
        if self._statistics_window is not None:
            self._statistics_window.show_stale()
        self._update_title()
        self._update_statistics_menu_state()
        self.status_label.config(text=msg("Choose a file to repair / rebuild."))
        RepairWindow(self.root, initial_source=source, on_open=self._open_file)

    def _on_data_modified(self, ds_path: str):
        self.state.mark_dirty(ds_path)
        self._update_title()

    def _on_structure_modified(self, ds_path: str):
        self.tree_panel.load_hdf(self.hdf)
        self.tree_panel.select_path(ds_path, notify=False)
        if self._find_window is not None:
            self._find_window.clear_results(msg("Structure changed; run a new search."))
        if self._statistics_window is not None:
            self._statistics_window.show_stale()
        self._update_statistics_menu_state()

    def _delete_object(self, path: str, object_type: str):
        if not self.hdf.is_open:
            return
        if self._has_background_task():
            messagebox.showinfo(
                msg("Delete"),
                msg("Wait for search or statistics to finish before deleting."),
                parent=self.root,
            )
            return
        path = path.strip("/")
        if not path or object_type not in ("group", "dataset"):
            return
        kind = msg("Group") if object_type == "group" else msg("Dataset")
        contents = (
            msg("\nAll Groups and Datasets inside it will also be deleted.")
            if kind == "Group"
            else ""
        )
        if not messagebox.askyesno(
            msg("Delete {0}", kind),
            msg(
                "Delete {0} '/{1}'?{2}\n\nThis change will be written to the file when you Save.",
                kind,
                path,
                contents,
            ),
            icon="warning",
            default=messagebox.NO,
            parent=self.root,
        ):
            return
        try:
            self.table_panel.sync_to_cache()
            current = self.table_panel.current_dataset
            if current == path or (current and current.startswith(path + "/")):
                self.table_panel.clear()
                self._current_ds_path = None
            self.hdf.delete_object(path)
            self.state.mark_dirty(path)
            self.tree_panel.load_hdf(self.hdf)
            current = self.table_panel.current_dataset
            if current:
                self.tree_panel.select_path(current, notify=False)
            if self._find_window is not None:
                self._find_window.clear_results(msg("Structure changed; run a new search."))
            if self._statistics_window is not None:
                self._statistics_window.show_stale()
            self._update_statistics_menu_state()
            self._update_title()
            self.status_label.config(text=msg("Deleted {0}: /{1} (unsaved)", kind, path))
        except Exception as exc:
            messagebox.showerror(msg("Delete Error"), error_text(exc), parent=self.root)

    def _copy_relative_path(self, path: str, object_type: str):
        if getattr(self, "_save_active", False):
            return
        relative = path.strip("/")
        if not relative:
            return
        if system_clipboard.set_text(relative, self.root):
            self.status_label.config(text=msg("Copied relative path: {0}", relative))
        else:
            self.status_label.config(text=msg("Could not copy the relative path to the clipboard."))

    def _copy_object(self, path: str, object_type: str):
        if getattr(self, "_save_active", False):
            return
        if not self.hdf.is_open or object_type not in ("group", "dataset") or not path:
            return
        try:
            self.table_panel.sync_to_cache()
        except (ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror(
                msg("Copy"),
                msg("Fix the invalid cell value before copying.\n\n{0}", exc),
                parent=self.root,
            )
            return
        try:
            size = self.hdf.estimate_object_size(path)
        except Exception as exc:
            messagebox.showerror(msg("Copy Error"), error_text(exc), parent=self.root)
            return
        if size >= COPY_CONFIRM_BYTES and not messagebox.askyesno(
            msg("Copy"),
            msg(
                "/{0} holds about {1} of data.\nCopying reads it into memory and writes a temporary copy so other windows can paste it. Continue?",
                path,
                _format_bytes(size),
            ),
            parent=self.root,
        ):
            return
        try:
            item = self.hdf.capture_object(path, dirty_paths=self.state.dirty_datasets)
        except Exception as exc:
            messagebox.showerror(msg("Copy Error"), error_text(exc), parent=self.root)
            return

        previous_spool = clipboard_transport.token_path(self._clipboard_token)
        try:
            token = clipboard_transport.publish(item)
            spool_path = clipboard_transport.token_path(token)
        except Exception as exc:
            self._clipboard = item
            self._clipboard_token = None
            self._local_clipboard_only = True
            self.status_label.config(
                text=msg("Copied /{0} for this window only; sharing failed: {1}", path, exc)
            )
            return
        if not system_clipboard.set_payload(token, self.root):
            if spool_path:
                try:
                    Path(spool_path).unlink(missing_ok=True)
                except OSError:
                    pass
            self._clipboard = item
            self._clipboard_token = None
            self._local_clipboard_only = True
            self.status_label.config(
                text=msg(
                    "Copied /{0} for this window only; the system clipboard is unavailable", path
                )
            )
            return
        self._clipboard = item
        self._clipboard_token = token
        self._local_clipboard_only = False
        if previous_spool and previous_spool != spool_path:
            try:
                Path(previous_spool).unlink(missing_ok=True)
            except OSError:
                pass
        self.status_label.config(
            text=msg("Copied /{0}; paste it into a Group in this or another window", path)
        )

    def _paste_object(self, path: str, object_type: str):
        if not self.hdf.is_open:
            messagebox.showinfo(
                msg("Paste"), msg("Open an HDF file before pasting."), parent=self.root
            )
            return
        if self._has_background_task():
            messagebox.showinfo(
                msg("Paste"),
                msg("Wait for search or statistics to finish before pasting."),
                parent=self.root,
            )
            return
        try:
            item = self._resolve_clipboard()
        except Exception as exc:
            messagebox.showerror(msg("Paste"), error_text(exc), parent=self.root)
            return
        if item is None:
            self.status_label.config(text=msg("Clipboard is empty; copy a Group or Dataset first"))
            return
        if object_type == "group":
            target = path
        elif object_type == "dataset":
            target = path.rsplit("/", 1)[0] if "/" in path else ""
        else:
            target = ""
        try:
            self.table_panel.sync_to_cache()
        except (ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror(
                msg("Paste"),
                msg("Fix the invalid cell value before pasting.\n\n{0}", exc),
                parent=self.root,
            )
            return
        try:
            new_path = self.hdf.paste_object(target, item)
        except Exception as exc:
            messagebox.showerror(msg("Paste Error"), error_text(exc), parent=self.root)
            return

        self.state.mark_dirty(new_path)
        previous_dataset = self.table_panel.current_dataset
        self.tree_panel.load_hdf(self.hdf)
        self.tree_panel.select_path(new_path, notify=False)
        if isinstance(item, ClipboardDataset):
            self.table_panel.show_dataset(new_path)
            self._current_ds_path = self.table_panel.current_dataset
            self._mark_statistics_stale_if_dataset_changed(previous_dataset)
        if self._find_window is not None:
            self._find_window.clear_results(msg("Structure changed; run a new search."))
        self._update_statistics_menu_state()
        self._update_title()
        self.status_label.config(text=msg("Pasted /{0} (unsaved)", new_path))

    def _read_clipboard_payload(self) -> str | None:
        try:
            return system_clipboard.get_payload(self.root) or None
        except Exception:
            return None

    def _has_clipboard(self) -> bool:
        if self._local_clipboard_only and self._clipboard is not None:
            return True
        text = self._read_clipboard_payload()
        if not clipboard_transport.is_token(text):
            return self._local_clipboard_only and self._clipboard is not None
        if self._clipboard is not None and text == self._clipboard_token:
            return True
        try:
            token = clipboard_transport.parse_token(text)
        except Exception:
            return False
        return token is not None and Path(token.path).is_file()

    def _resolve_clipboard(self) -> ClipboardObject | None:
        if self._local_clipboard_only and self._clipboard is not None:
            return self._clipboard
        text = self._read_clipboard_payload()
        if not clipboard_transport.is_token(text):
            # The system clipboard was emptied or replaced by another application.
            if self._local_clipboard_only and self._clipboard is not None:
                return self._clipboard
            self._clipboard = None
            self._clipboard_token = None
            return None
        if self._clipboard is not None and text == self._clipboard_token:
            return self._clipboard
        try:
            item = clipboard_transport.load(text)
        except Exception:
            self._clipboard = None
            self._clipboard_token = None
            raise
        self._clipboard = item
        self._clipboard_token = text
        self._local_clipboard_only = False
        return item

    def _new_group(self, path: str, object_type: str):
        if not self.hdf.is_open:
            return
        if self._has_background_task():
            messagebox.showinfo(
                msg("New Group"),
                msg("Wait for search or statistics to finish before adding a Group."),
                parent=self.root,
            )
            return
        if object_type == "group":
            parent = path
        elif object_type == "dataset":
            parent = path.rsplit("/", 1)[0] if "/" in path else ""
        else:
            parent = ""
        location = msg("/{0}", parent) if parent else "/"
        name = simpledialog.askstring(
            msg("New Group"),
            msg("Name for the new Group under {0}:", location),
            initialvalue="new_group",
            parent=self.root,
        )
        if name is None:
            return
        try:
            new_path = self.hdf.create_group(parent, name)
        except Exception as exc:
            messagebox.showerror(msg("New Group Error"), error_text(exc), parent=self.root)
            return
        self.state.mark_dirty(new_path)
        self.tree_panel.load_hdf(self.hdf)
        self.tree_panel.select_path(new_path, notify=False)
        if self._find_window is not None:
            self._find_window.clear_results(msg("Structure changed; run a new search."))
        self._update_statistics_menu_state()
        self._update_title()
        self.status_label.config(text=msg("Created Group /{0} (unsaved)", new_path))

    def _rename_object(self, path: str, object_type: str):
        if not self.hdf.is_open or object_type not in ("group", "dataset") or not path:
            return
        if self._has_background_task():
            messagebox.showinfo(
                msg("Rename"),
                msg("Wait for search or statistics to finish before renaming."),
                parent=self.root,
            )
            return
        name = simpledialog.askstring(
            msg("Rename"),
            msg("New name for /{0}:", path),
            initialvalue=path.rsplit("/", 1)[-1],
            parent=self.root,
        )
        if name is None:
            return
        try:
            self.table_panel.sync_to_cache()
        except (ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror(
                msg("Rename"),
                msg("Fix the invalid cell value before renaming.\n\n{0}", exc),
                parent=self.root,
            )
            return
        current = self.table_panel.current_dataset
        try:
            new_path = self.hdf.rename_object(path, name)
        except Exception as exc:
            messagebox.showerror(msg("Rename Error"), error_text(exc), parent=self.root)
            return
        if new_path == path:
            return
        self._rekey_dirty_state(path, new_path)
        self.state.mark_dirty(new_path)
        affected = bool(current) and (current == path or current.startswith(path + "/"))
        moved_current = new_path + current[len(path) :] if affected else current
        self.tree_panel.load_hdf(self.hdf)
        self.tree_panel.select_path(new_path, notify=False)
        if object_type == "dataset":
            self.table_panel.show_dataset(new_path)
            self._current_ds_path = self.table_panel.current_dataset
        elif affected:
            self.table_panel.show_dataset(moved_current)
            self._current_ds_path = self.table_panel.current_dataset
        if self._statistics_window is not None:
            self._statistics_window.show_stale()
        if self._find_window is not None:
            self._find_window.clear_results(msg("Structure changed; run a new search."))
        self._update_statistics_menu_state()
        self._update_title()
        self.status_label.config(text=msg("Renamed /{0} to /{1} (unsaved)", path, new_path))

    def _rekey_dirty_state(self, old: str, new: str):
        for dirty in sorted(self.state.dirty_datasets):
            if dirty == old or dirty.startswith(old + "/"):
                self.state.mark_clean(dirty)
                self.state.mark_dirty(new + dirty[len(old) :])

    def _on_file_drop(self, event):
        raw = event.data
        paths = self.root.tk.splitlist(raw)
        for p in paths:
            p = p.strip("{}").strip()
            if p:
                self._open_file(p)
                break

    def _on_search_result(self, result: SearchResult):
        if getattr(self, "_save_active", False):
            return
        if not self.hdf.is_open:
            return
        if not self.tree_panel.select_path(result.object_path, notify=False):
            self.status_label.config(text=msg("Cannot locate: {0}", result.location))
            return
        if result.object_type == "Dataset":
            previous_dataset = self.table_panel.current_dataset
            if self.table_panel.current_dataset != result.object_path:
                self.table_panel.show_dataset(result.object_path)
                self._mark_statistics_stale_if_dataset_changed(previous_dataset)
            if result.index is not None and not self.table_panel.navigate_to_index(
                result.object_path, result.index
            ):
                self.status_label.config(text=msg("Cannot locate cell: {0}", result.location))
                return
            self._current_ds_path = self.table_panel.current_dataset
            self._update_statistics_menu_state()
            self.status_label.config(text=msg("Located: {0}", result.location))
        else:
            self.status_label.config(text=msg("Located: {0}", result.location))

    def _show_find(self):
        if self._find_window is None or not self._find_window.window.winfo_exists():
            self._find_window = FindWindow(
                self.root,
                on_search=self._start_find_search,
                on_result=self._on_search_result,
                on_close=self._on_find_window_closed,
            )
        else:
            self._find_window.window.deiconify()
            self._find_window.window.lift()
            self._find_window.window.focus_set()

    def _on_find_window_closed(self):
        self._cancel_find_search()
        self._find_window = None

    def _start_find_search(self, query: str, mode: str):
        if getattr(self, "_save_active", False):
            if self._find_window is not None:
                self._find_window.show_error(msg("Saving is in progress; please wait."))
            return
        if self._find_window is None:
            return
        self._find_window.begin_search(query, mode)
        if not self.hdf.is_open:
            self._find_window.show_error(msg("No HDF file is open."))
            return
        if self._statistics_active is not None:
            self._find_window.show_error(msg("Statistics is still running; please wait."))
            return

        try:
            self.table_panel.sync_to_cache()
            staged_paths = getattr(self.hdf, "staged_dataset_paths", frozenset())
            has_renames = getattr(self.hdf, "has_staged_renames", False)
            if mode == NAME_SEARCH:
                objects = tuple(self.hdf.iter_objects())
                datasets = None
                staged_datasets = ()
                stored_paths = None
            else:
                objects = ()
                staged_datasets = (
                    tuple(
                        DatasetMeta.from_mapping(item)
                        for item in self.hdf.iter_dataset_metadata()
                        if item["path"] in staged_paths
                    )
                    if staged_paths
                    else ()
                )
                datasets = (
                    tuple(
                        DatasetMeta.from_mapping(item)
                        for item in self.hdf.iter_dataset_metadata()
                        if item["path"] not in staged_paths
                    )
                    if has_renames
                    else None
                )
                stored_paths = self.hdf.stored_dataset_paths if has_renames else None
            file_path = self.hdf.filepath
            if file_path is None:
                raise RuntimeError(msg("No HDF file is open"))
            dirty_data = {
                path: cached
                for path in set(self.state.dirty_datasets) | set(staged_paths)
                if (cached := self.hdf.get_cached_data(path)) is not None
            }
        except Exception as exc:
            self._find_window.show_error(msg("Failed to prepare search: {0}", exc))
            return

        self._search_generation += 1
        job = _SearchJob(
            generation=self._search_generation,
            file_generation=self._file_generation,
            file_path=file_path,
            mode=mode,
            query=query,
            objects=objects,
            datasets=datasets,
            dirty_data=dirty_data,
            cancel_event=threading.Event(),
            deleted_paths=getattr(self.hdf, "deleted_paths", frozenset()),
            staged_datasets=staged_datasets,
            stored_paths=stored_paths,
        )
        if self._search_active is not None:
            self._search_active.cancel_event.set()
            self._search_pending = job
            self._find_window.set_status(msg("Cancelling previous search..."))
            self._ensure_background_poll()
            return
        self._begin_search_job(job)

    def _begin_search_job(self, job: _SearchJob):
        if job.mode == NAME_SEARCH:
            self._run_name_search(job)
            return

        self._search_active = job
        self._set_background_editing_blocked(True)
        self._update_statistics_menu_state()
        self._search_thread = threading.Thread(
            target=self._run_search_worker,
            args=(job,),
            name="hdfviewer-search",
            daemon=True,
        )
        self._search_thread.start()
        self._ensure_background_poll()

    def _run_name_search(self, job: _SearchJob):
        total = 0
        shown = 0
        batch: list[SearchResult] = []
        for result in iter_name_matches(job.objects, job.query):
            total += 1
            if shown >= MAX_SEARCH_RESULTS:
                continue
            batch.append(result)
            shown += 1
            if len(batch) >= RESULT_BATCH_SIZE:
                if self._find_window is not None:
                    self._find_window.add_results(batch)
                batch = []
        if batch and self._find_window is not None:
            self._find_window.add_results(batch)
        if (
            self._find_window is not None
            and job.file_generation == self._file_generation
            and job.generation == self._search_generation
        ):
            self._find_window.finish(SearchSummary(total, shown, 0, 0, (), False))

    def _run_search_worker(self, job: _SearchJob):
        try:
            datasets = job.datasets
            if datasets is None:
                datasets = load_dataset_metadata(job.file_path)
            datasets = tuple(datasets) + job.staged_datasets
            datasets = tuple(
                item
                for item in datasets
                if not any(
                    item.path == deleted or item.path.startswith(deleted + "/")
                    for deleted in job.deleted_paths
                )
            )
            summary = scan_datasets(
                job.file_path,
                datasets,
                job.query,
                job.mode,
                dirty_data=job.dirty_data,
                stored_paths=job.stored_paths,
                cancel_event=job.cancel_event,
                on_progress=lambda path, processed, total: self._search_queue.put(
                    ("progress", job.generation, path, processed, total)
                ),
                on_results=lambda batch: self._search_queue.put(("results", job.generation, batch)),
                on_error=lambda path, error: self._search_queue.put(
                    ("error", job.generation, path, error)
                ),
            )
        except Exception as exc:
            summary = SearchSummary(0, 0, 0, 0, (msg("{0}: {1}", job.file_path, exc),), False)
        self._search_queue.put(("complete", job.generation, summary))

    def _handle_search_event(self, event):
        kind = event[0]
        generation = event[1]
        if kind == "complete":
            self._finish_search_job(generation, event[2])
            return

        job = self._search_active
        if job is None or job.generation != generation:
            return
        if (
            self._find_window is None
            or generation != self._search_generation
            or job.file_generation != self._file_generation
        ):
            return
        if kind == "progress":
            self._find_window.update_progress(event[2], event[3], event[4])
        elif kind == "results":
            self._find_window.add_results(event[2])
        elif kind == "error":
            self._find_window.set_status(
                msg("Searching... skipped {0}: {1}", event[2] or msg("a Dataset"), event[3])
            )

    def _finish_search_job(self, generation: int, summary: SearchSummary):
        job = self._search_active
        if job is None or job.generation != generation:
            return
        self._search_active = None
        self._search_thread = None
        is_current = (
            not self._closing
            and self._find_window is not None
            and generation == self._search_generation
            and job.file_generation == self._file_generation
        )
        if is_current:
            self._find_window.finish(summary)

        pending = self._search_pending
        self._search_pending = None
        if (
            pending is not None
            and not self._closing
            and self._find_window is not None
            and pending.file_generation == self._file_generation
        ):
            self._begin_search_job(pending)
        self._release_editing_after_background_task()
        self._update_statistics_menu_state()

    def _cancel_find_search(self):
        self._search_generation += 1
        self._search_pending = None
        if self._search_active is not None:
            self._search_active.cancel_event.set()
        else:
            self._release_editing_after_background_task()
        self._update_statistics_menu_state()

    def _get_statistics_window(self) -> StatisticsWindow:
        if self._statistics_window is None or not self._statistics_window.window.winfo_exists():
            self._statistics_window = StatisticsWindow(
                self.root,
                self._on_statistics_window_closed,
                on_highlight=self._on_statistics_highlight,
                on_clear_highlight=self.table_panel.clear_highlight,
            )
        else:
            self._statistics_window.window.deiconify()
            self._statistics_window.window.lift()
        return self._statistics_window

    def _on_statistics_highlight(self, kind: str):
        self.table_panel.set_highlight_kind(kind)

    def _mark_statistics_stale_if_dataset_changed(self, previous_dataset: str | None):
        if (
            previous_dataset != self.table_panel.current_dataset
            and self._statistics_window is not None
        ):
            self._statistics_window.show_stale()

    def _on_statistics_window_closed(self):
        self._statistics_generation += 1
        if self._statistics_active is not None:
            self._statistics_active.cancel_event.set()
        self._statistics_window = None

    def _start_statistics(self, scope: str):
        window = self._get_statistics_window()
        if not self.hdf.is_open or self.table_panel.current_dataset is None:
            window.show_error(msg("No Dataset is open."))
            return
        if self._has_background_task():
            window.show_error(msg("Another search or statistics task is still running."))
            return

        dataset_path = self.table_panel.current_dataset
        info = self.table_panel.current_info
        if info is None:
            window.show_error(msg("No Dataset is open."))
            return
        if scope == "Current Page" and info["ndim"] < 3:
            window.show_error(msg("Current Page is only available for ndim >= 3 datasets."))
            return
        if scope == "Current Page" and any(size == 0 for size in info["shape"][2:]):
            window.show_error(msg("This Dataset has no pages because a page dimension is empty."))
            return

        try:
            self.table_panel.sync_to_cache()
            page_indices = self.table_panel.page_indices
            validate_statistics_dtype(info["dtype_obj"])
            file_generation = self._file_generation
        except Exception as exc:
            window.show_error(msg("Cannot calculate statistics: {0}", exc))
            return

        self._statistics_generation += 1
        job = _StatisticsJob(
            generation=self._statistics_generation,
            file_generation=file_generation,
            dataset_path=dataset_path,
            scope=scope,
            page_indices=page_indices,
            data=None,
            cancel_event=threading.Event(),
        )
        self._statistics_active = job
        self._set_background_editing_blocked(True)
        window.show_running(dataset_path, scope, page_indices)
        self._statistics_thread = threading.Thread(
            target=self._run_statistics_worker,
            args=(job,),
            name="hdfviewer-statistics",
            daemon=True,
        )
        self._statistics_thread.start()
        self._update_statistics_menu_state()
        self._ensure_background_poll()

    def _run_statistics_worker(self, job: _StatisticsJob):
        try:
            if job.data is None:
                values = self.hdf.compute_statistics(
                    job.dataset_path,
                    page_indices=job.page_indices if job.scope == "Current Page" else None,
                    cancel_event=job.cancel_event,
                )
            else:
                values = compute_statistics(job.data, cancel_event=job.cancel_event)
        except StatisticsCancelled:
            self._statistics_queue.put(("cancelled", job.generation))
        except Exception as exc:
            self._statistics_queue.put(("error", job.generation, error_text(exc)))
        else:
            self._statistics_queue.put(("complete", job.generation, values))

    def _handle_statistics_event(self, event):
        kind, generation = event[0], event[1]
        job = self._statistics_active
        if job is None or job.generation != generation:
            return
        self._statistics_active = None
        self._statistics_thread = None
        is_current = (
            not self._closing
            and job.file_generation == self._file_generation
            and self.table_panel.current_dataset == job.dataset_path
        )
        if self._statistics_window is not None and is_current:
            if kind == "complete":
                self._statistics_window.show_result(
                    job.dataset_path,
                    job.scope,
                    job.page_indices,
                    event[2],
                )
            elif kind == "error":
                self._statistics_window.show_error(
                    msg("Cannot calculate statistics: {0}", event[2])
                )
            elif kind == "cancelled":
                self._statistics_window.show_error(msg("Statistics cancelled."))
        elif self._statistics_window is not None:
            self._statistics_window.show_stale()
        self._release_editing_after_background_task()
        self._update_statistics_menu_state()

    def _ensure_background_poll(self):
        if self._closing or self._background_poll_id is not None:
            return
        self._background_poll_id = self.root.after(50, self._poll_background_events)

    def _poll_background_events(self):
        self._background_poll_id = None
        if self._closing:
            return
        if getattr(self, "_save_active", False):
            self._poll_save_events()
        for _ in range(200):
            try:
                event = self._search_queue.get_nowait()
            except Empty:
                break
            self._handle_search_event(event)
        for _ in range(200):
            try:
                event = self._statistics_queue.get_nowait()
            except Empty:
                break
            self._handle_statistics_event(event)
        for _ in range(200):
            try:
                event = self._summary_queue.get_nowait()
            except Empty:
                break
            self._handle_handoff_event(event)

        if (
            self._has_background_task()
            or not self._search_queue.empty()
            or not self._statistics_queue.empty()
            or self._summary_active is not None
            or not self._summary_queue.empty()
        ):
            self._ensure_background_poll()

    def _release_editing_after_background_task(self):
        if not self._has_background_task():
            self._set_background_editing_blocked(False)

    def _set_background_editing_blocked(self, blocked: bool):
        blocked = bool(blocked)
        if getattr(self, "_background_editing_blocked", None) == blocked:
            return
        self._background_editing_blocked = blocked
        self.table_panel.set_editing_blocked(blocked)

    def _cancel_background_tasks(self):
        """Invalidate running work without waiting on the Tk event loop."""
        self._cancel_handoff_summary()
        self._search_generation += 1
        self._statistics_generation += 1

        for job in (self._search_active, self._search_pending, self._statistics_active):
            if job is not None:
                job.cancel_event.set()

        # The workers are daemon threads and may still be unwinding. Detach
        # their UI state immediately; generation checks discard late events.
        self._search_active = None
        self._search_pending = None
        self._search_thread = None
        self._statistics_active = None
        self._statistics_thread = None

        self._release_editing_after_background_task()

        if self._background_poll_id is not None:
            try:
                self.root.after_cancel(self._background_poll_id)
            except tk.TclError:
                pass
            self._background_poll_id = None

    def _save(self):
        if getattr(self, "_save_active", False):
            return
        if not self.hdf.is_open:
            return
        try:
            self.table_panel.sync_to_cache()
            if not self.state.any_dirty():
                self.status_label.config(text=msg("Nothing to save"))
                return
            dirty = self.state.dirty_datasets
            self._cancel_handoff_summary()
            self.hdf.save(datasets=dirty)
            self.state.mark_clean()
            self._update_title()
            self.status_label.config(text=msg("Saved"))
        except Exception as e:
            messagebox.showerror(msg("Save Error"), error_text(e))
        finally:
            self._show_initial_summary()

    def _save_as(self):
        if getattr(self, "_save_active", False):
            return
        if not self.hdf.is_open:
            return
        filepath = filedialog.asksaveasfilename(
            title=msg("Save HDF As"),
            defaultextension=".hdf",
            filetypes=[(msg("HDF5 files"), "*.hdf *.h5 *.hdf5"), (msg("All files"), "*.*")],
        )
        if not filepath:
            return
        try:
            self.table_panel.sync_to_cache()
            dirty = self.state.dirty_datasets
            self._cancel_handoff_summary()
            self.hdf.save(target_path=filepath, datasets=dirty)
            self.state.open(self.hdf.filepath)
            self.state.mark_clean()
            self._update_title()
            self.status_label.config(text=msg("Saved as: {0}", filepath))
        except Exception as e:
            messagebox.showerror(msg("Save Error"), error_text(e))
        finally:
            self._show_initial_summary()

    def _save_rebuilt(self):
        self._start_rebuilt_save()

    def _save_as_rebuilt(self):
        if not self.hdf.is_open or self._has_background_task():
            return
        filepath = filedialog.asksaveasfilename(
            parent=self.root,
            title=msg("Save As and Rebuild"),
            defaultextension=".hdf",
            filetypes=[(msg("HDF5 files"), "*.hdf *.h5 *.hdf5"), (msg("All files"), "*.*")],
        )
        if filepath:
            self._start_rebuilt_save(filepath)

    def _start_rebuilt_save(self, target_path=None):
        if not self.hdf.is_open:
            return
        if self._has_background_task():
            messagebox.showinfo(
                msg("Save and Rebuild"),
                msg("Wait for the current background task to finish first."),
                parent=self.root,
            )
            return
        try:
            self.table_panel.sync_to_cache()
        except Exception as exc:
            messagebox.showerror(msg("Save Error"), error_text(exc), parent=self.root)
            return
        self._cancel_handoff_summary()
        self._save_active = True
        self._save_progress = msg("Preparing to save and rebuild...")
        self._save_queue = Queue()
        self.table_panel.set_io_blocked(True)
        self.tree_panel.set_io_blocked(True)
        for index in range(5):  # Open, Save, Save As and the two rebuilding commands.
            self._file_menu.entryconfigure(index, state="disabled")
        self.save_progress.pack(side="right", padx=6, pady=3, before=self.status_label)
        self.save_progress.start(12)
        self.status_label.config(text=self._save_progress)
        self._update_statistics_menu_state()
        self._save_thread = threading.Thread(
            target=self._run_rebuilt_save,
            args=(target_path,),
            name="hdfviewer-save-rebuild",
            daemon=False,
        )
        try:
            self._save_thread.start()
        except Exception as exc:
            self._save_queue.put(("error", error_text(exc)))
        self._ensure_background_poll()

    def _run_rebuilt_save(self, target_path):
        try:
            result = self.hdf.save_rebuilt(
                target_path, on_progress=lambda text: setattr(self, "_save_progress", text)
            )
            self._save_queue.put(("complete", result))
        except Exception as exc:
            self._save_queue.put(("error", error_text(exc)))

    def _poll_save_events(self):
        if self._save_progress is not None:
            self.status_label.config(text=self._save_progress)
        try:
            kind, result = self._save_queue.get_nowait()
        except Empty:
            return
        self._save_active = False
        self._save_thread = None
        self.save_progress.stop()
        self.save_progress.pack_forget()
        self.table_panel.set_io_blocked(False)
        self.tree_panel.set_io_blocked(False)
        for index in range(5):
            self._file_menu.entryconfigure(index, state="normal")
        if kind == "complete":
            self.state.open(result["path"])
            self.state.mark_clean()
            self._file_generation += 1
            if self._find_window is not None:
                self._find_window.clear_results(msg("File changed; run a new search."))
            if self._statistics_window is not None:
                self._statistics_window.show_stale()
            self.status_label.config(
                text=msg(
                    "Saved and rebuilt: {0} ({1} → {2})",
                    result["path"],
                    _format_bytes(result["before_bytes"]),
                    _format_bytes(result["after_bytes"]),
                )
            )
        else:
            self.status_label.config(
                text=msg("Save and rebuild failed; unsaved edits are retained.")
            )
            messagebox.showerror(msg("Save Error"), result, parent=self.root)
        self._update_title()
        self._update_statistics_menu_state()
        self._show_initial_summary()

    def _on_close(self):
        if getattr(self, "_save_active", False):
            messagebox.showinfo(
                msg("Save and Rebuild"),
                msg("Saving is in progress; please wait."),
                parent=self.root,
            )
            return
        if self._check_dirty_before_action() == "cancel":
            return
        self._closing = True
        graph = getattr(self, "_graph_window", None)
        if graph is not None and graph.window.winfo_exists():
            graph.close()
        self._cancel_background_tasks()
        try:
            self.hdf.close()
        finally:
            self.root.destroy()

    def _check_dirty_before_action(self) -> str:
        if getattr(self, "_save_active", False):
            return "cancel"
        try:
            self.table_panel.sync_to_cache()
        except (ValueError, TypeError, OverflowError):
            # Invalid text remains editable. The user may still discard it;
            # choosing Save below retries validation and keeps the document open.
            pass
        if not self.state.any_dirty():
            return "proceed"
        result = messagebox.askyesnocancel(
            msg("Unsaved Changes"),
            msg(
                "'{0}' has unsaved changes.\nDo you want to save before closing?",
                self.state.file_basename,
            ),
        )
        if result is None:
            return "cancel"
        if result:
            try:
                self.table_panel.sync_to_cache()
                dirty = self.state.dirty_datasets
                self._cancel_handoff_summary()
                self.hdf.save(datasets=dirty)
                self.state.mark_clean()
            except Exception as e:
                messagebox.showerror(msg("Save Error"), error_text(e))
                self._show_initial_summary()
                return "cancel"
        return "proceed"

    def _update_title(self):
        base = self.state.file_basename
        if self.state.any_dirty():
            self.root.title(msg("HDF Viewer/Editor - {0} *", base))
        else:
            self.root.title(msg("HDF Viewer/Editor - {0}", base))

    def run(self):
        self.root.mainloop()
