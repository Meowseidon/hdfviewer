from __future__ import annotations

import io
import threading
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue
from tkinter import colorchooser, filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from graph_rendering import (
    PRESETS,
    Rule,
    matrix_data,
    original_index,
    parse_reference_lines,
    preset_rules,
    render_matrix,
)
from image_clipboard import copy_png
from page_controls import PageControls


class GraphToolbar(NavigationToolbar2Tk):
    toolitems = tuple(item for item in NavigationToolbar2Tk.toolitems if item[0] != "Save")


class GraphWindow:
    """One live graph window; Tk and Matplotlib stay on the UI thread."""

    def __init__(self, parent, get_snapshot, get_page_shape=None, select_page=None):
        self.get_snapshot = get_snapshot
        self.get_page_shape = get_page_shape
        self.select_page = select_page
        self.window = tk.Toplevel(parent)
        self.window.title("Dataset Graph")
        self.window.geometry("1250x830")
        self.window.minsize(1000, 650)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.snapshot = None
        self.rendered_snapshot = None
        self.rendered_transpose = False
        self.rules = []
        self._generation = 0
        self._refresh_id = None
        self._poll_id = None
        self._results = Queue()
        self._worker_running = False
        self._pending = None
        self._closed = False
        self._ready = False
        self.preset = tk.StringVar(value=PRESETS[1])
        self.scale = tk.StringVar(value="Log10")
        self.transpose = tk.BooleanVar(value=False)
        self.follow = tk.BooleanVar(value=True)
        self.shared = tk.BooleanVar(value=True)
        self.range_mode = tk.StringVar(value="Auto")
        self.minimum = tk.StringVar()
        self.maximum = tk.StringVar()
        self.reference_x = tk.StringVar()
        self.reference_y = tk.StringVar()
        top = ttk.Frame(self.window, padding=8)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        self.header = ttk.Label(top, anchor="w", justify="left", wraplength=480)
        self.header.grid(row=0, column=0, sticky="w")
        self.page_controls = PageControls(top, self._change_page, columns=2)
        self.page_controls.grid(row=0, column=1, sticky="w", padx=(16, 0))
        panes = ttk.PanedWindow(self.window, orient="horizontal")
        panes.pack(fill="both", expand=True)
        controls = ttk.Frame(panes, padding=8)
        panes.add(controls, weight=0)
        plot = ttk.Frame(panes)
        panes.add(plot, weight=1)
        ttk.Label(controls, text="Preset").pack(anchor="w")
        combo = ttk.Combobox(controls, textvariable=self.preset, values=PRESETS, state="readonly")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda _: self.load_preset())
        ttk.Checkbutton(
            controls, text="Transpose", variable=self.transpose, command=self.apply
        ).pack(anchor="w", pady=(8, 0))
        ttk.Checkbutton(
            controls, text="Follow current view", variable=self.follow, command=self._follow_changed
        ).pack(anchor="w")
        ttk.Label(controls, text="Rules · first match wins").pack(anchor="w", pady=(10, 4))
        self.rule_list = tk.Listbox(controls, height=6, width=34, exportselection=False)
        self.rule_list.pack(fill="x")
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        for text, command in (
            ("Add", self.add_rule),
            ("Edit", self.edit_rule),
            ("Delete", self.delete_rule),
            ("↑", lambda: self.move_rule(-1)),
            ("↓", lambda: self.move_rule(1)),
        ):
            ttk.Button(row, text=text, width=5, command=command).pack(side="left", padx=1)
        self.rule_list.bind("<Double-Button-1>", lambda _: self.edit_rule())
        ttk.Label(controls, text="Colour scale").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls, textvariable=self.scale, values=("Linear", "Log10"), state="readonly"
        ).pack(fill="x")
        ttk.Checkbutton(controls, text="Share |data| range", variable=self.shared).pack(anchor="w")
        ttk.Label(controls, text="Colour range").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls, textvariable=self.range_mode, values=("Auto", "Manual"), state="readonly"
        ).pack(fill="x")
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        for label, var in (("Min", self.minimum), ("Max", self.maximum)):
            ttk.Label(row, text=label).pack(side="left")
            ttk.Entry(row, textvariable=var, width=12).pack(side="left", padx=3)
        ttk.Label(
            controls,
            text="Manual limits persist across pages.\nLog10 requires positive mapped values.\nPurple = outside Log10 domain.\nGrey = NaN / Inf; light grey = unmatched.",
            justify="left",
        ).pack(anchor="w", pady=6)
        for text, command in (
            ("Reference lines...", self.edit_reference_lines),
            ("Apply settings", self.apply),
            ("Refresh data", self.refresh),
            ("Copy image", self.copy_image),
            ("Export image...", self.export),
        ):
            button = ttk.Button(controls, text=text, command=command)
            button.pack(fill="x", pady=3)
            if text == "Copy image":
                self.copy_button = button
            elif text == "Export image...":
                self.export_button = button
        self.figure = Figure(figsize=(7, 6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = GraphToolbar(self.canvas, plot, pack_toolbar=False)
        self.toolbar.pack(fill="x")
        # Use the explicit export action so its DPI and validation match Copy.
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.status = ttk.Label(self.window, padding=6, anchor="w")
        self.status.pack(fill="x")
        self.hover = ttk.Label(self.window, padding=(6, 0, 6, 6), anchor="w")
        self.hover.pack(fill="x")
        self.load_preset(render=False)
        self._set_ready(False)
        self.refresh()

    def _set_ready(self, ready):
        self._ready = ready
        if not ready and hasattr(self, "hover"):
            self.hover.configure(text="")
        for button in (self.copy_button, self.export_button):
            button.configure(state="normal" if ready else "disabled")

    def load_preset(self, render=True):
        self.rules, scale = preset_rules(self.preset.get())
        self.scale.set(scale)
        self.range_mode.set("Auto")
        self._update_rules()
        if render:
            self.apply()

    def _update_rules(self, select=0):
        self.rule_list.delete(0, "end")
        for rule in self.rules:
            self.rule_list.insert(
                "end",
                f"{'✓' if rule.enabled else '–'} {rule.label} → {rule.color}{' |data|' if rule.absolute and rule.mode == 'Colormap' else ''}",
            )
        if self.rules:
            self.rule_list.selection_set(max(0, min(select, len(self.rules) - 1)))

    def edit_reference_lines(self):
        dialog = tk.Toplevel(self.window)
        dialog.title("Reference lines")
        dialog.transient(self.window)
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text="Enter coordinates separated by commas; leave blank to clear.\n"
            "x draws vertical lines; y draws horizontal lines.\n"
            "Coordinates follow the displayed axes, including after transpose.",
            justify="left",
        ).grid(row=0, columnspan=2, sticky="w", pady=(0, 8))
        x = tk.StringVar(value=self.reference_x.get())
        y = tk.StringVar(value=self.reference_y.get())
        for row, label, variable in ((1, "x:", x), (2, "y:", y)):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(frame, textvariable=variable, width=42).grid(row=row, column=1, padx=8)

        def save():
            try:
                parse_reference_lines(x.get(), "x")
                parse_reference_lines(y.get(), "y")
            except ValueError as exc:
                messagebox.showerror("Reference lines", str(exc), parent=dialog)
                return
            self.reference_x.set(x.get())
            self.reference_y.set(y.get())
            self.apply()
            dialog.destroy()

        ttk.Button(frame, text="Apply", command=save).grid(row=3, column=1, sticky="e", pady=8)
        ttk.Button(frame, text="Cancel", command=dialog.destroy).grid(row=3, column=0)
        dialog.grab_set()

    def add_rule(self):
        self.edit_rule(new=True)

    def edit_rule(self, new=False):
        selected = self.rule_list.curselection()
        if not new and not selected:
            return
        index = len(self.rules) if new else selected[0]
        rule = Rule() if new else self.rules[index]
        dialog = tk.Toplevel(self.window)
        dialog.title("Graph rule")
        dialog.transient(self.window)
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        variables = {}
        fields = (
            ("operator", "Comparison", rule.operator, (">", ">=", "=", "!=", "<=", "<", "All")),
            ("threshold", "Threshold", str(rule.threshold), None),
            ("mode", "Colour mode", rule.mode, ("Solid", "Colormap")),
            (
                "color",
                "Colour / colormap",
                rule.color,
                ("Blues", "Reds", "viridis", "plasma", "coolwarm", "RdBu", "Greys", "#FFF0A6"),
            ),
        )
        for r, (key, label, value, choices) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=r, column=0, sticky="w", pady=4)
            var = tk.StringVar(value=value)
            variables[key] = var
            widget = (
                ttk.Combobox(frame, textvariable=var, values=choices, width=22)
                if choices
                else ttk.Entry(frame, textvariable=var)
            )
            widget.grid(row=r, column=1, sticky="ew", padx=8)

        def choose_color():
            color = colorchooser.askcolor(parent=dialog)[1]
            if color:
                variables["mode"].set("Solid")
                variables["color"].set(color)

        ttk.Button(frame, text="Choose solid colour...", command=choose_color).grid(row=4, column=1)
        absolute = tk.BooleanVar(value=rule.absolute)
        enabled = tk.BooleanVar(value=rule.enabled)
        ttk.Checkbutton(frame, text="Map abs(data) (colormap only)", variable=absolute).grid(
            row=5, columnspan=2, sticky="w", pady=5
        )
        ttk.Checkbutton(frame, text="Enabled", variable=enabled).grid(
            row=6, columnspan=2, sticky="w"
        )

        def save():
            try:
                updated = Rule(
                    **{k: v.get() for k, v in variables.items() if k != "threshold"},
                    threshold=float(variables["threshold"].get()),
                    absolute=absolute.get(),
                    enabled=True,
                )
                render_matrix(np.array([[0.0]]), [updated])
                updated = replace(updated, enabled=enabled.get())
            except Exception as exc:
                messagebox.showerror("Invalid rule", str(exc), parent=dialog)
                return
            if new:
                self.rules.append(updated)
            else:
                self.rules[index] = updated
            self._update_rules(index)
            dialog.destroy()

        ttk.Button(frame, text="Save rule", command=save).grid(row=7, column=1, pady=8)
        ttk.Button(frame, text="Cancel", command=dialog.destroy).grid(row=7, column=0)
        dialog.grab_set()

    def delete_rule(self):
        selected = self.rule_list.curselection()
        if selected:
            del self.rules[selected[0]]
            self._update_rules(selected[0])

    def move_rule(self, delta):
        selected = self.rule_list.curselection()
        if selected:
            old, new = selected[0], selected[0] + delta
            if 0 <= new < len(self.rules):
                self.rules[old], self.rules[new] = self.rules[new], self.rules[old]
                self._update_rules(new)

    def _follow_changed(self):
        if self.follow.get():
            self.refresh()
        else:
            if self._refresh_id:
                self.window.after_cancel(self._refresh_id)
                self._refresh_id = None
            self._update_header()
            if self.snapshot is not None and not self._ready:
                self.apply()

    def source_changed(self):
        if self._closed:
            return
        if not self.follow.get():
            self._update_page_controls()
            return
        self._generation += 1
        self._pending = None
        self._set_ready(False)
        self.status.configure(text="Current view changed; refreshing...")
        if self._refresh_id:
            self.window.after_cancel(self._refresh_id)
        self._refresh_id = self.window.after(180, self.refresh)

    def _update_header(self):
        if self.snapshot is not None:
            _, path, page, data, filename = self.snapshot
            self.header.configure(
                text=f"{filename}   /{path.strip('/')}\nSlice indices (zero-based): {page}    Shape: {data.shape or 'scalar'}    {'Live' if self.follow.get() else 'Frozen snapshot'}"
            )
        self._update_page_controls()

    def _update_page_controls(self):
        if self.snapshot is None or self.get_page_shape is None or self.select_page is None:
            self.page_controls.set_page((), ())
            return
        try:
            shape = self.get_page_shape(self.snapshot)
        except (ValueError, KeyError):
            self.page_controls.set_page(
                self.page_controls.shape, self.page_controls.page, enabled=False
            )
            return
        self.page_controls.set_page(shape, self.snapshot[2])

    def _change_page(self, page):
        if self.snapshot is None or self.select_page is None:
            return False
        try:
            snapshot = self.select_page(self.snapshot, page, self.follow.get())
            if snapshot is None:
                return False
            matrix_data(snapshot[3])
        except Exception as exc:
            self.status.configure(text=f"Cannot change slice: {exc}")
            return False
        if self._refresh_id:
            self.window.after_cancel(self._refresh_id)
            self._refresh_id = None
        self.snapshot = snapshot
        self._update_header()
        self.apply()
        return True

    def refresh(self):
        self._refresh_id = None
        try:
            self.snapshot = self.get_snapshot()
            matrix_data(self.snapshot[3])
        except Exception as exc:
            self.snapshot = None
            self._generation += 1
            self._pending = None
            self._set_ready(False)
            self.figure.clear()
            self.canvas.draw_idle()
            self.header.configure(text="No plottable current view")
            self._update_page_controls()
            self.status.configure(text=str(exc))
            return
        self._update_header()
        self.apply()

    def apply(self):
        if self.snapshot is None:
            return
        self._generation += 1
        self._set_ready(False)
        try:
            limits = (
                (float(self.minimum.get()), float(self.maximum.get()))
                if self.range_mode.get() == "Manual"
                else None
            )
            job = (
                self._generation,
                self.snapshot,
                tuple(self.rules),
                self.scale.get(),
                limits,
                self.shared.get(),
                self.transpose.get(),
                parse_reference_lines(self.reference_x.get(), "x"),
                parse_reference_lines(self.reference_y.get(), "y"),
            )
        except ValueError as exc:
            self.status.configure(text=f"Invalid graph settings: {exc}")
            return
        self._pending = job  # Coalesce requests; only one worker can run at a time.
        self.status.configure(text="Rendering...")
        self._start_pending()

    def _start_pending(self):
        if self._worker_running or self._pending is None:
            return
        job, self._pending = self._pending, None
        self._worker_running = True

        def worker():
            try:
                result = render_matrix(job[1][3], job[2], job[3], job[4], job[5])
                self._results.put((job, result, None))
            except Exception as exc:
                self._results.put((job, None, str(exc)))

        threading.Thread(target=worker, name="hdfviewer-graph", daemon=True).start()
        self._poll_id = self.window.after(40, self._poll)

    def _poll(self):
        self._poll_id = None
        try:
            job, result, error = self._results.get_nowait()
        except Empty:
            self._poll_id = self.window.after(40, self._poll)
            return
        self._worker_running = False
        if job[0] == self._generation:
            if error:
                self.status.configure(text=f"Cannot draw graph: {error}")
            else:
                try:
                    self._draw(job, result)
                except Exception as exc:
                    self.status.configure(text=f"Cannot draw graph: {exc}")
        self._start_pending()

    def _draw(self, job, result):
        snapshot, transpose = job[1], job[6]
        self.figure.clear()
        self.axes = self.figure.add_subplot()
        rgba = result.rgba.transpose(1, 0, 2) if transpose else result.rgba
        self.axes.imshow(rgba, origin="upper", interpolation="nearest", aspect="equal")
        # Reference lines span the axes but must not expand the matrix bounds.
        self.axes.set_autoscale_on(False)
        for x in job[7]:
            self.axes.axvline(x, color="#374151", linestyle="--", linewidth=1, zorder=3)
        for y in job[8]:
            self.axes.axhline(y, color="#374151", linestyle="--", linewidth=1, zorder=3)
        self.axes.set_xlabel("Row index (axis 0)" if transpose else "Column index (axis 1)")
        self.axes.set_ylabel("Column index (axis 1)" if transpose else "Row index (axis 0)")
        self.axes.set_title(
            f"/{snapshot[1].strip('/')}\npage {snapshot[2]} · {'Transposed · ' if transpose else ''}{job[3]}",
            fontsize=10,
        )
        for cmap, norm, label in result.scales:
            self.figure.colorbar(
                ScalarMappable(norm=norm, cmap=cmap),
                ax=self.axes,
                fraction=0.045,
                pad=0.04,
                extend="both" if job[4] else "neither",
            ).set_label(label, fontsize=8)
        if result.legend:
            self.figure.legend(
                handles=[Patch(facecolor=color, label=label) for label, color in result.legend],
                loc="outside lower center",
                fontsize=8,
                ncols=2,
            )
        counts = "   ".join(f"{key}: {value:,}" for key, value in result.counts.items())
        self.figure.suptitle(f"{snapshot[4]}\n{counts}", fontsize=8)
        self.rendered_snapshot = snapshot
        self.rendered_transpose = transpose
        self.toolbar.update()
        self.canvas.draw()
        self.status.configure(text=counts)
        self._set_ready(True)

    def _hover(self, event):
        if (
            not self._ready
            or event.inaxes is not getattr(self, "axes", None)
            or event.xdata is None
            or event.ydata is None
        ):
            return
        data = self.rendered_snapshot[3]
        matrix = matrix_data(data)
        row, col = int(np.floor(event.ydata + 0.5)), int(np.floor(event.xdata + 0.5))
        height, width = matrix.T.shape if self.rendered_transpose else matrix.shape
        if 0 <= row < height and 0 <= col < width:
            index = original_index(
                row, col, data.shape, self.rendered_snapshot[2], self.rendered_transpose
            )
            r, c = (col, row) if self.rendered_transpose else (row, col)
            self.hover.configure(
                text=f"Original index (zero-based): {index}    value = {matrix[r, c]}"
            )

    def image_bytes(self):
        if not self._ready:
            raise ValueError("Wait for a valid graph before copying or exporting.")
        output = io.BytesIO()
        self.figure.savefig(output, format="png", dpi=200, facecolor="white", bbox_inches="tight")
        return output.getvalue()

    def copy_image(self):
        try:
            copy_png(self.image_bytes(), self.window.winfo_id())
            self.status.configure(
                text="Image copied to clipboard (200 DPI). Paste into your target application."
            )
        except Exception as exc:
            messagebox.showerror("Copy image", str(exc), parent=self.window)

    def export(self):
        if not self._ready:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.window,
            title="Export graph",
            defaultextension=".png",
            initialfile="dataset_graph.png",
            filetypes=[("PNG image", "*.png"), ("SVG image", "*.svg"), ("PDF document", "*.pdf")],
        )
        if filename:
            try:
                if Path(filename).suffix.lower() not in (".png", ".svg", ".pdf"):
                    raise ValueError("Choose PNG, SVG or PDF.")
                self.figure.savefig(filename, dpi=200, facecolor="white", bbox_inches="tight")
                self.status.configure(text=f"Exported: {filename}")
            except Exception as exc:
                messagebox.showerror("Export graph", str(exc), parent=self.window)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._pending = None
        for callback in (self._refresh_id, self._poll_id):
            if callback:
                self.window.after_cancel(callback)
        for name in ("_idle_draw_id", "_event_loop_id"):
            callback = getattr(self.canvas, name, None)
            if callback:
                self.canvas.get_tk_widget().after_cancel(callback)
                setattr(self.canvas, name, None)
        self.figure.clear()
        self.window.destroy()
