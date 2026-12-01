from __future__ import annotations

import io
import threading
import tkinter as _tk
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue

import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from PIL import Image, ImageTk

from graph_rendering import (
    PRESETS,
    Rule,
    matrix_data,
    original_index,
    parse_reference_lines,
    preset_rules,
    render_matrix,
)
from i18n import error_text, join_text, msg, render, subscribe
from image_clipboard import copy_png
from localized_ui import colorchooser, filedialog, messagebox, tk, ttk
from page_controls import PageControls
from theme import palette, subscribe_theme


class GraphToolbar(NavigationToolbar2Tk):
    toolitems = tuple(item for item in NavigationToolbar2Tk.toolitems if item[0] != "Save")

    def __init__(self, *args, **kwargs):
        self._tip_window = None
        self._tip_id = None
        self._message_source = ""
        self._icon_cache = {}
        super().__init__(*args, **kwargs)
        for name, tooltip, _, _ in self.toolitems:
            if name is not None:
                button = self._buttons[name]
                button.bind("<Enter>", lambda _, b=button, t=tooltip: self._schedule_tip(b, t))
                button.bind("<Leave>", lambda _: self._hide_tip())
                button.bind("<ButtonPress>", lambda _: self._hide_tip(), add="+")
        self._language_changed()
        subscribe(self._language_changed)
        self._apply_theme()
        subscribe_theme(self._theme_changed)

    def _apply_theme(self):
        colors = palette()
        self.configure(background=colors.window)
        for button in self._buttons.values():
            options = {
                "background": colors.window,
                "foreground": colors.foreground,
                "activebackground": colors.selection_bg,
                "activeforeground": colors.selection_fg,
                "highlightbackground": colors.window,
                "highlightcolor": colors.accent,
            }
            if isinstance(button, _tk.Checkbutton):
                options["selectcolor"] = colors.surface_alt
            button.configure(**options)
            image_file = getattr(button, "_image_file", None)
            if image_file:
                button.configure(image=self._icon(image_file))
        for child in self.winfo_children():
            if isinstance(child, _tk.Label):
                child.configure(background=colors.window, foreground=colors.foreground)
            elif isinstance(child, _tk.Frame):
                child.configure(background=colors.border)

    def _theme_changed(self):
        try:
            if self.winfo_exists():
                self._apply_theme()
        except _tk.TclError:
            pass

    def _icon(self, path):
        dark = palette().dark
        key = (path, dark)
        image = self._icon_cache.get(key)
        if image is not None:
            return image
        if dark:
            with Image.open(path) as source:
                pixels = np.asarray(source.convert("RGBA"), dtype=np.uint8).copy()
            pixels[..., :3] = 255 - pixels[..., :3]
            image = ImageTk.PhotoImage(Image.fromarray(pixels), master=self)
        else:
            image = tk.PhotoImage(master=self, file=path)
        self._icon_cache[key] = image
        return image

    def _schedule_tip(self, button, text):
        self._hide_tip()
        self._tip_id = self.after(450, lambda: self._show_tip(button, text))

    def _show_tip(self, button, text):
        self._tip_id = None
        self._tip_window = tk.Toplevel(self)
        self._tip_window.overrideredirect(True)
        self._tip_window.geometry(
            f"+{button.winfo_rootx()}+{button.winfo_rooty() + button.winfo_height()}"
        )
        ttk.Label(self._tip_window, text=msg(text), padding=5, relief="solid").pack()

    def _hide_tip(self):
        if self._tip_id:
            self.after_cancel(self._tip_id)
            self._tip_id = None
        if self._tip_window:
            self._tip_window.destroy()
            self._tip_window = None

    def set_message(self, text):
        self._message_source = text
        super().set_message(render(text))

    def _language_changed(self):
        if self.winfo_exists():
            for name, button in self._buttons.items():
                button.configure(text=render(name))
            super().set_message(render(self._message_source))

    def configure_subplots(self):
        dialog = tk.Toplevel(self)
        dialog.title(msg("Configure subplots"))
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        names = ("left", "bottom", "right", "top", "wspace", "hspace")
        labels = ("Left", "Bottom", "Right", "Top", "Horizontal spacing", "Vertical spacing")
        variables = []
        for row, (name, label) in enumerate(zip(names, labels)):
            ttk.Label(frame, text=msg(label)).grid(row=row, column=0, sticky="w", pady=3)
            variable = tk.StringVar(
                dialog, value=str(getattr(self.canvas.figure.subplotpars, name))
            )
            ttk.Entry(frame, textvariable=variable, width=16).grid(row=row, column=1, padx=8)
            variables.append(variable)

        def apply():
            try:
                values = [float(variable.get()) for variable in variables]
                if (
                    not all(np.isfinite(values))
                    or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1)
                    or min(values[4:]) < 0
                ):
                    raise ValueError(msg("Invalid subplot margins or spacing."))
                self.canvas.figure.set_layout_engine(None)
                self.canvas.figure.subplots_adjust(**dict(zip(names, values)))
                self.canvas.draw_idle()
            except ValueError as exc:
                messagebox.showerror(msg("Configure subplots"), error_text(exc), parent=dialog)

        ttk.Button(frame, text=msg("Apply"), command=apply).grid(row=6, column=1, pady=8)
        ttk.Button(frame, text=msg("Close"), command=dialog.destroy).grid(row=6, column=0)

    def destroy(self):
        self._hide_tip()
        super().destroy()


class GraphWindow:
    """One live graph window; Tk and Matplotlib stay on the UI thread."""

    def __init__(self, parent, get_snapshot, get_page_shape=None, select_page=None):
        self.get_snapshot = get_snapshot
        self.get_page_shape = get_page_shape
        self.select_page = select_page
        self.window = tk.Toplevel(parent)
        self.window.title(msg("Dataset Graph"))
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
        self._plot_texts = []
        installed_fonts = set(font_manager.fontManager.get_font_names())
        self._plot_fonts = [
            name
            for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
            if name in installed_fonts
        ]
        self.preset = tk.StringVar(value=PRESETS[1])
        self.scale = tk.StringVar(value=msg("Log10"))
        self.transpose = tk.BooleanVar(value=False)
        self.follow = tk.BooleanVar(value=True)
        self.shared = tk.BooleanVar(value=True)
        self.range_mode = tk.StringVar(value=msg("Auto"))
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
        ttk.Label(controls, text=msg("Preset")).pack(anchor="w")
        combo = ttk.Combobox(controls, textvariable=self.preset, values=PRESETS, state="readonly")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda _: self.load_preset())
        ttk.Checkbutton(
            controls, text=msg("Transpose"), variable=self.transpose, command=self.apply
        ).pack(anchor="w", pady=(8, 0))
        ttk.Checkbutton(
            controls,
            text=msg("Follow current view"),
            variable=self.follow,
            command=self._follow_changed,
        ).pack(anchor="w")
        ttk.Label(controls, text=msg("Rules · first match wins")).pack(anchor="w", pady=(10, 4))
        self.rule_list = tk.Listbox(controls, height=6, width=34, exportselection=False)
        self.rule_list.pack(fill="x")
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        for text, command in (
            (msg("Add"), self.add_rule),
            (msg("Edit"), self.edit_rule),
            (msg("Delete"), self.delete_rule),
            ("↑", lambda: self.move_rule(-1)),
            ("↓", lambda: self.move_rule(1)),
        ):
            ttk.Button(row, text=text, width=5, command=command).pack(side="left", padx=1)
        self.rule_list.bind("<Double-Button-1>", lambda _: self.edit_rule())
        ttk.Label(controls, text=msg("Colour scale")).pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls,
            textvariable=self.scale,
            values=(msg("Linear"), msg("Log10")),
            state="readonly",
        ).pack(fill="x")
        ttk.Checkbutton(controls, text=msg("Share |data| range"), variable=self.shared).pack(
            anchor="w"
        )
        ttk.Label(controls, text=msg("Colour range")).pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls,
            textvariable=self.range_mode,
            values=(msg("Auto"), msg("Manual")),
            state="readonly",
        ).pack(fill="x")
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        for label, var in ((msg("Min"), self.minimum), (msg("Max"), self.maximum)):
            ttk.Label(row, text=label).pack(side="left")
            ttk.Entry(row, textvariable=var, width=12).pack(side="left", padx=3)
        ttk.Label(
            controls,
            text=msg(
                "Manual limits persist across pages.\nLog10 requires positive mapped values.\nPurple = outside Log10 domain.\nGrey = NaN / Inf; light grey = unmatched."
            ),
            justify="left",
        ).pack(anchor="w", pady=6)
        for text, command in (
            (msg("Reference lines..."), self.edit_reference_lines),
            (msg("Apply settings"), self.apply),
            (msg("Refresh data"), self.refresh),
            (msg("Copy image"), self.copy_image),
            (msg("Export image..."), self.export),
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
        subscribe(self._language_changed)
        subscribe_theme(self._theme_changed)

    def _theme_changed(self):
        if self._closed or not self.window.winfo_exists():
            return
        self._apply_plot_theme()
        self.canvas.draw_idle()

    def _apply_plot_theme(self):
        colors = palette()
        self.figure.set_facecolor(colors.surface)
        self.figure.set_edgecolor(colors.surface)
        self.canvas.get_tk_widget().configure(background=colors.surface)
        for axes in self.figure.axes:
            axes.set_facecolor(colors.surface)
            axes.tick_params(axis="both", colors=colors.foreground, labelcolor=colors.foreground)
            axes.xaxis.label.set_color(colors.foreground)
            axes.yaxis.label.set_color(colors.foreground)
            axes.title.set_color(colors.foreground)
            for line in axes.lines:
                line.set_color(colors.graph_line)
            for spine in axes.spines.values():
                spine.set_color(colors.border)
        if self.figure._suptitle is not None:
            self.figure._suptitle.set_color(colors.muted)
        legends = list(getattr(self.figure, "legends", ()))
        legacy = getattr(self.figure, "legend_", None)
        if legacy is not None and legacy not in legends:
            legends.append(legacy)
        for legend in legends:
            frame = legend.get_frame()
            frame.set_facecolor(colors.surface)
            frame.set_edgecolor(colors.border)
            for text in legend.get_texts():
                text.set_color(colors.foreground)

    def _plot_text(self, artist, source):
        self._plot_texts.append((artist, source))
        artist.set_text(render(source))
        artist.set_fontfamily(self._plot_fonts)

    def _language_changed(self):
        if not self._closed and self.window.winfo_exists():
            for artist, source in self._plot_texts:
                artist.set_text(render(source))
            self.canvas.draw_idle()

    def _set_ready(self, ready):
        self._ready = ready
        if not ready and hasattr(self, "hover"):
            self.hover.configure(text="")
        for button in (self.copy_button, self.export_button):
            button.configure(state="normal" if ready else "disabled")

    def load_preset(self, render=True):
        self.rules, scale = preset_rules(self.preset.get())
        self.scale.set(scale)
        self.range_mode.set(msg("Auto"))
        self._update_rules()
        if render:
            self.apply()

    def _update_rules(self, select=0):
        self.rule_list.delete(0, "end")
        for rule in self.rules:
            self.rule_list.insert(
                "end",
                msg(
                    "{0} {1} → {2}{3}",
                    "✓" if rule.enabled else "–",
                    rule.label,
                    rule.color,
                    " |data|" if rule.absolute and rule.mode == "Colormap" else "",
                ),
            )
        if self.rules:
            self.rule_list.selection_set(max(0, min(select, len(self.rules) - 1)))

    def edit_reference_lines(self):
        dialog = tk.Toplevel(self.window)
        dialog.title(msg("Reference lines"))
        dialog.transient(self.window)
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text=msg(
                "Enter coordinates separated by commas; leave blank to clear.\nx draws vertical lines; y draws horizontal lines.\nCoordinates follow the displayed axes, including after transpose."
            ),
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
                messagebox.showerror(msg("Reference lines"), error_text(exc), parent=dialog)
                return
            self.reference_x.set(x.get())
            self.reference_y.set(y.get())
            self.apply()
            dialog.destroy()

        ttk.Button(frame, text=msg("Apply"), command=save).grid(row=3, column=1, sticky="e", pady=8)
        ttk.Button(frame, text=msg("Cancel"), command=dialog.destroy).grid(row=3, column=0)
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
        dialog.title(msg("Graph rule"))
        dialog.transient(self.window)
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(fill="both", expand=True)
        variables = {}
        fields = (
            (
                "operator",
                msg("Comparison"),
                rule.operator,
                (">", ">=", "=", "!=", "<=", "<", msg("All")),
            ),
            ("threshold", msg("Threshold"), str(rule.threshold), None),
            ("mode", msg("Colour mode"), rule.mode, (msg("Solid"), msg("Colormap"))),
            (
                "color",
                msg("Colour / colormap"),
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
                variables["mode"].set(msg("Solid"))
                variables["color"].set(color)

        ttk.Button(frame, text=msg("Choose solid colour..."), command=choose_color).grid(
            row=4, column=1
        )
        absolute = tk.BooleanVar(value=rule.absolute)
        enabled = tk.BooleanVar(value=rule.enabled)
        ttk.Checkbutton(frame, text=msg("Map abs(data) (colormap only)"), variable=absolute).grid(
            row=5, columnspan=2, sticky="w", pady=5
        )
        ttk.Checkbutton(frame, text=msg("Enabled"), variable=enabled).grid(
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
                messagebox.showerror(msg("Invalid rule"), error_text(exc), parent=dialog)
                return
            if new:
                self.rules.append(updated)
            else:
                self.rules[index] = updated
            self._update_rules(index)
            dialog.destroy()

        ttk.Button(frame, text=msg("Save rule"), command=save).grid(row=7, column=1, pady=8)
        ttk.Button(frame, text=msg("Cancel"), command=dialog.destroy).grid(row=7, column=0)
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
        self.status.configure(text=msg("Current view changed; refreshing..."))
        if self._refresh_id:
            self.window.after_cancel(self._refresh_id)
        self._refresh_id = self.window.after(180, self.refresh)

    def _update_header(self):
        if self.snapshot is not None:
            _, path, page, data, filename = self.snapshot
            self.header.configure(
                text=msg(
                    "{0}   /{1}\nSlice indices (zero-based): {2}    Shape: {3}    {4}",
                    filename,
                    path.strip("/"),
                    page,
                    data.shape or msg("scalar"),
                    msg("Live") if self.follow.get() else msg("Frozen snapshot"),
                )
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
            self.status.configure(text=msg("Cannot change slice: {0}", exc))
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
            self._apply_plot_theme()
            self.canvas.draw_idle()
            self.header.configure(text=msg("No plottable current view"))
            self._update_page_controls()
            self.status.configure(text=error_text(exc))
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
            self.status.configure(text=msg("Invalid graph settings: {0}", exc))
            return
        self._pending = job  # Coalesce requests; only one worker can run at a time.
        self.status.configure(text=msg("Rendering..."))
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
                self._results.put((job, None, error_text(exc)))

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
                self.status.configure(text=msg("Cannot draw graph: {0}", error))
            else:
                try:
                    self._draw(job, result)
                except Exception as exc:
                    self.status.configure(text=msg("Cannot draw graph: {0}", exc))
        self._start_pending()

    def _draw(self, job, result):
        snapshot, transpose = job[1], job[6]
        self.figure.clear()
        self._plot_texts = []
        self.axes = self.figure.add_subplot()
        rgba = result.rgba.transpose(1, 0, 2) if transpose else result.rgba
        self.axes.imshow(rgba, origin="upper", interpolation="nearest", aspect="equal")
        # Reference lines span the axes but must not expand the matrix bounds.
        self.axes.set_autoscale_on(False)
        line_color = palette().graph_line
        for x in job[7]:
            self.axes.axvline(x, color=line_color, linestyle="--", linewidth=1, zorder=3)
        for y in job[8]:
            self.axes.axhline(y, color=line_color, linestyle="--", linewidth=1, zorder=3)
        self._plot_text(
            self.axes.xaxis.label,
            msg("Row index (axis 0)") if transpose else msg("Column index (axis 1)"),
        )
        self._plot_text(
            self.axes.yaxis.label,
            msg("Column index (axis 1)") if transpose else msg("Row index (axis 0)"),
        )
        self.axes.title.set_fontsize(10)
        self._plot_text(
            self.axes.title,
            msg(
                "/{0}\npage {1} · {2}{3}",
                snapshot[1].strip("/"),
                snapshot[2],
                msg("Transposed · ") if transpose else "",
                msg(job[3]),
            ),
        )
        for cmap, norm, label in result.scales:
            colorbar = self.figure.colorbar(
                ScalarMappable(norm=norm, cmap=cmap),
                ax=self.axes,
                fraction=0.045,
                pad=0.04,
                extend="both" if job[4] else "neither",
            )
            colorbar.set_label("", fontsize=8)
            self._plot_text(colorbar.ax.yaxis.label, label)
        if result.legend:
            legend = self.figure.legend(
                handles=[
                    Patch(facecolor=color, label=render(label)) for label, color in result.legend
                ],
                loc="outside lower center",
                fontsize=8,
                ncols=2,
            )
            for artist, (label, _) in zip(legend.get_texts(), result.legend):
                self._plot_text(artist, label)
        counts = join_text(
            "   ", (msg("{0}: {1:,}", msg(key), value) for key, value in result.counts.items())
        )
        self._plot_text(self.figure.suptitle("", fontsize=8), msg("{0}\n{1}", snapshot[4], counts))
        self.rendered_snapshot = snapshot
        self.rendered_transpose = transpose
        self._apply_plot_theme()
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
                text=msg("Original index (zero-based): {0}    value = {1}", index, matrix[r, c])
            )

    def image_bytes(self):
        if not self._ready:
            raise ValueError(msg("Wait for a valid graph before copying or exporting."))
        output = io.BytesIO()
        self.figure.savefig(
            output,
            format="png",
            dpi=200,
            facecolor=self.figure.get_facecolor(),
            bbox_inches="tight",
        )
        return output.getvalue()

    def copy_image(self):
        try:
            copy_png(self.image_bytes(), self.window.winfo_id())
            self.status.configure(
                text=msg("Image copied to clipboard (200 DPI). Paste into your target application.")
            )
        except Exception as exc:
            messagebox.showerror(msg("Copy image"), error_text(exc), parent=self.window)

    def export(self):
        if not self._ready:
            return
        filename = filedialog.asksaveasfilename(
            parent=self.window,
            title=msg("Export graph"),
            defaultextension=".png",
            initialfile="dataset_graph.png",
            filetypes=[
                (msg("PNG image"), "*.png"),
                (msg("SVG image"), "*.svg"),
                (msg("PDF document"), "*.pdf"),
            ],
        )
        if filename:
            try:
                if Path(filename).suffix.lower() not in (".png", ".svg", ".pdf"):
                    raise ValueError(msg("Choose PNG, SVG or PDF."))
                self.figure.savefig(
                    filename, dpi=200, facecolor=self.figure.get_facecolor(), bbox_inches="tight"
                )
                self.status.configure(text=msg("Exported: {0}", filename))
            except Exception as exc:
                messagebox.showerror(msg("Export graph"), error_text(exc), parent=self.window)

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
