"""Continuous Dataset scrolling over a bounded, overlapping tksheet buffer."""

import math
from bisect import bisect_right
from tkinter import ttk


class VirtualScroll:
    def __init__(self, frame, sheet, shape, offsets, limits, load):
        self.sheet = sheet
        self.shape = shape
        self.offsets = offsets
        self.limits = limits
        self.load = load
        self._moving = False
        self.bars = (
            ttk.Scrollbar(frame, orient="vertical", command=lambda *a: self.scroll(0, *a)),
            ttk.Scrollbar(frame, orient="horizontal", command=lambda *a: self.scroll(1, *a)),
        )
        self.bars[0].grid(row=0, column=1, sticky="ns")
        self.bars[1].grid(row=1, column=0, sticky="ew")
        sheet.bind("<<SheetRedrawn>>", self.update)
        # A separate bindtag survives tksheet.enable_bindings("all") after edits.
        tag = f"VirtualScroll{sheet}"
        for widget in (sheet.MT, sheet.RI, sheet.CH):
            widget.bindtags((tag, *widget.bindtags()))
        sheet.bind_class(tag, "<MouseWheel>", self._wheel)
        sheet.bind_class(tag, "<Button-4>", self._wheel)
        sheet.bind_class(tag, "<Button-5>", self._wheel)
        for key in ("Up", "Down", "Left", "Right", "Prior", "Next", "Home", "End", "Tab"):
            sheet.bind_class(tag, f"<KeyPress-{key}>", self._key)

    def set_visible(self, visible):
        for bar in self.bars:
            if visible:
                bar.grid()
            else:
                bar.grid_remove()

    def _positions(self, axis):
        return self.sheet.MT.row_positions if axis == 0 else self.sheet.MT.col_positions

    def _extent_pixels(self, axis):
        table = self.sheet.MT
        return table.winfo_height() if axis == 0 else table.winfo_width()

    def _cell_at(self, axis, pixel):
        positions = self._positions(axis)
        if len(positions) < 2:
            return 0.0
        index = min(max(0, bisect_right(positions, pixel) - 1), len(positions) - 2)
        return index + (pixel - positions[index]) / (positions[index + 1] - positions[index])

    def position(self, axis):
        table = self.sheet.MT
        pixel = table.canvasy(0) if axis == 0 else table.canvasx(0)
        return self.offsets()[axis] + self._cell_at(axis, max(0, pixel))

    def visible(self, axis):
        positions = self._positions(axis)
        default = (
            self.sheet.MT.get_default_row_height()
            if axis == 0
            else self.sheet.default_column_width()
        )
        size = positions[1] - positions[0] if len(positions) > 1 else default
        return max(1.0, self._extent_pixels(axis) / size)

    def update(self, event=None):
        for axis, (bar, size) in enumerate(zip(self.bars, self.shape())):
            if size:
                first = max(0.0, self.position(axis))
                bar.set(min(1, first / size), min(1, (first + self.visible(axis)) / size))
            else:
                bar.set(0, 1)

    def scroll(self, axis, command, value, units=None):
        size = self.shape()[axis]
        if not size:
            return
        target = (
            float(value) * size
            if command == "moveto"
            else self.position(axis)
            + int(value) * (self.visible(axis) * 0.9 if units == "pages" else 1)
        )
        positions = [self.position(0), self.position(1)]
        positions[axis] = target
        self.move_to(*positions)

    def move_to(self, row, column):
        if self._moving:
            return False
        # The first scroll can arrive before Tk has laid out the canvases.
        self.sheet.update_idletasks()
        targets = [row, column]
        offsets = list(self.offsets())
        for axis, (size, limit) in enumerate(zip(self.shape(), self.limits())):
            targets[axis] = max(0.0, min(targets[axis], max(0, size - self.visible(axis))))
            end = targets[axis] + min(self.visible(axis), limit)
            if targets[axis] < offsets[axis] or end > min(size, offsets[axis] + limit):
                offsets[axis] = min(
                    max(0, size - limit), max(0, math.floor(targets[axis]) - limit // 4)
                )
        self._moving = True
        try:
            if offsets != list(self.offsets()) and not self.load(offsets):
                return False
            for axis, target in enumerate(targets):
                positions = self._positions(axis)
                if len(positions) < 2:
                    continue
                local = max(0.0, target - self.offsets()[axis])
                index = min(int(local), len(positions) - 2)
                pixel = positions[index] + (local - index) * (
                    positions[index + 1] - positions[index]
                )
                # tksheet includes three padding pixels in its scrollregion.
                fraction = pixel / (positions[-1] + 3)
                setter = self.sheet.MT.set_yviews if axis == 0 else self.sheet.MT.set_xviews
                setter("moveto", fraction)
            self.update()
            return True
        finally:
            self._moving = False

    def _wheel(self, event):
        if event.state & 4:  # Preserve Ctrl+wheel font zoom.
            return None
        axis = 1 if event.state & 1 else 0
        delta = getattr(event, "delta", 0)
        steps = (
            -max(1, abs(delta) // 120) if delta > 0 or event.num == 4 else max(1, abs(delta) // 120)
        )
        self.scroll(axis, "scroll", steps * 3, "units")
        return "break"

    def _key(self, event):
        selected = self.sheet.get_currently_selected()
        if event.keysym in ("Prior", "Next"):
            self.scroll(0, "scroll", -1 if event.keysym == "Prior" else 1, "pages")
            return "break"
        if not selected or event.state & 1:
            return None
        offsets = self.offsets()
        row, column = selected.row + offsets[0], selected.column + offsets[1]
        sizes = self.shape()
        if event.keysym in ("Home", "End"):
            column = 0 if event.keysym == "Home" else sizes[1] - 1
            if event.state & 4:
                row = 0 if event.keysym == "Home" else sizes[0] - 1
        else:
            dr, dc = {
                "Up": (-1, 0),
                "Down": (1, 0),
                "Left": (0, -1),
                "Right": (0, 1),
                "Tab": (0, 1),
            }[event.keysym]
            row, column = row + dr, column + dc
            # Normal movement keeps the widget's native selection behavior.
            if all(
                offset <= value < offset + len(self._positions(axis)) - 1
                for axis, (value, offset) in enumerate(zip((row, column), offsets))
            ):
                return None
        row = max(0, min(row, sizes[0] - 1))
        column = max(0, min(column, sizes[1] - 1))
        if self.move_to(row, column):
            self.sheet.select_cell(row - self.offsets()[0], column - self.offsets()[1])
            self.sheet.see(row - self.offsets()[0], column - self.offsets()[1])
        return "break"
