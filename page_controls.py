"""Editable, zero-based high-dimensional slice navigation shared by both views."""

from i18n import msg
from localized_ui import messagebox, tk, ttk


class PageControls(ttk.Frame):
    def __init__(self, parent, on_change, columns=3):
        super().__init__(parent)
        self.on_change = on_change
        self.columns = columns
        self.shape = ()
        self.page = ()
        self.variables = []
        self.entries = []
        self._buttons = []

    def set_page(self, shape, page, *, enabled=True):
        shape, page = tuple(shape), tuple(page)
        if shape != self.shape:
            for child in self.winfo_children():
                child.destroy()
            self.variables, self.entries, self._buttons = [], [], []
            self.shape = shape
            for axis, size in enumerate(shape):
                frame = ttk.Frame(self)
                frame.grid(
                    row=axis // self.columns,
                    column=axis % self.columns,
                    sticky="w",
                    padx=(0, 12),
                    pady=2,
                )
                ttk.Label(frame, text=msg("Dim {0}:", axis + 2)).pack(side="left")
                previous = ttk.Button(
                    frame, text="◀", width=3, command=lambda a=axis: self.step(a, -1)
                )
                previous.pack(side="left", padx=2)
                variable = tk.StringVar()
                entry = ttk.Entry(frame, textvariable=variable, width=max(4, len(str(size - 1))))
                entry.pack(side="left")
                entry.bind("<Return>", self.submit)
                entry.bind("<Escape>", lambda _: self.set_page(self.shape, self.page))
                ttk.Label(frame, text=msg(" / {0}", max(0, size - 1))).pack(side="left")
                following = ttk.Button(
                    frame, text="▶", width=3, command=lambda a=axis: self.step(a, 1)
                )
                following.pack(side="left", padx=2)
                self.variables.append(variable)
                self.entries.append(entry)
                self._buttons.append((previous, following))
            if shape:
                self.go = ttk.Button(self, text=msg("Go"), width=4, command=self.submit)
                self.go.grid(
                    row=(len(shape) - 1) // self.columns,
                    column=(len(shape) - 1) % self.columns + 1,
                    sticky="w",
                )
        self.page = page
        active = enabled and bool(shape) and all(size > 0 for size in shape)
        for axis, (variable, entry, buttons, size) in enumerate(
            zip(self.variables, self.entries, self._buttons, shape)
        ):
            index = page[axis]
            variable.set(str(index) if size else "—")
            entry.configure(state="normal" if active else "disabled")
            buttons[0].configure(state="normal" if active and index > 0 else "disabled")
            buttons[1].configure(state="normal" if active and index < size - 1 else "disabled")
        if shape:
            self.go.configure(state="normal" if active else "disabled")

    def submit(self, event=None):
        try:
            page = tuple(int(variable.get()) for variable in self.variables)
            if any(index < 0 or index >= size for index, size in zip(page, self.shape)):
                raise ValueError
        except ValueError:
            messagebox.showerror(
                msg("Slice index"),
                msg("Enter a zero-based integer within each dimension's range."),
                parent=self,
            )
            self.set_page(self.shape, self.page)
            return "break"
        if self.on_change(page) is False:
            self.set_page(self.shape, self.page)
        return "break"

    def step(self, axis, delta):
        page = list(self.page)
        page[axis] += delta
        if 0 <= page[axis] < self.shape[axis]:
            if self.on_change(tuple(page)) is False:
                self.set_page(self.shape, self.page)
