from file_association import (
    Association,
    AssociationManager,
    current_association,
    registered_association,
)
from i18n import error_text, msg
from localized_ui import DisplayVar, messagebox, tk, ttk


class AssociationWindow:
    def __init__(self, parent, manager=None):
        self.manager = manager if manager is not None else AssociationManager()
        self.window = tk.Toplevel(parent)
        self.window.title(msg(".hdf Default Application"))
        self.window.geometry("720x540")
        self.window.minsize(640, 500)
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda event: self.close())
        self._target = None
        self.current_text = DisplayVar(self.window)
        self.backup_text = DisplayVar(self.window)
        self.status = DisplayVar(self.window)
        main = ttk.Frame(self.window, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(
            main,
            text=msg(
                "Manage the default application for .hdf files (current Windows user).\nWindows requires you to confirm default changes in Settings."
            ),
            justify="left",
        ).pack(anchor="w", pady=(0, 12))
        for title, variable in (
            (msg("Current default"), self.current_text),
            (msg("Saved default"), self.backup_text),
        ):
            group = ttk.LabelFrame(main, text=title, padding=10)
            group.pack(fill="x", pady=(0, 10))
            label = ttk.Label(group, textvariable=variable, wraplength=650, justify="left")
            label.pack(fill="x")
            group.bind(
                "<Configure>",
                lambda event, label=label: label.configure(wraplength=max(200, event.width - 24)),
            )
        ttk.Label(main, text=msg("Backup file:")).pack(anchor="w")
        location = ttk.Entry(main)
        location.insert(0, str(self.manager.backup_path))
        location.configure(state="readonly")
        location.pack(fill="x", pady=(2, 10))
        ttk.Label(
            main,
            text=msg(
                "Set as Default saves the original application before registering hdfviewer. Repeated attempts keep that backup. Restore opens Settings so you can select the saved application. Return here and Refresh to verify the result."
            ),
            wraplength=650,
            justify="left",
        ).pack(fill="x")
        buttons = ttk.Frame(main)
        buttons.pack(fill="x", pady=14)
        self.backup_button = ttk.Button(buttons, text=msg("Back Up Current"), command=self._backup)
        self.backup_button.pack(side="left")
        self.set_button = ttk.Button(
            buttons, text=msg("Set hdfviewer as Default..."), command=self._set
        )
        self.set_button.pack(side="left", padx=8)
        self.restore_button = ttk.Button(
            buttons, text=msg("Restore Saved Default..."), command=self._restore
        )
        self.restore_button.pack(side="left")
        ttk.Label(main, textvariable=self.status, wraplength=650, justify="left").pack(
            fill="both", expand=True
        )
        footer = ttk.Frame(main)
        footer.pack(fill="x", pady=(10, 0))
        self.refresh_button = ttk.Button(footer, text=msg("Refresh"), command=self.refresh)
        self.refresh_button.pack(side="left")
        ttk.Button(footer, text=msg("Close"), command=self.close).pack(side="right")
        self.refresh()
        self.window.bind("<FocusIn>", self._on_focus)

    def _on_focus(self, event):
        if event.widget is self.window:
            self.refresh()

    def refresh(self):
        try:
            current = current_association()
            record = self.manager.load_backup()
            self.current_text.set(current.description)
            self.backup_text.set(
                msg(
                    "{0}\nSaved: {1}",
                    Association(**record["association"]).description,
                    record["saved_at"],
                )
                if record
                else msg("No backup yet")
            )
            self.backup_button.configure(state="normal")
            self.set_button.configure(state="normal")
            self.restore_button.configure(state="normal" if record else "disabled")
            if self._target is not None:
                if current.matches(self._target):
                    self.status.set(msg("Verified: .hdf now uses the selected application."))
                else:
                    self.status.set(
                        msg(
                            "Change not confirmed. In Windows Settings, select .hdf and choose:\n{0}\nThen return here and Refresh.",
                            self._target.description,
                        )
                    )
            else:
                if current.prog_id.casefold() == r"applications\pythonw.exe":
                    self.status.set(
                        msg(
                            "Windows has selected Python, which cannot open HDF data directly. Click Set hdfviewer as Default and choose hdfviewer (not Python)."
                        )
                    )
                else:
                    self.status.set(
                        msg("Ready. Only .hdf is managed; .h5 and .hdf5 are unaffected.")
                    )
        except (OSError, ValueError) as error:
            self.current_text.set(msg("Unable to read association / backup"))
            self.backup_text.set(msg("Backup unavailable; see details below"))
            self.status.set(error_text(error))
            for button in (self.backup_button, self.set_button, self.restore_button):
                button.configure(state="disabled")

    def _backup(self):
        try:
            existing = self.manager.load_backup()
            if existing and not messagebox.askyesno(
                msg("Replace Association Backup"),
                msg(
                    "Replace the saved default below with the CURRENT default?\n\n{0}",
                    Association(**existing["association"]).description,
                ),
                default=messagebox.NO,
                parent=self.window,
            ):
                return
            self.manager.backup(replace=existing is not None)
            self._target = None
            self.refresh()
            self.status.set(msg("Current default saved. {0}", str(self.manager.backup_path)))
        except (OSError, ValueError) as error:
            self._error(error)

    def _set(self):
        try:
            self.manager.set_hdfviewer()
            self._target = registered_association()
            self.refresh()
        except (OSError, ValueError) as error:
            self._error(error)

    def _restore(self):
        try:
            record = self.manager.load_backup()
            if record is None:
                raise ValueError(msg("No association backup is available."))
            previous = Association(**record["association"])
            messagebox.showinfo(
                msg("Restore Saved Default"),
                msg(
                    "In Windows Settings, search for .hdf and choose this saved application:\n\n{0}\n\nIf it is no longer installed, reinstall it first. Return here and Refresh to verify the change.",
                    previous.description,
                ),
                parent=self.window,
            )
            self._target = self.manager.restore()
            self.refresh()
        except (OSError, ValueError) as error:
            self._error(error)

    def _error(self, error):
        self.refresh()
        self.status.set(error_text(error))
        messagebox.showerror(msg(".hdf Default Application"), error_text(error), parent=self.window)

    def close(self):
        self.window.destroy()
