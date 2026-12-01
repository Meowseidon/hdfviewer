from i18n import msg
from localized_ui import tk, ttk


class TreePanel(ttk.Frame):
    def __init__(
        self,
        parent,
        on_dataset_select=None,
        on_delete=None,
        on_copy=None,
        on_paste=None,
        on_new_group=None,
        on_rename=None,
        can_paste=None,
        on_group_select=None,
        on_blank_double_click=None,
        on_copy_path=None,
    ):
        super().__init__(parent)
        self._on_dataset_select = on_dataset_select
        self._on_group_select = on_group_select
        self._on_blank_double_click = on_blank_double_click
        self._on_copy_path = on_copy_path
        self._on_delete = on_delete
        self._on_copy = on_copy
        self._on_paste = on_paste
        self._on_new_group = on_new_group
        self._on_rename = on_rename
        self._can_paste = can_paste or (lambda: False)
        self._hdf = None
        self._loaded_groups: set[str] = set()
        self._suppress_select_events = False
        self._io_blocked = False

        self.tree = ttk.Treeview(self, show="tree")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewOpen>>", self._on_node_open)
        self.tree.bind("<<TreeviewSelect>>", self._on_node_select)
        self.tree.bind("<Double-Button-1>", self._on_double_click)
        self.tree.bind("<Button-3>", self._show_context_menu)
        self.tree.bind("<Delete>", self._delete_selected)
        self.tree.bind("<Control-c>", self._copy_selected)
        self.tree.bind("<Control-C>", self._copy_selected)
        self.tree.bind("<Control-Shift-C>", self._copy_path_selected)
        self.tree.bind("<Control-Shift-c>", self._copy_path_selected)
        self.tree.bind("<Control-v>", self._paste_selected)
        self.tree.bind("<Control-V>", self._paste_selected)
        self.tree.bind("<F2>", self._rename_selected)
        self._context_menu = tk.Menu(self, tearoff=False)
        self._copy_index = self._add_menu_command(
            msg("Copy"), accelerator="Ctrl+C", command=self._copy_selected
        )
        self._copy_path_index = self._add_menu_command(
            msg("Copy Relative Path"), accelerator="Ctrl+Shift+C", command=self._copy_path_selected
        )
        self._paste_index = self._add_menu_command(
            msg("Paste"), accelerator="Ctrl+V", command=self._paste_selected
        )
        self._context_menu.add_separator()
        self._new_group_index = self._add_menu_command(
            msg("New Group..."), command=self._new_group_selected
        )
        self._rename_index = self._add_menu_command(
            msg("Rename..."), accelerator="F2", command=self._rename_selected
        )
        self._context_menu.add_separator()
        self._delete_index = self._add_menu_command(msg("Delete..."), command=self._delete_selected)

    def _add_menu_command(self, label: str, **kwargs) -> int:
        self._context_menu.add_command(label=label, **kwargs)
        return self._context_menu.index("end")

    def _show_context_menu(self, event):
        if self._io_blocked:
            return
        node = self.tree.identify_row(event.y)
        on_node = bool(node) and bool(self.tree.item(node, "tags"))
        if on_node:
            self.tree.selection_set(node)
            self.tree.focus(node)
        else:
            # Blank space below the tree targets the root Group.
            self.tree.selection_set(())
        for index in (self._copy_index, self._copy_path_index, self._rename_index, self._delete_index):
            self._context_menu.entryconfigure(index, state="normal" if on_node else "disabled")
        self._context_menu.entryconfigure(
            self._paste_index, state="normal" if self._can_paste() else "disabled"
        )
        self._context_menu.entryconfigure(self._new_group_index, state="normal")
        try:
            self._context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._context_menu.grab_release()

    def _selected_object(self) -> tuple[str, str] | None:
        node = self.tree.focus()
        if not node or node not in self.tree.selection():
            selection = self.tree.selection()
            node = selection[0] if selection else ""
        if not node:
            return None
        tags = self.tree.item(node, "tags")
        if not tags or len(tags) < 2:
            return None
        return tags[0], tags[1]

    def _delete_selected(self, event=None):
        selected = self._selected_object()
        if selected and self._on_delete:
            self._on_delete(*selected)
        return "break"

    def _copy_selected(self, event=None):
        selected = self._selected_object()
        if selected and self._on_copy:
            self._on_copy(*selected)
        return "break"

    def _copy_path_selected(self, event=None):
        selected = self._selected_object()
        if selected and self._on_copy_path:
            self._on_copy_path(*selected)
        return "break"

    def _paste_selected(self, event=None):
        if not self._on_paste:
            return "break"
        selected = self._selected_object()
        path, object_type = selected if selected else ("", "root")
        self._on_paste(path, object_type)
        return "break"

    def _new_group_selected(self, event=None):
        if not self._on_new_group:
            return "break"
        selected = self._selected_object()
        path, object_type = selected if selected else ("", "root")
        self._on_new_group(path, object_type)
        return "break"

    def _rename_selected(self, event=None):
        selected = self._selected_object()
        if selected and self._on_rename:
            self._on_rename(*selected)
        return "break"

    def load_hdf(self, hdf_manager):
        self._hdf = hdf_manager
        self._loaded_groups.clear()
        self.tree.delete(*self.tree.get_children())
        if not hdf_manager.is_open:
            return
        self._lazy_load_children("")

    def _lazy_load_children(self, parent_path: str, parent_iid: str | None = None):
        if self._io_blocked:
            return
        if parent_path in self._loaded_groups:
            return
        children = self._hdf.get_children(parent_path)
        for child in children:
            if child["type"] == "group":
                node_id = self.tree.insert(
                    parent_iid or "",
                    "end",
                    text=msg("  {0}", child["name"]),
                    image="",
                    open=False,
                    tags=(child["path"], "group"),
                )
                self.tree.insert(node_id, "end", text="")  # dummy child for expand arrow
            else:
                shape_str = self._format_shape(child["shape"])
                label = msg("  {0}  [{1}]", child["name"], shape_str)
                self.tree.insert(
                    parent_iid or "", "end", text=label, tags=(child["path"], "dataset")
                )
        self._loaded_groups.add(parent_path)

    def select_path(self, path: str, notify: bool = True) -> bool:
        """Expand ancestors through the lazy model and select the node at path."""
        normalized_path = path.strip("/")
        if not normalized_path:
            return False

        parent_path = ""
        parent_iid = ""
        parts = normalized_path.split("/")
        target_iid = None
        for part_index, part in enumerate(parts):
            self._lazy_load_children(parent_path, parent_iid)
            child_path = f"{parent_path}/{part}" if parent_path else part
            target_iid = next(
                (
                    iid
                    for iid in self.tree.get_children(parent_iid)
                    if self.tree.item(iid, "tags") and self.tree.item(iid, "tags")[0] == child_path
                ),
                None,
            )
            if target_iid is None:
                return False

            if part_index < len(parts) - 1:
                tags = self.tree.item(target_iid, "tags")
                if not tags or "group" not in tags:
                    return False
                if child_path not in self._loaded_groups:
                    children = self.tree.get_children(target_iid)
                    if children and not self.tree.item(children[0], "tags"):
                        self.tree.delete(children[0])
                    self._lazy_load_children(child_path, target_iid)
                self.tree.item(target_iid, open=True)
                parent_path = child_path
                parent_iid = target_iid

        if target_iid is None:
            return False
        if not notify:
            self._suppress_select_events = True
            self.after_idle(self._clear_select_suppression)
        self.tree.selection_set(target_iid)
        self.tree.focus(target_iid)
        self.tree.see(target_iid)
        return True

    def _clear_select_suppression(self):
        self._suppress_select_events = False

    def _format_shape(self, shape):
        if shape is None:
            return "?"
        return "×".join(str(s) for s in shape)

    def _on_node_open(self, event):
        if self._io_blocked:
            return
        node = self.tree.focus()
        if not node:
            return
        tags = self.tree.item(node, "tags")
        if not tags:
            return
        grp_path = tags[0]
        if "group" not in tags:
            return
        if grp_path in self._loaded_groups:
            return
        children = self.tree.get_children(node)
        if children:
            self.tree.delete(children[0])  # remove dummy
        self._lazy_load_children(grp_path, node)

    def _on_node_select(self, event):
        if self._io_blocked:
            return
        if self._suppress_select_events:
            return
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if not tags:
            return
        if "dataset" in tags:
            if self._on_dataset_select:
                self._on_dataset_select(tags[0])
        elif "group" in tags and self._on_group_select:
            self._on_group_select(tags[0])

    def _on_double_click(self, event):
        if self._io_blocked:
            return
        if self.tree.identify_row(event.y):
            return
        if self._on_blank_double_click:
            self._on_blank_double_click()
            return "break"

    def set_io_blocked(self, blocked: bool):
        self._io_blocked = bool(blocked)
        self.tree.state(["disabled"] if blocked else ["!disabled"])
