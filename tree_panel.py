import tkinter as tk
from tkinter import ttk


class TreePanel(ttk.Frame):
    def __init__(self, parent, on_dataset_select=None, on_delete=None):
        super().__init__(parent)
        self._on_dataset_select = on_dataset_select
        self._on_delete = on_delete
        self._hdf = None
        self._loaded_groups: set[str] = set()
        self._suppress_select_events = False

        self.tree = ttk.Treeview(self, show="tree")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewOpen>>", self._on_node_open)
        self.tree.bind("<<TreeviewSelect>>", self._on_node_select)
        self.tree.bind("<Button-3>", self._show_context_menu)
        self.tree.bind("<Delete>", self._delete_selected)
        self._context_menu = tk.Menu(self, tearoff=False)
        self._context_menu.add_command(label="Delete...", command=self._delete_selected)

    def _show_context_menu(self, event):
        node = self.tree.identify_row(event.y)
        if not node or not self.tree.item(node, "tags"):
            return
        self.tree.selection_set(node)
        self.tree.focus(node)
        try:
            self._context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self._context_menu.grab_release()

    def _delete_selected(self, event=None):
        selection = self.tree.selection()
        if selection and self._on_delete:
            tags = self.tree.item(selection[0], "tags")
            if tags and len(tags) >= 2:
                self._on_delete(tags[0], tags[1])
        return "break"

    def load_hdf(self, hdf_manager):
        self._hdf = hdf_manager
        self._loaded_groups.clear()
        self.tree.delete(*self.tree.get_children())
        if not hdf_manager.is_open:
            return
        self._lazy_load_children("")

    def _lazy_load_children(self, parent_path: str, parent_iid: str | None = None):
        if parent_path in self._loaded_groups:
            return
        children = self._hdf.get_children(parent_path)
        for child in children:
            if child["type"] == "group":
                node_id = self.tree.insert(
                    parent_iid or "",
                    "end",
                    text=f"  {child['name']}",
                    image="",
                    open=False,
                    tags=(child["path"], "group"),
                )
                self.tree.insert(node_id, "end", text="")  # dummy child for expand arrow
            else:
                shape_str = self._format_shape(child["shape"])
                label = f"  {child['name']}  [{shape_str}]"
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
        if self._suppress_select_events:
            return
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if not tags or "dataset" not in tags:
            return
        ds_path = tags[0]
        if self._on_dataset_select:
            self._on_dataset_select(ds_path)
