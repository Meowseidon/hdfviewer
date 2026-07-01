import tkinter as tk
from tkinter import ttk


class TreePanel(ttk.Frame):
    def __init__(self, parent, on_dataset_select=None):
        super().__init__(parent)
        self._on_dataset_select = on_dataset_select
        self._hdf = None
        self._loaded_groups: set[str] = set()

        self.tree = ttk.Treeview(self, show="tree")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewOpen>>", self._on_node_open)
        self.tree.bind("<<TreeviewSelect>>", self._on_node_select)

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
                    parent_iid or "", "end",
                    text=f"  {child['name']}",
                    image="", open=False,
                    tags=(child["path"], "group")
                )
                self.tree.insert(node_id, "end", text="")  # dummy child for expand arrow
            else:
                shape_str = self._format_shape(child["shape"])
                label = f"  {child['name']}  [{shape_str}]"
                self.tree.insert(
                    parent_iid or "", "end",
                    text=label,
                    tags=(child["path"], "dataset")
                )
        self._loaded_groups.add(parent_path)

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
        sel = self.tree.selection()
        if not sel:
            return
        tags = self.tree.item(sel[0], "tags")
        if not tags or "dataset" not in tags:
            return
        ds_path = tags[0]
        if self._on_dataset_select:
            self._on_dataset_select(ds_path)
