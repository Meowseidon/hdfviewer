import ast
import json
import tempfile
import time
import tkinter as tk
import unittest
from collections import Counter
from pathlib import Path
from string import Formatter
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from tk_support import HiddenTkTestCase

from app import App
from association_window import AssociationWindow
from file_association import Association, AssociationManager
from graph_window import GraphWindow
from hdf_io import HdfManager
from i18n import (
    DEFAULT_LANGUAGE,
    error_text,
    get_language,
    join_text,
    load_language,
    msg,
    render,
    set_language,
)
from localized_ui import messagebox, simpledialog, ttk
from repair_window import RepairWindow
from search import SearchSummary, iter_name_matches
from translations import ZH


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


class TranslationTests(unittest.TestCase):
    def setUp(self):
        previous = get_language()
        self.addCleanup(set_language, previous)
        set_language("zh_CN")

    def test_default_and_preference_round_trip(self):
        self.assertEqual(DEFAULT_LANGUAGE, "zh_CN")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            with patch("i18n.settings_path", return_value=path):
                load_language()
                self.assertEqual(get_language(), "zh_CN")
                self.assertFalse(path.exists())
                path.write_text('{"other": 42}', encoding="utf-8")
                set_language("en", persist=True)
                self.assertEqual(json.loads(path.read_text())["other"], 42)
                set_language("zh_CN")
                load_language()
                self.assertEqual(get_language(), "en")
                self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_missing_corrupt_or_unknown_preference_uses_chinese(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            with patch("i18n.settings_path", return_value=path):
                for content in ("{broken", "[]", '{"language": "unknown"}', "{}"):
                    path.write_text(content, encoding="utf-8")
                    set_language("en")
                    load_language()
                    self.assertEqual(get_language(), "zh_CN")

    def test_nested_messages_and_data_are_not_confused(self):
        value = msg("Opened: {0}", "Save/{中文}.hdf")
        self.assertEqual(render(value), "已打开：Save/{中文}.hdf")
        combined = join_text("\n", (msg("Scope: {0}", msg("Current Page")), value))
        self.assertIn("范围：当前切片", render(combined))
        self.assertIs(msg(combined), combined)
        set_language("en")
        self.assertEqual(render(value), "Opened: Save/{中文}.hdf")
        self.assertIn("Scope: Current Page", render(combined))

    def test_application_errors_keep_translatable_arguments(self):
        manager = HdfManager()
        with self.assertRaises(ValueError) as caught:
            manager._validate_object_name("")
        source = error_text(caught.exception)
        self.assertEqual(render(source), "名称不能为空")
        wrapped = msg("Cannot draw graph: {0}", ValueError(msg("Unknown graph preset")))
        self.assertEqual(render(wrapped), "无法绘制图表：未知绘图预设")
        unknown = ValueError("library diagnostic: /Save")
        self.assertEqual(render(error_text(unknown)), str(unknown))
        set_language("en")
        self.assertEqual(render(source), "The name cannot be empty")

    def test_catalog_preserves_all_format_fields(self):
        def fields(text):
            return Counter(
                (name, spec, conversion)
                for _, name, spec, conversion in Formatter().parse(text)
                if name is not None
            )

        for english, chinese in ZH.items():
            with self.subTest(source=english):
                self.assertEqual(fields(english), fields(chinese))

    def test_user_facing_message_templates_have_translations(self):
        # Compositional templates, file/registry identifiers and numeric units
        # deliberately contain no translated prose.
        opaque = {
            "{0:.0f} {1}",
            "{0:.1f} {1}",
            "{0}: {1} = {2:g}",
            "clipboard-{0}.h5",
            "Software\\Classes\\{0}",
            "Software\\Classes\\{0}\\Application",
            "Software\\Classes\\{0}\\shell\\open\\command",
            ".__hdfviewer_{0}",
        }
        for path in Path(__file__).resolve().parents[1].glob("*.py"):
            if path.stem in {"i18n", "translations", "localized_ui"}:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "msg"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                ):
                    source = node.args[0].value
                    prose = "".join(literal for literal, _, _, _ in Formatter().parse(source))
                    if any(character.isalpha() for character in prose):
                        with self.subTest(file=path.name, line=node.lineno):
                            self.assertTrue(source in ZH or source in opaque, source)


class LanguageUiTests(HiddenTkTestCase):
    def setUp(self):
        super().setUp()
        set_language("zh_CN")
        self.app = App()
        self.root = self.app.root
        self.addCleanup(self._cleanup_app)

    def _cleanup_app(self):
        self.app.hdf.close()
        self.root.update_idletasks()
        for callback in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.tk.call("after", "cancel", callback)
        self.root.destroy()

    def test_default_menus_and_repeat_switch_preserve_unsaved_table(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "Save.h5"
            with h5py.File(path, "w") as hdf:
                hdf["Save"] = np.arange(24).reshape(2, 3, 4)
            self.app._open_file(str(path))
            self.app._on_dataset_selected("Save")
            panel = self.app.table_panel
            panel._sheet.set_cell_data(0, 0, "123")
            panel._on_sheet_modified()
            undo = list(panel._sheet.MT.undo_stack)
            selected = self.app.tree_panel.tree.selection()
            generation = self.app._file_generation
            self.assertIn("查看与编辑器", self.root.title())
            self.assertEqual(self.app._statistics_menu.entrycget(0, "label"), "当前切片")
            for language in ("en", "zh_CN", "en", "zh_CN"):
                set_language(language)
                self.assertEqual(panel._sheet.get_cell_data(0, 0), "123")
                self.assertEqual(list(panel._sheet.MT.undo_stack), undo)
                self.assertEqual(self.app.tree_panel.tree.selection(), selected)
                self.assertEqual(self.app._file_generation, generation)
                self.assertTrue(panel.is_dirty)
                self.assertEqual(panel.current_dataset, "Save")
                self.assertEqual(self.app._language_var.get(), language)
            self.assertEqual(panel._sheet.ops.copy_label, "复制")
            self.assertIn("形状", panel._info_bar.cget("text"))
            self.assertIn("已修改", panel._status_bar.cget("text"))
            with h5py.File(path, "r") as hdf:
                self.assertEqual(hdf["Save"][0, 0, 0], 0)
            self.app.hdf.close()

    def test_search_results_statistics_and_input_update_in_place(self):
        self.app._show_find()
        find = self.app._find_window
        find.query_var.set("Save")
        find.mode_var.set("data")
        results = list(
            iter_name_matches(({"name": "Save", "path": "Save", "type": "dataset"},), "Save")
        )
        find.add_results(results)
        iid = find.results.get_children()[0]
        find.results.selection_set(iid)
        find.finish(SearchSummary(1, 1, 1, 1, (), False))
        stats = self.app._get_statistics_window()
        stats.show_result("Save", "Current Page", (2,), {"Zero": 2, "Total": 3})
        self.assertIn("数据集", find.results.item(iid, "values")[1])
        self.assertEqual(stats._highlight_buttons["Zero"].cget("text"), "零值：2")
        set_language("en")
        self.assertEqual(find.query_var.get(), "Save")
        self.assertEqual(find.mode_var.get(), "data")
        self.assertEqual(find.results.selection(), (iid,))
        self.assertEqual(find.results.item(iid, "values")[0], "/Save")
        self.assertIn("Dataset", find.results.item(iid, "values")[1])
        self.assertIn("Found 1 matches", find.status_label.cget("text"))
        self.assertIn("Scope: Current Page", stats.status_label.cget("text"))
        self.assertEqual(stats._highlight_buttons["Zero"].cget("text"), "Zero: 2")
        self.assertIn("Click a statistic", stats.output.get("1.0", "end"))

    def test_combobox_presents_translation_and_retains_canonical_enum(self):
        variable = tk.StringVar(self.root, value="Auto")
        combo = ttk.Combobox(
            self.root, textvariable=variable, values=("Auto", "Manual"), state="readonly"
        )
        self.assertEqual(combo.get(), "自动")
        combo.current(1)
        self.assertEqual(variable.get(), "Manual")
        set_language("en")
        self.assertEqual(combo.get(), "Manual")
        variable.set("Auto")
        set_language("zh_CN")
        self.assertEqual(combo.get(), "自动")
        self.assertEqual(variable.get(), "Auto")
        combo.destroy()
        variable.set("Manual")  # Destroy removes the model trace.

    def test_repair_and_association_outputs_retranslate_without_reloading(self):
        repair = RepairWindow(self.root, initial_source="Save.hdf")
        repair.exclusions.insert("1.0", "/Save")
        repair.status.set(msg("Scanning /{0}", "Save"))
        repair.findings.configure(state="normal")
        repair.findings.insert("1.0", msg("Metadata scan passed ({0} objects).", 5))
        repair.findings.configure(state="disabled")
        with tempfile.TemporaryDirectory() as folder:
            manager = AssociationManager(Path(folder) / "association.json")
            with patch(
                "association_window.current_association", return_value=Association("", "", "", "")
            ) as query:
                association = AssociationWindow(self.root, manager)
                self.assertEqual(association.current_text.get(), "未设置默认程序")
                set_language("en")
                self.assertEqual(query.call_count, 1)
                self.assertEqual(association.current_text.get(), "No default application")
                self.assertEqual(repair.status.get(), "Scanning /Save")
                self.assertIn(
                    "Metadata scan passed (5 objects).", repair.findings.get("1.0", "end")
                )
                self.assertEqual(repair.exclusions.get("1.0", "end").strip(), "/Save")
                self.assertEqual(repair.source.get(), "Save.hdf")
                association.close()
        repair.close()

    def test_graph_labels_retranslate_without_rendering_or_resetting_zoom(self):
        snapshot = (0, "Save", (), np.array([[-100.0, 0.0, 1.0], [-1.0, 0.0, 100.0]]), "Save.hdf")
        graph = GraphWindow(self.root, lambda: snapshot)
        self.addCleanup(graph.close)
        deadline = time.monotonic() + 10
        while not graph._ready and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.assertTrue(graph._ready, graph.status.cget("text"))
        self.assertIn("列索引", graph.axes.get_xlabel())
        self.assertIn("对数", graph.axes.get_title())
        self.assertIn("正值", graph.figure._suptitle.get_text())
        graph.axes.set_xlim(0.2, 1.6)
        axes, generation = graph.axes, graph._generation
        graph._hover(SimpleNamespace(inaxes=axes, xdata=0, ydata=0))
        set_language("en")
        self.assertIs(graph.axes, axes)
        self.assertEqual(graph.axes.get_xlim(), (0.2, 1.6))
        self.assertEqual(graph._generation, generation)
        self.assertEqual(graph.scale.get(), "Log10")
        self.assertEqual(graph.axes.get_xlabel(), "Column index (axis 1)")
        self.assertIn("Positive", graph.figure._suptitle.get_text())
        self.assertIn("Original index", graph.hover.cget("text"))
        set_language("zh_CN")
        self.assertIn("原始索引", graph.hover.cget("text"))
        with patch("graph_window.render_matrix", side_effect=AssertionError("must not rerender")):
            set_language("en")
        self.assertTrue(graph.image_bytes().startswith(b"\x89PNG"))

    def test_language_menu_persists_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            with patch("i18n.settings_path", return_value=path):
                self.app._change_language("en")
                self.assertEqual(json.loads(path.read_text())["language"], "en")
                self.assertEqual(self.app._language_var.get(), "en")
                self.assertEqual(self.root.title(), "HDF Viewer/Editor")

    def test_modal_buttons_and_default_cancel_semantics_are_localized(self):
        observed = []

        def choose_no():
            dialogs = [
                child for child in self.root.winfo_children() if isinstance(child, tk.Toplevel)
            ]
            dialog = dialogs[-1]
            buttons = [child for child in descendants(dialog) if child.winfo_class() == "TButton"]
            observed.extend(
                (button.cget("text"), str(button.cget("default"))) for button in buttons
            )
            next(button for button in buttons if button.cget("text") == "否").invoke()

        self.root.after(10, choose_no)
        with patch.object(tk.Misc, "wait_visibility"):
            result = messagebox.askyesno(
                msg("Delete"),
                msg("Delete {0}", msg("Group")),
                default=messagebox.NO,
                icon="warning",
                parent=self.root,
            )
        self.assertFalse(result)
        self.assertEqual(observed, [("是", "normal"), ("否", "active")])

    def test_string_dialog_preserves_input_when_language_changes(self):
        observed = []

        def submit():
            dialog = next(
                child for child in self.root.winfo_children() if isinstance(child, tk.Toplevel)
            )
            dialog.entry.delete(0, "end")
            dialog.entry.insert(0, "Save/中文")
            set_language("en")
            observed.extend(
                child.cget("text")
                for child in descendants(dialog)
                if child.winfo_class() == "TButton"
            )
            dialog.ok()

        self.root.after(10, submit)
        with patch.object(tk.Misc, "wait_visibility"):
            value = simpledialog.askstring(
                msg("Rename"),
                msg("New name for /{0}:", "Save"),
                initialvalue="Save",
                parent=self.root,
            )
        self.assertEqual(value, "Save/中文")
        self.assertEqual(observed, ["OK", "Cancel"])


if __name__ == "__main__":
    unittest.main()
