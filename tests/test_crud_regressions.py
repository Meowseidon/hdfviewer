import numpy as np
from crud_support import CrudFixture


class CrudRegressionTests(CrudFixture):
    """Persisted behavior for defects reported in the CRUD audit."""

    def test_update_page_then_next_preserves_other_pages(self):
        self.select("group/volume")
        self.edit(0, 0, "999")
        self.panel._dim_step(2, 1)
        self.save()
        expected = self.volume.copy()
        expected[0, 0, 0] = 999
        np.testing.assert_array_equal(self.persisted("group/volume"), expected)

    def test_update_page_then_search_jump_preserves_other_pages(self):
        self.select("group/volume")
        self.edit(0, 0, "999")
        self.assertTrue(self.panel.navigate_to_index("group/volume", (1, 2, 3)))
        self.save()
        expected = self.volume.copy()
        expected[0, 0, 0] = 999
        np.testing.assert_array_equal(self.persisted("group/volume"), expected)
