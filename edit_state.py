import os

from i18n import msg


class EditState:
    def __init__(self):
        self._dirty: set[str] = set()
        self._file: str | None = None
        self._just_saved: bool = False

    def open(self, path: str):
        self._file = os.path.abspath(path)
        self._dirty.clear()
        self._just_saved = False

    @property
    def file(self) -> str | None:
        return self._file

    @property
    def file_basename(self) -> str:
        return os.path.basename(self._file) if self._file else msg("(no file)")

    def mark_dirty(self, dataset_path: str):
        self._dirty.add(dataset_path)
        self._just_saved = False

    def mark_clean(self, dataset_path: str | None = None):
        if dataset_path:
            self._dirty.discard(dataset_path)
        else:
            self._dirty.clear()
        if not self._dirty:
            self._just_saved = True

    def is_dirty(self, dataset_path: str | None = None) -> bool:
        if dataset_path:
            return dataset_path in self._dirty
        return bool(self._dirty)

    @property
    def dirty_datasets(self) -> set[str]:
        return self._dirty.copy()

    def any_dirty(self) -> bool:
        return bool(self._dirty)
