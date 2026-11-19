"""Share copied HDF objects between HDF Viewer processes.

The system clipboard only carries a small token; the copied object lives in a
temporary HDF5 file next to it. A second window reads the token, opens the
spool file, and rebuilds the in-memory clipboard item. Nothing but a path is
trusted from the clipboard, and that path must stay inside the spool folder.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import h5py
import numpy as np

from hdf_clipboard import (
    ClipboardDataset,
    ClipboardError,
    ClipboardGroup,
    ClipboardObject,
    capture_object,
)
from hdf_io import HdfManager
from i18n import msg

PREFIX = "HDFVIEWER-CLIPBOARD:"
VERSION = 1
SPOOL_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
SPOOL_MAX_FILES = 20


@dataclass(frozen=True)
class ClipboardToken:
    path: str
    name: str
    kind: str
    created: float


def spool_directory() -> Path:
    directory = Path(tempfile.gettempdir()) / "hdfviewer-clipboard"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_token(text: str | None) -> bool:
    return bool(text) and text.startswith(PREFIX)


def _inside_spool(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(spool_directory().resolve())
    except OSError:
        return False


def parse_token(text: str | None) -> ClipboardToken | None:
    if not is_token(text):
        return None
    try:
        payload = json.loads(text[len(PREFIX) :])
    except (TypeError, ValueError) as exc:
        raise ClipboardError(msg("The HDF clipboard data is not readable")) from exc
    if not isinstance(payload, dict) or payload.get("version") != VERSION:
        raise ClipboardError(msg("The HDF clipboard data uses an unsupported version"))
    name = payload.get("name")
    if not isinstance(name, str) or not name or "/" in name:
        raise ClipboardError(msg("The HDF clipboard object name is invalid"))
    path = Path(str(payload.get("path", "")))
    if not _inside_spool(path):
        raise ClipboardError(msg("The HDF clipboard file is outside the temporary folder"))
    try:
        created = float(payload.get("created", 0) or 0)
    except (TypeError, ValueError):
        created = 0.0
    return ClipboardToken(
        path=str(path),
        name=name,
        kind=str(payload.get("kind", "")),
        created=created,
    )


def token_path(text: str | None) -> str | None:
    try:
        token = parse_token(text)
    except ClipboardError:
        return None
    return token.path if token is not None else None


def _publish_file(item: ClipboardObject) -> Path:
    path = spool_directory() / f"clipboard-{uuid4().hex}.h5"
    with h5py.File(path, "w"):
        pass
    manager = HdfManager()
    try:
        manager.open(str(path))
        manager.paste_object("", item)
        manager.save(datasets=set())
    except Exception:
        manager.close()
        path.unlink(missing_ok=True)
        raise
    finally:
        manager.close()
    return path


def publish(item: ClipboardObject) -> str:
    """Write item to the spool and return the text to put on the clipboard."""
    if not isinstance(item, (ClipboardGroup, ClipboardDataset)):
        raise ClipboardError(msg("Only Groups and Datasets can be shared between windows"))
    path = _publish_file(item)
    try:
        payload = {
            "version": VERSION,
            "path": str(path),
            "name": item.name,
            "kind": "group" if isinstance(item, ClipboardGroup) else "dataset",
            "created": time.time(),
        }
        return PREFIX + json.dumps(payload, ensure_ascii=False)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def load(text: str | None) -> ClipboardObject:
    """Rebuild an in-memory clipboard item from a system clipboard token."""
    token = parse_token(text)
    if token is None:
        raise ClipboardError(msg("The clipboard does not contain an HDF object"))
    path = Path(token.path)
    if not path.is_file():
        raise ClipboardError(
            msg("The copied HDF data is no longer available; copy the object again")
        )
    try:
        with h5py.File(path, "r") as hdf:
            if token.name not in hdf:
                raise ClipboardError(
                    msg("The copied HDF object is missing from its temporary file")
                )
            root = hdf[token.name]

            def read_data(display_path: str) -> np.ndarray:
                dataset = hdf[display_path]
                raw = dataset[()] if dataset.ndim == 0 else dataset[:]
                return np.asarray(raw, dtype=dataset.dtype)

            return capture_object(root, token.name, read_data)
    except ClipboardError:
        raise
    except Exception as exc:
        raise ClipboardError(msg("Cannot read the copied HDF data: {0}", exc)) from exc


def cleanup_spool(exempt_path: str | None = None, max_age_seconds: int = SPOOL_MAX_AGE_SECONDS):
    """Remove old spool files, keeping the file the clipboard still points at."""
    directory = spool_directory()
    deadline = time.time() - max_age_seconds
    exempt = Path(exempt_path) if exempt_path else None
    remaining: list[tuple[float, Path]] = []
    for entry in directory.iterdir():
        if not entry.is_file() or entry.suffix != ".h5":
            continue
        if exempt is not None and entry == exempt:
            continue
        try:
            modified = entry.stat().st_mtime
        except OSError:
            continue
        if modified < deadline:
            try:
                entry.unlink()
            except OSError:
                pass
        else:
            remaining.append((modified, entry))
    remaining.sort()
    for _, entry in remaining[:-SPOOL_MAX_FILES]:
        try:
            entry.unlink()
        except OSError:
            pass
