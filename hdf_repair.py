"""Rebuild readable HDF5 objects into a separately verified file."""

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import h5py
import numpy as np

from i18n import error_text, msg
from search import iter_block_slices

VERIFY_BLOCK_BYTES = 16 * 1024 * 1024


class RepairCancelled(Exception):
    pass


@dataclass(frozen=True)
class RepairIssue:
    path: str
    error: str


@dataclass(frozen=True)
class RepairScan:
    source: str
    size: int
    mtime_ns: int
    issues: tuple[RepairIssue, ...]
    objects: int


def _check_cancel(cancel_event: Event | None):
    if cancel_event is not None and cancel_event.is_set():
        raise RepairCancelled(msg("Repair cancelled; no result was published."))


def _has_references(dtype: np.dtype) -> bool:
    dtype = np.dtype(dtype)
    if h5py.check_dtype(ref=dtype) is not None:
        return True
    if dtype.fields:
        return any(_has_references(field[0]) for field in dtype.fields.values())
    if dtype.subdtype:
        return _has_references(dtype.subdtype[0])
    vlen = h5py.check_dtype(vlen=dtype)
    return vlen not in (None, str, bytes) and _has_references(np.dtype(vlen))


def _check_object(obj):
    for name in obj.attrs:
        if _has_references(obj.attrs.get_id(name).dtype):
            raise ValueError(
                msg("Object/region references in attribute '{0}' are unsupported", name)
            )
        obj.attrs[name]
    if isinstance(obj, h5py.Dataset):
        if _has_references(obj.dtype):
            raise ValueError(msg("Object/region reference Datasets are unsupported"))
        if obj.is_virtual or obj.external:
            raise ValueError(msg("Virtual/external-storage Datasets are unsupported"))
        obj.shape
        obj.id.get_storage_size()


def scan_hdf(
    source: str,
    *,
    cancel_event: Event | None = None,
    on_progress: Callable[[str], None] = lambda _text: None,
) -> RepairScan:
    """Inspect metadata independently per branch; never follow symbolic links."""
    source_path = Path(source).resolve(strict=True)
    before = source_path.stat()
    issues = []
    seen = set()
    objects = 0
    with h5py.File(source_path, "r") as hdf:

        def walk(path):
            nonlocal objects
            _check_cancel(cancel_event)
            on_progress(msg("Scanning /{0}", path))
            try:
                obj = hdf[path] if path else hdf
                _check_object(obj)
                address = h5py.h5o.get_info(obj.id).addr
                if address in seen:
                    return
                seen.add(address)
                objects += 1
                if isinstance(obj, h5py.Group):
                    names = list(obj.keys())
                    for name in names:
                        child = f"{path}/{name}" if path else name
                        try:
                            link = obj.get(name, getlink=True)
                        except Exception as exc:
                            issues.append(RepairIssue("/" + child, error_text(exc)))
                            continue
                        if isinstance(link, h5py.HardLink):
                            walk(child)
            except RepairCancelled:
                raise
            except Exception as exc:
                issues.append(RepairIssue("/" + path, error_text(exc)))

        walk("")
    after = source_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(
            msg("Source changed while scanning; scan it again after writing has stopped")
        )
    return RepairScan(str(source_path), after.st_size, after.st_mtime_ns, tuple(issues), objects)


def _excluded(path: str, exclusions: tuple[str, ...]) -> bool:
    return any(path == item or path.startswith(item + "/") for item in exclusions)


def _hash_file(path: Path, cancel_event, on_progress):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            _check_cancel(cancel_event)
            block = stream.read(VERIFY_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            on_progress(
                msg(
                    "Hashing {0}: {1:,} / {2:,} bytes",
                    path.name,
                    stream.tell(),
                    path.stat().st_size,
                )
            )
    return digest.hexdigest()


def _update_digest(digest, value):
    if isinstance(value, h5py.Empty):
        digest.update(b"null:" + str(value.dtype).encode())
        return
    array = np.asarray(value)
    if array.dtype.fields:
        for field in array.dtype.names:
            _update_digest(digest, array[field])
    elif array.dtype.hasobject:
        for item in array.flat:
            if isinstance(item, (str, bytes)):
                payload = item.encode("utf-8") if isinstance(item, str) else item
                digest.update(b"s" if isinstance(item, str) else b"b")
                digest.update(len(payload).to_bytes(8, "little"))
                digest.update(payload)
            else:
                nested = np.asarray(item)
                digest.update(str((nested.shape, nested.dtype.str)).encode())
                _update_digest(digest, nested)
    else:
        digest.update(array.tobytes())


def _verify_attrs(left, right):
    if set(left.attrs) != set(right.attrs):
        raise ValueError(msg("Attribute names differ"))
    for name in left.attrs:
        a, b = left.attrs.get_id(name), right.attrs.get_id(name)
        if a.shape != b.shape or a.get_type() != b.get_type():
            raise ValueError(msg("Attribute type/shape differs: {0}", name))
        hashes = [hashlib.sha256(), hashlib.sha256()]
        for digest, value in zip(hashes, (left.attrs[name], right.attrs[name])):
            _update_digest(digest, value)
        if hashes[0].digest() != hashes[1].digest():
            raise ValueError(msg("Attribute value differs: {0}", name))


def rebuild_hdf(
    source: str,
    target: str,
    exclusions: Iterable[str] = (),
    *,
    scan: RepairScan | None = None,
    cancel_event: Event | None = None,
    on_progress: Callable[[str], None] = lambda _text: None,
) -> dict:
    """Copy explicit surviving branches, verify all data, then publish without overwrite."""
    source_path = Path(source).resolve(strict=True)
    target_path = Path(target).resolve()
    report_path = target_path.with_name(target_path.name + ".repair.json")
    if target_path == source_path or target_path.exists() or report_path.exists():
        raise ValueError(
            msg("Choose a new output filename; the source and existing files cannot be overwritten")
        )
    requested_paths = tuple(sorted({item.strip().strip("/") for item in exclusions}))
    excluded_paths = tuple(
        item
        for item in requested_paths
        if not any(item.startswith(parent + "/") for parent in requested_paths if item != parent)
    )
    if any(
        not item or any(part in ("", ".", "..") for part in item.split("/"))
        for item in excluded_paths
    ):
        raise ValueError(msg("Exclusions must be absolute object paths below the root Group"))
    scan = scan or scan_hdf(str(source_path), cancel_event=cancel_event, on_progress=on_progress)
    before = source_path.stat()
    if (scan.source, scan.size, scan.mtime_ns) != (
        str(source_path),
        before.st_size,
        before.st_mtime_ns,
    ):
        raise RuntimeError(msg("Source changed since scanning; scan it again"))
    unresolved = [
        issue.path for issue in scan.issues if not _excluded(issue.path.strip("/"), excluded_paths)
    ]
    if unresolved:
        raise ValueError(
            msg(
                "Unreadable/unsupported paths must be explicitly excluded: {0}",
                ", ".join(unresolved),
            )
        )
    source_hash = _hash_file(source_path, cancel_event, on_progress)
    fd, temporary = tempfile.mkstemp(prefix=".hdf-rebuild-", suffix=".h5", dir=target_path.parent)
    os.close(fd)
    temporary_path = Path(temporary)
    temporary_report = temporary_path.with_suffix(".json")
    report = {
        "source": str(source_path),
        "output": str(target_path),
        "excluded_paths": ["/" + item for item in excluded_paths],
        "scan_issues": [vars(issue) for issue in scan.issues],
        "source_sha256": source_hash,
        "datasets": [],
        "symbolic_links": [],
        "dataset_hash_algorithm": "SHA-256 of concatenated per-block SHA-256 digests",
        "verify_block_bytes": VERIFY_BLOCK_BYTES,
    }
    try:
        with h5py.File(source_path, "r") as original, h5py.File(temporary_path, "w") as rebuilt:
            for path in excluded_paths:
                parent, _, name = path.rpartition("/")
                if original[parent or "/"].get(name, getlink=True) is None:
                    raise ValueError(msg("Excluded path does not exist: /{0}", path))
            seen = {h5py.h5o.get_info(original.id).addr: "/"}
            retained = [""]

            def copy_attrs(left, right):
                for name in left.attrs:
                    right.attrs.create(name, left.attrs[name], dtype=left.attrs.get_id(name).dtype)

            def copy_group(left, right, path):
                copy_attrs(left, right)
                for name in left:
                    _check_cancel(cancel_event)
                    child = f"{path}/{name}" if path else name
                    if _excluded(child, excluded_paths):
                        continue
                    on_progress(msg("Copying /{0}", child))
                    link = left.get(name, getlink=True)
                    if isinstance(link, (h5py.SoftLink, h5py.ExternalLink)):
                        right[name] = link
                        report["symbolic_links"].append("/" + child)
                        continue
                    obj = left[name]
                    _check_object(obj)
                    address = h5py.h5o.get_info(obj.id).addr
                    retained.append(child)
                    if address in seen:
                        right[name] = rebuilt[seen[address]]
                        continue
                    seen[address] = child
                    if isinstance(obj, h5py.Group):
                        tracked = bool(
                            obj.id.get_create_plist().get_link_creation_order()
                            & h5py.h5p.CRT_ORDER_TRACKED
                        )
                        copy_group(obj, right.create_group(name, track_order=tracked), child)
                    else:
                        try:
                            original.copy(obj, right, name=name)
                        except Exception as exc:
                            raise RuntimeError(msg("Cannot copy /{0}: {1}", child, exc)) from exc

            copy_group(original, rebuilt, "")
            rebuilt.flush()

        # Reopen after closing the writer, so verification reads the saved file.
        with h5py.File(source_path, "r") as original, h5py.File(temporary_path, "r") as rebuilt:
            address_map = {}
            for path in retained:
                _check_cancel(cancel_event)
                on_progress(msg("Verifying /{0}", path))
                left, right = original[path or "/"], rebuilt[path or "/"]
                try:
                    if type(left) is not type(right):
                        raise ValueError(msg("Object type differs"))
                    src_address, dst_address = (
                        h5py.h5o.get_info(left.id).addr,
                        h5py.h5o.get_info(right.id).addr,
                    )
                    if address_map.setdefault(src_address, dst_address) != dst_address:
                        raise ValueError(msg("Hard-link identity differs"))
                    _verify_attrs(left, right)
                    if isinstance(left, h5py.Group):
                        expected = {
                            name
                            for name in left
                            if not _excluded(f"{path}/{name}".lstrip("/"), excluded_paths)
                        }
                        if expected != set(right):
                            raise ValueError(msg("Group members differ"))
                        for name in expected:
                            a, b = left.get(name, getlink=True), right.get(name, getlink=True)
                            if (
                                type(a) is not type(b)
                                or getattr(a, "path", None) != getattr(b, "path", None)
                                or getattr(a, "filename", None) != getattr(b, "filename", None)
                            ):
                                raise ValueError(msg("Link differs: {0}", name))
                    elif isinstance(left, h5py.Dataset):
                        if left.shape != right.shape or left.id.get_type() != right.id.get_type():
                            raise ValueError(msg("Dataset type/shape differs"))
                        for prop in (
                            "chunks",
                            "maxshape",
                            "compression",
                            "compression_opts",
                            "shuffle",
                            "fletcher32",
                            "scaleoffset",
                        ):
                            if getattr(left, prop) != getattr(right, prop):
                                raise ValueError(msg("Dataset storage setting differs: {0}", prop))
                        hashes = [hashlib.sha256(), hashlib.sha256()]
                        if left.shape is not None:
                            elements = (
                                1
                                if left.dtype.hasobject
                                else max(1, VERIFY_BLOCK_BYTES // max(1, left.dtype.itemsize))
                            )
                            for selector in iter_block_slices(left.shape, elements):
                                _check_cancel(cancel_event)
                                a, b = hashlib.sha256(), hashlib.sha256()
                                _update_digest(a, left[selector])
                                _update_digest(b, right[selector])
                                if a.digest() != b.digest():
                                    raise ValueError(
                                        msg("Dataset content differs at {0}", selector)
                                    )
                                hashes[0].update(a.digest())
                                hashes[1].update(b.digest())
                        report["datasets"].append(
                            {
                                "path": "/" + path,
                                "shape": left.shape,
                                "dtype": str(left.dtype),
                                "content_sha256": hashes[0].hexdigest(),
                            }
                        )
                    elif left.id != right.id:
                        raise ValueError(msg("Named datatype differs"))
                except Exception as exc:
                    raise RuntimeError(msg("Verification failed at /{0}: {1}", path, exc)) from exc
        final_hash = _hash_file(source_path, cancel_event, on_progress)
        after = source_path.stat()
        if final_hash != source_hash or (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise RuntimeError(msg("Source changed during rebuilding; result was discarded"))
        report.update(
            source_unchanged=True,
            dataset_count=len(report["datasets"]),
            output_bytes=temporary_path.stat().st_size,
            output_sha256=_hash_file(temporary_path, cancel_event, on_progress),
        )
        temporary_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _check_cancel(cancel_event)
        # Hard-link publication is atomic and cannot replace an existing filename.
        os.link(temporary_path, target_path)
        try:
            os.link(temporary_report, report_path)
        except Exception:
            if target_path.exists() and os.path.samefile(temporary_path, target_path):
                target_path.unlink()
            raise
        return report
    finally:
        temporary_path.unlink(missing_ok=True)
        temporary_report.unlink(missing_ok=True)
