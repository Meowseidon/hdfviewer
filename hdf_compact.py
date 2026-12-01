"""Stream the visible HDF tree into an empty file without a source-file scan."""

import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from hdf_clipboard import has_reference_dtype
from hdf_io import _StagedDataset, _StagedGroup
from hdf_repair import _check_object, _update_digest
from i18n import msg
from search import iter_block_slices

BLOCK_BYTES = 16 * 1024 * 1024
# Linear chunk iteration is one metadata pass; the index-based lookup costs a
# full lookup per chunk. Bound the materialised iterator to keep memory small.
MAX_ENUMERATED_CHUNKS = 1_000_000


def _digest(value):
    digest = hashlib.sha256()
    _update_digest(digest, value)
    return digest.hexdigest()


def _identity(obj):
    return ("file", h5py.h5o.get_info(obj.id).addr)


def _tracks_order(group):
    return bool(group.id.get_create_plist().get_link_creation_order() & h5py.h5p.CRT_ORDER_TRACKED)


def _destination_type(source):
    """Return the source datatype, making fixed strings safe to write.

    A NULLTERM fixed string cannot hold a value that fills its whole width
    (e.g. a one-byte string containing "yes"). Writing such a value through
    HDF5 stores NULs instead. NULLPAD keeps the bytes and reads back
    identically, so only that padding mode is changed.
    """
    type_id = source.id.get_type()
    if (
        type_id.get_class() == h5py.h5t.STRING
        and not type_id.is_variable_str()
        and type_id.get_strpad() == h5py.h5t.STR_NULLTERM
    ):
        safe = type_id.copy()
        safe.set_strpad(h5py.h5t.STR_NULLPAD)
        return safe
    return type_id


def _create_dataset(parent, name, source, shape):
    """Keep the entire filter pipeline and fill/allocation properties."""
    if shape is None:
        space = h5py.h5s.create(h5py.h5s.NULL)
    else:
        maximum = (
            tuple(
                h5py.h5s.UNLIMITED if limit is None else max(limit, size)
                for limit, size in zip(source.maxshape, shape)
            )
            if source.chunks is not None
            else shape
        )
        space = h5py.h5s.create_simple(shape, maximum)
    return h5py.Dataset(
        h5py.h5d.create(
            parent.id,
            name.encode("utf-8"),
            _destination_type(source),
            space,
            dcpl=source.id.get_create_plist(),
        )
    )


def _chunks(dataset):
    """Yield (logical offset, stored size) for each allocated chunk.

    h5py's per-index lookup performs one chunk-index search per call, which
    is orders of magnitude slower than a single linear iteration on files
    with many chunks. Fall back to the indexed API on older h5py/HDF5
    builds or for pathologically high chunk counts.
    """
    count = dataset.id.get_num_chunks()
    iterate = getattr(dataset.id, "chunk_iter", None)
    if iterate is not None and 0 < count <= MAX_ENUMERATED_CHUNKS:
        entries = []
        try:
            iterate(entries.append)
        except (RuntimeError, TypeError, NotImplementedError):
            pass
        else:
            for entry in entries:
                yield entry.chunk_offset, entry.size
            return
    for index in range(count):
        entry = dataset.id.get_chunk_info(index)
        yield entry.chunk_offset, entry.size


def write_rebuilt(manager, target, on_progress):
    """Write each retained object once; verify only the new file, in bounded blocks.

    A disk-backed manifest records expected block digests during the write. This
    avoids a metadata pre-scan, raw-file hashing, and rereading source data for
    verification. Deleted links are filtered before their objects are opened.
    """
    original = manager._file
    root = original["/"]
    seen = {_identity(root): "/"}
    deleted, renamed, staged_children, changed = set(), {}, {}, {}
    # Index only pending edits, not the file tree. Parent identities make edits
    # inside a multiply linked Group visible through every alias.
    for path in manager._deleted:
        actual = manager._actual_path(path)
        parent, _, name = actual.rpartition("/")
        deleted.add((_identity(original[parent or "/"]), name))
    for actual, display in manager._renamed.items():
        parent, _, name = actual.rpartition("/")
        renamed[(_identity(original[parent or "/"]), name)] = display.rsplit("/", 1)[-1]
    for path in sorted(manager._dirty):
        if manager._is_deleted(path) or manager._staged_resolve(path) is not None:
            continue
        if path in manager._cache:
            changed[_identity(original[manager._actual_path(path)])] = manager._cache[path]
    for path in sorted(manager._staged, key=lambda item: manager._staged[item].order):
        parent, _, name = path.rpartition("/")
        resolved = manager._staged_resolve(parent)
        identity = (
            ("staged", resolved[0])
            if resolved is not None
            else _identity(original[manager._actual_path(parent) or "/"])
        )
        staged_children.setdefault(identity, []).append((name, path))

    written_bytes, dataset_count = 0, 0
    target = Path(target)
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", dir=target.parent) as manifest:

        def record(*fields):
            manifest.write(json.dumps(fields) + "\n")

        def attrs(source, destination, staged=False):
            entries = (
                ((item.name, item.value, item.dtype) for item in source)
                if staged
                else (
                    (key, source.attrs[key], source.attrs.get_id(key).dtype) for key in source.attrs
                )
            )
            for key, value, dtype in entries:
                if has_reference_dtype(dtype):
                    raise ValueError(
                        msg("Structural editing is blocked by references in /{0}", key)
                    )
                destination.attrs.create(key, value, dtype=dtype)
                record("attribute", destination.name, key, _digest(value))

        def write_data(source, destination, raw_chunks=False):
            nonlocal written_bytes
            path = destination.name
            shape, dtype = destination.shape, destination.dtype
            record("dataset", path, shape, destination.id.get_type().encode().hex())
            if shape is None or any(size == 0 for size in shape):
                return
            if isinstance(source, h5py.Dataset) and not source.id.get_storage_size():
                return  # Keep unallocated fill-value datasets sparse.

            def block(selection):
                nonlocal written_bytes
                data = source[selection]
                destination[selection] = data
                record("data", path, [(s.start, s.stop) for s in selection], _digest(data))
                written_bytes += np.asarray(data).nbytes
                on_progress(msg("Writing {0}: {1:,} bytes processed", path, written_bytes))

            elements = 1024 if dtype.hasobject else max(1, BLOCK_BYTES // max(1, dtype.itemsize))
            if isinstance(source, h5py.Dataset) and source.chunks is not None:
                for offset, stored_size in _chunks(source):
                    if raw_chunks and not dtype.hasobject and stored_size <= BLOCK_BYTES:
                        mask, data = source.id.read_direct_chunk(offset)
                        destination.id.write_direct_chunk(offset, data, filter_mask=mask)
                        record("chunk", path, offset, mask, hashlib.sha256(data).hexdigest())
                        written_bytes += len(data)
                        on_progress(msg("Writing {0}: {1:,} bytes processed", path, written_bytes))
                    else:
                        local_shape = tuple(
                            min(chunk_size, size - start)
                            for chunk_size, size, start in zip(source.chunks, shape, offset)
                        )
                        for local in iter_block_slices(local_shape, elements):
                            block(
                                tuple(
                                    slice(start + part.start, start + part.stop)
                                    for start, part in zip(offset, local)
                                )
                            )
            else:
                for selection in iter_block_slices(shape, elements):
                    block(selection)

        with h5py.File(
            target, "w", userblock_size=original.userblock_size, track_order=_tracks_order(root)
        ) as output:
            attrs(root, output)

            def existing(source, parent, name):
                nonlocal dataset_count
                identity = _identity(source)
                if identity in seen:
                    parent[name] = output[seen[identity]]
                    record("link", parent[name].name, seen[identity])
                    return
                on_progress(msg("Writing object /{0}", f"{parent.name}/{name}".strip("/")))
                try:
                    _check_object(source)
                except ValueError as exc:
                    raise ValueError(
                        msg("Cannot copy /{0}: {1}", source.name.strip("/"), exc)
                    ) from exc
                if isinstance(source, h5py.Group):
                    destination = parent.create_group(name, track_order=_tracks_order(source))
                    seen[identity] = destination.name
                    attrs(source, destination)
                    group(source, destination, identity)
                elif isinstance(source, h5py.Dataset):
                    data = changed.get(identity, source)
                    destination = _create_dataset(parent, name, source, data.shape)
                    seen[identity] = destination.name
                    attrs(source, destination)
                    write_data(data, destination, raw_chunks=data is source)
                    dataset_count += 1
                else:
                    # Named datatypes have no dataset payload to scan or copy.
                    original.copy(source, parent, name=name)
                    seen[identity] = parent[name].name

            def staged(path, parent, name):
                nonlocal dataset_count
                concrete, node = manager._staged_resolve(path)
                identity = ("staged", concrete)
                if identity in seen:
                    parent[name] = output[seen[identity]]
                    record("link", parent[name].name, seen[identity])
                    return
                if isinstance(node, _StagedGroup):
                    destination = parent.create_group(name, track_order=node.track_order)
                    seen[identity] = destination.name
                    attrs(node.attributes, destination, staged=True)
                    group(None, destination, identity)
                elif isinstance(node, _StagedDataset):
                    data = manager._staged_dataset_data(concrete, node)
                    destination = (
                        parent.create_dataset(name, data=h5py.Empty(node.dtype))
                        if data is None
                        else parent.create_dataset(
                            name, shape=data.shape, dtype=node.dtype, **node.options
                        )
                    )
                    seen[identity] = destination.name
                    attrs(node.attributes, destination, staged=True)
                    write_data(data, destination)
                    dataset_count += 1

            def group(source, destination, identity):
                if source is not None:
                    for name in source:
                        if (identity, name) in deleted:
                            continue
                        new_name = renamed.get((identity, name), name)
                        link = source.get(name, getlink=True)
                        if isinstance(link, (h5py.SoftLink, h5py.ExternalLink)):
                            destination[new_name] = link
                        else:
                            existing(source[name], destination, new_name)
                for name, path in staged_children.get(identity, ()):
                    staged(path, destination, name)

            group(root, output, _identity(root))

        if original.userblock_size:
            with Path(manager.filepath).open("rb") as left, target.open("r+b") as right:
                remaining = original.userblock_size
                while remaining:
                    data = left.read(min(remaining, BLOCK_BYTES))
                    if not data:
                        raise OSError(msg("Cannot read the HDF user block."))
                    right.write(data)
                    remaining -= len(data)

        on_progress(msg("Verifying the newly written file..."))
        manifest.seek(0)
        checked = 0
        with h5py.File(target, "r") as output:
            for line in manifest:
                kind, path, *fields = json.loads(line)
                obj = output[path]
                valid = True
                if kind == "attribute":
                    key, expected = fields
                    valid = _digest(obj.attrs[key]) == expected
                elif kind == "dataset":
                    shape, datatype = fields
                    valid = obj.shape == (tuple(shape) if shape is not None else None)
                    valid &= obj.id.get_type() == h5py.h5t.decode(bytes.fromhex(datatype))
                elif kind == "link":
                    valid = obj.id == output[fields[0]].id
                elif kind == "data":
                    selection, expected = fields
                    data = obj[tuple(slice(*part) for part in selection)]
                    valid = _digest(data) == expected
                    checked += np.asarray(data).nbytes
                elif kind == "chunk":
                    offset, expected_mask, expected = fields
                    mask, data = obj.id.read_direct_chunk(tuple(offset))
                    valid = mask == expected_mask and hashlib.sha256(data).hexdigest() == expected
                    checked += len(data)
                if not valid:
                    raise RuntimeError(
                        msg("Verification failed at /{0}: {1}", path.strip("/"), kind)
                    )
                on_progress(msg("Verifying {0}: {1:,} bytes checked", path, checked))
        return {"dataset_count": dataset_count, "output_bytes": target.stat().st_size}
