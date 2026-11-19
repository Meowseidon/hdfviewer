from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Any

import h5py
import numpy as np

from hdf_io import HDF_IO_LOCK
from i18n import error_text, msg

NAME_SEARCH = "name"
STRING_SEARCH = "string"
DATA_SEARCH = "data"

MAX_SEARCH_RESULTS = 5000
SEARCH_BLOCK_ELEMENTS = 65536
STRING_BLOCK_ELEMENTS = 65536
SEARCH_BLOCK_BYTES = 4 * 1024 * 1024
STRING_CELL_BLOCK_ELEMENTS = 1024
RESULT_BATCH_SIZE = 100


@dataclass(frozen=True)
class DatasetMeta:
    path: str
    shape: tuple[int, ...]
    dtype: np.dtype
    size: int

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @classmethod
    def from_mapping(cls, metadata: Mapping[str, Any]) -> DatasetMeta:
        shape = tuple(int(size) for size in (metadata.get("shape") or ()))
        dtype = np.dtype(metadata.get("dtype_obj", metadata["dtype"]))
        size = int(metadata.get("size", prod(shape) if shape else 1))
        return cls(
            path=str(metadata["path"]).strip("/"),
            shape=shape,
            dtype=dtype,
            size=size,
        )


@dataclass(frozen=True)
class SearchResult:
    object_path: str
    object_type: str
    location: str
    context: str
    index: tuple[int, ...] | None = None
    value: str | None = None


@dataclass(frozen=True)
class SearchSummary:
    total_matches: int
    shown_matches: int
    total_elements: int
    processed_elements: int
    errors: tuple[str, ...] = ()
    cancelled: bool = False


ProgressCallback = Callable[[str, int, int], None]
ResultBatchCallback = Callable[[list[SearchResult]], None]
ErrorCallback = Callable[[str, str], None]


def display_path(path: str) -> str:
    normalized = path.strip("/")
    return msg("/{0}", normalized) if normalized else "/"


def format_index(path: str, index: tuple[int, ...]) -> str:
    if not index:
        return display_path(path)
    return msg("{0} [{1}]", display_path(path), ", ".join(str(value) for value in index))


def truncate_text(value: str, limit: int = 120) -> str:
    value = value.replace("\r", " ").replace("\n", " ")
    if len(value) <= limit:
        return value
    return msg("{0}…", value[: max(0, limit - 1)])


def scalar_to_text(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    elif isinstance(value, np.generic):
        try:
            value = value.item()
        except Exception:
            pass

    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return str(value)


def is_string_dtype(dtype: Any) -> bool:
    dtype = np.dtype(dtype)
    if dtype.kind in {"S", "U"}:
        return True
    return h5py.check_string_dtype(dtype) is not None


def load_dataset_metadata(file_path: str) -> tuple[DatasetMeta, ...]:
    """Read Dataset metadata from an independent read-only handle."""
    with HDF_IO_LOCK:
        hdf_file = h5py.File(file_path, "r")
    try:
        metadata: list[DatasetMeta] = []

        def walk(group_path: str):
            with HDF_IO_LOCK:
                group = hdf_file[group_path] if group_path else hdf_file
                entries = []
                for name in group:
                    path = f"{group_path}/{name}" if group_path else name
                    obj = group[name]
                    if isinstance(obj, h5py.Dataset):
                        if obj.shape is None:
                            continue
                        entries.append(
                            DatasetMeta(
                                path=path,
                                shape=tuple(obj.shape),
                                dtype=obj.dtype,
                                size=obj.size,
                            )
                        )
                    elif isinstance(obj, h5py.Group):
                        entries.append(path)

            for entry in entries:
                if isinstance(entry, DatasetMeta):
                    metadata.append(entry)
                else:
                    walk(entry)

        walk("")
        return tuple(metadata)
    finally:
        with HDF_IO_LOCK:
            hdf_file.close()


def iter_name_matches(objects: Iterable[Mapping[str, Any]], query: str) -> Iterable[SearchResult]:
    if not query:
        return
    lowered_query = query.casefold()
    for item in objects:
        name = str(item["name"])
        if lowered_query not in name.casefold():
            continue
        path = str(item["path"]).strip("/")
        object_type = msg("Group") if item["type"] == "group" else msg("Dataset")
        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        context = msg("{0}; parent: {1}", object_type, display_path(parent))
        yield SearchResult(
            object_path=path,
            object_type=object_type,
            location=display_path(path),
            context=context,
        )


def iter_block_slices(
    shape: tuple[int, ...], max_elements: int = SEARCH_BLOCK_ELEMENTS
) -> Iterable[tuple[slice, ...]]:
    if max_elements < 1:
        raise ValueError("max_elements must be positive")
    if not shape:
        yield ()
        return
    if any(size <= 0 for size in shape):
        return

    block_shape = list(shape)
    while prod(block_shape) > max_elements:
        axis = max(range(len(block_shape)), key=block_shape.__getitem__)
        block_shape[axis] = max(1, (block_shape[axis] + 1) // 2)

    starts = product(*(range(0, size, block) for size, block in zip(shape, block_shape)))
    for start in starts:
        yield tuple(
            slice(offset, min(offset + block, size))
            for offset, block, size in zip(start, block_shape, shape)
        )


def block_elements_for_dtype(dtype: Any, max_elements: int) -> int:
    """Return a bounded element count for one content-search block.

    Fixed-width values are limited by their raw NumPy item size. Object-like
    strings use a cell limit because ``dtype.itemsize`` only describes the
    object reference, not the variable-length payload.
    """
    if max_elements < 1:
        raise ValueError("max_elements must be positive")
    normalized = np.dtype(dtype)
    if normalized.hasobject:
        return min(max_elements, STRING_CELL_BLOCK_ELEMENTS)
    itemsize = max(1, int(normalized.itemsize))
    return min(max_elements, max(1, SEARCH_BLOCK_BYTES // itemsize))


def _selector_size(selector: tuple[slice, ...], shape: tuple[int, ...]) -> int:
    if not selector:
        return 1
    return prod((item.stop or size) - (item.start or 0) for item, size in zip(selector, shape))


def _read_source(source: Any, selector: tuple[slice, ...]) -> np.ndarray:
    with HDF_IO_LOCK:
        raw_data = source[()] if not selector else source[selector]
    return np.asarray(raw_data)


def _context_from_values(values: np.ndarray, position: int) -> str:
    lower = max(0, position - 2)
    upper = min(values.size, position + 3)
    rendered = []
    for value in values[lower:upper]:
        try:
            rendered.append(truncate_text(scalar_to_text(value), 48))
        except Exception:
            rendered.append("<unprintable>")
    return msg("nearby: [{0}]", ", ".join(rendered))


class _ProgressReporter:
    def __init__(self, callback: ProgressCallback | None):
        self._callback = callback
        self._last_processed = -1
        self._last_time = 0.0
        self._last_path = ""

    def update(self, path: str, processed: int, total: int, force: bool = False):
        if self._callback is None:
            return
        now = time.monotonic()
        step = max(1, total // 100)
        if (
            force
            or processed == total
            or processed - self._last_processed >= step
            or path != self._last_path
            or now - self._last_time >= 0.1
        ):
            self._callback(path, processed, total)
            self._last_processed = processed
            self._last_time = now
            self._last_path = path


class _ResultCollector:
    def __init__(self, callback: ResultBatchCallback | None, max_results: int):
        self._callback = callback
        self._max_results = max_results
        self._batch: list[SearchResult] = []
        self.total_matches = 0
        self.shown_matches = 0

    def add(self, result: SearchResult):
        self.total_matches += 1
        if self.shown_matches >= self._max_results:
            return
        self._batch.append(result)
        self.shown_matches += 1
        if len(self._batch) >= RESULT_BATCH_SIZE:
            self.flush()

    def flush(self):
        if self._batch and self._callback is not None:
            batch = self._batch
            self._batch = []
            self._callback(batch)
        else:
            self._batch = []


def _scan_full_dataset(
    source: Any,
    metadata: DatasetMeta,
    query: str,
    collector: _ResultCollector,
    cancel_event: threading.Event,
    processed: int,
    total: int,
    reporter: _ProgressReporter,
    record_error: Callable[[str, Exception], None],
) -> tuple[int, bool]:
    lowered_query = query.casefold()
    max_elements = block_elements_for_dtype(metadata.dtype, SEARCH_BLOCK_ELEMENTS)
    for selector in iter_block_slices(metadata.shape, max_elements):
        if cancel_event.is_set():
            return processed, True
        expected = _selector_size(selector, metadata.shape)
        try:
            block = _read_source(source, selector)
        except Exception as exc:
            record_error(metadata.path, exc)
            processed += expected
            reporter.update(display_path(metadata.path), processed, total)
            continue

        flat_values = block.reshape(-1)
        for flat_position, local_index in enumerate(np.ndindex(block.shape)):
            value = block[local_index]
            try:
                value_text = scalar_to_text(value)
            except Exception as exc:
                record_error(metadata.path, exc)
                continue
            if lowered_query not in value_text.casefold():
                continue
            full_index = tuple(
                (item.start or 0) + offset for item, offset in zip(selector, local_index)
            )
            context = msg(
                "value: {0}; {1}",
                truncate_text(value_text),
                _context_from_values(flat_values, flat_position),
            )
            collector.add(
                SearchResult(
                    object_path=metadata.path,
                    object_type=msg("Dataset"),
                    location=format_index(metadata.path, full_index),
                    context=context,
                    index=full_index,
                    value=truncate_text(value_text),
                )
            )
        processed += expected
        reporter.update(display_path(metadata.path), processed, total)
    return processed, cancel_event.is_set()


def _cell_for_character(
    spans: list[tuple[int, int, int]], starts: list[int], position: int
) -> int | None:
    if not starts:
        return None
    index = int(np.searchsorted(starts, position, side="right") - 1)
    if index < 0:
        return None
    start, end, cell = spans[index]
    return cell if start <= position < end else None


def _scan_string_dataset(
    source: Any,
    metadata: DatasetMeta,
    query: str,
    collector: _ResultCollector,
    cancel_event: threading.Event,
    processed: int,
    total: int,
    reporter: _ProgressReporter,
    record_error: Callable[[str, Exception], None],
) -> tuple[int, bool]:
    query_lower = query.lower()
    overlap_length = len(query_lower) - 1
    carry_text = ""
    carry_spans: list[tuple[int, int, int]] = []
    character_offset = 0
    length = metadata.shape[1]
    max_elements = block_elements_for_dtype(metadata.dtype, STRING_BLOCK_ELEMENTS)

    for start in range(0, length, max_elements):
        if cancel_event.is_set():
            return processed, True
        stop = min(length, start + max_elements)
        count = stop - start
        selector = (slice(0, 1), slice(start, stop))
        try:
            block = _read_source(source, selector)
        except Exception as exc:
            record_error(metadata.path, exc)
            carry_text = ""
            carry_spans = []
            processed += count
            reporter.update(display_path(metadata.path), processed, total)
            continue

        parts: list[str] = []
        segment_spans: list[tuple[int, int, int]] = []
        segment_offset = 0
        for cell_offset, value in enumerate(block.reshape(-1)):
            try:
                value_text = scalar_to_text(value)
            except Exception as exc:
                record_error(metadata.path, exc)
                value_text = ""
            parts.append(value_text)
            value_end = segment_offset + len(value_text)
            if value_end > segment_offset:
                segment_spans.append((segment_offset, value_end, start + cell_offset))
            segment_offset = value_end

        segment = "".join(parts)
        carry_length = len(carry_text)
        combined = carry_text + segment
        combined_spans = carry_spans + [
            (span_start + carry_length, span_end + carry_length, cell)
            for span_start, span_end, cell in segment_spans
        ]
        combined_lower = combined.lower()
        span_starts = [span[0] for span in combined_spans]

        position = combined_lower.find(query_lower)
        while position >= 0:
            match_end = position + len(query_lower)
            if match_end > carry_length:
                cell = _cell_for_character(combined_spans, span_starts, position)
                if cell is not None:
                    global_position = character_offset - carry_length + position
                    match_text = combined[position : position + len(query)]
                    context = _short_string_context(combined, position, len(query))
                    collector.add(
                        SearchResult(
                            object_path=metadata.path,
                            object_type=msg("Dataset"),
                            location=(
                                msg(
                                    "{0} [char {1}, cell {2}]",
                                    display_path(metadata.path),
                                    global_position,
                                    cell,
                                )
                            ),
                            context=msg("text: {0}", context),
                            index=(0, cell),
                            value=truncate_text(match_text),
                        )
                    )
            position = combined_lower.find(query_lower, position + 1)

        keep = min(overlap_length, len(combined))
        keep_start = len(combined) - keep
        carry_text = combined[keep_start:]
        carry_spans = [
            (
                max(span_start, keep_start) - keep_start,
                span_end - keep_start,
                cell,
            )
            for span_start, span_end, cell in combined_spans
            if span_end > keep_start
        ]
        character_offset += len(segment)
        processed += count
        reporter.update(display_path(metadata.path), processed, total)

    return processed, cancel_event.is_set()


def _short_string_context(text: str, position: int, length: int) -> str:
    return truncate_text(_context_window(text, position, length), 100)


def _context_window(text: str, position: int, length: int, radius: int = 32) -> str:
    lower = max(0, position - radius)
    upper = min(len(text), position + length + radius)
    prefix = "…" if lower else ""
    suffix = "…" if upper < len(text) else ""
    return msg("{0}{1}{2}", prefix, text[lower:upper], suffix)


def scan_datasets(
    file_path: str,
    datasets: Sequence[DatasetMeta | Mapping[str, Any]],
    query: str,
    mode: str,
    dirty_data: Mapping[str, np.ndarray] | None = None,
    stored_paths: Mapping[str, str] | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    on_results: ResultBatchCallback | None = None,
    on_error: ErrorCallback | None = None,
    max_results: int = MAX_SEARCH_RESULTS,
) -> SearchSummary:
    if max_results < 0:
        raise ValueError("max_results cannot be negative")
    if not query:
        return SearchSummary(0, 0, 0, 0)
    if mode not in {STRING_SEARCH, DATA_SEARCH}:
        raise ValueError(msg("Unsupported scan mode: {0}", mode))

    normalized = [
        item if isinstance(item, DatasetMeta) else DatasetMeta.from_mapping(item)
        for item in datasets
    ]
    if mode == STRING_SEARCH:
        selected = [
            item
            for item in normalized
            if item.ndim == 2
            and item.shape[0] == 1
            and item.shape[1] >= 1
            and is_string_dtype(item.dtype)
        ]
        total = sum(item.shape[1] for item in selected)
    else:
        selected = normalized
        total = sum(item.size for item in selected)

    cancel_event = cancel_event or threading.Event()
    dirty_data = dirty_data or {}
    stored_paths = stored_paths or {}
    reporter = _ProgressReporter(on_progress)
    collector = _ResultCollector(on_results, max_results)
    errors: list[str] = []
    reported_errors: set[str] = set()
    processed = 0

    def record_error(path: str, error: Exception):
        key = path or "<file>"
        if key in reported_errors:
            return
        reported_errors.add(key)
        message = msg("{0}: {1}", display_path(path) if path else file_path, error)
        errors.append(message)
        if on_error is not None:
            on_error(path, error_text(error))

    reporter.update("", 0, total, force=True)
    hdf_file = None
    try:
        if any(item.path not in dirty_data for item in selected):
            try:
                with HDF_IO_LOCK:
                    hdf_file = h5py.File(file_path, "r")
            except Exception as exc:
                record_error("", exc)
                reporter.update("", total, total, force=True)
                return SearchSummary(
                    collector.total_matches,
                    collector.shown_matches,
                    total,
                    total,
                    tuple(errors),
                    False,
                )

        cancelled = False
        for item in selected:
            if cancel_event.is_set():
                cancelled = True
                break
            try:
                if item.path in dirty_data:
                    source = dirty_data[item.path]
                else:
                    with HDF_IO_LOCK:
                        source = hdf_file[stored_paths.get(item.path, item.path)]
                if mode == STRING_SEARCH:
                    if item.ndim != 2 or not is_string_dtype(item.dtype):
                        continue
                    processed, cancelled = _scan_string_dataset(
                        source,
                        item,
                        query,
                        collector,
                        cancel_event,
                        processed,
                        total,
                        reporter,
                        record_error,
                    )
                else:
                    processed, cancelled = _scan_full_dataset(
                        source,
                        item,
                        query,
                        collector,
                        cancel_event,
                        processed,
                        total,
                        reporter,
                        record_error,
                    )
            except Exception as exc:
                record_error(item.path, exc)
                processed += item.size if mode == DATA_SEARCH else item.shape[1]
                reporter.update(display_path(item.path), processed, total)
            if cancelled:
                break
    finally:
        collector.flush()
        if hdf_file is not None:
            try:
                with HDF_IO_LOCK:
                    hdf_file.close()
            except Exception as exc:
                record_error("", exc)

    cancelled = cancel_event.is_set()
    reporter.update("", processed, total, force=True)
    return SearchSummary(
        collector.total_matches,
        collector.shown_matches,
        total,
        processed,
        tuple(errors),
        cancelled,
    )
