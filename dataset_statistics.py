from __future__ import annotations

from collections.abc import Sequence
from threading import Event
from typing import Any

import numpy as np

from i18n import msg

STATISTICS_BLOCK_ELEMENTS = 65536
SUPPORTED_STATISTICS_KINDS = {"i", "u", "f", "b"}
STATISTICS_HIGHLIGHT_KINDS = ("Zero", "Non-zero", "Positive", "Negative")

_STATISTICS_COMPARISONS = {
    "Zero": np.equal,
    "Non-zero": np.not_equal,
    "Positive": np.greater,
    "Negative": np.less,
    "Non-negative": np.greater_equal,
}


class StatisticsCancelled(Exception):
    """Raised when a statistics reduction is cancelled between blocks."""


def validate_statistics_dtype(dtype: Any) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.kind not in SUPPORTED_STATISTICS_KINDS:
        raise TypeError(
            msg(
                "Statistics supports signed/unsigned integers, floating-point, and boolean data only"
            )
        )
    return dtype


def _check_cancelled(cancel_event: Event | None):
    if cancel_event is not None and cancel_event.is_set():
        raise StatisticsCancelled


def _iter_blocks(array: np.ndarray, cancel_event: Event | None):
    _check_cancelled(cancel_event)
    if array.size == 0:
        return
    if array.flags.c_contiguous:
        flat = array.reshape(-1)
        for start in range(0, flat.size, STATISTICS_BLOCK_ELEMENTS):
            _check_cancelled(cancel_event)
            yield flat[start : start + STATISTICS_BLOCK_ELEMENTS]
            _check_cancelled(cancel_event)
        return

    iterator = np.nditer(
        array,
        flags=["buffered", "external_loop"],
        op_flags=[["readonly"]],
        order="C",
        buffersize=STATISTICS_BLOCK_ELEMENTS,
    )
    for block in iterator:
        _check_cancelled(cancel_event)
        yield block
        _check_cancelled(cancel_event)


def statistics_mask(data: np.ndarray, kind: str) -> np.ndarray:
    """Return the NumPy-comparison mask for one supported statistics kind."""
    try:
        comparison = _STATISTICS_COMPARISONS[kind]
    except KeyError as exc:
        raise ValueError(msg("Unknown statistics kind: {0}", kind)) from exc

    array = np.asarray(data)
    validate_statistics_dtype(array.dtype)
    return np.asarray(comparison(array, 0), dtype=bool)


def compute_statistics(data: np.ndarray, cancel_event: Event | None = None) -> dict[str, int]:
    array = np.asarray(data)
    validate_statistics_dtype(array.dtype)
    total = zero = non_zero = positive = negative = non_negative = 0
    for block in _iter_blocks(array, cancel_event):
        total += int(block.size)
        zero += int(np.count_nonzero(statistics_mask(block, "Zero")))
        non_zero += int(np.count_nonzero(statistics_mask(block, "Non-zero")))
        positive += int(np.count_nonzero(statistics_mask(block, "Positive")))
        negative += int(np.count_nonzero(statistics_mask(block, "Negative")))
        non_negative += int(np.count_nonzero(statistics_mask(block, "Non-negative")))
    _check_cancelled(cancel_event)
    return {
        "Total": total,
        "Zero": zero,
        "Non-zero": non_zero,
        "Positive": positive,
        "Negative": negative,
        "Non-negative": non_negative,
    }


def current_page(data: np.ndarray, page_indices: Sequence[int]) -> np.ndarray:
    array = np.asarray(data)
    if array.ndim <= 2:
        if page_indices:
            raise ValueError(msg("Datasets with ndim < 3 do not have page indices"))
        return array
    if len(page_indices) != array.ndim - 2:
        raise ValueError(
            msg("Expected {0} page indices, got {1}", array.ndim - 2, len(page_indices))
        )
    if any(size == 0 for size in array.shape[2:]):
        return np.empty((0, 0), dtype=array.dtype)
    index = (slice(None), slice(None), *tuple(page_indices))
    return array[index]
