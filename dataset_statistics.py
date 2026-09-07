from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

SUPPORTED_STATISTICS_KINDS = {"i", "u", "f", "b"}


def validate_statistics_dtype(dtype: Any) -> np.dtype:
    dtype = np.dtype(dtype)
    if dtype.kind not in SUPPORTED_STATISTICS_KINDS:
        raise TypeError(
            "Statistics supports signed/unsigned integers, floating-point, and boolean data only"
        )
    return dtype


def compute_statistics(data: np.ndarray) -> dict[str, int]:
    array = np.asarray(data)
    validate_statistics_dtype(array.dtype)
    return {
        "Total": int(array.size),
        "Zero": int(np.count_nonzero(array == 0)),
        "Non-zero": int(np.count_nonzero(array != 0)),
        "Negative": int(np.count_nonzero(array < 0)),
        "Non-negative": int(np.count_nonzero(array >= 0)),
    }


def current_page(data: np.ndarray, page_indices: Sequence[int]) -> np.ndarray:
    array = np.asarray(data)
    if array.ndim <= 2:
        if page_indices:
            raise ValueError("Datasets with ndim < 3 do not have page indices")
        return array
    if len(page_indices) != array.ndim - 2:
        raise ValueError(f"Expected {array.ndim - 2} page indices, got {len(page_indices)}")
    index = (slice(None), slice(None), *tuple(page_indices))
    return array[index]
