"""Rule based matrix colouring, independent of the Tk window."""

from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm, Normalize, to_rgba

from i18n import msg

OPERATORS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "=": np.equal,
    "!=": np.not_equal,
    "<=": np.less_equal,
    "<": np.less,
}
PRESETS = (">0 and <=0", ">0, =0, <0", "Global colormap")
MAX_GRAPH_CELLS = 16_000_000
UNMATCHED_COLOR = "#E5E7EB"
INVALID_COLOR = "#999999"
LOG_DOMAIN_COLOR = "#D8B4FE"


@dataclass(frozen=True)
class Rule:
    operator: str = ">"
    threshold: float = 0
    mode: str = "Colormap"
    color: str = "Reds"
    absolute: bool = False
    enabled: bool = True

    @property
    def label(self):
        return (
            msg("All finite values")
            if self.operator == "All"
            else msg("data {0} {1:g}", self.operator, self.threshold)
        )


@dataclass
class GraphResult:
    rgba: np.ndarray
    counts: dict[str, int]
    scales: list
    legend: list


def preset_rules(name):
    if name == PRESETS[0]:
        return [Rule(), Rule("<=", mode="Solid", color="#FFF0A6")], "Linear"
    if name == PRESETS[1]:
        return [
            Rule(absolute=True),
            Rule("=", mode="Solid", color="#FFF0A6"),
            Rule("<", color="Blues", absolute=True),
        ], "Log10"
    if name == PRESETS[2]:
        return [Rule("All", color="viridis")], "Linear"
    raise ValueError(msg("Unknown graph preset"))


def matrix_data(data):
    array = np.asarray(data)
    if array.dtype.kind not in "biuf":
        raise ValueError(msg("Graph supports integer, floating-point and boolean data only."))
    if array.ndim > 2:
        raise ValueError(msg("Graph needs a single current page."))
    if not array.size:
        raise ValueError(msg("This Dataset has no cells to plot."))
    if array.size > MAX_GRAPH_CELLS:
        raise ValueError(msg("Graph supports up to {0:,} cells per page.", MAX_GRAPH_CELLS))
    return array.reshape((1, 1) if array.ndim == 0 else (-1, 1)) if array.ndim < 2 else array


def render_matrix(data, rules, scale="Linear", limits=None, shared=True):
    array = matrix_data(data)
    if scale not in ("Linear", "Log10"):
        raise ValueError(msg("Unknown colour scale"))
    if limits is not None:
        low, high = limits
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError(msg("Manual range needs finite minimum < maximum."))
        if scale == "Log10" and low <= 0:
            raise ValueError(msg("Log10 range must be strictly positive."))
    finite = np.isfinite(array)
    remaining = finite.copy()
    rgba = np.empty((*array.shape, 4), dtype=np.float32)
    rgba[:] = to_rgba(UNMATCHED_COLOR)
    rgba[~finite] = to_rgba(INVALID_COLOR)
    layers = []
    legend = []
    domain_count = 0
    for rule in rules:
        if not rule.enabled:
            continue
        if not np.isfinite(rule.threshold):
            raise ValueError(msg("Rule threshold must be finite."))
        if rule.operator != "All" and rule.operator not in OPERATORS:
            raise ValueError(msg("Unknown comparison"))
        mask = (
            remaining.copy()
            if rule.operator == "All"
            else remaining & OPERATORS[rule.operator](array, rule.threshold)
        )
        remaining[mask] = False
        count = int(mask.sum())
        label = msg("{0} ({1:,})", rule.label, count)
        if rule.mode == "Solid":
            color = to_rgba(rule.color)
            rgba[mask] = color
            legend.append((label, color))
        elif rule.mode == "Colormap":
            cmap = colormaps[rule.color]  # Validate even if no cells match.
            # Convert before abs: signed integer minimum must not overflow.
            values = array[mask].astype(np.float64)
            if rule.absolute:
                values = np.abs(values)
            valid = values > 0 if scale == "Log10" else np.ones(values.shape, dtype=bool)
            domain = mask.copy()
            domain[mask] = ~valid
            rgba[domain] = to_rgba(LOG_DOMAIN_COLOR)
            domain_count += int((~valid).sum())
            mask[mask.copy()] = valid
            layers.append((mask, values[valid], cmap, label, rule.absolute))
        else:
            raise ValueError(msg("Unknown colouring mode"))
    magnitude_values = [v for _, v, _, _, absolute in layers if absolute and v.size]
    shared_limits = None
    if shared and magnitude_values:
        shared_limits = (
            min(v.min() for v in magnitude_values),
            max(v.max() for v in magnitude_values),
        )
    scales = []
    for mask, values, cmap, label, absolute in layers:
        if not values.size:
            continue
        low, high = (
            limits
            or (shared_limits if shared and absolute else None)
            or (values.min(), values.max())
        )
        if low == high:
            # A constant layer uses a middle shade with an explicit constant label.
            rgba[mask] = cmap(0.6)
            legend.append(
                (msg("{0}: {1} = {2:g}", label, "|data|" if absolute else "data", low), cmap(0.6))
            )
            continue
        norm = (
            LogNorm(low, high, clip=True) if scale == "Log10" else Normalize(low, high, clip=True)
        )
        rgba[mask] = cmap(norm(values))
        scales.append(
            (cmap, norm, msg("{0}\n{1} · {2}", label, "|data|" if absolute else "data", msg(scale)))
        )
    unmatched = int(remaining.sum())
    invalid = int((~finite).sum())
    for count, label, color in (
        (unmatched, msg("Unmatched"), UNMATCHED_COLOR),
        (invalid, msg("NaN / Inf"), INVALID_COLOR),
        (domain_count, msg("Outside Log10 domain"), LOG_DOMAIN_COLOR),
    ):
        if count:
            legend.append((msg("{0} ({1:,})", label, count), to_rgba(color)))
    counts = {
        "Positive": int(((array > 0) & finite).sum()),
        "Zero": int(((array == 0) & finite).sum()),
        "Negative": int(((array < 0) & finite).sum()),
        "NaN / Inf": invalid,
        "Unmatched": unmatched,
        "Log10 domain": domain_count,
    }
    return GraphResult(rgba, counts, scales, legend)


def original_index(row, column, shape, page_indices=(), transpose=False):
    if transpose:
        row, column = column, row
    if not shape:
        return ()
    if len(shape) == 1:
        return (row,)
    return (row, column, *page_indices)


def parse_reference_lines(text, axis):
    """Parse displayed-axis coordinates; an empty field clears its lines."""
    try:
        values = tuple(
            dict.fromkeys(
                float(part.strip()) for part in text.replace("，", ",").split(",") if part.strip()
            )
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            msg("Reference {0}: enter finite numbers separated by commas.", axis)
        ) from exc
    return values
