"""Feature engineering, imputation, control-chart bounds, ACF/PACF, and CV slice planning
for `jaspPredictiveAnalyticsNeo`.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from jasp.time import epoch_to_datetime_utc
from jasp_stats.timeseries import compute_acf_pacf, lag_matrix, na_interpolation


# ── Feature Engineering: Time Signature & Zero-Var Standardization ───────────


def timeseries_signature_date(epochs: Sequence[float] | np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Generate the exact 25 time-based features from `helper_utils.R :: get_timeseries_signature_date`."""
    ep = np.asarray(epochs, dtype=np.float64)
    n = ep.size
    col_names = [
        "index.num",
        "year",
        "year.iso",
        "half",
        "quarter",
        "month",
        "month.xts",
        "day",
        "hour",
        "minute",
        "second",
        "wday",
        "wday.xts",
        "mday",
        "qday",
        "yday",
        "mweek",
        "week",
        "week.iso",
        "diff",
        "week2",
        "week3",
        "week4",
        "mday7",
        "hour12",
        "am.pm",
    ]
    mat = np.empty((n, len(col_names)), dtype=np.float64)

    for i, sec in enumerate(ep.tolist()):
        d = epoch_to_datetime_utc(sec)
        iso_year, iso_week, _ = d.isocalendar()
        month = d.month
        day = d.day
        hour = d.hour
        minute = d.minute
        second = d.second
        half = 1 if month <= 6 else 2
        quarter = (month - 1) // 3 + 1
        # lubridate::wday defaults to Sunday = 1 .. Saturday = 7 (Python weekday(): Mon=0..Sun=6)
        wday = ((d.weekday() + 1) % 7) + 1
        wday_xts = wday - 1
        yday = d.timetuple().tm_yday
        q_start_month = (quarter - 1) * 3 + 1
        q_start = dt.date(d.year, q_start_month, 1)
        qday = (d.date() - q_start).days + 1
        # ICU WeekOfMonth (Sunday-first week of month, 1-indexed)
        first_of_month = dt.date(d.year, month, 1)
        first_wday_sun0 = (first_of_month.weekday() + 1) % 7
        mweek = ((day - 1 + first_wday_sun0) // 7) + 1
        # lubridate::week = floor((yday - 1) / 7) + 1
        week = ((yday - 1) // 7) + 1
        week2 = week % 2
        week3 = week % 3
        week4 = week % 4
        mday7 = (day // 7) + 1
        hour12 = hour - 12 if hour > 12 else hour
        am_pm = 2 if hour > 12 else 1

        mat[i, 0] = sec
        mat[i, 1] = float(d.year)
        mat[i, 2] = float(iso_year)
        mat[i, 3] = float(half)
        mat[i, 4] = float(quarter)
        mat[i, 5] = float(month)
        mat[i, 6] = float(month - 1)
        mat[i, 7] = float(day)
        mat[i, 8] = float(hour)
        mat[i, 9] = float(minute)
        mat[i, 10] = float(second)
        mat[i, 11] = float(wday)
        mat[i, 12] = float(wday_xts)
        mat[i, 13] = float(day)
        mat[i, 14] = float(qday)
        mat[i, 15] = float(yday)
        mat[i, 16] = float(mweek)
        mat[i, 17] = float(week)
        mat[i, 18] = float(iso_week)
        mat[i, 19] = 0.0  # diff filled below
        mat[i, 20] = float(week2)
        mat[i, 21] = float(week3)
        mat[i, 22] = float(week4)
        mat[i, 23] = float(mday7)
        mat[i, 24] = float(hour12)
        mat[i, 25] = float(am_pm)

    if n >= 2:
        diffs = np.diff(ep)
        mat[1:, 19] = diffs
        mat[0, 19] = diffs[0]
    elif n == 1:
        mat[0, 19] = 0.0

    return mat, col_names


@dataclass
class Preprocessor:
    """Zero-variance filter + centering & scaling (`ddof=1`) matching `caret::preProcess(c("center","scale","zv"))`."""

    keep_indices: list[int]
    kept_names: list[str]
    means: np.ndarray
    stds: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, col_names: Sequence[str]) -> "Preprocessor":
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        _, p = mat.shape
        keep_idx: list[int] = []
        kept_names: list[str] = []
        means: list[float] = []
        stds: list[float] = []
        for j in range(p):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            if finite.size < 2:
                continue
            if float(np.max(finite) - np.min(finite)) == 0.0:
                continue
            mu = float(np.mean(finite))
            sd = float(np.std(finite, ddof=1))
            if not math.isfinite(sd) or sd == 0.0:
                continue
            keep_idx.append(j)
            kept_names.append(str(col_names[j]))
            means.append(mu)
            stds.append(sd)
        return cls(
            keep_indices=keep_idx,
            kept_names=kept_names,
            means=np.asarray(means, dtype=np.float64),
            stds=np.asarray(stds, dtype=np.float64),
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        mat = np.asarray(X, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        n = mat.shape[0]
        if not self.keep_indices:
            return np.empty((n, 0), dtype=np.float64)
        sub = mat[:, self.keep_indices].copy()
        return (sub - self.means[None, :]) / self.stds[None, :]


# ── Cross-Validation Slice Plan (`.crossValidationPlanHelper` parity) ────────


@dataclass(frozen=True)
class CvSlice:
    name: str
    analysis: tuple[int, ...]      # 0-based indices into training-subset data
    assessment: tuple[int, ...]    # 0-based indices into training-subset data


def build_cv_plan(
    n: int,
    *,
    initial: int,
    assess: int,
    skip: int,
    lag: int = 0,
    cumulative: bool = False,
    max_slice: int = 5,
    slice_start: Literal["head", "tail"] = "tail",
) -> list[CvSlice]:
    """Exact port of `.crossValidationPlanHelper` returning 0-based index slices."""
    if n < initial + assess + lag:
        return []
    step = max(1, int(skip))
    max_s = max(1, int(max_slice))

    # Work in 1-based indices to match R seq() identically, then subtract 1
    if slice_start == "head":
        stops = list(range(initial + lag, n - assess + 1, step))
        if not stops:
            return []
        stops = stops[:max_s]
        slices: list[CvSlice] = []
        for idx, stop in enumerate(stops, start=1):
            start = (lag + 1) if cumulative else (stop - initial + 1)
            an = tuple(range(start - 1, stop))
            as_ = tuple(range(stop, stop + assess))
            slices.append(CvSlice(name=f"slice{idx}", analysis=an, assessment=as_))
        return slices

    # tail: stops = n - seq(assess, n - initial - lag, by = skip), head(..., max_slice), then rev()
    offsets = list(range(assess, n - initial - lag + 1, step))
    if not offsets:
        return []
    stops = [n - off for off in offsets][:max_s]
    raw_slices: list[CvSlice] = []
    for idx, stop in enumerate(stops, start=1):
        start = (lag + 1) if cumulative else (stop - initial + 1)
        an = tuple(range(start - 1, stop))
        as_ = tuple(range(stop, stop + assess))
        raw_slices.append(CvSlice(name=f"slice{idx}", analysis=an, assessment=as_))
    # Reverse so chronologically oldest -> most recent (matching upstream rev(indices))
    raw_slices.reverse()
    return raw_slices


# ── Control Chart Bounds & Crossing Points ───────────────────────────────────


def compute_control_bounds(
    y: np.ndarray,
    *,
    error_bound_method: Literal["stdDevBound", "manualBound"] = "stdDevBound",
    manual_bound_method: Literal["manualBoundUniform", "manualBoundCustom"] = "manualBoundUniform",
    manual_bound_mean: float = 0.0,
    manual_bound_error: float = 0.0,
    manual_upper_bound: float = 0.0,
    manual_lower_bound: float = 0.0,
    sigma_bound: float = 2.0,
    trimmed_mean_check: bool = False,
    trimmed_mean_percent: float = 0.0,
    control_period_check: bool = False,
    control_period_start: int = 0,
    control_period_end: int = 0,
) -> dict[str, Any]:
    """Compute control bounds, plot limits, out-of-bound flags, areas, and distances."""
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size

    if error_bound_method == "manualBound" and manual_bound_method == "manualBoundUniform":
        upper = float(manual_bound_mean + manual_bound_error)
        lower = float(manual_bound_mean - manual_bound_error)
        plot_hi = float(manual_bound_mean + 2.0 * manual_bound_error)
        plot_lo = float(manual_bound_mean - 2.0 * manual_bound_error)
    elif error_bound_method == "manualBound" and manual_bound_method == "manualBoundCustom":
        upper = float(manual_upper_bound)
        lower = float(manual_lower_bound)
        mid = 0.5 * (upper + lower)
        half = abs(upper - mid)
        plot_hi = float(mid + 2.0 * half)
        plot_lo = float(mid - 2.0 * half)
    else:
        if control_period_check and control_period_end > 0:
            s0 = max(0, int(control_period_start) - 1)
            e0 = min(n, int(control_period_end))
            y_ctrl = y_arr[s0:e0] if e0 > s0 else y_arr
        else:
            y_ctrl = y_arr
        finite_ctrl = y_ctrl[np.isfinite(y_ctrl)]
        if finite_ctrl.size == 0:
            mu = math.nan
            sd = math.nan
        else:
            trim_p = float(trimmed_mean_percent) if trimmed_mean_check else 0.0
            if trim_p > 0.0:
                trim_p = min(0.5, max(0.0, trim_p))
                xs = np.sort(finite_ctrl)
                lo_k = int(math.floor(xs.size * trim_p))
                hi_k = xs.size - lo_k
                mu = float(np.mean(xs[lo_k:hi_k])) if hi_k > lo_k else float(np.median(xs))
            else:
                mu = float(np.mean(finite_ctrl))
            sd = float(np.std(finite_ctrl, ddof=1)) if finite_ctrl.size >= 2 else 0.0
        upper = float(mu + sigma_bound * sd)
        lower = float(mu - sigma_bound * sd)
        plot_hi = float(mu + 2.0 * sigma_bound * sd)
        plot_lo = float(mu - 2.0 * sigma_bound * sd)

    if plot_lo > plot_hi:
        plot_lo, plot_hi = plot_hi, plot_lo

    finite = np.isfinite(y_arr)
    out_bound = np.zeros(n, dtype=bool)
    areas: list[str | None] = [None] * n
    distances = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        if not finite[i]:
            continue
        yi = float(y_arr[i])
        if yi > upper:
            out_bound[i] = True
            areas[i] = "Above"
            distances[i] = yi - upper
        elif yi < lower:
            out_bound[i] = True
            areas[i] = "Below"
            distances[i] = yi - lower
        else:
            out_bound[i] = False
            areas[i] = "Inside"
            distances[i] = yi - lower

    return {
        "upper_limit": upper,
        "lower_limit": lower,
        "plot_limit": (plot_hi, plot_lo),
        "out_bound": out_bound,
        "areas": areas,
        "distances": distances,
    }


def find_crossings(
    tt: np.ndarray,
    y: np.ndarray,
    epochs: np.ndarray,
    limit: float,
) -> list[tuple[float, float, float]]:
    """Exact port of `.findCross`: linear intersection points `(tt_cross, epoch_cross, limit)`."""
    n = len(y)
    if n < 2 or not math.isfinite(limit):
        return []
    out: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        y0, y1 = float(y[i]), float(y[i + 1])
        if not (math.isfinite(y0) and math.isfinite(y1)):
            continue
        d0, d1 = y0 - limit, y1 - limit
        if d0 * d1 < 0.0 and y1 != y0:
            frac = (limit - y0) / (y1 - y0)
            tt_c = (1.0 - frac) * float(tt[i]) + frac * float(tt[i + 1])
            ep_c = (1.0 - frac) * float(epochs[i]) + frac * float(epochs[i + 1])
            out.append((tt_c, ep_c, float(limit)))
    return out


__all__ = [
    "CvSlice",
    "Preprocessor",
    "build_cv_plan",
    "compute_acf_pacf",
    "compute_control_bounds",
    "find_crossings",
    "lag_matrix",
    "na_interpolation",
    "timeseries_signature_date",
]
