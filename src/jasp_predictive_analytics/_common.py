"""Feature engineering, imputation, control-chart bounds, ACF/PACF, and CV slice planning
for `jaspPredictiveAnalyticsNeo`.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy import interpolate as sp_interp

from jasp.time import epoch_to_datetime_utc


# ── Missing-Value Interpolation (`imputeTS::na_interpolation` parity) ────────


def _stineman_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Stineman (1980) scaled slopes matching `stinepack::stinemanSlopes(..., scale = TRUE)`."""
    m = len(x)
    if m == 2:
        s = (y[1] - y[0]) / (x[1] - x[0])
        return np.array([s, s], dtype=np.float64)

    sx = float(x[-1] - x[0])
    sy = float(np.max(y) - np.min(y))
    if sy <= 0.0:
        sy = 1.0
    xs = x / (sx if sx > 0.0 else 1.0)
    ys = y / sy

    dx = np.diff(xs)
    dy = np.diff(ys)
    slopes = np.empty(m, dtype=np.float64)

    dx2dy2p = dx[1:] ** 2 + dy[1:] ** 2
    dx2dy2m = dx[:-1] ** 2 + dy[:-1] ** 2
    num = dy[:-1] * dx2dy2p + dy[1:] * dx2dy2m
    den = dx[:-1] * dx2dy2p + dx[1:] * dx2dy2m
    slopes[1:-1] = np.where(den != 0.0, num / den, 0.0)

    s0 = float(dy[0] / dx[0])
    if (s0 >= 0.0 and s0 >= slopes[1]) or (s0 <= 0.0 and s0 <= slopes[1]):
        slopes[0] = 2.0 * s0 - slopes[1]
    else:
        slopes[0] = s0 + abs(s0) * (s0 - slopes[1]) / (abs(s0) + abs(s0 - slopes[1]))

    sn = float(dy[-1] / dx[-1])
    if (sn >= 0.0 and sn >= slopes[-2]) or (sn <= 0.0 and sn <= slopes[-2]):
        slopes[-1] = 2.0 * sn - slopes[-2]
    else:
        slopes[-1] = sn + abs(sn) * (sn - slopes[-2]) / (abs(sn) + abs(sn - slopes[-2]))

    return slopes * (sy / (sx if sx > 0.0 else 1.0))


def _stinterp(x: np.ndarray, y: np.ndarray, xo: np.ndarray) -> np.ndarray:
    """Exact port of `stinepack::stinterp` (Stineman 1980 rational monotone interpolation)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xo = np.asarray(xo, dtype=np.float64)
    m = len(x)
    yp = _stineman_slopes(x, y)

    out = np.full(len(xo), np.nan, dtype=np.float64)
    for k, xv in enumerate(xo):
        if xv < x[0] or xv > x[-1]:
            continue
        if xv == x[-1]:
            out[k] = y[-1]
            continue
        j = int(np.searchsorted(x, xv, side="right")) - 1
        j = max(0, min(m - 2, j))
        if xv == x[j]:
            out[k] = y[j]
            continue
        dx = x[j + 1] - x[j]
        s = (y[j + 1] - y[j]) / dx
        dxo1 = xv - x[j]
        dxo2 = xv - x[j + 1]
        y0o = y[j] + s * dxo1
        if m <= 2:
            out[k] = y0o
            continue
        dyo1 = (yp[j] - s) * dxo1
        dyo2 = (yp[j + 1] - s) * dxo2
        prod = dyo1 * dyo2
        if prod > 0.0:
            out[k] = y0o + prod / (dyo1 + dyo2)
        elif prod < 0.0:
            out[k] = y0o + prod * (dxo1 + dxo2) / (dyo1 - dyo2) / dx
        else:
            out[k] = y0o
    return out


def na_interpolation(
    y: Sequence[float] | np.ndarray,
    option: Literal["linear", "spline", "stine"] = "linear",
) -> np.ndarray:
    """Impute missing (`NaN`) values in a univariate time series matching `imputeTS::na_interpolation`."""
    arr = np.asarray(y, dtype=np.float64).copy()
    miss = ~np.isfinite(arr)
    if not np.any(miss):
        return arr
    obs_idx = np.flatnonzero(~miss)
    if obs_idx.size < 2:
        raise ValueError("At least 2 non-NA data points required in the time series to apply na_interpolation.")

    n = arr.size
    x_obs = obs_idx.astype(np.float64)
    y_obs = arr[obs_idx]
    x_all = np.arange(n, dtype=np.float64)

    if option == "linear":
        # Exact match to stats::approx(indx, y[indx], 1:n, rule = 2)$y
        interp = np.interp(x_all, x_obs, y_obs)
    elif option == "spline":
        # Exact match to stats::spline(indx, y[indx], n = n, method = "fmm")$y
        cs = sp_interp.CubicSpline(x_obs, y_obs, bc_type="not-a-knot")
        x_eval = np.linspace(float(x_obs[0]), float(x_obs[-1]), n)
        interp = cs(x_eval)
    elif option == "stine":
        interp = _stinterp(x_obs, y_obs, x_all)
        # LOCF / NOCB endpoint carry matching imputeTS::na_interpolation(option="stine")
        finite_i = np.flatnonzero(np.isfinite(interp))
        if finite_i.size > 0:
            first_i, last_i = int(finite_i[0]), int(finite_i[-1])
            interp[:first_i] = interp[first_i]
            interp[last_i + 1 :] = interp[last_i]
    else:
        raise ValueError(f"Unsupported interpolation option '{option}'.")

    arr[miss] = interp[miss]
    return arr


# ── Feature Engineering: Lags, Time Signature & Zero-Var Standardization ─────


def lag_matrix(y: np.ndarray, n_lags: int) -> tuple[np.ndarray, list[str]]:
    """Create lag matrix `[y_lag1, ..., y_lagL]` with leading NaNs matching upstream `lagit()`."""
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.size
    if n_lags <= 0:
        return np.empty((n, 0), dtype=np.float64), []
    mat = np.full((n, n_lags), np.nan, dtype=np.float64)
    names: list[str] = []
    for k in range(1, n_lags + 1):
        if k < n:
            mat[k:, k - 1] = y_arr[: n - k]
        names.append(f"y_lag{k}")
    return mat, names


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


# ── Exact ACF & PACF (`stats::acf` / `stats::pacf` parity) ───────────────────


def compute_acf_pacf(y: Sequence[float] | np.ndarray, max_lag: int = 30) -> dict[str, Any]:
    """Compute exact sample ACF (`0..L`) and Levinson-Durbin PACF (`1..L`) matching R `stats::acf`/`pacf`."""
    arr = np.asarray(y, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 2:
        return {"n_used": int(n), "acf_lags": [], "acf": [], "pacf_lags": [], "pacf": []}

    lag_max = min(max(1, int(max_lag)), n - 1)
    yc = arr - float(np.mean(arr))
    c0 = float(np.dot(yc, yc)) / n
    acf_vals = np.zeros(lag_max + 1, dtype=np.float64)
    acf_vals[0] = 1.0
    if c0 > 0.0:
        for k in range(1, lag_max + 1):
            acf_vals[k] = float(np.dot(yc[: n - k], yc[k:])) / (n * c0)

    # Exact Durbin-Levinson recursion for PACF (matches R stats::pacf / AR Yule-Walker)
    pacf_vals = np.zeros(lag_max, dtype=np.float64)
    phi = np.zeros((lag_max + 1, lag_max + 1), dtype=np.float64)
    if lag_max >= 1:
        phi[1, 1] = acf_vals[1]
        pacf_vals[0] = phi[1, 1]
    for k in range(2, lag_max + 1):
        num = acf_vals[k] - float(np.dot(phi[k - 1, 1:k], acf_vals[1:k][::-1]))
        den = 1.0 - float(np.dot(phi[k - 1, 1:k], acf_vals[1:k]))
        if abs(den) < 1e-15:
            phi[k, k] = 0.0
        else:
            phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf_vals[k - 1] = phi[k, k]

    return {
        "n_used": int(n),
        "acf_lags": list(range(0, lag_max + 1)),
        "acf": acf_vals.tolist(),
        "pacf_lags": list(range(1, lag_max + 1)),
        "pacf": pacf_vals.tolist(),
    }
