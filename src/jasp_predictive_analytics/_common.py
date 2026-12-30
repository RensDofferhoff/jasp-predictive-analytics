"""Standalone QML coercion, timestamp parsing, feature engineering, imputation,
control-chart bounds, ACF/PACF, and CV slice planning for `jaspPredictiveAnalyticsNeo`.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from scipy import interpolate as sp_interp

import jasp

_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)

UNIT_TO_SECONDS: dict[str, float] = {
    "secs": 1.0,
    "mins": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
}

_ISO_DATETIME_RE = re.compile(
    r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})"
    r"(?:[T ](\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:\.(\d+))?)?)?"
    r"(Z|[+-]\d{2}:?\d{2})?$"
)


# ── QML Wire Unwrapping & Coercion ───────────────────────────────────────────


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively unwrap JASP wire float sentinels `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}`."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(x) for x in val]
    return val


def unwrap_qml(val: Any) -> Any:
    """Unwrap `{value, types}` / `{value, optionKey}` / `{"$jaspFloat": ...}` envelopes."""
    v = unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return unwrap_jasp_float(v["value"])
    return v


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML 1-element list envelopes (e.g. `[0.5]` -> `0.5`)."""
    v = unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def extract_qml_types(raw: Any) -> list[str]:
    if isinstance(raw, dict) and "types" in raw:
        t_raw = raw.get("types")
        if isinstance(t_raw, list):
            return [str(unwrap_component_scalar(t) or "") for t in t_raw if t is not None]
        if isinstance(t_raw, str) and t_raw:
            return [t_raw]
    return []


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_component_scalar(item)
            if isinstance(u, dict) and "value" in u:
                u = unwrap_component_scalar(u["value"])
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any, default: str = "") -> str:
    v = unwrap_component_scalar(val)
    if isinstance(v, dict) and "value" in v:
        v = unwrap_component_scalar(v["value"])
    if v is None:
        return default
    if isinstance(v, list):
        first = unwrap_component_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def coerce_float(val: Any, default: float = 0.0) -> float:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        return int(round(f)) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def normalize_proportion(val: Any, default: float = 0.05) -> float:
    """Normalize a QML CIField percentage (0..100) or proportion (0..1) into [0, 1]."""
    f = coerce_float(val, default)
    if not math.isfinite(f) or f < 0.0:
        return default
    if f > 1.0:
        f = f / 100.0
    return min(1.0, max(0.0, f))


def safe_slug(prefix: str, text: str, idx: int = 0) -> str:
    decoded = jasp.decode(jasp.slug_node_id(text))
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", decoded).strip("_")
    return f"{prefix}_{idx}_{cleaned}" if cleaned else f"{prefix}_{idx}"


# ── Timestamp Parsing, Formatting & Calendar Stepping ────────────────────────


def parse_single_timestamp(val: Any) -> float:
    """Parse date/datetime value into UTC epoch seconds (float64)."""
    if val is None:
        raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")
    if isinstance(val, dt.datetime):
        v_utc = val.astimezone(dt.timezone.utc) if val.tzinfo else val.replace(tzinfo=dt.timezone.utc)
        return (v_utc - _EPOCH).total_seconds()
    if isinstance(val, dt.date):
        v_utc = dt.datetime(val.year, val.month, val.day, tzinfo=dt.timezone.utc)
        return (v_utc - _EPOCH).total_seconds()
    if isinstance(val, (bool, int, float, np.integer, np.floating)):
        raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")

    s = str(val).strip()
    if not s:
        raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")
    m = _ISO_DATETIME_RE.match(s)
    if not m:
        raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")

    year = int(m.group(1))
    month = int(m.group(2))
    day = int(m.group(3))
    hour = int(m.group(4)) if m.group(4) is not None else 0
    minute = int(m.group(5)) if m.group(5) is not None else 0
    second = int(m.group(6)) if m.group(6) is not None else 0
    micro = 0
    if m.group(7) is not None:
        frac = (m.group(7) + "000000")[:6]
        micro = int(frac)
    zone = m.group(8)
    tz_offset = dt.timedelta(0)
    if zone and zone != "Z":
        zc = zone.replace(":", "")
        sign = -1 if zc[0] == "-" else 1
        tz_offset = dt.timedelta(hours=int(zc[1:3]), minutes=int(zc[3:5])) * sign

    try:
        parsed = dt.datetime(year, month, day, hour, minute, second, micro, tzinfo=dt.timezone.utc)
    except ValueError as exc:
        raise ValueError(
            "'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)"
        ) from exc

    return ((parsed - tz_offset) - _EPOCH).total_seconds()


def parse_timestamp_series(series: pl.Series) -> np.ndarray:
    """Parse a Polars Series (`Date`, `Datetime`, `Utf8`, `Enum`, `Categorical`) to UTC epoch seconds."""
    dtype = series.dtype
    if dtype == pl.Date:
        if series.null_count() > 0:
            raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")
        return series.cast(pl.Int64).to_numpy().astype(np.float64) * 86400.0
    if isinstance(dtype, pl.Datetime):
        if series.null_count() > 0:
            raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")
        tu = getattr(dtype, "time_unit", "us") or "us"
        div = {"ns": 1e9, "us": 1e6, "ms": 1e3}.get(tu, 1e6)
        s_utc = series.dt.convert_time_zone("UTC") if getattr(dtype, "time_zone", None) else series
        return s_utc.cast(pl.Int64).to_numpy().astype(np.float64) / div
    if dtype.is_numeric() or dtype == pl.Boolean:
        raise ValueError("'Time' must be in a date-like format (e.g., yyyy-mm-dd hh:mm:ss or yyyy-mm-dd)")

    raw = series.cast(pl.Utf8).to_list()
    out = np.empty(len(raw), dtype=np.float64)
    for i, val in enumerate(raw):
        out[i] = parse_single_timestamp(val)
    return out


def epoch_to_datetime_utc(sec: float) -> dt.datetime:
    return _EPOCH + dt.timedelta(seconds=float(sec))


def format_timestamps_iso_utc(epochs: Sequence[float] | np.ndarray) -> list[str]:
    return [epoch_to_datetime_utc(float(s)).strftime("%Y-%m-%dT%H:%M:%SZ") for s in epochs]


def format_timestamps_display(epochs: Sequence[float] | np.ndarray) -> list[str]:
    arr = np.asarray(epochs, dtype=np.float64)
    if arr.size == 0:
        return []
    dts = [epoch_to_datetime_utc(float(s)) for s in arr]
    all_midnight = all(d.hour == 0 and d.minute == 0 and d.second == 0 and d.microsecond == 0 for d in dts)
    fmt = "%Y-%m-%d" if all_midnight else "%Y-%m-%d %H:%M:%S"
    return [d.strftime(fmt) for d in dts]


def _add_calendar_months(base_dt: dt.datetime, n_months: int) -> dt.datetime:
    total_months = (base_dt.year * 12 + (base_dt.month - 1)) + n_months
    year, month0 = divmod(total_months, 12)
    month = month0 + 1
    max_day = calendar.monthrange(year, month)[1]
    return base_dt.replace(year=year, month=month, day=min(base_dt.day, max_day))


def _add_calendar_years(base_dt: dt.datetime, n_years: int) -> dt.datetime:
    target_year = base_dt.year + n_years
    try:
        return base_dt.replace(year=target_year)
    except ValueError:
        return base_dt.replace(year=target_year, day=28)


def make_period_steps(start_epoch: float, n_periods: int, unit: str) -> np.ndarray:
    """Generate `n_periods` future UTC epoch seconds after `start_epoch` matching R `seq.POSIXt`."""
    if n_periods <= 0:
        return np.empty(0, dtype=np.float64)
    if unit == "months":
        base_dt = epoch_to_datetime_utc(start_epoch)
        return np.array(
            [(_add_calendar_months(base_dt, k) - _EPOCH).total_seconds() for k in range(1, n_periods + 1)],
            dtype=np.float64,
        )
    if unit == "years":
        base_dt = epoch_to_datetime_utc(start_epoch)
        return np.array(
            [(_add_calendar_years(base_dt, k) - _EPOCH).total_seconds() for k in range(1, n_periods + 1)],
            dtype=np.float64,
        )
    step = UNIT_TO_SECONDS.get(unit)
    if step is None:
        raise ValueError(f"Unsupported periodical prediction unit '{unit}'.")
    return start_epoch + np.arange(1, n_periods + 1, dtype=np.float64) * step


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
