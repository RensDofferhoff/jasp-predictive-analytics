"""Theme-free Altair / Vega-Lite v6 plot builders for `jaspPredictiveAnalyticsNeo`.

All emitted charts follow NEO JASP Vega-Lite v6 invariants:
- Theme-free (zero hardcoded background, fonts, or light/dark ink colors).
- Zero `jasp_zoom` emissions (managed centrally by `@jasp/results-ui`).
- `clip=True` on curves, ribbons, rules, bars, and point layers.
- Pre-binned histograms (`bin=alt.Bin(binned=True)` + `alt.X2`).
- Identical axis titles & shared color scales/legends across layered and concatenated panels.
- `_row_id` + `jasp_select` on raw-observation charts for desktop point brushing.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

from jasp.time import format_timestamps_iso_utc
from jasp_graphs.timeseries import acf_pacf_chart

from ._common import find_crossings

# Okabe-Ito / colorblind-safe palette (theme-free, readable in light & dark themes)
_IN_CONTROL_BLUE = "#4E84C4"
_OUT_BOUND_ORANGE = "#D16103"
_LIMIT_RED = "#B91C1C"
_CI_BLUE = "#2563EB"
_SLATE = "#475569"
_SERIES_PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#7C3AED",
    "#0F766E",
    "#BE185D",
    "#65A30D",
    "#B45309",
    "#1D4ED8",
]


def _x_enc(field: str, title: str, *, is_temporal: bool, grid: bool = False) -> alt.X:
    axis = alt.Axis(grid=grid) if grid else alt.Axis()
    if is_temporal:
        return alt.X(f"{field}:T", title=title, axis=axis)
    return alt.X(f"{field}:Q", title=title, scale=alt.Scale(zero=False), axis=axis)


def _y_enc(
    field: str,
    title: str,
    *,
    domain: tuple[float, float] | None = None,
    grid: bool = False,
) -> alt.Y:
    axis = alt.Axis(grid=grid) if grid else alt.Axis()
    if domain is not None and math.isfinite(domain[0]) and math.isfinite(domain[1]) and domain[1] > domain[0]:
        return alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=[domain[0], domain[1]]), axis=axis)
    return alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False), axis=axis)


# ── 1. Control Chart (Full & Focused) ────────────────────────────────────────


def build_control_plot(
    *,
    tt: np.ndarray,
    epochs: np.ndarray,
    y: np.ndarray,
    out_bound: np.ndarray,
    row_ids: Sequence[int] | None,
    upper_limit: float,
    lower_limit: float,
    plot_limit: tuple[float, float],
    dep_label: str,
    time_label: str,
    spread_equally: bool = True,
    line_type: Literal["points", "line", "both"] = "line",
    axis_limit: Literal["allData", "controlBounds"] = "allData",
    show_grid: bool = False,
) -> alt.LayerChart:
    """Build control chart with dashed limits, boundary-crossing segment split, and `_row_id` selection."""
    is_temporal = not spread_equally
    x_field = "time" if is_temporal else "tt"
    x_title = time_label if is_temporal else "Time"
    y_domain = (plot_limit[1], plot_limit[0]) if axis_limit == "controlBounds" else None

    x_enc = _x_enc(x_field, x_title, is_temporal=is_temporal, grid=show_grid)
    y_enc = _y_enc("y", dep_label, domain=y_domain, grid=show_grid)

    status_domain = ["In Control", "Out of Bounds"]
    status_range = [_IN_CONTROL_BLUE, _OUT_BOUND_ORANGE]
    color_enc = alt.Color(
        "status:N",
        title="Status",
        scale=alt.Scale(domain=status_domain, range=status_range),
        legend=alt.Legend(title="Status", orient="bottom"),
    )

    layers: list[alt.Chart] = []

    # Horizontal dashed control bounds
    rule_vals = [v for v in (upper_limit, lower_limit) if math.isfinite(v)]
    if rule_vals:
        df_rules = pl.DataFrame({"lim": rule_vals})
        layers.append(
            alt.Chart(df_rules)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5, color=_LIMIT_RED, clip=True)
            .encode(y=_y_enc("lim", dep_label, domain=y_domain, grid=show_grid))
        )

    # Line segments with exact boundary crossings colored by in-control vs out-of-bounds
    if line_type in ("line", "both") and len(y) >= 2:
        pts: list[tuple[float, float, float, bool]] = []
        for i in range(len(y)):
            if math.isfinite(float(y[i])):
                pts.append((float(tt[i]), float(epochs[i]), float(y[i]), bool(out_bound[i])))
        cross_hi = find_crossings(tt, y, epochs, upper_limit)
        cross_lo = find_crossings(tt, y, epochs, lower_limit)
        for tt_c, ep_c, lim_c in cross_hi + cross_lo:
            pts.append((tt_c, ep_c, lim_c, True))
        pts.sort(key=lambda r: r[0])

        # Build contiguous colored line segments (each segment is a 2-point group)
        seg_x: list[Any] = []
        seg_y: list[float] = []
        seg_id: list[int] = []
        seg_status: list[str] = []
        for s_i in range(len(pts) - 1):
            t0, e0, y0, _ = pts[s_i]
            t1, e1, y1, _ = pts[s_i + 1]
            y_mid = 0.5 * (y0 + y1)
            is_oob = (y_mid > upper_limit) or (y_mid < lower_limit)
            st = "Out of Bounds" if is_oob else "In Control"
            x0_v = format_timestamps_iso_utc([e0])[0] if is_temporal else t0
            x1_v = format_timestamps_iso_utc([e1])[0] if is_temporal else t1
            seg_x.extend([x0_v, x1_v])
            seg_y.extend([y0, y1])
            seg_id.extend([s_i, s_i])
            seg_status.extend([st, st])

        if seg_x:
            df_seg = pl.DataFrame({x_field: seg_x, "y": seg_y, "seg": seg_id, "status": seg_status})
            layers.append(
                alt.Chart(df_seg)
                .mark_line(strokeWidth=1.8, clip=True)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    detail="seg:N",
                    color=color_enc,
                )
            )

    # Observed points (with `_row_id` brushing when points are shown)
    if line_type in ("points", "both"):
        valid_idx = [i for i in range(len(y)) if math.isfinite(float(y[i]))]
        x_pts: list[Any] = (
            format_timestamps_iso_utc([epochs[i] for i in valid_idx])
            if is_temporal
            else [float(tt[i]) for i in valid_idx]
        )
        y_pts = [float(y[i]) for i in valid_idx]
        st_pts = ["Out of Bounds" if bool(out_bound[i]) else "In Control" for i in valid_idx]
        cols: dict[str, Any] = {x_field: x_pts, "y": y_pts, "status": st_pts}
        has_sel = row_ids is not None
        if has_sel and row_ids is not None:
            cols["_row_id"] = [int(row_ids[i]) for i in valid_idx]
        df_pts = pl.DataFrame(cols)

        pt_chart = alt.Chart(df_pts).mark_circle(size=44, clip=True)
        tt_list = [
            alt.Tooltip(f"{x_field}:T" if is_temporal else f"{x_field}:Q", title=x_title),
            alt.Tooltip("y:Q", title=dep_label, format=".4g"),
            alt.Tooltip("status:N", title="Status"),
        ]
        if has_sel:
            sel = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            pt_chart = pt_chart.encode(
                x=x_enc,
                y=y_enc,
                color=color_enc,
                opacity=alt.condition(sel, alt.value(0.9), alt.value(0.25)),
                tooltip=tt_list,
            ).add_params(sel)
        else:
            pt_chart = pt_chart.encode(x=x_enc, y=y_enc, color=color_enc, tooltip=tt_list)
        layers.append(pt_chart)

    chart = (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=580, height=340)
    )
    return chart


# ── 2. Outlier Histogram (Pre-Binned Stacked Bars) ───────────────────────────


def build_histogram_plot(
    y: np.ndarray,
    out_bound: np.ndarray,
    *,
    dep_label: str,
) -> alt.Chart:
    """Pre-binned stacked histogram colored by In Control vs Out of Bounds (Doane's rule)."""
    y_arr = np.asarray(y, dtype=np.float64)
    oob = np.asarray(out_bound, dtype=bool)
    valid = np.isfinite(y_arr)
    yv = y_arr[valid]
    obv = oob[valid]
    n = yv.size

    if n < 2 or float(np.ptp(yv)) == 0.0:
        x0 = float(yv[0]) if n >= 1 else 0.0
        edges = np.array([x0 - 0.5, x0 + 0.5], dtype=np.float64)
    else:
        # Match upstream Doane-style bin count capped sensibly to [5, 40]
        sigma_g1 = math.sqrt((6.0 * max(1, n - 2)) / ((n + 1.0) * (n + 3.0)))
        std = float(np.std(yv, ddof=1))
        skew = abs(float(np.mean(((yv - float(np.mean(yv))) / std) ** 3))) if std > 0.0 else 0.0
        k_bins = int(round(1.0 + math.log2(n) + math.log2(1.0 + skew / max(sigma_g1, 1e-9))))
        k_bins = max(5, min(40, k_bins))
        _, edges = np.histogram(yv, bins=k_bins)

    in_counts, _ = np.histogram(yv[~obv], bins=edges)
    out_counts, _ = np.histogram(yv[obv], bins=edges)

    bin_starts: list[float] = []
    bin_ends: list[float] = []
    counts: list[int] = []
    statuses: list[str] = []
    for i in range(len(edges) - 1):
        b0, b1 = float(edges[i]), float(edges[i + 1])
        bin_starts.extend([b0, b0])
        bin_ends.extend([b1, b1])
        counts.extend([int(in_counts[i]), int(out_counts[i])])
        statuses.extend(["In Control", "Out of Bounds"])

    df_hist = pl.DataFrame(
        {
            "bin_start": bin_starts,
            "bin_end": bin_ends,
            "count": counts,
            "status": statuses,
        }
    )

    return (
        alt.Chart(df_hist)
        .mark_bar(clip=True)
        .encode(
            x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title=dep_label),
            x2=alt.X2("bin_end:Q"),
            y=alt.Y("count:Q", title="Count", stack="zero"),
            color=alt.Color(
                "status:N",
                title="Status",
                scale=alt.Scale(domain=["In Control", "Out of Bounds"], range=[_IN_CONTROL_BLUE, _OUT_BOUND_ORANGE]),
                legend=alt.Legend(title="Status", orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("bin_start:Q", title="Bin start", format=".4g"),
                alt.Tooltip("bin_end:Q", title="Bin end", format=".4g"),
                alt.Tooltip("status:N", title="Status"),
                alt.Tooltip("count:Q", title="Count"),
            ],
        )
        .properties(width=450, height=320)
    )


# ── 3. ACF & PACF Plots ──────────────────────────────────────────────────────


def build_acf_plot(
    lags: Sequence[int],
    values: Sequence[float],
    n_used: int,
    *,
    y_title: str = "ACF",
) -> alt.LayerChart:
    """Lollipop/stem ACF or PACF plot with +/- 1.96/sqrt(n) dashed 95% bounds."""
    clim = float(sp_stats.norm.ppf(0.975) / math.sqrt(max(1, n_used)))
    return acf_pacf_chart(
        lags,
        values,
        ci_upper=clim,
        y_title=y_title,
        show_ci=True,
        style="stem",
        ci_color=_CI_BLUE,
        width=480,
        height=300,
    )


# ── 4. Forecast Evaluation Plan Plot ─────────────────────────────────────────


def build_cv_plan_plot(
    *,
    tt: np.ndarray,
    epochs: np.ndarray,
    y: np.ndarray,
    slices: Sequence[dict[str, Any]],
    dep_label: str,
    time_label: str,
    equal_distance: bool = True,
    max_slices: int = 5,
    slice_start: Literal["head", "tail"] = "tail",
) -> alt.Chart | alt.VConcatChart:
    """Stacked per-slice evaluation plan showing Analysis vs Assessment windows."""
    is_temporal = not equal_distance
    x_field = "time" if is_temporal else "tt"
    x_title = time_label if is_temporal else "Time"

    ordered = list(reversed(slices)) if slice_start == "tail" else list(slices)
    shown = ordered[: max(1, int(max_slices))]

    color_enc = alt.Color(
        "period:N",
        title="Time period",
        scale=alt.Scale(domain=["Analysis", "Assessment"], range=[_IN_CONTROL_BLUE, _OUT_BOUND_ORANGE]),
        legend=alt.Legend(title="Time period", orient="bottom"),
    )

    panels: list[alt.Chart] = []
    for sl in shown:
        an_idx = sl["analysis"]
        as_idx = sl["assessment"]
        idxs = list(an_idx) + list(as_idx)
        periods = ["Analysis"] * len(an_idx) + ["Assessment"] * len(as_idx)
        # Connect last Analysis point to first Assessment point seamlessly
        x_vals: list[Any] = (
            format_timestamps_iso_utc([epochs[i] for i in idxs])
            if is_temporal
            else [float(tt[i]) for i in idxs]
        )
        y_vals = [float(y[i]) if math.isfinite(float(y[i])) else None for i in idxs]
        df_sl = pl.DataFrame({x_field: x_vals, "y": y_vals, "period": periods})
        p = (
            alt.Chart(df_sl)
            .mark_line(strokeWidth=1.8, clip=True)
            .encode(
                x=_x_enc(x_field, x_title, is_temporal=is_temporal, grid=True),
                y=_y_enc("y", dep_label, grid=True),
                color=color_enc,
                tooltip=[
                    alt.Tooltip(f"{x_field}:T" if is_temporal else f"{x_field}:Q", title=x_title),
                    alt.Tooltip("y:Q", title=dep_label, format=".4g"),
                    alt.Tooltip("period:N", title="Time period"),
                ],
            )
            .properties(title=str(sl["name"]), width=560, height=150)
        )
        panels.append(p)

    if len(panels) == 1:
        return panels[0]
    return (
        alt.vconcat(*panels)
        .resolve_scale(x="independent", y="independent", color="shared")
        .resolve_legend(color="shared")
    )


# ── 5. PIT Binned Density Plots (Pre-Binned 10-Bin Uniformity Panels) ────────


def build_pit_plot(
    pit_by_model: dict[str, list[float]],
) -> alt.LayerChart | alt.ConcatChart:
    """10-bin `[0, 1]` PIT density histograms with uniform `0.1` dashed reference line."""
    edges = np.linspace(0.0, 1.0, 11)
    panels: list[alt.LayerChart] = []

    for model_label, raw_vals in pit_by_model.items():
        vals = np.asarray([v for v in raw_vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
        counts, _ = np.histogram(np.clip(vals, 0.0, 1.0), bins=edges)
        total = max(1, int(np.sum(counts)))
        rel_freq = counts / float(total)

        df_bin = pl.DataFrame(
            {
                "bin_start": edges[:-1].tolist(),
                "bin_end": edges[1:].tolist(),
                "density": rel_freq.tolist(),
            }
        )
        bars = (
            alt.Chart(df_bin)
            .mark_bar(color="#94A3B8", stroke="#334155", strokeWidth=0.8, clip=True)
            .encode(
                x=alt.X("bin_start:Q", bin=alt.Bin(binned=True), title="PIT", scale=alt.Scale(domain=[0.0, 1.0])),
                x2=alt.X2("bin_end:Q"),
                y=alt.Y("density:Q", title="Density"),
                tooltip=[
                    alt.Tooltip("bin_start:Q", title="Bin start", format=".2f"),
                    alt.Tooltip("bin_end:Q", title="Bin end", format=".2f"),
                    alt.Tooltip("density:Q", title="Density", format=".3f"),
                ],
            )
        )
        ref_line = (
            alt.Chart(pl.DataFrame({"u": [0.1]}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.4, color=_LIMIT_RED, clip=True)
            .encode(y=alt.Y("u:Q", title="Density"))
        )
        panels.append(alt.layer(bars, ref_line).properties(title=model_label, width=300, height=240))

    if len(panels) == 1:
        return panels[0]
    cols = 2 if len(panels) > 1 else 1
    return alt.concat(*panels, columns=cols)


# ── 6. Forecast Verification Prediction Plots (Per-Slice Comparison) ─────────


def build_verification_prediction_plot(
    *,
    tt: np.ndarray,
    y: np.ndarray,
    slices: Sequence[dict[str, Any]],
    model_preds_by_slice: dict[str, list[dict[str, Any]]],
    upper_limit: float,
    lower_limit: float,
    plot_limit: tuple[float, float],
    dep_label: str,
    max_slices: int = 5,
    slice_start: Literal["head", "tail"] = "tail",
) -> alt.LayerChart | alt.VConcatChart:
    """Per-slice comparison of observed Data vs selected model mean forecasts + dashed control bounds."""
    n_slices = len(slices)
    slice_order = list(range(n_slices - 1, -1, -1)) if slice_start == "tail" else list(range(n_slices))
    shown_indices = slice_order[: max(1, int(max_slices))]

    series_names = ["Data"] + list(model_preds_by_slice.keys())
    series_colors = ["#1E293B"] + [_SERIES_PALETTE[i % len(_SERIES_PALETTE)] for i in range(len(model_preds_by_slice))]
    has_bma = "BMA" in series_names
    color_enc = alt.Color(
        "series:N",
        title="Model",
        scale=alt.Scale(domain=series_names, range=series_colors),
        legend=alt.Legend(title="Model", orient="bottom", labelLimit=320),
    )
    dash_enc = (
        alt.StrokeDash(
            "series:N",
            title="Model",
            scale=alt.Scale(
                domain=series_names,
                range=[[6, 3] if s == "BMA" else [1, 0] for s in series_names],
            ),
            legend=alt.Legend(title="Model", orient="bottom", labelLimit=320),
        )
        if has_bma
        else None
    )

    y_dom = (plot_limit[1], plot_limit[0]) if (math.isfinite(plot_limit[0]) and math.isfinite(plot_limit[1]) and plot_limit[0] > plot_limit[1]) else None
    rule_vals = [v for v in (upper_limit, lower_limit) if math.isfinite(v)]
    tt_list = [
        alt.Tooltip("tt:Q", title="Time"),
        alt.Tooltip("series:N", title="Model"),
        alt.Tooltip("value:Q", title=dep_label, format=".4g"),
    ]

    panels: list[alt.LayerChart] = []
    for s_idx in shown_indices:
        sl = slices[s_idx]
        an_idx = sl["analysis"]
        as_idx = sl["assessment"]
        full_idx = list(an_idx) + list(as_idx)

        base_tt: list[float] = []
        base_val: list[float] = []
        base_ser: list[str] = []
        bma_tt: list[float] = []
        bma_val: list[float] = []
        bma_ser: list[str] = []

        for idx in full_idx:
            yv = float(y[idx])
            if math.isfinite(yv):
                base_tt.append(float(tt[idx]))
                base_val.append(yv)
                base_ser.append("Data")

        for m_label, per_slice in model_preds_by_slice.items():
            if s_idx >= len(per_slice) or per_slice[s_idx] is None:
                continue
            p_means = per_slice[s_idx]["mean"]
            target_tt = bma_tt if m_label == "BMA" else base_tt
            target_val = bma_val if m_label == "BMA" else base_val
            target_ser = bma_ser if m_label == "BMA" else base_ser
            for k, idx in enumerate(as_idx):
                if k < len(p_means) and p_means[k] is not None and math.isfinite(float(p_means[k])):
                    target_tt.append(float(tt[idx]))
                    target_val.append(float(p_means[k]))
                    target_ser.append(m_label)

        df_base = pl.DataFrame({"tt": base_tt, "value": base_val, "series": base_ser})
        sub_layers: list[alt.Chart] = []
        if rule_vals:
            sub_layers.append(
                alt.Chart(pl.DataFrame({"lim": rule_vals}))
                .mark_rule(strokeDash=[5, 4], strokeWidth=1.3, color=_LIMIT_RED, clip=True)
                .encode(y=_y_enc("lim", dep_label, domain=y_dom, grid=True))
            )

        base_enc: dict[str, Any] = {
            "x": _x_enc("tt", "Time", is_temporal=False, grid=True),
            "y": _y_enc("value", dep_label, domain=y_dom, grid=True),
            "color": color_enc,
            "tooltip": tt_list,
        }
        if dash_enc is not None:
            base_enc["strokeDash"] = dash_enc
        sub_layers.append(alt.Chart(df_base).mark_line(strokeWidth=1.9, clip=True).encode(**base_enc))

        # Draw BMA as a dedicated dashed overlay on top so it is never occluded by closely matching models
        if bma_tt:
            df_bma = pl.DataFrame({"tt": bma_tt, "value": bma_val, "series": bma_ser})
            bma_enc: dict[str, Any] = {
                "x": _x_enc("tt", "Time", is_temporal=False, grid=True),
                "y": _y_enc("value", dep_label, domain=y_dom, grid=True),
                "color": color_enc,
                "tooltip": tt_list,
            }
            if dash_enc is not None:
                bma_enc["strokeDash"] = dash_enc
            sub_layers.append(alt.Chart(df_bma).mark_line(strokeWidth=2.2, clip=True).encode(**bma_enc))

        layer_chart = alt.layer(*sub_layers)
        if dash_enc is not None:
            layer_chart = layer_chart.resolve_scale(color="shared", strokeDash="shared").resolve_legend(
                color="shared", strokeDash="shared"
            )
        else:
            layer_chart = layer_chart.resolve_scale(color="shared").resolve_legend(color="shared")
        panels.append(layer_chart.properties(title=str(sl["name"]), width=580, height=175))

    if len(panels) == 1:
        return panels[0]
    if dash_enc is not None:
        return (
            alt.vconcat(*panels)
            .resolve_scale(x="independent", color="shared", strokeDash="shared")
            .resolve_legend(color="shared", strokeDash="shared")
        )
    return (
        alt.vconcat(*panels)
        .resolve_scale(x="independent", color="shared")
        .resolve_legend(color="shared")
    )


# ── 7. Future Prediction Plot ────────────────────────────────────────────────


def build_future_prediction_plot(
    *,
    hist_tt: np.ndarray,
    hist_epochs: np.ndarray,
    hist_y: np.ndarray,
    fut_tt: np.ndarray,
    fut_epochs: np.ndarray,
    fut_median: np.ndarray,
    fut_lower: np.ndarray,
    fut_upper: np.ndarray,
    upper_limit: float,
    lower_limit: float,
    plot_limit: tuple[float, float],
    dep_label: str,
    time_label: str,
    model_label: str,
    spread_equally: bool = True,
    axis_limit: Literal["allData", "controlBounds"] = "allData",
    breach_x: float | str | None = None,
) -> alt.LayerChart:
    """Plot historical series + future forecast median + 95% credible ribbon + control bounds."""
    is_temporal = not spread_equally
    x_field = "time" if is_temporal else "tt"
    x_title = time_label if is_temporal else "Time"
    y_dom = (plot_limit[1], plot_limit[0]) if axis_limit == "controlBounds" else None

    x_enc = _x_enc(x_field, x_title, is_temporal=is_temporal, grid=True)
    y_enc = _y_enc("val", dep_label, domain=y_dom, grid=True)

    series_domain = ["Actual", model_label]
    series_range = ["#1E293B", _CI_BLUE]
    color_enc = alt.Color(
        "series:N",
        title="Series",
        scale=alt.Scale(domain=series_domain, range=series_range),
        legend=alt.Legend(title="Series", orient="bottom"),
    )

    layers: list[alt.Chart] = []

    # Shaded 95% credible ribbon for future predictions
    fut_x: list[Any] = format_timestamps_iso_utc(fut_epochs) if is_temporal else fut_tt.tolist()
    df_rib = pl.DataFrame(
        {
            x_field: fut_x,
            "lwr": np.asarray(fut_lower, dtype=np.float64).tolist(),
            "upr": np.asarray(fut_upper, dtype=np.float64).tolist(),
        }
    )
    layers.append(
        alt.Chart(df_rib)
        .mark_area(opacity=0.28, color=_CI_BLUE, clip=True)
        .encode(
            x=x_enc,
            y=_y_enc("lwr", dep_label, domain=y_dom, grid=True),
            y2="upr:Q",
        )
    )

    # Control bounds (horizontal dashed red)
    rule_vals = [v for v in (upper_limit, lower_limit) if math.isfinite(v)]
    if rule_vals:
        layers.append(
            alt.Chart(pl.DataFrame({"lim": rule_vals}))
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.4, color=_LIMIT_RED, clip=True)
            .encode(y=_y_enc("lim", dep_label, domain=y_dom, grid=True))
        )

    # Vertical dashed split rule at end of history
    if len(hist_tt) > 0:
        split_v: Any = format_timestamps_iso_utc([float(hist_epochs[-1])])[0] if is_temporal else float(hist_tt[-1])
        layers.append(
            alt.Chart(pl.DataFrame({x_field: [split_v]}))
            .mark_rule(strokeDash=[4, 4], strokeWidth=1.2, opacity=0.75, clip=True)
            .encode(x=x_enc)
        )

    # Optional vertical dashed breach marker
    if breach_x is not None:
        layers.append(
            alt.Chart(pl.DataFrame({x_field: [breach_x]}))
            .mark_rule(strokeDash=[4, 3], strokeWidth=1.5, color=_LIMIT_RED, clip=True)
            .encode(x=x_enc)
        )

    # Combined Actual + Forecast median line
    valid_h = [i for i in range(len(hist_y)) if math.isfinite(float(hist_y[i]))]
    h_x: list[Any] = (
        format_timestamps_iso_utc([hist_epochs[i] for i in valid_h])
        if is_temporal
        else [float(hist_tt[i]) for i in valid_h]
    )
    h_y = [float(hist_y[i]) for i in valid_h]
    f_y = np.asarray(fut_median, dtype=np.float64).tolist()

    df_lines = pl.DataFrame(
        {
            x_field: h_x + fut_x,
            "val": h_y + f_y,
            "series": ["Actual"] * len(h_x) + [model_label] * len(fut_x),
        }
    )
    layers.append(
        alt.Chart(df_lines)
        .mark_line(strokeWidth=1.9, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            color=color_enc,
            tooltip=[
                alt.Tooltip(f"{x_field}:T" if is_temporal else f"{x_field}:Q", title=x_title),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("val:Q", title=dep_label, format=".4g"),
            ],
        )
    )

    return (
        alt.layer(*layers)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=580, height=340)
    )
