"""Predictive Analytics (`predictiveAnalytics`) for `jaspPredictiveAnalyticsNeo`.

Standalone NEO Python NG port of `jasp-stats/jaspPredictiveAnalytics`, combining:
- Statistical process control bounds, control charts (full & focused), summary & outlier
  diagnostic tables, outlier histogram, and exact ACF/PACF plots.
- Feature engineering: missing-value interpolation (`imputeTS::na_interpolation`), lagged
  dependent variables (`y_lag1..L`), automatic 25-column date/time signature features, and
  factor dummy coding preserving explicit `jasp.factor_levels()` ordering.
- Rolling & cumulative time-series cross-validation across all 11 QML forecasting models
  (`lmSpike`, `lmSpikeReg`, `lmSpikeRegLag`, `bstsLinear`, `bstsLinearReg`, `bstsAr`,
  `bstsArReg`, `prophet`, `prophetReg`, `bartReg`, `bartRegLag`).
- Exact `scoringRules` / `scoringutils` probabilistic & deterministic evaluation metrics
  (CRPS, DSS, Log score, Coverage, Bias, PIT, MAE, RMSE, R^2) + PIT binned density plots.
- Ensemble Bayesian Model Averaging (`EBMAforecast` EM & Gibbs mixture weights + out-of-sample
  evaluation + weights tables).
- Out-of-sample Future Prediction (Training Indicator or Periodical across 7 time units) with
  credible intervals and out-of-bound breach probability reporting.
- Granular `@jasp.step(cache="auto")` CAS DAG looping OUTSIDE steps over individual models
  and CV slices, full D11 `_end` token safety, and theme-free Vega-Lite v6 charts.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import jasp
from jasp_stats import r_quantile

from ._common import (
    CvSlice,
    build_cv_plan,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    compute_acf_pacf,
    compute_control_bounds,
    extract_qml_types,
    format_timestamps_display,
    format_timestamps_iso_utc,
    lag_matrix,
    make_period_steps,
    na_interpolation,
    normalize_proportion,
    parse_timestamp_series,
    timeseries_signature_date,
    unwrap_jasp_float,
)
from ._models import (
    fit_and_predict_model,
    model_display_label,
    normalize_model_code,
)
from ._scoring import (
    EbmaFit,
    ebma_predict,
    ebma_sample_draws,
    fit_ebma_em,
    fit_ebma_gibbs,
    quant_inv,
    score_predictions,
)
from .plots import (
    build_acf_plot,
    build_control_plot,
    build_cv_plan_plot,
    build_future_prediction_plot,
    build_histogram_plot,
    build_pit_plot,
    build_verification_prediction_plot,
)


# ── Pydantic Options Model (1:1 Parity with `predictiveAnalytics.qml`) ───────


class PredictiveAnalyticsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Variables
    dependent: str = ""
    dependent_types: list[str] = Field(default_factory=list, alias="dependent.types")
    time: str = ""
    time_types: list[str] = Field(default_factory=list, alias="time.types")
    covariates: list[str] = Field(default_factory=list)
    covariates_types: list[str] = Field(default_factory=list, alias="covariates.types")
    factors: list[str] = Field(default_factory=list)
    factors_types: list[str] = Field(default_factory=list, alias="factors.types")
    training_indicator: str = Field(default="", alias="trainingIndicator")
    training_indicator_types: list[str] = Field(default_factory=list, alias="trainingIndicator.types")

    # Time Series Descriptives — Error Bound Selection Method
    error_bound_method_drop: Literal["stdDevBound", "manualBound"] = Field(
        default="stdDevBound", alias="errorBoundMethodDrop"
    )
    manual_bound_method: Literal["manualBoundUniform", "manualBoundCustom"] = Field(
        default="manualBoundUniform", alias="manualBoundMethod"
    )
    manual_bound_mean: float = Field(default=0.0, alias="manualBoundMean")
    manual_bound_error_bound: float = Field(default=0.0, alias="manualBoundErrorBound")
    manual_upper_bound: float = Field(default=0.0, alias="manualUpperBound")
    manual_lower_bound: float = Field(default=0.0, alias="manualLowerBound")
    sigma_bound: float = Field(default=2.0, alias="sigmaBound")
    trimmed_mean_check: bool = Field(default=False, alias="trimmedMeanCheck")
    trimmed_mean_percent: float = Field(default=0.0, ge=0.0, le=0.5, alias="trimmedMeanPercent")
    control_period_check: bool = Field(default=False, alias="controlPeriodCheck")
    control_period_start: int = Field(default=0, alias="controlPeriodStart")
    control_period_end: int = Field(default=0, alias="controlPeriodEnd")

    # Control Plots
    control_plot_check: bool = Field(default=True, alias="controlPlotCheck")
    control_spread_points_equally: bool = Field(default=True, alias="controlSpreadPointsEqually")
    control_line_type: Literal["points", "line", "both"] = Field(default="line", alias="controlLineType")
    x_axis_limit: Literal["allData", "controlBounds"] = Field(default="allData", alias="xAxisLimit")
    control_plot_grid: bool = Field(default=False, alias="controlPlotGrid")
    control_plot_zoom_check: bool = Field(default=False, alias="controlPlotZoomCheck")
    zoom_period_start: int = Field(default=0, alias="zoomPeriodStart")
    zoom_period_end: int = Field(default=0, alias="zoomPeriodEnd")
    control_plot_reporting_check: bool = Field(default=False, alias="controlPlotReportingCheck")
    control_plot_reporting_percent: float = Field(default=0.05, alias="controlPlotReportingPercent")

    # Diagnostics
    summary_stats_table_check: bool = Field(default=False, alias="summaryStatsTableCheck")
    outlier_table_check: bool = Field(default=False, alias="outlierTableCheck")
    outlier_table_transpose_check: bool = Field(default=False, alias="outlierTableTransposeCheck")
    outlier_table_focus_check: bool = Field(default=False, alias="outlierTableFocusCheck")
    outlier_table_start: int = Field(default=0, alias="outLierTableStart")
    outlier_table_end: int = Field(default=0, alias="outLierTableEnd")
    outlier_histogram_check: bool = Field(default=False, alias="outlierHistogramCheck")
    acf_plot_check: bool = Field(default=False, alias="acfPlotCheck")
    acf_lags_max: int = Field(default=30, ge=1, alias="acfLagsMax")
    acf_partial_check: bool = Field(default=False, alias="acfPartialCheck")

    # Feature Engineering
    feat_eng_lags: int = Field(default=0, ge=0, alias="featEngLags")
    feat_eng_auto_time_based: bool = Field(default=False, alias="featEngAutoTimeBased")
    feat_eng_impute_ts: bool = Field(default=False, alias="featEngImputeTS")

    # Forecast Evaluation
    resample_forecast_horizon: int = Field(default=10, ge=2, alias="resampleForecastHorizon")
    resample_initial_training: int = Field(default=20, ge=2, alias="resampleInitialTraining")
    resample_skip: int = Field(default=10, ge=1, alias="resampleSkip")
    resample_slice_start: Literal["head", "tail"] = Field(default="tail", alias="resampleSliceStart")
    resample_max_slice: int = Field(default=5, ge=1, alias="resampleMaxSlice")
    resample_cumulative_check: bool = Field(default=False, alias="resampleCumulativeCheck")
    resample_check_show_training_plan: bool = Field(default=False, alias="resampleCheckShowTrainingPlan")
    resample_plan_plot_equal_distance: bool = Field(default=True, alias="resamplePlanPlotEqualDistance")
    resample_plan_plot_max_plots: int = Field(default=5, ge=1, alias="resamplePlanPlotMaxPlots")

    selected_models: list[str] = Field(default_factory=list, alias="selectedModels")

    # Metrics
    metric_crps: bool = Field(default=True, alias="metricCrps")
    metric_dss: bool = Field(default=True, alias="metricDss")
    metric_log: bool = Field(default=True, alias="metricLog")
    metric_coverage: bool = Field(default=True, alias="metricCoverage")
    metric_bias: bool = Field(default=True, alias="metricBias")
    metric_pit: bool = Field(default=True, alias="metricPit")
    metric_mae: bool = Field(default=True, alias="metricMae")
    metric_rmse: bool = Field(default=True, alias="metricRmse")
    metric_r2: bool = Field(default=True, alias="metricR2")

    # PIT & Verification Plots
    pit_plots: list[str] = Field(default_factory=list, alias="pitPlots")
    models_to_plot: list[str] = Field(default_factory=list, alias="modelsToPlot")
    models_to_plot_slices: int = Field(default=5, ge=1, alias="modelsToPlotSlices")

    # Ensemble Bayesian Model Averaging
    check_perform_bma: bool = Field(default=False, alias="checkPerformBma")
    bma_method: Literal["bmaMethodEm", "bmaMethodGibbs"] = Field(default="bmaMethodEm", alias="bmaMethod")
    bma_test_period: Literal["bmaTestNextSlice", "bmaSameSlice"] = Field(
        default="bmaTestNextSlice", alias="bmaTestPeriod"
    )
    bma_test_prop: float = Field(default=0.30, alias="bmaTestProp")
    bma_weights_table: bool = Field(default=True, alias="bmaWeightsTable")
    bma_weights_table_per_slice: bool = Field(default=False, alias="bmaWeightsTablePerSlice")

    # Future Prediction
    selected_future_prediction_model: str = Field(default="", alias="selectedFuturePredictionModel")
    future_pred_prediction_type: Literal[
        "noFuturePrediction", "trainingIndicator", "periodicalPrediction", "timepoints"
    ] = Field(default="noFuturePrediction", alias="futurePredPredictionType")
    periodical_prediction_number: int = Field(default=10, ge=1, alias="periodicalPredictionNumber")
    periodical_prediction_unit: Literal[
        "secs", "mins", "hours", "days", "weeks", "months", "years"
    ] = Field(default="days", alias="periodicalPredictionUnit")
    future_pred_training_period: Literal["last", "all"] = Field(
        default="last", alias="futurePredTrainingPeriod"
    )
    future_pred_training_points: int = Field(default=20, ge=2, alias="futurePredTrainingPoints")
    check_future_prediction_plot: bool = Field(default=False, alias="checkFuturePredictionPlot")
    future_pred_spread_points_equally: bool = Field(default=False, alias="futurePredSpreadPointsEqually")
    future_pred_reporting_check: bool = Field(default=False, alias="futurePredReportingCheck")
    future_pred_threshold: float = Field(default=0.95, alias="futurePredThreshold")

    # Upstream QML RadioButton `name: "all"` & commented-out placeholder controls (for 0 QML warnings)
    all_training_radio: Any = Field(default=None, alias="all")
    control_mean_legacy: Any = Field(default=None, alias="controlMean")
    control_error_legacy: Any = Field(default=None, alias="controlError")
    outlier_histogram_density: Any = Field(default=None, alias="outlierHistogramDensity")
    models_to_plot_ci: Any = Field(default=None, alias="modelsToPlotCredibleInterval")
    timepoints_legacy: Any = Field(default=None, alias="timepoints")
    future_prediction_points: Any = Field(default=None, alias="futurePredictionPoints")

    # Optional seed for deterministic tests/reproducibility (not bound in QML)
    seed: int = Field(default=42)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = unwrap_jasp_float(dict(data))
        for key, tkey in (
            ("dependent", "dependent.types"),
            ("time", "time.types"),
            ("covariates", "covariates.types"),
            ("factors", "factors.types"),
            ("trainingIndicator", "trainingIndicator.types"),
        ):
            if key in out and tkey not in out and tkey.replace(".", "_") not in out:
                t = extract_qml_types(out[key])
                if t:
                    out[tkey] = t
        # Handle upstream QML `RadioButton { name: "all" }` quirk cleanly
        if coerce_bool(out.get("all"), False) and "futurePredTrainingPeriod" not in out:
            out["futurePredTrainingPeriod"] = "all"
        return out

    @field_validator(
        "dependent_types",
        "time_types",
        "covariates",
        "covariates_types",
        "factors",
        "factors_types",
        "training_indicator_types",
        "selected_models",
        "pit_plots",
        "models_to_plot",
        mode="before",
    )
    @classmethod
    def _v_str_list(cls, v: Any) -> list[str]:
        return coerce_str_list(v)

    @field_validator(
        "dependent",
        "time",
        "training_indicator",
        "selected_future_prediction_model",
        mode="before",
    )
    @classmethod
    def _v_str(cls, v: Any) -> str:
        return coerce_single_str(v)

    @field_validator(
        "manual_bound_mean",
        "manual_bound_error_bound",
        "manual_upper_bound",
        "manual_lower_bound",
        "sigma_bound",
        "trimmed_mean_percent",
        mode="before",
    )
    @classmethod
    def _v_float(cls, v: Any) -> float:
        return coerce_float(v, 0.0)

    @field_validator("control_plot_reporting_percent", mode="before")
    @classmethod
    def _v_ctrl_rep_pct(cls, v: Any) -> float:
        return normalize_proportion(v, default=0.05)

    @field_validator("bma_test_prop", mode="before")
    @classmethod
    def _v_bma_prop(cls, v: Any) -> float:
        p = normalize_proportion(v, default=0.30)
        return p if 0.0 < p < 1.0 else 0.30

    @field_validator("future_pred_threshold", mode="before")
    @classmethod
    def _v_fut_thr(cls, v: Any) -> float:
        return normalize_proportion(v, default=0.95)

    @field_validator(
        "control_period_start",
        "control_period_end",
        "zoom_period_start",
        "zoom_period_end",
        "outlier_table_start",
        "outlier_table_end",
        "feat_eng_lags",
        "seed",
        mode="before",
    )
    @classmethod
    def _v_nonneg_int(cls, v: Any) -> int:
        return max(0, coerce_int(v, 0))

    @field_validator(
        "acf_lags_max",
        "resample_skip",
        "resample_max_slice",
        "resample_plan_plot_max_plots",
        "models_to_plot_slices",
        "periodical_prediction_number",
        mode="before",
    )
    @classmethod
    def _v_pos_int(cls, v: Any) -> int:
        return max(1, coerce_int(v, 1))

    @field_validator(
        "resample_forecast_horizon",
        "resample_initial_training",
        "future_pred_training_points",
        mode="before",
    )
    @classmethod
    def _v_ge2_int(cls, v: Any) -> int:
        return max(2, coerce_int(v, 2))

    @field_validator(
        "trimmed_mean_check",
        "control_period_check",
        "control_plot_check",
        "control_spread_points_equally",
        "control_plot_grid",
        "control_plot_zoom_check",
        "control_plot_reporting_check",
        "summary_stats_table_check",
        "outlier_table_check",
        "outlier_table_transpose_check",
        "outlier_table_focus_check",
        "outlier_histogram_check",
        "acf_plot_check",
        "acf_partial_check",
        "feat_eng_auto_time_based",
        "feat_eng_impute_ts",
        "resample_cumulative_check",
        "resample_check_show_training_plan",
        "resample_plan_plot_equal_distance",
        "metric_crps",
        "metric_dss",
        "metric_log",
        "metric_coverage",
        "metric_bias",
        "metric_pit",
        "metric_mae",
        "metric_rmse",
        "metric_r2",
        "check_perform_bma",
        "bma_weights_table",
        "bma_weights_table_per_slice",
        "check_future_prediction_plot",
        "future_pred_spread_points_equally",
        "future_pred_reporting_check",
        mode="before",
    )
    @classmethod
    def _v_bool(cls, v: Any) -> bool:
        return coerce_bool(v, False)


# ── Granular Content-Addressed Steps (`@jasp.step(cache="auto")`) ────────────


@jasp.step(cache="auto")
def prepare_predan_data_step(
    sub: jasp.DatasetView,
    dependent: str,
    time_col: str,
    covariates: list[str],
    factors: list[str],
    training_indicator: str,
) -> dict[str, Any]:
    """Validate and extract raw columns, preserving explicit factor level ordering and `_row_id`."""
    df = sub.to_polars(include_row_id=True)
    n = df.height
    if n == 0:
        return {"error": "The dataset contains no rows."}

    # Parse Time column strictly
    try:
        epochs = parse_timestamp_series(df.get_column(time_col))
    except ValueError as exc:
        return {"error": str(exc)}

    y_ser = df.get_column(dependent).cast(pl.Float64, strict=False)
    y_arr = np.array([math.nan if v is None else float(v) for v in y_ser.to_list()], dtype=np.float64)
    base_rids = [int(r) for r in df.get_column("__row_id").to_list()]

    # Validate covariates (no missing values)
    cov_cols: list[np.ndarray] = []
    cov_names: list[str] = []
    for c in covariates:
        cs = df.get_column(c).cast(pl.Float64, strict=False)
        arr = np.array([math.nan if v is None else float(v) for v in cs.to_list()], dtype=np.float64)
        if np.any(~np.isfinite(arr)):
            return {
                "error": f"Covariate '{sub.display_name(c)}' contains missing or non-finite values."
            }
        cov_cols.append(arr)
        cov_names.append(sub.display_name(c))

    # Validate factors & encode using explicit `jasp.factor_levels()` ordering (never alphabetically sorted!)
    fac_cols: list[np.ndarray] = []
    fac_names: list[str] = []
    for f in factors:
        fs = df.get_column(f)
        if fs.null_count() > 0:
            return {"error": f"Factor '{sub.display_name(f)}' contains missing values."}
        levels = jasp.factor_levels(fs, observed_only=True)
        raw_vals = [str(v) for v in fs.to_list()]
        disp_f = sub.display_name(f)
        # Match R `model.matrix(~ . - 1, fctrs)` full indicator encoding (zv filter drops constant columns)
        for lvl in levels:
            lvl_str = str(lvl)
            fac_cols.append(np.array([1.0 if v == lvl_str else 0.0 for v in raw_vals], dtype=np.float64))
            fac_names.append(f"{disp_f}_{lvl_str}")

    # Validate Training Indicator (must be uninterrupted 1s followed by uninterrupted 0s)
    train_mask = np.ones(n, dtype=bool)
    if training_indicator:
        ti_ser = df.get_column(training_indicator).cast(pl.Float64, strict=False)
        ti_raw = ti_ser.to_list()
        if any(v is None or not math.isfinite(float(v)) for v in ti_raw):
            return {"error": "'Include in Training' variable contains missing values."}
        ti_bool = [bool(int(round(float(v)))) for v in ti_raw]
        # Compute run-length encoding values
        rle_vals: list[bool] = []
        for b in ti_bool:
            if not rle_vals or rle_vals[-1] != b:
                rle_vals.append(b)
        if rle_vals != [True, False]:
            return {
                "error": (
                    "The 'Include in Training' variable you provided does not consist of an uninterrupted "
                    "sequence of ones (1) followed by an uninterrupted sequence of zeros (0). "
                    "This is necessary as the module performs forecast verification on historical data to "
                    "perform out-of-sample predictions for the future. Since time series data is temporally "
                    "dependent, you cannot randomly allocate the ones and zeros in the 'Include in Training' "
                    "variable. Please provide an alternative 'Include in Training' variable or only perform "
                    "forecast verification/periodical prediction."
                )
            }
        train_mask = np.asarray(ti_bool, dtype=bool)

    exog_all = (
        np.column_stack(cov_cols + fac_cols)
        if (cov_cols or fac_cols)
        else np.empty((n, 0), dtype=np.float64)
    )
    exog_names = cov_names + fac_names

    return {
        "error": None,
        "y": y_arr.tolist(),
        "epochs": epochs.tolist(),
        "base_rids": base_rids,
        "train_mask": train_mask.tolist(),
        "exog_flat": exog_all.ravel().tolist(),
        "exog_ncols": int(exog_all.shape[1]),
        "exog_names": exog_names,
        "n_rows": int(n),
    }


@jasp.step(cache="auto")
def engineer_features_step(
    y_all: list[float],
    epochs_all: list[float],
    exog_flat: list[float],
    exog_ncols: int,
    exog_names: list[str],
    train_mask: list[bool],
    feat_lags: int,
    feat_auto_time: bool,
    feat_impute: bool,
) -> dict[str, Any]:
    """Apply missing-value interpolation, lag matrix construction, and automatic date signature features."""
    n = len(y_all)
    y = np.asarray(y_all, dtype=np.float64)
    epochs = np.asarray(epochs_all, dtype=np.float64)
    mask = np.asarray(train_mask, dtype=bool)
    exog = (
        np.asarray(exog_flat, dtype=np.float64).reshape(n, exog_ncols)
        if exog_ncols > 0
        else np.empty((n, 0), dtype=np.float64)
    )

    if feat_impute and np.any(~np.isfinite(y)):
        # Impute only across training rows if future y is intentionally NA under trainingIndicator
        if np.any(~mask):
            y_tr = y[mask]
            if np.any(~np.isfinite(y_tr)) and int(np.sum(np.isfinite(y_tr))) >= 2:
                y = y.copy()
                y[mask] = na_interpolation(y_tr, option="linear")
        elif int(np.sum(np.isfinite(y))) >= 2:
            y = na_interpolation(y, option="linear")

    exog_parts: list[np.ndarray] = []
    out_exog_names: list[str] = []
    if exog.shape[1] > 0:
        exog_parts.append(exog)
        out_exog_names.extend(exog_names)

    if feat_auto_time:
        ts_mat, ts_names = timeseries_signature_date(epochs)
        exog_parts.append(ts_mat)
        out_exog_names.extend(ts_names)

    exog_full = np.hstack(exog_parts) if exog_parts else np.empty((n, 0), dtype=np.float64)
    lags_full, lag_names = lag_matrix(y, feat_lags)

    tr_idx = np.flatnonzero(mask)
    fut_idx = np.flatnonzero(~mask)

    return {
        "y_train": y[tr_idx].tolist(),
        "epochs_train": epochs[tr_idx].tolist(),
        "exog_train_flat": exog_full[tr_idx].ravel().tolist(),
        "lags_train_flat": lags_full[tr_idx].ravel().tolist(),
        "y_future": y[fut_idx].tolist(),
        "epochs_future": epochs[fut_idx].tolist(),
        "exog_future_flat": exog_full[fut_idx].ravel().tolist(),
        "exog_ncols": int(exog_full.shape[1]),
        "exog_names": out_exog_names,
        "lag_ncols": int(lags_full.shape[1]),
        "lag_names": lag_names,
    }


@jasp.step(cache="auto")
def fit_predict_slice_step(
    model_code: str,
    train_y: list[float],
    train_epochs: list[float],
    train_exog_flat: list[float],
    exog_ncols: int,
    exog_names: list[str],
    train_lags_flat: list[float],
    lag_ncols: int,
    lag_names: list[str],
    test_y: list[float],
    test_epochs: list[float],
    test_exog_flat: list[float],
    seed: int,
) -> dict[str, Any]:
    """Fit ONE model on ONE CV slice and score predictions (called inside outer loop for granular CAS)."""
    n_tr = len(train_y)
    h = len(test_epochs)
    tr_ex = np.asarray(train_exog_flat, dtype=np.float64).reshape(n_tr, exog_ncols) if exog_ncols > 0 else np.empty((n_tr, 0))
    te_ex = np.asarray(test_exog_flat, dtype=np.float64).reshape(h, exog_ncols) if exog_ncols > 0 else np.empty((h, 0))
    tr_lg = np.asarray(train_lags_flat, dtype=np.float64).reshape(n_tr, lag_ncols) if lag_ncols > 0 else np.empty((n_tr, 0))

    dist = fit_and_predict_model(
        model_code,
        np.asarray(train_y, dtype=np.float64),
        np.asarray(train_epochs, dtype=np.float64),
        tr_ex,
        exog_names,
        tr_lg,
        lag_names,
        np.asarray(test_epochs, dtype=np.float64),
        te_ex,
        lag_ncols,
        seed=seed,
    )

    real = np.asarray(test_y, dtype=np.float64)
    scores = score_predictions(dist, real)

    mean_p = np.nanmean(dist, axis=1)
    lwr_p = np.empty(h, dtype=np.float64)
    upr_p = np.empty(h, dtype=np.float64)
    for i in range(h):
        row = dist[i]
        row = row[np.isfinite(row)]
        if row.size > 0:
            lo, hi = r_quantile(row, [0.025, 0.975], qtype=7)
            lwr_p[i], upr_p[i] = float(lo), float(hi)
        else:
            lwr_p[i], upr_p[i] = math.nan, math.nan

    score_means = {
        k: (float(np.nanmean(v)) if np.any(np.isfinite(v)) else math.nan)
        for k, v in scores.items()
    }
    return {
        "mean": mean_p.tolist(),
        "lwr": lwr_p.tolist(),
        "upr": upr_p.tolist(),
        "score_means": score_means,
        "pit": scores["pit"].tolist(),
        "real": real.tolist(),
    }


@jasp.step(cache="auto")
def fit_ebma_slice_step(
    cal_preds_flat: list[float],
    n_cal: int,
    n_models: int,
    cal_y: list[float],
    test_preds_flat: list[float] | None,
    n_test: int,
    test_y: list[float] | None,
    model_names: list[str],
    method: Literal["EM", "gibbs"],
    seed: int,
) -> dict[str, Any]:
    """Calibrate ONE eBMA ensemble slice and evaluate on its corresponding test slice."""
    F_cal = np.asarray(cal_preds_flat, dtype=np.float64).reshape(n_cal, n_models)
    y_c = np.asarray(cal_y, dtype=np.float64)

    if method == "gibbs":
        fit: EbmaFit = fit_ebma_gibbs(F_cal, y_c, model_names, seed=seed)
    else:
        fit = fit_ebma_em(F_cal, y_c, model_names, tol=0.05)

    out: dict[str, Any] = {
        "weights": fit.weights.tolist(),
        "variance": float(fit.variance),
        "log_lik": float(fit.log_lik),
        "test_mean": None,
        "score_means": None,
        "pit": None,
    }
    if test_preds_flat is not None and test_y is not None and n_test > 0:
        F_te = np.asarray(test_preds_flat, dtype=np.float64).reshape(n_test, n_models)
        y_t = np.asarray(test_y, dtype=np.float64)
        pred_mean = ebma_predict(fit, F_te)
        sd_val = math.sqrt(max(1e-12, float(fit.variance)))
        sc = score_predictions(pred_mean, y_t, sd=sd_val)
        out["test_mean"] = pred_mean.tolist()
        out["score_means"] = {
            k: (float(np.nanmean(v)) if np.any(np.isfinite(v)) else math.nan)
            for k, v in sc.items()
        }
        out["pit"] = sc["pit"].tolist()

    return out


@jasp.step(cache="auto")
def fit_predict_future_model_step(
    model_code: str,
    train_y: list[float],
    train_epochs: list[float],
    train_exog_flat: list[float],
    exog_ncols: int,
    exog_names: list[str],
    train_lags_flat: list[float],
    lag_ncols: int,
    lag_names: list[str],
    fut_epochs: list[float],
    fut_exog_flat: list[float],
    upper_limit: float,
    lower_limit: float,
    seed: int,
) -> dict[str, Any]:
    """Fit ONE model on the future training window and compute forecast summary + OOB probabilities."""
    n_tr = len(train_y)
    h = len(fut_epochs)
    tr_ex = np.asarray(train_exog_flat, dtype=np.float64).reshape(n_tr, exog_ncols) if exog_ncols > 0 else np.empty((n_tr, 0))
    fu_ex = np.asarray(fut_exog_flat, dtype=np.float64).reshape(h, exog_ncols) if exog_ncols > 0 else np.empty((h, 0))
    tr_lg = np.asarray(train_lags_flat, dtype=np.float64).reshape(n_tr, lag_ncols) if lag_ncols > 0 else np.empty((n_tr, 0))

    dist = fit_and_predict_model(
        model_code,
        np.asarray(train_y, dtype=np.float64),
        np.asarray(train_epochs, dtype=np.float64),
        tr_ex,
        exog_names,
        tr_lg,
        lag_names,
        np.asarray(fut_epochs, dtype=np.float64),
        fu_ex,
        lag_ncols,
        seed=seed,
    )

    med = np.empty(h, dtype=np.float64)
    lwr = np.empty(h, dtype=np.float64)
    upr = np.empty(h, dtype=np.float64)
    lwr_prob = np.empty(h, dtype=np.float64)
    upr_prob = np.empty(h, dtype=np.float64)
    for i in range(h):
        row = dist[i]
        row = row[np.isfinite(row)]
        if row.size > 0:
            q025, q50, q975 = r_quantile(row, [0.025, 0.5, 0.975], qtype=7)
            med[i], lwr[i], upr[i] = float(q50), float(q025), float(q975)
            lwr_prob[i] = quant_inv(row, lower_limit)
            upr_prob[i] = 1.0 - quant_inv(row, upper_limit)
        else:
            med[i] = lwr[i] = upr[i] = lwr_prob[i] = upr_prob[i] = math.nan

    return {
        "median": med.tolist(),
        "lwr": lwr.tolist(),
        "upr": upr.tolist(),
        "lwr_prob": lwr_prob.tolist(),
        "upr_prob": upr_prob.tolist(),
    }


# ── Helpers for Clean Table Rendering ────────────────────────────────────────


def _clean_num(v: float | None) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _build_control_summary_rows(
    y: np.ndarray,
    areas: Sequence[str | None],
    distances: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute Control Summary Table rows matching `.predanSummaryTable`."""
    n_total = len(y)
    groups = ["Above", "Below", "Inside"]
    rows: list[dict[str, Any]] = []

    for area_name in groups:
        idx = [i for i, a in enumerate(areas) if a == area_name and math.isfinite(float(y[i]))]
        if not idx:
            continue
        vals = y[idx]
        dists = distances[idx]
        finite_d = dists[np.isfinite(dists)]
        rows.append(
            {
                "area": area_name,
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if vals.size >= 2 else None,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "valid": int(vals.size),
                "percent": round(vals.size / float(max(1, n_total)), 4),
                "deviation": float(np.mean(finite_d)) if finite_d.size > 0 else None,
            }
        )

    finite_y = y[np.isfinite(y)]
    if finite_y.size > 0:
        rows.append(
            {
                "area": "All",
                "mean": float(np.mean(finite_y)),
                "sd": float(np.std(finite_y, ddof=1)) if finite_y.size >= 2 else None,
                "min": float(np.min(finite_y)),
                "max": float(np.max(finite_y)),
                "valid": int(finite_y.size),
                "percent": round(finite_y.size / float(max(1, n_total)), 4),
                "deviation": None,
            }
        )
    return rows


# ── Main `@jasp.analysis` Entry Point ────────────────────────────────────────


@jasp.analysis("predictiveAnalytics")
def predictive_analytics(
    data: jasp.Dataset,
    opts: PredictiveAnalyticsOptions,
) -> jasp.Report:
    report = jasp.Report()

    ready = bool(opts.dependent and opts.time)
    if not ready:
        return report

    # Validation: covariates/factors require trainingIndicator for non-verification future predictions
    if (
        (len(opts.covariates) + len(opts.factors) > 0)
        and (not opts.training_indicator)
        and (opts.future_pred_prediction_type != "noFuturePrediction")
    ):
        report.callout(
            "predan_future_cov_error",
            (
                "When 'Covariates' or 'Factors' are provided, they also need to be supplied for the future "
                "prediction period. Please provide the 'Include in Training' variable where a value of '1' "
                "indicates that this period is used for training/verification — and a value of '0' that it is "
                "used for prediction. The values for the dependent variable are allowed to be missing for the "
                "prediction period. Alternatively, remove the covariates and select 'Periodical' under 'Future "
                "Prediction', or choose 'No forecast - verification only'."
            ),
            level="error",
            title="Future Prediction",
        )
        return report

    # Project ONLY the columns needed by the analysis (CAS-minimal view)
    needed_cols: list[str] = [opts.dependent, opts.time]
    for c in opts.covariates:
        if c not in needed_cols:
            needed_cols.append(c)
    for f in opts.factors:
        if f not in needed_cols:
            needed_cols.append(f)
    if opts.training_indicator and opts.training_indicator not in needed_cols:
        needed_cols.append(opts.training_indicator)

    sub = data.select(needed_cols)
    dep_label = data.display_name(opts.dependent)
    time_label = data.display_name(opts.time)

    prep_data = prepare_predan_data_step(
        sub,
        opts.dependent,
        opts.time,
        list(opts.covariates),
        list(opts.factors),
        opts.training_indicator,
    )
    if prep_data.get("error"):
        report.callout("predan_data_error", prep_data["error"], level="error", title="Predictive Analytics")
        return report

    y_all = np.asarray(prep_data["y"], dtype=np.float64)
    epochs_all = np.asarray(prep_data["epochs"], dtype=np.float64)
    base_rids = list(prep_data["base_rids"])
    train_mask = np.asarray(prep_data["train_mask"], dtype=bool)

    tr_idx = np.flatnonzero(train_mask)
    y_ctrl = y_all[tr_idx]
    epochs_ctrl = epochs_all[tr_idx]
    rids_ctrl = [base_rids[i] for i in tr_idx.tolist()]
    tt_ctrl = np.arange(1, len(y_ctrl) + 1, dtype=np.float64)

    bounds = compute_control_bounds(
        y_ctrl,
        error_bound_method=opts.error_bound_method_drop,
        manual_bound_method=opts.manual_bound_method,
        manual_bound_mean=opts.manual_bound_mean,
        manual_bound_error=opts.manual_bound_error_bound,
        manual_upper_bound=opts.manual_upper_bound,
        manual_lower_bound=opts.manual_lower_bound,
        sigma_bound=opts.sigma_bound,
        trimmed_mean_check=opts.trimmed_mean_check,
        trimmed_mean_percent=opts.trimmed_mean_percent,
        control_period_check=opts.control_period_check,
        control_period_start=opts.control_period_start,
        control_period_end=opts.control_period_end,
    )
    upper_limit = float(bounds["upper_limit"])
    lower_limit = float(bounds["lower_limit"])
    plot_limit = bounds["plot_limit"]
    out_bound = bounds["out_bound"]
    areas = bounds["areas"]
    distances = bounds["distances"]

    # ── Section 1: Descriptives (Control Plots & Out-of-Bound Reporting) ─────
    desc_rep = jasp.Report()
    if opts.control_plot_reporting_check and opts.control_plot_check:
        n_valid = int(np.sum(np.isfinite(y_ctrl)))
        perc_oob = float(np.sum(out_bound)) / float(max(1, n_valid))
        oob_pct_display = round(perc_oob, 3) * 100.0
        crossed = perc_oob > float(opts.control_plot_reporting_percent)
        if crossed:
            rep_txt = (
                f"Warning! The out-of-bounds percent threshold has been crossed. "
                f"{oob_pct_display:g}% of the data is out of bounds."
            )
            desc_rep.callout("control_plot_report", rep_txt, level="warning", title="Control Chart Report")
        else:
            rep_txt = f"No warning. Only {oob_pct_display:g}% of the data is out of control."
            desc_rep.callout("control_plot_report", rep_txt, level="info", title="Control Chart Report")

    if opts.control_plot_check:
        ctrl_chart = build_control_plot(
            tt=tt_ctrl,
            epochs=epochs_ctrl,
            y=y_ctrl,
            out_bound=out_bound,
            row_ids=rids_ctrl,
            upper_limit=upper_limit,
            lower_limit=lower_limit,
            plot_limit=plot_limit,
            dep_label=dep_label,
            time_label=time_label,
            spread_equally=opts.control_spread_points_equally,
            line_type=opts.control_line_type,
            axis_limit=opts.x_axis_limit,
            show_grid=opts.control_plot_grid,
        )
        desc_rep.plot("control_plot", "Basic Control Plot", ctrl_chart, width=580, height=340)

    if opts.control_plot_zoom_check and opts.zoom_period_end > 0:
        z_start = max(0, int(opts.zoom_period_start) - 1)
        z_end = min(len(y_ctrl), int(opts.zoom_period_end))
        if z_end > z_start:
            zoom_chart = build_control_plot(
                tt=tt_ctrl[z_start:z_end],
                epochs=epochs_ctrl[z_start:z_end],
                y=y_ctrl[z_start:z_end],
                out_bound=out_bound[z_start:z_end],
                row_ids=rids_ctrl[z_start:z_end],
                upper_limit=upper_limit,
                lower_limit=lower_limit,
                plot_limit=plot_limit,
                dep_label=dep_label,
                time_label=time_label,
                spread_equally=opts.control_spread_points_equally,
                line_type=opts.control_line_type,
                axis_limit=opts.x_axis_limit,
                show_grid=opts.control_plot_grid,
            )
            desc_rep.plot("control_plot_zoom", "Basic Control Plot - Focused", zoom_chart, width=580, height=340)

    desc_nodes = desc_rep.to_document().nodes
    if desc_nodes:
        report.section("descriptives", "Descriptives", desc_nodes)

    # ── Section 2: Diagnostics (Tables, Histogram, ACF/PACF) ─────────────────
    diag_rep = jasp.Report()
    if opts.summary_stats_table_check:
        sum_rows = _build_control_summary_rows(y_ctrl, areas, distances)
        sum_cols = [
            jasp.TableColumn(key="area", label="Control Area", type="string"),
            jasp.TableColumn(key="mean", label="Mean", type="number"),
            jasp.TableColumn(key="sd", label="SD", type="number"),
            jasp.TableColumn(key="min", label="Minimum", type="number"),
            jasp.TableColumn(key="max", label="Maximum", type="number"),
            jasp.TableColumn(key="valid", label="Valid", type="int"),
            jasp.TableColumn(key="percent", label="Percent", type="number"),
            jasp.TableColumn(key="deviation", label="Average Deviation", type="number"),
        ]
        diag_rep.table(
            "control_summary_table",
            "Control Summary Table",
            columns=sum_cols,
            rows=sum_rows,
            footnotes=[
                jasp.Footnote(
                    id="fn_ctrl_limits",
                    text=(
                        f"Control limits for {dep_label}: lower = {lower_limit:.4g}, upper = {upper_limit:.4g}."
                    ),
                )
            ],
        )

    if opts.outlier_table_check:
        if opts.outlier_table_focus_check and opts.outlier_table_end > 1:
            o_start = max(0, int(opts.outlier_table_start) - 1)
            o_end = min(len(y_ctrl), int(opts.outlier_table_end))
            sub_indices = list(range(o_start, o_end)) if o_end > o_start else []
            out_title = "Outlier Table - Focused"
        else:
            sub_indices = list(range(len(y_ctrl)))
            out_title = "Outlier Table"

        oob_rows: list[dict[str, Any]] = []
        for idx in sub_indices:
            if bool(out_bound[idx]) and math.isfinite(float(y_ctrl[idx])):
                oob_rows.append(
                    {
                        "time": int(tt_ctrl[idx]),
                        "area": str(areas[idx] or ""),
                        "value": round(float(y_ctrl[idx]), 2),
                        "deviation": round(float(distances[idx]), 2) if math.isfinite(float(distances[idx])) else None,
                    }
                )

        if opts.outlier_table_transpose_check and oob_rows:
            t_cols = [jasp.TableColumn(key="metric", label="", type="string")]
            for k, r in enumerate(oob_rows):
                t_cols.append(jasp.TableColumn(key=f"o_{k}", label=f"t = {r['time']}", type="string"))
            t_rows = [
                {"metric": "Control area", **{f"o_{k}": r["area"] for k, r in enumerate(oob_rows)}},
                {"metric": "Value", **{f"o_{k}": f"{r['value']:.2f}" for k, r in enumerate(oob_rows)}},
                {
                    "metric": "Deviation",
                    **{
                        f"o_{k}": (f"{r['deviation']:.2f}" if r["deviation"] is not None else "")
                        for k, r in enumerate(oob_rows)
                    },
                },
            ]
            diag_rep.table("outlier_table", out_title, columns=t_cols, rows=t_rows)
        else:
            o_cols = [
                jasp.TableColumn(key="time", label="Time", type="int"),
                jasp.TableColumn(key="area", label="Control area", type="string"),
                jasp.TableColumn(key="value", label="Value", type="number"),
                jasp.TableColumn(key="deviation", label="Deviation", type="number"),
            ]
            diag_rep.table("outlier_table", out_title, columns=o_cols, rows=oob_rows)

    if opts.outlier_histogram_check:
        hist_chart = build_histogram_plot(y_ctrl, out_bound, dep_label=dep_label)
        diag_rep.plot("outlier_histogram", "Histogram Plot", hist_chart, width=450, height=320)

    if opts.acf_plot_check:
        acf_res = compute_acf_pacf(y_ctrl, max_lag=opts.acf_lags_max)
        if acf_res["acf"]:
            acf_chart = build_acf_plot(acf_res["acf_lags"], acf_res["acf"], acf_res["n_used"], y_title="ACF")
            diag_rep.plot("acf_plot", "Autocorrelation Function", acf_chart, width=480, height=300)
        if opts.acf_partial_check and acf_res["pacf"]:
            pacf_chart = build_acf_plot(
                acf_res["pacf_lags"], acf_res["pacf"], acf_res["n_used"], y_title="Partial ACF"
            )
            diag_rep.plot("pacf_plot", "Partial Autocorrelation Function", pacf_chart, width=480, height=300)

    diag_nodes = diag_rep.to_document().nodes
    if diag_nodes:
        report.section("diagnostics", "Diagnostics", diag_nodes)

    # ── Feature Engineering (Cached Step) ────────────────────────────────────
    feat = engineer_features_step(
        prep_data["y"],
        prep_data["epochs"],
        prep_data["exog_flat"],
        prep_data["exog_ncols"],
        prep_data["exog_names"],
        prep_data["train_mask"],
        opts.feat_eng_lags,
        opts.feat_eng_auto_time_based,
        opts.feat_eng_impute_ts,
    )
    y_eng = np.asarray(feat["y_train"], dtype=np.float64)
    epochs_eng = np.asarray(feat["epochs_train"], dtype=np.float64)
    n_train_total = len(y_eng)
    exog_ncols = int(feat["exog_ncols"])
    exog_names = list(feat["exog_names"])
    lag_ncols = int(feat["lag_ncols"])
    lag_names = list(feat["lag_names"])
    exog_train = (
        np.asarray(feat["exog_train_flat"], dtype=np.float64).reshape(n_train_total, exog_ncols)
        if exog_ncols > 0
        else np.empty((n_train_total, 0), dtype=np.float64)
    )
    lags_train = (
        np.asarray(feat["lags_train_flat"], dtype=np.float64).reshape(n_train_total, lag_ncols)
        if lag_ncols > 0
        else np.empty((n_train_total, 0), dtype=np.float64)
    )

    # ── Section 3: Forecast Verification ─────────────────────────────────────
    cv_rep = jasp.Report()
    n_usable = n_train_total - opts.feat_eng_lags
    need_cv = bool(
        opts.resample_check_show_training_plan
        or opts.selected_models
        or (opts.future_pred_prediction_type != "noFuturePrediction" and opts.selected_future_prediction_model)
    )

    if opts.feat_eng_lags > opts.resample_initial_training:
        cv_rep.callout(
            "cv_lag_error",
            (
                "The length of the training window is shorter than the number of lags selected in the "
                "'Feature Engineering' section. This makes it impossible to compute all values of the lagged "
                "dependent variable. Either increase the training window size or reduce the number of lags."
            ),
            level="error",
            title="Forecast Verification",
        )
        report.section("forecast_verification", "Forecast Verification", cv_rep.to_document().nodes)
        return report

    if need_cv and n_usable < (opts.resample_initial_training + opts.resample_forecast_horizon):
        cv_rep.callout(
            "cv_data_error",
            (
                "Too little data available for training! The available observations after accounting for "
                "lags are not enough for the indicated Training and Prediction Window. Please reduce the "
                "Training Window, Prediction Window, or number of lags."
            ),
            level="error",
            title="Forecast Verification",
        )
        report.section("forecast_verification", "Forecast Verification", cv_rep.to_document().nodes)
        return report

    cv_slices: list[CvSlice] = build_cv_plan(
        n_train_total,
        initial=opts.resample_initial_training,
        assess=opts.resample_forecast_horizon,
        skip=opts.resample_skip,
        lag=opts.feat_eng_lags,
        cumulative=opts.resample_cumulative_check,
        max_slice=opts.resample_max_slice,
        slice_start=opts.resample_slice_start,
    )
    slice_dicts = [{"name": s.name, "analysis": list(s.analysis), "assessment": list(s.assessment)} for s in cv_slices]

    if opts.resample_check_show_training_plan and slice_dicts:
        plan_h = max(180, 160 * min(len(slice_dicts), opts.resample_plan_plot_max_plots))
        plan_chart = build_cv_plan_plot(
            tt=tt_ctrl,
            epochs=epochs_ctrl,
            y=y_ctrl,
            slices=slice_dicts,
            dep_label=dep_label,
            time_label=time_label,
            equal_distance=opts.resample_plan_plot_equal_distance,
            max_slices=opts.resample_plan_plot_max_plots,
            slice_start=opts.resample_slice_start,
        )
        cv_rep.plot("cv_plan_plot", "Forecast Evaluation Plan", plan_chart, width=580, height=plan_h)

    # Deduplicate & canonicalize selected models preserving user order
    selected_codes: list[str] = []
    for raw_m in opts.selected_models:
        c = normalize_model_code(raw_m)
        if c and c != "BMA" and c not in selected_codes:
            selected_codes.append(c)

    # Fit & evaluate each (model, slice) OUTSIDE `@jasp.step` for granular CAS caching!
    cv_results_by_code: dict[str, list[dict[str, Any]]] = {}
    cv_errors: list[str] = []
    if selected_codes and cv_slices:
        for m_idx, code in enumerate(selected_codes):
            jasp.check_cancelled()
            per_slice: list[dict[str, Any]] = []
            try:
                for s_idx, sl in enumerate(cv_slices):
                    jasp.check_cancelled()
                    an = list(sl.analysis)
                    as_ = list(sl.assessment)
                    res_sl = fit_predict_slice_step(
                        code,
                        y_eng[an].tolist(),
                        epochs_eng[an].tolist(),
                        exog_train[an].ravel().tolist(),
                        exog_ncols,
                        exog_names,
                        lags_train[an].ravel().tolist(),
                        lag_ncols,
                        lag_names,
                        y_eng[as_].tolist(),
                        epochs_eng[as_].tolist(),
                        exog_train[as_].ravel().tolist(),
                        int(opts.seed) + m_idx * 97 + s_idx * 13,
                    )
                    per_slice.append(res_sl)
                cv_results_by_code[code] = per_slice
            except ValueError as exc:
                cv_errors.append(f"{model_display_label(code)}: {exc}")

    if cv_errors:
        cv_rep.callout("cv_model_errors", "\n".join(cv_errors), level="error", title="Model Fitting Error")

    fitted_codes = [c for c in selected_codes if c in cv_results_by_code]

    # ── Ensemble Bayesian Model Averaging (eBMA) ─────────────────────────────
    bma_slices: list[dict[str, Any]] = []
    if opts.check_perform_bma and fitted_codes and cv_slices:
        bma_method_str: Literal["EM", "gibbs"] = "gibbs" if opts.bma_method == "bmaMethodGibbs" else "EM"
        bma_labels = [model_display_label(c) for c in fitted_codes]
        n_s = len(cv_slices)
        n_m = len(fitted_codes)

        for s_idx in range(n_s):
            jasp.check_cancelled()
            # Shape (horizon, n_models) of mean forecasts on slice s_idx
            F_cur = np.column_stack([cv_results_by_code[c][s_idx]["mean"] for c in fitted_codes])
            y_cur = np.asarray(cv_results_by_code[fitted_codes[0]][s_idx]["real"], dtype=np.float64)
            h_cur = len(y_cur)

            if opts.bma_test_period == "bmaSameSlice":
                n_cal = max(1, min(h_cur - 1, int(round(h_cur * (1.0 - float(opts.bma_test_prop))))))
                F_cal = F_cur[:n_cal, :]
                y_cal = y_cur[:n_cal]
                F_te = F_cur[n_cal:, :]
                y_te = y_cur[n_cal:]
                bma_out = fit_ebma_slice_step(
                    F_cal.ravel().tolist(),
                    int(F_cal.shape[0]),
                    n_m,
                    y_cal.tolist(),
                    F_te.ravel().tolist(),
                    int(F_te.shape[0]),
                    y_te.tolist(),
                    bma_labels,
                    bma_method_str,
                    int(opts.seed) + 500 + s_idx,
                )
            else:
                # bmaTestNextSlice: calibrate on slice s_idx, evaluate on slice s_idx + 1 (if it exists)
                if s_idx + 1 < n_s:
                    F_nxt = np.column_stack([cv_results_by_code[c][s_idx + 1]["mean"] for c in fitted_codes])
                    y_nxt = np.asarray(cv_results_by_code[fitted_codes[0]][s_idx + 1]["real"], dtype=np.float64)
                    bma_out = fit_ebma_slice_step(
                        F_cur.ravel().tolist(),
                        int(F_cur.shape[0]),
                        n_m,
                        y_cur.tolist(),
                        F_nxt.ravel().tolist(),
                        int(F_nxt.shape[0]),
                        y_nxt.tolist(),
                        bma_labels,
                        bma_method_str,
                        int(opts.seed) + 500 + s_idx,
                    )
                else:
                    bma_out = fit_ebma_slice_step(
                        F_cur.ravel().tolist(),
                        int(F_cur.shape[0]),
                        n_m,
                        y_cur.tolist(),
                        None,
                        0,
                        None,
                        bma_labels,
                        bma_method_str,
                        int(opts.seed) + 500 + s_idx,
                    )
            bma_slices.append(bma_out)

    # ── Forecast Evaluation Metric Table ─────────────────────────────────────
    if fitted_codes:
        m_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="model", label="Model", type="string")]
        metric_spec = [
            (opts.metric_crps, "crps", "CRPS"),
            (opts.metric_dss, "dss", "DSS"),
            (opts.metric_log, "log", "Log score"),
            (opts.metric_coverage, "coverage", "Coverage"),
            (opts.metric_bias, "bias", "Bias"),
            (opts.metric_pit, "pit", "PIT"),
            (opts.metric_mae, "mae", "MAE"),
            (opts.metric_rmse, "rmse", "RMSE"),
            (opts.metric_r2, "rsq", "R\u00b2"),
        ]
        for enabled, mkey, mlabel in metric_spec:
            if enabled:
                m_cols.append(jasp.TableColumn(key=mkey, label=mlabel, type="number"))

        m_rows: list[dict[str, Any]] = []
        m_notes: list[jasp.Footnote] = []
        for code in fitted_codes:
            per_s = cv_results_by_code[code]
            row: dict[str, Any] = {"model": model_display_label(code)}
            for enabled, mkey, _ in metric_spec:
                if not enabled:
                    continue
                vals = [s["score_means"][mkey] for s in per_s if math.isfinite(float(s["score_means"][mkey]))]
                row[mkey] = float(np.mean(vals)) if vals else None
            m_rows.append(row)

        if opts.check_perform_bma and bma_slices:
            bma_row: dict[str, Any] = {"model": "BMA"}
            scored_bma = [b["score_means"] for b in bma_slices if b.get("score_means") is not None]
            for enabled, mkey, _ in metric_spec:
                if not enabled:
                    continue
                vals = [sc[mkey] for sc in scored_bma if math.isfinite(float(sc[mkey]))]
                bma_row[mkey] = float(np.mean(vals)) if vals else None
            m_rows.append(bma_row)
            if not scored_bma:
                m_notes.append(
                    jasp.Footnote(
                        id="fn_bma_single_slice",
                        text=(
                            "Out-of-sample eBMA evaluation metrics require at least two cross-validation "
                            "slices under 'Next test slice'."
                        ),
                    )
                )

        cv_rep.table(
            "metric_table",
            "Forecast Evaluation Metric Table",
            columns=m_cols,
            rows=m_rows,
            footnotes=m_notes,
        )

    # ── PIT Binned Density Plots ─────────────────────────────────────────────
    if opts.pit_plots and fitted_codes:
        pit_map: dict[str, list[float]] = {}
        for raw_m in opts.pit_plots:
            code = normalize_model_code(raw_m)
            if code == "BMA" and bma_slices:
                vals: list[float] = []
                for b in bma_slices:
                    if b.get("pit"):
                        vals.extend(b["pit"])
                if vals:
                    pit_map["BMA"] = vals
            elif code in cv_results_by_code:
                vals = []
                for s in cv_results_by_code[code]:
                    vals.extend(s["pit"])
                pit_map[model_display_label(code)] = vals
        if pit_map:
            n_panels = len(pit_map)
            n_cols = 2 if n_panels > 1 else 1
            n_rows = int(math.ceil(n_panels / float(n_cols)))
            pit_chart = build_pit_plot(pit_map)
            cv_rep.plot(
                "pit_plots",
                "PIT Binned Density Plot",
                pit_chart,
                width=320 * n_cols,
                height=260 * n_rows,
            )

    # ── Verification Prediction Plots ────────────────────────────────────────
    if opts.models_to_plot and fitted_codes and slice_dicts:
        plot_series: dict[str, list[dict[str, Any] | None]] = {}
        for raw_m in opts.models_to_plot:
            code = normalize_model_code(raw_m)
            if code == "BMA" and bma_slices:
                bma_series: list[dict[str, Any] | None] = [None] * len(slice_dicts)
                if opts.bma_test_period == "bmaSameSlice":
                    for s_idx, b in enumerate(bma_slices):
                        if b.get("test_mean") is not None:
                            h_sl = len(cv_slices[s_idx].assessment)
                            tm = b["test_mean"]
                            pad = [None] * max(0, h_sl - len(tm)) + tm
                            bma_series[s_idx] = {"mean": pad}
                else:
                    # Next-slice BMA predictions align with slice s_idx + 1
                    for s_idx, b in enumerate(bma_slices):
                        if s_idx + 1 < len(slice_dicts) and b.get("test_mean") is not None:
                            bma_series[s_idx + 1] = {"mean": b["test_mean"]}
                if any(x is not None for x in bma_series):
                    plot_series["BMA"] = bma_series
            elif code in cv_results_by_code:
                plot_series[model_display_label(code)] = cv_results_by_code[code]

        if plot_series:
            n_shown = min(len(slice_dicts), opts.models_to_plot_slices)
            pred_h = 240 if n_shown == 1 else 185 * n_shown
            ver_chart = build_verification_prediction_plot(
                tt=tt_ctrl,
                y=y_eng,
                slices=slice_dicts,
                model_preds_by_slice=plot_series,
                upper_limit=upper_limit,
                lower_limit=lower_limit,
                plot_limit=plot_limit,
                dep_label=dep_label,
                max_slices=opts.models_to_plot_slices,
                slice_start=opts.resample_slice_start,
            )
            cv_rep.plot("verification_prediction_plot", "Prediction Plots", ver_chart, width=580, height=pred_h)

    cv_nodes = cv_rep.to_document().nodes
    if cv_nodes:
        report.section("forecast_verification", "Forecast Verification", cv_nodes)

    # ── Section 4: Bayesian Model Averaging (Weights Table) ──────────────────
    if opts.check_perform_bma and bma_slices and opts.bma_weights_table:
        bma_rep = jasp.Report()
        w_mat = np.column_stack([b["weights"] for b in bma_slices])  # (n_models, n_slices)
        w_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="model", label="Model", type="string")]
        if opts.bma_weights_table_per_slice:
            for s_i in range(w_mat.shape[1]):
                w_cols.append(jasp.TableColumn(key=f"slice{s_i + 1}", label=f"Slice {s_i + 1}", type="number"))
        else:
            w_cols.append(jasp.TableColumn(key="weights", label="Weights", type="number"))

        w_rows: list[dict[str, Any]] = []
        for m_i, code in enumerate(fitted_codes):
            row: dict[str, Any] = {"model": model_display_label(code)}
            if opts.bma_weights_table_per_slice:
                for s_i in range(w_mat.shape[1]):
                    row[f"slice{s_i + 1}"] = float(w_mat[m_i, s_i])
            else:
                row["weights"] = float(np.mean(w_mat[m_i, :]))
            w_rows.append(row)

        method_desc = "Gibbs sampling" if opts.bma_method == "bmaMethodGibbs" else "Expectation-Maximization (EM)"
        bma_rep.table(
            "bma_weights_table",
            "BMA - Model Weights",
            columns=w_cols,
            rows=w_rows,
            footnotes=[
                jasp.Footnote(
                    id="fn_bma_method",
                    text=f"Weights estimated via {method_desc} over {w_mat.shape[1]} cross-validation slice(s).",
                )
            ],
        )
        report.section("bma", "Bayesian Model Averaging", bma_rep.to_document().nodes)

    # ── Section 5: Future Prediction ─────────────────────────────────────────
    sel_fut_code = normalize_model_code(opts.selected_future_prediction_model)
    if (
        opts.future_pred_prediction_type != "noFuturePrediction"
        and sel_fut_code
        and fitted_codes
    ):
        fut_rep = jasp.Report()

        # Select future training window (`last` vs `all`)
        if opts.future_pred_training_period == "last":
            w_len = min(n_train_total, max(2, int(opts.future_pred_training_points)))
            tr_slice = slice(n_train_total - w_len, n_train_total)
        else:
            tr_slice = slice(0, n_train_total)

        y_fut_tr = y_eng[tr_slice]
        ep_fut_tr = epochs_eng[tr_slice]
        ex_fut_tr = exog_train[tr_slice]
        lg_fut_tr = lags_train[tr_slice]

        finite_ftr = y_fut_tr[np.isfinite(y_fut_tr)]
        if finite_ftr.size < 2 or float(np.var(finite_ftr, ddof=1)) == 0.0:
            fut_rep.callout(
                "future_pred_error",
                (
                    "Cannot train models for future prediction. The data used for training contains only "
                    "missing values or has a variance of zero, making prediction impossible. Either provide "
                    "better data or change the training window for future prediction."
                ),
                level="error",
                title="Future Prediction",
            )
            report.section("future_prediction", "Future Prediction", fut_rep.to_document().nodes)
            return report

        # Build future timestamps and exogenous matrix
        if opts.future_pred_prediction_type == "trainingIndicator":
            fut_epochs = np.asarray(feat["epochs_future"], dtype=np.float64)
            h_fut = fut_epochs.size
            fut_exog = (
                np.asarray(feat["exog_future_flat"], dtype=np.float64).reshape(h_fut, exog_ncols)
                if (exog_ncols > 0 and h_fut > 0)
                else np.empty((h_fut, 0), dtype=np.float64)
            )
        else:
            # periodicalPrediction
            fut_epochs = make_period_steps(
                float(ep_fut_tr[-1]),
                int(opts.periodical_prediction_number),
                opts.periodical_prediction_unit,
            )
            h_fut = fut_epochs.size
            if opts.feat_eng_auto_time_based and h_fut > 0:
                ts_fut, _ = timeseries_signature_date(fut_epochs)
                fut_exog = ts_fut
            else:
                fut_exog = np.empty((h_fut, 0), dtype=np.float64)

        if h_fut == 0:
            fut_rep.callout(
                "future_pred_empty",
                "No future time points available to forecast.",
                level="warning",
                title="Future Prediction",
            )
            report.section("future_prediction", "Future Prediction", fut_rep.to_document().nodes)
            return report

        fut_tt = np.arange(n_train_total + 1, n_train_total + h_fut + 1, dtype=np.float64)

        # Determine which model(s) to fit on the future training window (looping OUTSIDE `@jasp.step`!)
        models_needed = list(fitted_codes) if sel_fut_code == "BMA" else [sel_fut_code]
        fut_preds: dict[str, dict[str, Any]] = {}
        fut_err: str | None = None
        for m_i, code in enumerate(models_needed):
            jasp.check_cancelled()
            try:
                fut_preds[code] = fit_predict_future_model_step(
                    code,
                    y_fut_tr.tolist(),
                    ep_fut_tr.tolist(),
                    ex_fut_tr.ravel().tolist(),
                    exog_ncols,
                    exog_names,
                    lg_fut_tr.ravel().tolist(),
                    lag_ncols,
                    lag_names,
                    fut_epochs.tolist(),
                    fut_exog.ravel().tolist(),
                    upper_limit,
                    lower_limit,
                    int(opts.seed) + 1000 + m_i * 31,
                )
            except ValueError as exc:
                fut_err = f"{model_display_label(code)}: {exc}"
                break

        if fut_err:
            fut_rep.callout("future_pred_fit_err", fut_err, level="error", title="Future Prediction")
            report.section("future_prediction", "Future Prediction", fut_rep.to_document().nodes)
            return report

        if sel_fut_code == "BMA" and bma_slices:
            # Apply most-recent slice eBMA weights matching `.adjustFuturePredictions`
            w_last = np.asarray(bma_slices[-1]["weights"], dtype=np.float64)
            w_last = w_last / max(1e-12, float(np.sum(w_last)))
            fut_med = sum(w_last[i] * np.asarray(fut_preds[c]["median"], dtype=np.float64) for i, c in enumerate(fitted_codes))
            fut_lwr = sum(w_last[i] * np.asarray(fut_preds[c]["lwr"], dtype=np.float64) for i, c in enumerate(fitted_codes))
            fut_upr = sum(w_last[i] * np.asarray(fut_preds[c]["upr"], dtype=np.float64) for i, c in enumerate(fitted_codes))
            fut_lwr_p = sum(w_last[i] * np.asarray(fut_preds[c]["lwr_prob"], dtype=np.float64) for i, c in enumerate(fitted_codes))
            fut_upr_p = sum(w_last[i] * np.asarray(fut_preds[c]["upr_prob"], dtype=np.float64) for i, c in enumerate(fitted_codes))
            disp_fut_model = "BMA"
        else:
            fp = fut_preds[sel_fut_code]
            fut_med = np.asarray(fp["median"], dtype=np.float64)
            fut_lwr = np.asarray(fp["lwr"], dtype=np.float64)
            fut_upr = np.asarray(fp["upr"], dtype=np.float64)
            fut_lwr_p = np.asarray(fp["lwr_prob"], dtype=np.float64)
            fut_upr_p = np.asarray(fp["upr_prob"], dtype=np.float64)
            disp_fut_model = model_display_label(sel_fut_code)

        # Out-of-bound threshold breach reporting
        thr = float(opts.future_pred_threshold)
        breach_mask = (fut_lwr_p > thr) | (fut_upr_p > thr)
        breach_indices = np.flatnonzero(breach_mask)
        breach_x_val: float | str | None = None
        breach_label: str = ""
        if breach_indices.size > 0:
            bi = int(breach_indices[0])
            if opts.future_pred_spread_points_equally:
                breach_x_val = float(fut_tt[bi])
                breach_label = str(int(fut_tt[bi]))
            else:
                breach_x_val = format_timestamps_iso_utc([float(fut_epochs[bi])])[0]
                breach_label = format_timestamps_display([float(fut_epochs[bi])])[0]

        if opts.future_pred_reporting_check:
            max_oob_prob = float(np.nanmax(np.maximum(fut_lwr_p, fut_upr_p)))
            if breach_indices.size > 0:
                fut_rep.callout(
                    "future_pred_report",
                    (
                        f"Warning! The process is predicted to cross the out-of-control probability "
                        f"threshold for the first time at time point: {breach_label}"
                    ),
                    level="warning",
                    title="Future Prediction Report",
                )
            else:
                fut_rep.callout(
                    "future_pred_report",
                    (
                        f"No warning. The process is not predicted to cross the out-of-control probability "
                        f"threshold. The highest out-of-bound probability is {max_oob_prob * 100.0:.2f}%."
                    ),
                    level="info",
                    title="Future Prediction Report",
                )

        if opts.check_future_prediction_plot:
            hist_tt_all = np.arange(1, n_train_total + 1, dtype=np.float64)
            fut_chart = build_future_prediction_plot(
                hist_tt=hist_tt_all,
                hist_epochs=epochs_eng,
                hist_y=y_eng,
                fut_tt=fut_tt,
                fut_epochs=fut_epochs,
                fut_median=fut_med,
                fut_lower=fut_lwr,
                fut_upper=fut_upr,
                upper_limit=upper_limit,
                lower_limit=lower_limit,
                plot_limit=plot_limit,
                dep_label=dep_label,
                time_label=time_label,
                model_label=disp_fut_model,
                spread_equally=opts.future_pred_spread_points_equally,
                axis_limit=opts.x_axis_limit,
                breach_x=(breach_x_val if opts.future_pred_reporting_check else None),
            )
            fut_rep.plot("future_prediction_plot", "Future Prediction Plot", fut_chart, width=580, height=340)

        if opts.future_pred_prediction_type == "periodicalPrediction":
            fut_rep.callout(
                "future_pred_periodical_note",
                (
                    "You extended the time series via periodical prediction. Please make sure that the "
                    "time series is indeed periodic and matches the number of periods and units of the "
                    "provided training data."
                ),
                level="info",
                title="Periodical Forecast Note",
            )

        fut_nodes = fut_rep.to_document().nodes
        if fut_nodes:
            report.section("future_prediction", "Future Prediction", fut_nodes)

    return report
