"""Comprehensive 4-layer verification suite for standalone `jaspPredictiveAnalyticsNeo` (`jasp_predictive_analytics`).

Covers:
- Layer 0: Manifest, Description.qml, verbatim upstream QML <-> Pydantic contract (`check_qml_options=True`),
           standalone isolation (zero runtime import of `jasp_prophet` or `jasp_bsts`), and QML wire unwrapping.
- Layer 1: Live R-4.5.0a oracle parity across `scoringRules 1.1.3`, `scoringutils 1.2.2`, `imputeTS 3.4`,
           `EBMAforecast 1.0.32`, `stats::acf`/`pacf`, `lubridate` date signatures, `jaspbayes_rs` collapsed
           spike-and-slab log marginal likelihood, and end-to-end execution of ALL 11 QML forecasting models,
           eBMA (EM + Gibbs, next-slice + same-slice), and Future Prediction (trainingIndicator + periodical).
- Layer 2: Granular `@jasp.step(cache="auto")` warm CAS hit assertions confirming that toggling metrics,
           diagnostics, plots, eBMA display options, or adding a new model reuses cached model fits.
- Layer 3: D11 `_end` encoded dataset (`make_encoded_dataset` with spaces/Unicode, native `pl.Date`,
           and integer `0`/`1` nominal factor preserving explicit level order), QML `{value, types}` envelopes,
           `assert_valid_document()`, `assert_no_leaked_tokens(..., check_ids=True)`, all plot variants,
           and validation error guardrails.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt
import jaspbayes_rs as jb

from jasp.time import make_period_steps, parse_single_timestamp
from jasp_predictive_analytics import MODULE, PredictiveAnalyticsOptions, predictive_analytics
from jasp_predictive_analytics._common import (
    compute_acf_pacf,
    na_interpolation,
    timeseries_signature_date,
)
from jasp_predictive_analytics._models import fit_and_predict_model, fit_lm_spike, predict_lm_spike
from jasp_predictive_analytics._scoring import (
    bias_sample,
    crps_norm,
    crps_sample,
    dss_norm,
    dss_sample,
    ebma_predict,
    fit_ebma_em,
    fit_ebma_gibbs,
    logs_norm,
    logs_sample,
    pit_sample,
)

_ORACLE_PATH = Path(__file__).parent / "fixtures" / "classic_predictive_analytics_oracle.json"


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))


# ── Layer 0: Module, Manifest, QML Contract & Standalone Check ───────────────


def test_layer0_module_qml_contract_and_standalone() -> None:
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML/module warnings: {warns}"
    assert set(MODULE.analyses.keys()) == {"predictiveAnalytics"}

    # Confirm strictly standalone in a fresh process (no cross-module dependency on jasp_prophet or jasp_bsts)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, jasp_predictive_analytics; assert 'jasp_prophet' not in sys.modules and 'jasp_bsts' not in sys.modules",
        ],
        check=True,
    )

    # Confirm QML envelope & CIField / RadioButton("all") coercion
    opts = PredictiveAnalyticsOptions.model_validate(
        {
            "dependent": {"value": "y", "types": ["scale"]},
            "time": {"value": "date", "types": ["nominal"]},
            "covariates": {"value": ["x1", "x2"], "types": ["scale", "scale"]},
            "controlPlotReportingPercent": 5,
            "bmaTestProp": 30,
            "futurePredThreshold": 90,
            "all": True,
        }
    )
    assert opts.dependent == "y"
    assert opts.time == "date"
    assert opts.covariates == ["x1", "x2"]
    assert math.isclose(opts.control_plot_reporting_percent, 0.05)
    assert math.isclose(opts.bma_test_prop, 0.30)
    assert math.isclose(opts.future_pred_threshold, 0.90)
    assert opts.future_pred_training_period == "all"


# ── Layer 1: Live R-4.5.0a Oracle Parity Tests ───────────────────────────────


def test_layer1_scoring_rules_exact_oracle_parity(oracle: dict[str, Any]) -> None:
    sc = oracle["scoring"]
    y = np.asarray(sc["y"], dtype=np.float64)
    dat = np.asarray(sc["dat"], dtype=np.float64)
    mu = np.asarray(sc["mu_norm"], dtype=np.float64)
    sd = np.asarray(sc["sd_norm"], dtype=np.float64)

    np.testing.assert_allclose(crps_sample(y, dat), sc["crps_sample"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dss_sample(y, dat), sc["dss_sample"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(logs_sample(y, dat), sc["logs_sample"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(crps_norm(y, mu, sd), sc["crps_norm"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(dss_norm(y, mu, sd), sc["dss_norm"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(logs_norm(y, mu, sd), sc["logs_norm"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(bias_sample(y, dat), sc["bias_sample"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pit_sample(y, dat), sc["pit_sample"], rtol=1e-11, atol=1e-11)


def test_layer1_imputation_acf_pacf_and_date_signature_parity(oracle: dict[str, Any]) -> None:
    imp = oracle["impute"]
    y_int = np.array([math.nan if v is None else float(v) for v in imp["y_interior"]])
    y_edg = np.array([math.nan if v is None else float(v) for v in imp["y_edges"]])

    np.testing.assert_allclose(na_interpolation(y_int, "linear"), imp["interior_linear"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(na_interpolation(y_edg, "linear"), imp["edges_linear"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(na_interpolation(y_int, "stine"), imp["interior_stine"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(na_interpolation(y_edg, "stine"), imp["edges_stine"], rtol=1e-12, atol=1e-12)
    # Cubic spline preserves exact observed nodes & smooth interior estimates
    sp_int = na_interpolation(y_int, "spline")
    assert np.all(np.isfinite(sp_int))
    obs_mask = np.isfinite(y_int)
    np.testing.assert_allclose(sp_int[obs_mask], y_int[obs_mask], rtol=1e-12, atol=1e-12)

    # Exact ACF & PACF vs R stats::acf / stats::pacf
    desc = oracle["descriptives"]
    ac = compute_acf_pacf(desc["y"], max_lag=15)
    np.testing.assert_allclose(ac["acf"], desc["acf"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ac["pacf"], desc["pacf"], rtol=1e-12, atol=1e-12)

    # Exact calendar date signature vs R lubridate
    sig = oracle["date_signature"]
    epochs = np.array([parse_single_timestamp(s) for s in sig["dates"]])
    mat, cnames = timeseries_signature_date(epochs)
    cmap = {c: mat[:, i] for i, c in enumerate(cnames)}
    for ok, ck in [
        ("index_num", "index.num"),
        ("year", "year"),
        ("year_iso", "year.iso"),
        ("half", "half"),
        ("quarter", "quarter"),
        ("month", "month"),
        ("day", "day"),
        ("hour", "hour"),
        ("minute", "minute"),
        ("second", "second"),
        ("wday", "wday"),
        ("qday", "qday"),
        ("yday", "yday"),
        ("week", "week"),
        ("week_iso", "week.iso"),
    ]:
        np.testing.assert_allclose(cmap[ck], sig[ok], rtol=0.0, atol=1e-9)

    # Calendar month and year stepping
    base_ep = parse_single_timestamp("2024-01-31")
    mo_steps = make_period_steps(base_ep, 3, "months")
    assert [parse_single_timestamp("2024-02-29"), parse_single_timestamp("2024-03-31"), parse_single_timestamp("2024-04-30")] == mo_steps.tolist()
    yr_steps = make_period_steps(parse_single_timestamp("2024-02-29"), 2, "years")
    assert [parse_single_timestamp("2025-02-28"), parse_single_timestamp("2026-02-28")] == yr_steps.tolist()


def test_layer1_ebma_em_and_gibbs_oracle_parity(oracle: dict[str, Any]) -> None:
    eb = oracle["ebma"]
    F_cal = np.asarray(eb["preds_cal"], dtype=np.float64)
    y_cal = np.asarray(eb["y_cal"], dtype=np.float64)
    F_te = np.asarray(eb["preds_test"], dtype=np.float64)

    em_tight = fit_ebma_em(F_cal, y_cal, ["m1", "m2", "m3"], tol=1e-10)
    np.testing.assert_allclose(em_tight.weights, eb["em_tight_weights"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(em_tight.variance, eb["em_tight_var"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(ebma_predict(em_tight, F_te), eb["em_tight_pred_test"], rtol=1e-3, atol=1e-3)

    gb = fit_ebma_gibbs(F_cal, y_cal, ["m1", "m2", "m3"], iterations=10000, burn=3000, thin=5, seed=42)
    np.testing.assert_allclose(gb.weights, eb["gibbs_weights"], rtol=0.08, atol=0.03)
    np.testing.assert_allclose(ebma_predict(gb, F_te), eb["gibbs_pred_test"], rtol=0.03, atol=0.05)
    # Verify our Gibbs posterior SD matches EBMAforecast's stored SD (see Methods Card Sec. 5)
    assert math.isclose(math.sqrt(gb.variance), eb["gibbs_var"], rel_tol=0.10)


def test_layer1_model_families_direct_oracle_parity(oracle: dict[str, Any]) -> None:
    desc = oracle["descriptives"]
    ref = oracle["models"]
    epochs = np.array([parse_single_timestamp(d) for d in desc["dates"]])
    y = np.asarray(desc["y"], dtype=np.float64)
    exog = np.column_stack([desc["x1"], desc["x2"]])
    empty_lag = np.empty((60, 0), dtype=np.float64)

    tr_y, te_y = y[:60], y[60:70]
    tr_ep, te_ep = epochs[:60], epochs[60:70]
    tr_ex, te_ex = exog[:60], exog[60:70]

    # 1. lmSpikeReg vs BoomSpikeSlab::lm.spike oracle
    lm_dist = fit_and_predict_model("lmSpikeReg", tr_y, tr_ep, tr_ex, ["x1", "x2"], empty_lag, [], te_ep, te_ex, 0, seed=42)
    lm_mean = np.mean(lm_dist, axis=1)
    np.testing.assert_allclose(lm_mean, ref["lm_spike_mean"], rtol=0.04, atol=0.6)
    assert math.sqrt(float(np.mean((te_y - lm_mean) ** 2))) < 2.2

    # 2. bstsLinear vs R bsts::AddLocalLinearTrend oracle
    llt_dist = fit_and_predict_model("bstsLinear", tr_y, tr_ep, np.empty((60, 0)), [], empty_lag, [], te_ep, np.empty((10, 0)), 0, seed=42)
    llt_mean = np.mean(llt_dist, axis=1)
    np.testing.assert_allclose(llt_mean, ref["bsts_llt_mean"], rtol=0.12, atol=2.5)

    # 3. bstsAr vs R bsts::AddAr oracle
    ar_dist = fit_and_predict_model("bstsAr", tr_y, tr_ep, np.empty((60, 0)), [], empty_lag, [], te_ep, np.empty((10, 0)), 0, seed=42)
    ar_mean = np.mean(ar_dist, axis=1)
    np.testing.assert_allclose(ar_mean, ref["bsts_ar_mean"], rtol=0.12, atol=3.0)

    # 4. bartReg vs R BART::wbart oracle
    bart_dist = fit_and_predict_model("bartReg", tr_y, tr_ep, tr_ex, ["x1", "x2"], empty_lag, [], te_ep, te_ex, 0, seed=42)
    bart_mean = np.mean(bart_dist, axis=1)
    np.testing.assert_allclose(bart_mean, ref["bart_mean"], rtol=0.08, atol=2.2)

    # 5. Cross-check collapsed Zellner log marginal likelihood directly against jaspbayes_rs
    X_s = np.column_stack([np.ones(60), (tr_ep - tr_ep.mean()) / tr_ep.std(ddof=1), tr_ex])
    jb_res = jb.bsts_spike_slab_log_marginal(
        X_s.ravel().tolist(), 60, 4, tr_y.tolist(), [True] * 60, float(np.std(tr_y, ddof=1)), [0, 1, 2, 3],
        prior_mean=[float(np.mean(tr_y)), 0.0, 0.0, 0.0],
    )
    assert math.isfinite(jb_res["log_marginal_likelihood"])
    lm_fit = fit_lm_spike(X_s, tr_y, niter=500, burn=100, seed=42)
    np.testing.assert_allclose(lm_fit.beta_draws.mean(axis=0), jb_res["post_mean"], rtol=0.12, atol=0.35)


def test_layer1_all_11_qml_models_ebma_and_future_end_to_end(oracle: dict[str, Any]) -> None:
    desc = oracle["descriptives"]
    y_with_na = list(desc["y"])
    y_with_na[8] = None  # exercise missing-value interpolation in feature engineering
    train_ind = [1] * 72 + [0] * 8

    df = pl.DataFrame(
        {
            "date": desc["dates"],
            "y": y_with_na,
            "x1": desc["x1"],
            "x2": desc["x2"],
            "fac": desc["fac"],
            "train_ind": train_ind,
        }
    )

    all_11_models = [
        "lmSpike",
        "lmSpikeReg",
        "lmSpikeRegLag",
        "bstsLinear",
        "bstsLinearReg",
        "bstsAr",
        "bstsArReg",
        "prophet",
        "prophetReg",
        "bartReg",
        "bartRegLag",
    ]

    res = jt.run(
        predictive_analytics,
        df,
        {
            "dependent": "y",
            "time": "date",
            "covariates": ["x1", "x2"],
            "factors": ["fac"],
            "trainingIndicator": "train_ind",
            "errorBoundMethodDrop": "stdDevBound",
            "sigmaBound": 2.0,
            "trimmedMeanCheck": True,
            "trimmedMeanPercent": 0.1,
            "controlPlotCheck": True,
            "controlSpreadPointsEqually": True,
            "controlLineType": "both",
            "controlPlotGrid": True,
            "controlPlotZoomCheck": True,
            "zoomPeriodStart": 5,
            "zoomPeriodEnd": 45,
            "controlPlotReportingCheck": True,
            "controlPlotReportingPercent": 0.05,
            "summaryStatsTableCheck": True,
            "outlierTableCheck": True,
            "outlierTableTransposeCheck": False,
            "outlierHistogramCheck": True,
            "acfPlotCheck": True,
            "acfLagsMax": 15,
            "acfPartialCheck": True,
            "featEngLags": 2,
            "featEngAutoTimeBased": True,
            "featEngImputeTS": True,
            "resampleInitialTraining": 36,
            "resampleForecastHorizon": 8,
            "resampleSkip": 8,
            "resampleMaxSlice": 2,
            "resampleSliceStart": "tail",
            "resampleCumulativeCheck": False,
            "resampleCheckShowTrainingPlan": True,
            "resamplePlanPlotEqualDistance": True,
            "resamplePlanPlotMaxPlots": 2,
            "selectedModels": all_11_models,
            "pitPlots": ["lmSpike", "bstsLinear", "bartReg", "BMA"],
            "modelsToPlot": ["lmSpikeReg", "prophetReg", "bartRegLag", "BMA"],
            "modelsToPlotSlices": 2,
            "checkPerformBma": True,
            "bmaMethod": "bmaMethodEm",
            "bmaTestPeriod": "bmaTestNextSlice",
            "bmaWeightsTable": True,
            "bmaWeightsTablePerSlice": True,
            "selectedFuturePredictionModel": "BMA",
            "futurePredPredictionType": "trainingIndicator",
            "futurePredTrainingPeriod": "all",
            "checkFuturePredictionPlot": True,
            "futurePredSpreadPointsEqually": False,
            "futurePredReportingCheck": True,
            "futurePredThreshold": 0.50,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res.document)

    # All 11 models + BMA present in metric table with finite CRPS, RMSE, MAE
    mt = res.table("metric_table")
    assert len(mt.rows) == 12
    for row in mt.rows:
        assert row["crps"] is not None and math.isfinite(row["crps"])
        assert row["rmse"] is not None and math.isfinite(row["rmse"])
        assert row["mae"] is not None and math.isfinite(row["mae"])
        assert row["dss"] is not None and math.isfinite(row["dss"])
        assert row["log"] is not None and math.isfinite(row["log"])

    # BMA weights table has 11 rows x per-slice columns summing to 1
    wt = res.table("bma_weights_table")
    assert len(wt.rows) == 11
    col_keys = [c.key for c in wt.columns]
    assert "slice1" in col_keys and "slice2" in col_keys
    assert math.isclose(sum(r["slice1"] for r in wt.rows), 1.0, abs_tol=1e-4)
    assert math.isclose(sum(r["slice2"] for r in wt.rows), 1.0, abs_tol=1e-4)

    # Summary & outlier tables populated
    st = res.table("control_summary_table")
    assert any(r["area"] == "All" for r in st.rows)
    ot = res.table("outlier_table")
    assert len(ot.rows) >= 2

    # All 9 plot nodes emitted cleanly
    for pid in (
        "control_plot",
        "control_plot_zoom",
        "outlier_histogram",
        "acf_plot",
        "pacf_plot",
        "cv_plan_plot",
        "pit_plots",
        "verification_prediction_plot",
        "future_prediction_plot",
    ):
        assert res.plot(pid).spec
    assert "control_plot_report" in res.node_ids
    assert "future_pred_report" in res.node_ids


def test_layer1_gibbs_same_slice_manual_bounds_and_periodical_future(oracle: dict[str, Any]) -> None:
    desc = oracle["descriptives"]
    df = pl.DataFrame({"date": desc["dates"], "y": desc["y"]})

    # Test manual custom bounds + focused transposed outlier table + cumulative head CV +
    # Gibbs eBMA (same-slice) + periodical future prediction with single model
    res = jt.run(
        predictive_analytics,
        df,
        {
            "dependent": "y",
            "time": "date",
            "errorBoundMethodDrop": "manualBound",
            "manualBoundMethod": "manualBoundCustom",
            "manualUpperBound": 35.0,
            "manualLowerBound": 20.0,
            "controlPlotCheck": True,
            "controlSpreadPointsEqually": False,
            "controlLineType": "points",
            "xAxisLimit": "controlBounds",
            "outlierTableCheck": True,
            "outlierTableTransposeCheck": True,
            "outlierTableFocusCheck": True,
            "outLierTableStart": 1,
            "outLierTableEnd": 60,
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 10,
            "resampleSkip": 10,
            "resampleMaxSlice": 2,
            "resampleSliceStart": "head",
            "resampleCumulativeCheck": True,
            "resampleCheckShowTrainingPlan": True,
            "resamplePlanPlotEqualDistance": False,
            "selectedModels": ["lmSpike", "bstsAr", "prophet"],
            "modelsToPlot": ["lmSpike", "BMA"],
            "checkPerformBma": True,
            "bmaMethod": "bmaMethodGibbs",
            "bmaTestPeriod": "bmaSameSlice",
            "bmaTestProp": 0.40,
            "bmaWeightsTable": True,
            "bmaWeightsTablePerSlice": False,
            "selectedFuturePredictionModel": "prophet",
            "futurePredPredictionType": "periodicalPrediction",
            "periodicalPredictionNumber": 6,
            "periodicalPredictionUnit": "days",
            "futurePredTrainingPeriod": "last",
            "futurePredTrainingPoints": 40,
            "checkFuturePredictionPlot": True,
            "futurePredSpreadPointsEqually": True,
            "futurePredReportingCheck": True,
            "futurePredThreshold": 0.80,
            "seed": 7,
        },
    )
    jt.assert_valid_document(res.document)
    mt = res.table("metric_table")
    assert len(mt.rows) == 4  # 3 models + BMA
    wt = res.table("bma_weights_table")
    assert [c.key for c in wt.columns] == ["model", "weights"]
    assert math.isclose(sum(r["weights"] for r in wt.rows), 1.0, abs_tol=1e-4)
    assert "future_pred_periodical_note" in res.node_ids
    assert res.plot("future_prediction_plot").spec
    assert res.plot("verification_prediction_plot").spec


# ── Layer 2: Granular `@jasp.step(cache="auto")` CAS Warm-Hit Verification ───


def test_layer2_granular_cas_cache_hits_on_ui_toggles_and_model_add(
    oracle: dict[str, Any], tmp_path: Path
) -> None:
    desc = oracle["descriptives"]
    df = pl.DataFrame({"date": desc["dates"][:64], "y": desc["y"][:64], "x1": desc["x1"][:64]})
    ds = jt.make_dataset(df, tmp_path / "predan_cas.json", dataset_id="predan-cas")
    cas = jasp.LocalDiskCas(tmp_path / "cas")

    base_opts: dict[str, Any] = {
        "dependent": "y",
        "time": "date",
        "covariates": ["x1"],
        "resampleInitialTraining": 32,
        "resampleForecastHorizon": 8,
        "resampleSkip": 8,
        "resampleMaxSlice": 2,
        "selectedModels": ["lmSpike", "bstsLinear", "bartReg"],
        "seed": 42,
    }

    # 1. Cold run: fits 3 models x 2 slices = 6 model steps + prepare + engineer
    r1 = jt.run(predictive_analytics, ds, base_opts, cache=cas, cas_threshold_ms=0.0, tmp_path=tmp_path / "r1")
    assert r1.stats.misses_persisted >= 8
    assert r1.stats.hits == 0

    # 2. Warm run: toggle metrics, plots, diagnostics, control bounds — 0 new misses!
    r2 = jt.run(
        predictive_analytics,
        ds,
        {
            **base_opts,
            "errorBoundMethodDrop": "manualBound",
            "manualBoundMethod": "manualBoundUniform",
            "manualBoundMean": 28.0,
            "manualBoundErrorBound": 6.0,
            "summaryStatsTableCheck": True,
            "outlierTableCheck": True,
            "outlierHistogramCheck": True,
            "acfPlotCheck": True,
            "acfPartialCheck": True,
            "metricR2": False,
            "metricBias": False,
            "pitPlots": ["lmSpike", "bartReg"],
            "modelsToPlot": ["lmSpike", "bstsLinear"],
            "modelsToPlotSlices": 1,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r2",
    )
    assert r2.stats.misses_persisted == 0, f"Expected 0 misses on pure UI/metric/plot toggle, got {r2.stats}"
    assert r2.stats.hits >= 8

    # 3. Warm run: enable eBMA -> existing 6 model fits hit CAS, only 2 eBMA slices compute
    r3 = jt.run(
        predictive_analytics,
        ds,
        {**base_opts, "checkPerformBma": True, "bmaWeightsTable": True, "bmaWeightsTablePerSlice": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r3",
    )
    assert r3.stats.hits >= 8
    assert r3.stats.misses_persisted == 2  # only the 2 eBMA slice calibrations

    # 4. Warm run: add 4th model (`prophet`) -> 3 existing models (6 slices) hit CAS, only 2 prophet slices compute
    r4 = jt.run(
        predictive_analytics,
        ds,
        {**base_opts, "selectedModels": ["lmSpike", "bstsLinear", "bartReg", "prophet"]},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "r4",
    )
    assert r4.stats.hits >= 8
    assert r4.stats.misses_persisted == 2  # only prophet x 2 slices


# ── Layer 3: D11 `_end` Encoded Dataset + Unicode + Native Date + Guardrails ─


def test_layer3_d11_encoded_unicode_native_date_and_integer_factor(
    oracle: dict[str, Any], tmp_path: Path
) -> None:
    desc = oracle["descriptives"]
    n = 64
    native_dates = [dt.date.fromisoformat(s) for s in desc["dates"][:n]]
    int_factor = [0 if i % 2 == 0 else 1 for i in range(n)]
    train_ind = [1] * 56 + [0] * 8

    raw_df = pl.DataFrame(
        {
            "Process Yield (μg/L)": desc["y"][:n],
            "Timestamp (UTC)": native_dates,
            "Temp (°C)": desc["x1"][:n],
            "라인 구분": pl.Series([str(v) for v in int_factor], dtype=pl.Enum(["1", "0"])),
            "Train Flag": train_ind,
        }
    )

    ds, d2t = jt.make_encoded_dataset(
        raw_df,
        tmp_path / "d11_ds",
        column_types={
            "Process Yield (μg/L)": "scale",
            "Timestamp (UTC)": "nominal",
            "Temp (°C)": "scale",
            "라인 구분": "nominal",
            "Train Flag": "scale",
        },
        levels={"라인 구분": ["1", "0"]},
    )

    res = jt.run(
        predictive_analytics,
        ds,
        {
            "dependent": {"value": d2t["Process Yield (μg/L)"], "types": ["scale"]},
            "time": {"value": d2t["Timestamp (UTC)"], "types": ["nominal"]},
            "covariates": {"value": [d2t["Temp (°C)"]], "types": ["scale"]},
            "factors": {"value": [d2t["라인 구분"]], "types": ["nominal"]},
            "trainingIndicator": {"value": d2t["Train Flag"], "types": ["scale"]},
            "controlPlotCheck": True,
            "controlLineType": "both",
            "summaryStatsTableCheck": True,
            "outlierTableCheck": True,
            "outlierHistogramCheck": True,
            "acfPlotCheck": True,
            "acfPartialCheck": True,
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 6,
            "resampleSkip": 6,
            "resampleMaxSlice": 2,
            "resampleCheckShowTrainingPlan": True,
            "selectedModels": ["lmSpikeReg", "bstsLinearReg", "bartReg"],
            "pitPlots": ["lmSpikeReg", "bartReg", "BMA"],
            "modelsToPlot": ["lmSpikeReg", "bstsLinearReg", "BMA"],
            "checkPerformBma": True,
            "bmaWeightsTable": True,
            "selectedFuturePredictionModel": "BMA",
            "futurePredPredictionType": "trainingIndicator",
            "checkFuturePredictionPlot": True,
            "futurePredReportingCheck": True,
            "seed": 42,
        },
        tmp_path=tmp_path / "d11_run",
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    # Confirm clean decoded Unicode display name appears in footnote & control chart
    fn_txt = res.table("control_summary_table").footnotes[0].text
    assert "Process Yield (μg/L)" in fn_txt
    assert "jasp_enc_hex_" not in fn_txt


def test_layer3_validation_guardrails(oracle: dict[str, Any]) -> None:
    desc = oracle["descriptives"]

    # 1. Empty / unready returns clean empty document
    r_empty = jt.run(predictive_analytics, {"y": [1.0, 2.0], "t": ["2023-01-01", "2023-01-02"]}, {})
    jt.assert_valid_document(r_empty.document)
    assert r_empty.document.nodes == []

    # 2. Numeric (non-date) Time variable emits clear error callout
    r_bad_t = jt.run(
        predictive_analytics,
        {"y": desc["y"][:20], "t": list(range(20))},
        {"dependent": "y", "time": "t"},
    )
    jt.assert_valid_document(r_bad_t.document)
    assert "predan_data_error" in r_bad_t.node_ids

    # 3. Non-contiguous trainingIndicator (1, 0, 1, 0) emits clear error callout
    r_bad_ti = jt.run(
        predictive_analytics,
        {"y": desc["y"][:20], "t": desc["dates"][:20], "ti": [1, 1, 0, 0, 1, 1] + [0] * 14},
        {"dependent": "y", "time": "t", "trainingIndicator": "ti"},
    )
    jt.assert_valid_document(r_bad_ti.document)
    assert "predan_data_error" in r_bad_ti.node_ids

    # 4. Covariates + periodical future prediction without trainingIndicator emits error callout
    r_cov_fut = jt.run(
        predictive_analytics,
        {"y": desc["y"][:20], "t": desc["dates"][:20], "x1": desc["x1"][:20]},
        {
            "dependent": "y",
            "time": "t",
            "covariates": ["x1"],
            "futurePredPredictionType": "periodicalPrediction",
        },
    )
    jt.assert_valid_document(r_cov_fut.document)
    assert "predan_future_cov_error" in r_cov_fut.node_ids

    # 5. featEngLags > resampleInitialTraining emits error callout
    r_lag = jt.run(
        predictive_analytics,
        {"y": desc["y"][:40], "t": desc["dates"][:40]},
        {
            "dependent": "y",
            "time": "t",
            "featEngLags": 12,
            "resampleInitialTraining": 10,
            "resampleForecastHorizon": 5,
            "selectedModels": ["lmSpike"],
        },
    )
    jt.assert_valid_document(r_lag.document)
    assert "cv_lag_error" in r_lag.node_ids

    # 6. Single-model & single-slice BMA degrades cleanly with footnote
    r_1s = jt.run(
        predictive_analytics,
        {"y": desc["y"][:40], "t": desc["dates"][:40]},
        {
            "dependent": "y",
            "time": "t",
            "resampleInitialTraining": 25,
            "resampleForecastHorizon": 10,
            "resampleMaxSlice": 1,
            "selectedModels": ["lmSpike"],
            "checkPerformBma": True,
            "bmaTestPeriod": "bmaTestNextSlice",
            "bmaWeightsTable": True,
        },
    )
    jt.assert_valid_document(r_1s.document)
    mt_1s = r_1s.table("metric_table")
    assert any(fn.id == "fn_bma_single_slice" for fn in mt_1s.footnotes)


def test_p1_future_prediction_zero_defaults_and_conditional_validation(
    oracle: dict[str, Any],
) -> None:
    """Regression: unused future-prediction defaults of 0 must never be rejected."""
    desc = oracle["descriptives"]
    n = 64
    df = pl.DataFrame(
        {
            "date": desc["dates"][:n],
            "y": desc["y"][:n],
            "train_ind": [1] * 56 + [0] * 8,
        }
    )

    # 1. Explicit 0 defaults accepted when futurePredPredictionType == "noFuturePrediction"
    opts_zero = PredictiveAnalyticsOptions.model_validate(
        {
            "dependent": "y",
            "time": "date",
            "futurePredPredictionType": "noFuturePrediction",
            "periodicalPredictionNumber": 0,
            "futurePredTrainingPoints": 0,
        }
    )
    assert opts_zero.periodical_prediction_number == 0
    assert opts_zero.future_pred_training_points == 0

    # Negative values are still rejected
    with pytest.raises(Exception):
        PredictiveAnalyticsOptions.model_validate({"periodicalPredictionNumber": -1})
    with pytest.raises(Exception):
        PredictiveAnalyticsOptions.model_validate({"futurePredTrainingPoints": -1})

    r_no_fut = jt.run(
        predictive_analytics,
        df.select(["date", "y"]),
        {
            "dependent": "y",
            "time": "date",
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 6,
            "resampleSkip": 10,
            "resampleMaxSlice": 1,
            "selectedModels": ["lmSpike"],
            "futurePredPredictionType": "noFuturePrediction",
            "periodicalPredictionNumber": 0,
            "futurePredTrainingPoints": 0,
            "seed": 42,
        },
    )
    jt.assert_valid_document(r_no_fut.document)
    assert len(r_no_fut.table("metric_table").rows) == 1

    # 2. Unused 0s accepted under trainingIndicator + futurePredTrainingPeriod == "all"
    r_ti = jt.run(
        predictive_analytics,
        df,
        {
            "dependent": "y",
            "time": "date",
            "trainingIndicator": "train_ind",
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 6,
            "resampleSkip": 10,
            "resampleMaxSlice": 1,
            "selectedModels": ["lmSpike"],
            "futurePredPredictionType": "trainingIndicator",
            "periodicalPredictionNumber": 0,
            "futurePredTrainingPeriod": "all",
            "futurePredTrainingPoints": 0,
            "selectedFuturePredictionModel": "lmSpike",
            "checkFuturePredictionPlot": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(r_ti.document)
    assert r_ti.plot("future_prediction_plot").spec

    # 3. Active periodicalPrediction with periodicalPredictionNumber == 0 emits clear error callout
    r_bad_per = jt.run(
        predictive_analytics,
        df.select(["date", "y"]),
        {
            "dependent": "y",
            "time": "date",
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 6,
            "resampleSkip": 10,
            "resampleMaxSlice": 1,
            "selectedModels": ["lmSpike"],
            "futurePredPredictionType": "periodicalPrediction",
            "periodicalPredictionNumber": 0,
            "futurePredTrainingPeriod": "last",
            "futurePredTrainingPoints": 30,
            "selectedFuturePredictionModel": "lmSpike",
            "seed": 42,
        },
    )
    jt.assert_valid_document(r_bad_per.document)
    assert len(r_bad_per.table("metric_table").rows) == 1
    assert "future_pred_invalid_periods" in r_bad_per.node_ids

    # 4. Active "last" training window with futurePredTrainingPoints < 2 emits clear error callout
    r_bad_win = jt.run(
        predictive_analytics,
        df.select(["date", "y"]),
        {
            "dependent": "y",
            "time": "date",
            "resampleInitialTraining": 30,
            "resampleForecastHorizon": 6,
            "resampleSkip": 10,
            "resampleMaxSlice": 1,
            "selectedModels": ["lmSpike"],
            "futurePredPredictionType": "periodicalPrediction",
            "periodicalPredictionNumber": 4,
            "futurePredTrainingPeriod": "last",
            "futurePredTrainingPoints": 0,
            "selectedFuturePredictionModel": "lmSpike",
            "seed": 42,
        },
    )
    jt.assert_valid_document(r_bad_win.document)
    assert len(r_bad_win.table("metric_table").rows) == 1
    assert "future_pred_invalid_window" in r_bad_win.node_ids


def test_lm_spike_univariate_time_prior_shrinkage_and_bma_dashed_overlay() -> None:
    """Regression test: `fit_lm_spike` uses `expected_model_size / k` (0.5 for y ~ time, k=2)
    matching `BoomSpikeSlab::SpikeSlabPrior`, and `verification_prediction_plot` overlays BMA
    as a crisp dashed line on top of base models so it is never occluded."""
    rng = np.random.default_rng(1234)
    n = 40
    t_raw = np.arange(1, n + 1, dtype=np.float64)
    t_std = (t_raw - t_raw.mean()) / t_raw.std(ddof=1)
    # Weak / noisy linear trend (slope ~ 1.5 with large noise sd = 6): spike-and-slab must
    # exclude `time` in most draws instead of forcing PIP = 1.0 (pure OLS).
    y = 32.0 + 1.5 * t_std + rng.normal(0.0, 6.0, size=n)
    X_tr = np.column_stack([np.ones(n), t_std])
    fit = fit_lm_spike(X_tr, y, niter=600, burn=100, expected_model_size=1.0, seed=42)
    time_pip = float(np.mean(fit.beta_draws[:, 1] != 0.0))
    assert time_pip < 0.75, f"Expected spike-and-slab shrinkage on weak time trend, got PIP={time_pip:.3f}"
    ols_slope = float(np.linalg.lstsq(X_tr, y, rcond=None)[0][1])
    assert abs(float(fit.beta_draws[:, 1].mean())) < abs(ols_slope)

    # Verify verification_prediction_plot renders BMA on a top dashed overlay layer with shared legend
    dates = [(dt.date(2024, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(60)]
    y_full = 32.0 + rng.normal(0.0, 4.0, size=60)
    df = pl.DataFrame({"date": dates, "y": y_full})
    res = jt.run(
        predictive_analytics,
        df,
        {
            "dependent": "y",
            "time": "date",
            "resampleInitialTraining": 36,
            "resampleForecastHorizon": 8,
            "resampleSkip": 8,
            "resampleSliceStart": "tail",
            "resampleMaxSlice": 2,
            "selectedModels": ["lmSpike", "bstsLinear"],
            "modelsToPlot": ["lmSpike", "bstsLinear", "BMA"],
            "modelsToPlotSlices": 2,
            "checkPerformBma": True,
            "bmaMethod": "bmaMethodEm",
            "seed": 101,
        },
    )
    jt.assert_valid_document(res.document)
    spec = res.plot("verification_prediction_plot").spec
    assert "vconcat" in spec and len(spec["vconcat"]) == 2
    # slice1 (top panel) has BMA rendered in a dedicated top overlay layer with dashed stroke
    slice1_layers = spec["vconcat"][0]["layer"]
    assert len(slice1_layers) == 3
    bma_layer = slice1_layers[-1]
    assert bma_layer["encoding"]["strokeDash"]["scale"]["range"][-1] == [6, 3]
    assert bma_layer["encoding"]["color"]["scale"]["range"][-1] == "#009E73"
    assert spec["resolve"]["scale"]["strokeDash"] == "shared"
    assert spec["resolve"]["legend"]["strokeDash"] == "shared"
