# Methods Card: Predictive Analytics (`predictiveAnalytics` — `jaspPredictiveAnalyticsNeo`)

> **Tier 2 Analysis Specification** — Maps upstream `jaspPredictiveAnalytics` QML options, statistical process control bounds, feature engineering, rolling/cumulative time-series cross-validation, probabilistic scoring rules, ensemble Bayesian Model Averaging (eBMA), and future forecasting in standalone `jasp-predictive-analytics` (`src/jasp_predictive_analytics/`) onto **`jaspBayesCore`** ([Chapter 10: Bayesian Structural Time Series](../../../../../tmp/jaspbayes-rs/docs/methods/10-bsts.md) and [Chapter 12: Bayesian Additive Regression Trees](../../../../../tmp/jaspbayes-rs/docs/methods/12-bart.md)) and shared Bayesian workflow conventions in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `predictiveAnalytics` (module `jaspPredictiveAnalyticsNeo`, package `jasp_predictive_analytics`)
- **Source:** `python/modules/jasp-predictive-analytics/src/jasp_predictive_analytics/` (`predictive_analytics.py`, `_models.py`, `_scoring.py`, `_prophet_engine.py`, `_common.py`, `plots.py`)
- **Core Engines:**
  - `jaspBayesCore` (`jaspbayes_rs`): `fit_bsts`, `predict_bsts`, `bsts_log_upper_inc_gamma_ratio` — Chapter 10 Equations `(0.0)`–`(0.3)`, `(1.1)`–`(1.5)`, `(2.2)`, `(2.5)`, `(3.1)`–`(3.3)`, `(4.3)`
  - `jaspBayesCore` (`jaspbayes_rs`): `fit_bart`, `BartFit.predict` — Chapter 12 Equations `(0.0)`–`(0.1)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.2)`, `(3.1)`–`(3.4)`
  - Pure NumPy/SciPy vendored engines: collapsed Zellner spike-and-slab regression (`_models.py`), Meta Prophet MAP + posterior predictive simulation (`_prophet_engine.py`), `scoringRules` / `scoringutils` / `EBMAforecast` (`_scoring.py`), and `imputeTS` interpolation (`_common.py`)
- **Reference R Implementation:** `jaspPredictiveAnalytics 0.95.5` (`R/predictiveAnalytics.R`, `R/modelFunctions.R`, `R/helper_utils.R`, `inst/qml/predictiveAnalytics.qml`) + `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`, `BART 2.9.9`, `prophet 1.0`, `EBMAforecast 1.0.32`, `imputeTS 3.4`, `scoringRules 1.1.3`, `scoringutils 1.2.2`

---

## 1. Forecasting Model Families, Scoring Rules & eBMA

Given an ordered univariate time series $(t_i, y_i)_{i=1}^n$ with optional numeric covariates, nominal factors, lagged responses $y_{i-1}, \dots, y_{i-L}$, and automatic calendar features, `predictiveAnalytics` evaluates up to 11 forecasting models across rolling or cumulative time-series cross-validation slices:

| QML Model Code | Engine & Mathematical Specification |
|---|---|
| `lmSpike`, `lmSpikeReg`, `lmSpikeRegLag` | Collapsed Zellner / diagonal-shrunk Spike-and-Slab Gaussian regression (`SpikeSlabPrior`: expected model size $1$, expected $R^2 = 0.5$, $\nu_0 = 0.01$, $\kappa = 0.01$, $w = 0.5$, $\sigma_{\max} = 1.2 s_y$, forced intercept $\pi_0 = 1$; Chapter 10, Eqs. `(3.1)`–`(3.3)` with `bsts_log_upper_inc_gamma_ratio`), generating posterior predictive draws $y_{\mathrm{new}}^{(m)} = x_{\mathrm{new}}^\top \beta^{(m)} + \varepsilon^{(m)}$. |
| `bstsLinear`, `bstsLinearReg` | `jaspbayes_rs.fit_bsts` + `predict_bsts` with Local Linear Trend state component (Chapter 10, Eq. `(2.2)`) and optional static spike-and-slab regression (`remove_intercept_ambiguity = True`). |
| `bstsAr`, `bstsArReg` | `jaspbayes_rs.fit_bsts` + `predict_bsts` with stationary AR(1) state component (Chapter 10, Eq. `(2.5)`) and optional static spike-and-slab regression (`remove_intercept_ambiguity = False`). |
| `prophet`, `prophetReg` | Self-contained split-variable L-BFGS-B MAP optimization of the piecewise-linear trend + automatic yearly/weekly/daily Fourier seasonalities + optional standardized additive regressors, paired with Laplace future-changepoint and Gaussian noise predictive draw simulation. |
| `bartReg`, `bartRegLag` | `jaspbayes_rs.fit_bart(..., sparse = True, nkeeptreedraws = 100, ndpost = 500, nskip = 100)` (Linero 2018 DART; Chapter 12, Eqs. `(0.0)`–`(2.2)`) + `BartFit.predict(x_test, include_noise = True)`. |

Lagged models (`lmSpikeRegLag`, `bartRegLag`) forecast $h$ steps ahead recursively: test responses and test lag columns are masked to prevent data leakage, and each predicted posterior mean $\hat{y}_i$ feeds the lag vector for step $i + 1$.

### Forecast Scoring Rules & eBMA Mixture Calibration

For an observed assessment point $y_i$ and sorted predictive sample $x_{(1)} \le \dots \le x_{(M)}$ with empirical mean $\hat{\mu}_i$, population variance $\hat{v}_i = M^{-1}\sum_{m=1}^M (x_m - \hat{\mu}_i)^2$, and `bw.nrd` Gaussian kernel bandwidth $h_i$:

```math
\begin{aligned}
\mathrm{CRPS}_{\mathrm{edf}}(y_i, x) &= \frac{2}{M}\sum_{m=1}^{M}\!\left(\mathbb{I}(y_i < x_{(m)}) - \frac{m - 0.5}{M}\right)(x_{(m)} - y_i), \\
\mathrm{DSS}_{\mathrm{edf}}(y_i, x) &= \frac{(y_i - \hat{\mu}_i)^2}{\hat{v}_i} + \ln \hat{v}_i,
\qquad
\mathrm{LogS}_{\mathrm{kde}}(y_i, x) = -\ln\!\left(\frac{1}{M h_i}\sum_{m=1}^{M}\phi\!\left(\frac{y_i - x_m}{h_i}\right)\right), \\
\mathrm{PIT}(y_i, x) &= \frac{1}{M}\sum_{m=1}^{M}\mathbb{I}(x_m \le y_i),
\qquad
\mathrm{Bias}(y_i, x) = 1 - 2\,\mathrm{PIT}(y_i, x).
\end{aligned}
```

Ensemble Bayesian Model Averaging (`checkPerformBma`) fits the $K$ component Gaussian mixture $y_i \sim \sum_{k=1}^{K} w_k \mathcal{N}(f_{ik}, \sigma^2)$ without linear bias re-estimation (`useModelParams = False`):
- **Expectation–Maximization (`bmaMethodEm`):** alternates exact E-step responsibilities $z_{ik} \propto w_k \mathcal{N}(y_i \mid f_{ik}, \sigma^2)$ with M-step weight averaging ($w_k = n^{-1}\sum_i z_{ik}$, pruning weights $< 10^{-4}$) and pooled mixture variance $\sigma^2 = n^{-1}\sum_{i, k} z_{ik}(y_i - f_{ik})^2$ until $\lvert \ell^{(t)} - \ell^{(t-1)} \rvert < 0.05$.
- **Gibbs sampling (`bmaMethodGibbs`):** draws latent assignments $z_i \sim \mathrm{Cat}(\propto w_k \mathcal{N}(y_i \mid f_{ik}, \sigma^2))$, weights $w \mid z \sim \mathrm{Dirichlet}(1 + n_1, \dots, 1 + n_K)$, and variance $\sigma^2 \mid z, y \sim \mathrm{InvGamma}(n / 2,\ \tfrac{1}{2}\sum_i (y_i - f_{i, z_i})^2)$, reporting posterior mean weights and variance. Out-of-sample eBMA forecasts are scored with closed-form Gaussian CRPS, DSS, Log score, 50% interval coverage, normal PIT $\Phi((y_i - \hat{\mu}_i)/\hat{\sigma})$, and normal bias $1 - 2\Phi((y_i - \hat{\mu}_i)/\hat{\sigma})$.

---

## 2. QML Option Mapping & Defaults (`jaspPredictiveAnalytics` 1:1 Contract)

| UI / QML Option | Python Field | Default | Mathematical Role & Dispatch |
|---|---|---|---|
| `dependent`, `time` | `dependent`, `time` | `""`, `""` | Scale response $y$ and UTC timestamp (`Date`/`Datetime` or `YYYY-MM-DD[ HH:MM:SS]` strings). |
| `covariates`, `factors`, `trainingIndicator` | `covariates`, `factors`, `training_indicator` | `[]`, `[]`, `""` | Optional scale covariates, full-indicator-encoded nominal factors, and contiguous `1...1, 0...0` train/future indicator. |
| `errorBoundMethodDrop`, `manualBoundMethod`, `manualBoundMean`, `manualBoundErrorBound`, `manualUpperBound`, `manualLowerBound`, `sigmaBound`, `trimmedMeanCheck`, `trimmedMeanPercent`, `controlPeriodCheck`, `controlPeriodStart`, `controlPeriodEnd` | `error_bound_method_drop`, `manual_bound_method`, ... | `"stdDevBound"`, `sigmaBound = 2.0`, `trimmedMeanPercent = 0.0` | Computes upper/lower control bounds and plot limits (`mu +/- 2 * half_width`) from data-based $\bar{y}_{\mathrm{trim}} \pm L s$ (full or custom period) or manual bounds. |
| `controlPlotCheck`, `controlSpreadPointsEqually`, `controlLineType`, `xAxisLimit`, `controlPlotGrid`, `controlPlotZoomCheck`, `zoomPeriodStart`, `zoomPeriodEnd`, `controlPlotReportingCheck`, `controlPlotReportingPercent` | `control_plot_check`, ... | `True`, `True`, `"line"`, `"allData"`, `False`, `0.05` | Emits full and optional focused control charts with boundary-crossing segment coloring and optional out-of-bound percent reporting callout. |
| `summaryStatsTableCheck`, `outlierTableCheck`, `outlierTableTransposeCheck`, `outlierTableFocusCheck`, `outLierTableStart`, `outLierTableEnd`, `outlierHistogramCheck`, `acfPlotCheck`, `acfLagsMax`, `acfPartialCheck` | `summary_stats_table_check`, ... | `False`, `acfLagsMax = 30` | Diagnostic tables (Control Summary and Outlier Table with focus/transpose), Doane-binned stacked histogram, and sample ACF / Levinson–Durbin PACF plots. |
| `featEngLags`, `featEngAutoTimeBased`, `featEngImputeTS` | `feat_eng_lags`, `feat_eng_auto_time_based`, `feat_eng_impute_ts` | `0`, `False`, `False` | Linear missing-value interpolation (`imputeTS::na_interpolation`), lagged columns `y_lag1..L`, and 25 calendar/time signature features. |
| `resampleForecastHorizon`, `resampleInitialTraining`, `resampleSkip`, `resampleSliceStart`, `resampleMaxSlice`, `resampleCumulativeCheck`, `resampleCheckShowTrainingPlan`, `resamplePlanPlotEqualDistance`, `resamplePlanPlotMaxPlots` | `resample_forecast_horizon`, ... | `10`, `20`, `10`, `"tail"`, `5`, `False` | Rolling or cumulative CV slice construction (reversed chronologically when `resampleSliceStart == "tail"` so the most recent slice is last for eBMA weights) and Evaluation Plan plot. |
| `selectedModels`, `metricCrps`, `metricDss`, `metricLog`, `metricCoverage`, `metricBias`, `metricPit`, `metricMae`, `metricRmse`, `metricR2`, `pitPlots`, `modelsToPlot`, `modelsToPlotSlices` | `selected_models`, `metric_*`, `pit_plots`, `models_to_plot`, `models_to_plot_slices` | `[]`, all metrics `True`, `modelsToPlotSlices = 5` | Dispatches each `(model, slice)` pair inside its own cached `@jasp.step`, renders Forecast Evaluation Metric Table, 10-bin PIT histograms, and per-slice Prediction Plots. |
| `checkPerformBma`, `bmaMethod`, `bmaTestPeriod`, `bmaTestProp`, `bmaWeightsTable`, `bmaWeightsTablePerSlice` | `check_perform_bma`, ... | `False`, `"bmaMethodEm"`, `"bmaTestNextSlice"`, `0.30`, `True`, `False` | Calibrates per-slice eBMA weights (`EM` or `Gibbs`), evaluates on next slice or within-slice holdout, and emits aggregate or per-slice Model Weights table. |
| `selectedFuturePredictionModel`, `futurePredPredictionType`, `periodicalPredictionNumber`, `periodicalPredictionUnit`, `futurePredTrainingPeriod`, `futurePredTrainingPoints`, `checkFuturePredictionPlot`, `futurePredSpreadPointsEqually`, `futurePredReportingCheck`, `futurePredThreshold` | `selected_future_prediction_model`, ... | `""`, `"noFuturePrediction"`, `10`, `"days"`, `"last"`, `20`, `False`, `0.95` | Fits the selected model (or full eBMA ensemble using most-recent slice weights) on the chosen training window, forecasts via `trainingIndicator` or calendar-accurate periodical stepping (`secs` through `years`), and reports first threshold breach. |

---

## 3. Preprocessing, Level Ordering, Guardrails & Step Caching

1. **Strict timestamp & covariate checks:** Rejects non-date/numeric `time` columns, missing values in covariates or factors, non-contiguous `trainingIndicator` sequences (requiring an uninterrupted block of `1`s followed by `0`s), and non-verification future forecasts when covariates/factors are supplied without `trainingIndicator`.
2. **Factor level ordering & D11 hygiene:** Nominal factors extract level order via `jasp.factor_levels(series, observed_only = True)` (preserving explicit `pl.Enum` ordering without alphabetical re-sorting). All labels use `data.display_name(col)` so zero `jasp_enc_hex_*_end` tokens leak into tables, footnotes, callouts, or Vega-Lite specs.
3. **Per-slice standardization:** Inside each training split, exogenous predictors (and lag columns for lagged models) pass through zero-variance filtering (`zv`) followed by centering and sample-SD scaling (`ddof = 1`) estimated strictly on training rows and applied to test rows.
4. **Granular CAS caching (`@jasp.step(cache="auto")`):** Looping over models and CV slices occurs **outside** `@jasp.step` (`fit_predict_slice_step`, `fit_ebma_slice_step`, `fit_predict_future_model_step`). Toggling metric checkboxes, PIT/prediction plot selections, control-chart options, diagnostic tables, or BMA display options hits CAS without refitting BART, BSTS, Prophet, or Spike-and-Slab regression. Cooperative cancellation (`jasp.check_cancelled()`) is checked across all model loops, MCMC callbacks, L-BFGS-B iterations, and EM/Gibbs iterations.

---

## 4. Tables, Plots & Reporting Rules

- **Descriptives:** Full & focused control charts (dashed control bounds, exact linear boundary-crossing segment splits, `_row_id` point brushing when points are shown) and optional Control Chart Report callout (`percOutControl > controlPlotReportingPercent`).
- **Diagnostics:** Control Summary Table (per-area Above/Below/Inside + All statistics and average signed distance from violated bound), Outlier Table (optional focus range & transpose mode), Doane-binned stacked Histogram Plot, and sample ACF / PACF lollipop plots with $\pm 1.96/\sqrt{n}$ 95% confidence bounds.
- **Forecast Verification:** Forecast Evaluation Plan plot, Forecast Evaluation Metric Table (selected metrics across models + optional `BMA` row), 10-bin `[0, 1]` PIT Binned Density Plots with dashed uniform `0.1` reference line, and per-slice Verification Prediction Plots.
- **Bayesian Model Averaging:** BMA - Model Weights table (mean across slices or one column per slice).
- **Future Prediction:** Future Prediction Plot (historical series + forecast median + 95% credible ribbon + dashed control bounds + forecast boundary rule + optional first breach rule) and optional Future Prediction Report breach callout (`max(P(Y < LL), P(Y > UL)) > futurePredThreshold`).

---

## 5. Known Differences vs. `jaspPredictiveAnalytics 0.95.5` & Reference R Packages

| Area | `jaspPredictiveAnalytics 0.95.5` + R Packages | `jasp-predictive-analytics` (`jaspPredictiveAnalyticsNeo`) |
|---|---|---|
| **eBMA Gibbs variance (`EBMAforecast 1.0.32`)** | `EBMAforecast::fitEnsemble` stores `mean(Sigma)` (standard deviation draws from `GibbsNormal`) in `@variance`, causing downstream `sqrt(@variance)` to take the fourth root of the variance. | `fit_ebma_gibbs` draws conjugate $\sigma^2 \mid z, y \sim \mathrm{InvGamma}(n/2, \tfrac{1}{2}\mathrm{SS})$ and reports the true posterior mean variance $\mathbb{E}[\sigma^2 \mid y]$ consistently in both EM and Gibbs modes. |
| **eBMA PIT & Bias metrics + edge cases** | Leaves `bias` and `pit` as `NA` for normal BMA (and drops `"BMA"` from PIT plots); errors on single-model or single-slice eBMA. | Computes exact closed-form normal PIT $\Phi((y - \hat{\mu})/\hat{\sigma})$ and bias $1 - 2\Phi((y - \hat{\mu})/\hat{\sigma})$ so `"BMA"` renders cleanly in both the metric table and PIT plots, and handles 1-model and 1-slice inputs gracefully with informative footnotes. |
| **Outlier table focused indexing & types** | `.predanOutlierTable` indexes subsetted `dataControl` by original 1-based `tt` values (yielding `NA` rows when focused) and declares `deviation` as `integer`. | Indexes filtered rows directly and emits `deviation` as numeric with 2-decimal precision, skipping missing `y` safely. |
| **Future model matching & BART predictive draws** | Matches `selectedFuturePredictionModel` against stripped base model names (failing on `*Reg`/`*Lag` variants); `BART::predict.wbart` omits observation noise $\varepsilon$. | Matches all 11 canonical QML model codes and `"BMA"` unambiguously; `jaspbayes_rs.BartFit.predict(..., include_noise = True)` draws full posterior predictive trajectories $f^{(s)}(x) + \mathcal{N}(0, \sigma_s^2)$ for calibrated probabilistic scores. |
| **Core MCMC & plotting stack** | `bsts 0.9.11`, `BoomSpikeSlab 1.2.7`, `BART 2.9.9`, `prophet 1.0` (CmdStan/RStan), static `ggplot2` PNGs. | Pure-Rust `jaspBayesCore` BSTS & BART/DART + pure NumPy/SciPy Spike-and-Slab & Prophet MAP engines, granular per-model/per-slice CAS caching, and interactive theme-free Vega-Lite v6 specifications. |
