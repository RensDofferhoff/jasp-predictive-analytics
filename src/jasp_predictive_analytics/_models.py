"""Forecasting model engines for all 11 QML models in `jaspPredictiveAnalyticsNeo`.

Model dispatch:
- `lmSpike`, `lmSpikeReg`, `lmSpikeRegLag`:
    Exact collapsed Zellner / diagonal-shrunk Spike-and-Slab regression Gibbs sampler
    matching `BoomSpikeSlab::lm.spike` (`SpikeSlabPrior`), using `jaspbayes_rs.bsts_log_upper_inc_gamma_ratio`
    for tail-safe truncated Inverse-Gamma normalization, plus recursive lagged multi-step prediction.
- `bstsLinear`, `bstsLinearReg`, `bstsAr`, `bstsArReg`:
    Pure-Rust `jaspbayes_rs.fit_bsts` + `jaspbayes_rs.predict_bsts` (Local Linear Trend or AR(1),
    with optional static spike-and-slab regression).
- `prophet`, `prophetReg`:
    Self-contained pure NumPy/SciPy Meta Prophet MAP + posterior predictive simulation (`_prophet_engine.py`).
- `bartReg`, `bartRegLag`:
    Pure-Rust `jaspbayes_rs.fit_bart(..., sparse=True, nkeeptreedraws=100, ndpost=500, nskip=100)`
    + `BartFit.predict(x_test, include_noise=True)` (plus recursive lagged forecasting for `bartRegLag`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import special as sp_special

import jasp
from jasp_bayes import import_jaspbayes

from ._common import Preprocessor
from ._prophet_engine import RegressorSpec, fit_prophet_map, predict_prophet_samples

jb = import_jaspbayes("Predictive Analytics")


# ── Canonical Model Registry (Exact QML `availableModelsHidden` Contract) ────


MODEL_LABELS: dict[str, str] = {
    "lmSpike": "linear regression - y ~ time",
    "lmSpikeReg": "linear regression - regression",
    "lmSpikeRegLag": "linear regression - regression + lag",
    "bstsLinear": "bsts - linear trend model",
    "bstsLinearReg": "bsts - linear trend model - regression",
    "bstsAr": "bsts - autoregressive model",
    "bstsArReg": "bsts - autoregressive model - regression",
    "prophet": "prophet",
    "prophetReg": "prophet - regression",
    "bartReg": "bart - regression",
    "bartRegLag": "bart - regression + lag",
    "BMA": "BMA",
}

_LABEL_TO_CODE: dict[str, str] = {v.lower(): k for k, v in MODEL_LABELS.items()}
_CODE_LOWER_MAP: dict[str, str] = {k.lower(): k for k in MODEL_LABELS}


def normalize_model_code(raw: str) -> str:
    """Resolve either QML value (`'bstsLinearReg'`, `'BMA'`) or display label to canonical code."""
    s = str(raw).strip()
    if s in MODEL_LABELS:
        return s
    low = s.lower()
    if low in _CODE_LOWER_MAP:
        return _CODE_LOWER_MAP[low]
    if low in _LABEL_TO_CODE:
        return _LABEL_TO_CODE[low]
    return s


def model_display_label(code: str) -> str:
    c = normalize_model_code(code)
    return MODEL_LABELS.get(c, c)


def model_uses_regressors(code: str) -> bool:
    c = normalize_model_code(code)
    return c.endswith("Reg") or c.endswith("RegLag")


def model_uses_lags(code: str) -> bool:
    c = normalize_model_code(code)
    return c.endswith("Lag")


# ── Exact Collapsed Zellner Spike-and-Slab Regression (`BoomSpikeSlab`) ──────


@dataclass
class LmSpikeFit:
    beta_draws: np.ndarray   # (n_keep, k)
    sigma_draws: np.ndarray  # (n_keep,)
    k: int


def _chol_spd(mat: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor with minimal diagonal jitter only if strictly rank-deficient."""
    try:
        return sp_linalg.cholesky(mat, lower=True, check_finite=False)
    except sp_linalg.LinAlgError:
        q = mat.shape[0]
        scale = max(float(np.trace(mat)) / max(1, q), 1.0)
        for exp in (-12, -10, -8, -6):
            try:
                return sp_linalg.cholesky(mat + (scale * (10.0**exp)) * np.eye(q), lower=True, check_finite=False)
            except sp_linalg.LinAlgError:
                continue
        eigvals, eigvecs = np.linalg.eigh(mat)
        eigvals = np.maximum(eigvals, 1e-8)
        return sp_linalg.cholesky((eigvecs * eigvals) @ eigvecs.T, lower=True, check_finite=False)


def _sample_trunc_gamma_precision(
    shape: float,
    rate: float,
    tau_min: float,
    rng: np.random.Generator,
) -> float:
    """Exact draw from `Gamma(shape, rate) * I(tau >= tau_min)`."""
    if tau_min <= 0.0:
        return float(rng.gamma(shape, 1.0 / rate))
    ell = rate * tau_min
    if ell <= shape + 2.5 * math.sqrt(max(shape, 1.0)):
        for _ in range(128):
            z = float(rng.gamma(shape, 1.0))
            if z >= ell:
                return z / rate
    # Deep upper tail exact rejection (exponential / log-concave tangent envelope)
    if shape <= 1.0:
        for _ in range(512):
            e = float(rng.exponential(1.0))
            z = ell + e
            if math.log(rng.random()) <= (shape - 1.0) * math.log1p(e / ell):
                return z / rate
        return tau_min
    lam = max(1e-6, 1.0 - (shape - 1.0) / ell)
    for _ in range(512):
        e = float(rng.exponential(1.0 / lam))
        u = e / ell
        if math.log(rng.random()) <= (shape - 1.0) * (math.log1p(u) - u):
            return (ell + e) / rate
    return tau_min


def fit_lm_spike(
    X: np.ndarray,
    y: np.ndarray,
    *,
    niter: int = 500,
    burn: int = 100,
    expected_model_size: float = 1.0,
    expected_r2: float = 0.5,
    prior_df: float = 0.01,
    prior_information_weight: float = 0.01,
    diagonal_shrinkage: float = 0.5,
    sigma_upper_limit: float | None = None,
    seed: int = 42,
) -> LmSpikeFit:
    """Collapsed Zellner / diagonal-shrunk Spike-and-Slab regression (`BoomSpikeSlab::lm.spike`).

    `X` MUST have column 0 equal to the intercept (`1.0`). Matches `jaspBayesCore` Chapter 10
    Section 3 (`SpikeSlabPrior`) and uses `jaspbayes_rs.bsts_log_upper_inc_gamma_ratio`.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, k = X_arr.shape
    if n < 2:
        raise ValueError("Spike-and-slab regression requires at least 2 observations.")

    sdy = float(np.std(y_arr, ddof=1))
    if not math.isfinite(sdy) or sdy <= 0.0:
        raise ValueError("Dependent variable has zero variance.")

    # Prior specification matching BoomSpikeSlab::SpikeSlabPrior / SpikeSlabPriorBase:
    # All k columns (including the intercept) receive prior inclusion probability
    # min(1, expected_model_size / k); identically zero columns receive 0.0.
    pis = np.zeros(k, dtype=np.float64)
    p_def = min(1.0, float(expected_model_size) / float(k))
    for j in range(k):
        if np.any(X_arr[:, j] != 0.0):
            pis[j] = p_def

    prior_mean = np.zeros(k, dtype=np.float64)
    prior_mean[0] = float(np.mean(y_arr))

    xtx = X_arr.T @ X_arr
    xty = X_arr.T @ y_arr
    yty = float(np.dot(y_arr, y_arr))

    xtx_scaled = xtx / float(n)
    w = float(diagonal_shrinkage)
    kappa = float(prior_information_weight)
    omega_inv = kappa * ((1.0 - w) * xtx_scaled + w * np.diag(np.diag(xtx_scaled)))
    omega_inv = 0.5 * (omega_inv + omega_inv.T)

    prior_ss = float(prior_df) * (1.0 - float(expected_r2)) * sdy * sdy
    # BoomSpikeSlab::SpikeSlabPrior defaults to sigma.upper.limit = Inf
    sig_max = math.inf if sigma_upper_limit is None else float(sigma_upper_limit)
    tau_min = (1.0 / (sig_max * sig_max)) if (math.isfinite(sig_max) and sig_max > 0.0) else 0.0
    post_shape = 0.5 * (float(prior_df) + float(n))
    log_q_prior = jb.bsts_log_upper_inc_gamma_ratio(0.5 * float(prior_df), 0.5 * tau_min * prior_ss) if tau_min > 0.0 else 0.0

    def eval_gamma(active_idx: list[int]) -> tuple[float, np.ndarray, float, np.ndarray]:
        if not active_idx:
            ss = max(1e-15, prior_ss + yty)
            lq = jb.bsts_log_upper_inc_gamma_ratio(post_shape, 0.5 * tau_min * ss) if tau_min > 0.0 else 0.0
            lm = -post_shape * math.log(0.5 * ss) + lq - log_q_prior
            return lm, np.empty(0, dtype=np.float64), ss, np.empty((0, 0), dtype=np.float64)

        idx = np.asarray(active_idx, dtype=np.int64)
        P = omega_inv[np.ix_(idx, idx)]
        V_inv = xtx[np.ix_(idx, idx)] + P
        b0 = prior_mean[idx]
        rhs = xty[idx] + P @ b0

        chol_P = _chol_spd(P)
        chol_V = _chol_spd(V_inv)
        log_det_P = 2.0 * float(np.sum(np.log(np.diag(chol_P))))
        log_det_V = 2.0 * float(np.sum(np.log(np.diag(chol_V))))

        beta_hat = sp_linalg.cho_solve((chol_V, True), rhs, check_finite=False)
        quad_prior = float(b0 @ (P @ b0))
        quad_post = float(rhs @ beta_hat)
        ss = max(1e-15, prior_ss + yty + quad_prior - quad_post)

        lq = jb.bsts_log_upper_inc_gamma_ratio(post_shape, 0.5 * tau_min * ss) if tau_min > 0.0 else 0.0
        lm = 0.5 * (log_det_P - log_det_V) - post_shape * math.log(0.5 * ss) + lq - log_q_prior
        return lm, beta_hat, ss, chol_V

    rng = np.random.default_rng(int(seed) * 7919 + 31)
    gamma = np.array([p >= 1.0 for p in pis], dtype=bool)
    if k > 0 and pis[0] > 0.0:
        gamma[0] = True
    free_vars = [j for j in range(k) if 0.0 < pis[j] < 1.0]

    n_keep = max(1, int(niter) - int(burn))
    beta_draws = np.zeros((n_keep, k), dtype=np.float64)
    sigma_draws = np.empty(n_keep, dtype=np.float64)

    active = np.flatnonzero(gamma).tolist()
    cur_lm, cur_bhat, cur_ss, cur_chol_V = eval_gamma(active)

    for it in range(int(niter)):
        if (it & 63) == 0:
            jasp.check_cancelled()
        # Single-site collapsed SSVS sweep in random order
        if free_vars:
            perm = rng.permutation(free_vars)
            for j in perm.tolist():
                was_on = bool(gamma[j])
                gamma[j] = not was_on
                prop_active = np.flatnonzero(gamma).tolist()
                prop_lm, prop_bhat, prop_ss, prop_chol_V = eval_gamma(prop_active)

                lp_on = (prop_lm if not was_on else cur_lm) + math.log(pis[j])
                lp_off = (cur_lm if not was_on else prop_lm) + math.log1p(-pis[j])
                p_on = float(sp_special.expit(lp_on - lp_off))
                set_on = rng.random() < p_on
                if set_on == (not was_on):
                    cur_lm, cur_bhat, cur_ss, cur_chol_V = prop_lm, prop_bhat, prop_ss, prop_chol_V
                    active = prop_active
                else:
                    gamma[j] = was_on

        if it >= burn:
            out_i = it - burn
            tau = _sample_trunc_gamma_precision(post_shape, 0.5 * cur_ss, tau_min, rng)
            sigma = 1.0 / math.sqrt(max(tau, 1e-300))
            sigma_draws[out_i] = sigma
            if active:
                z = rng.standard_normal(len(active))
                # Solve L^T delta = z where V_inv = L L^T => Cov(delta) = V_inv^{-1}
                delta = sp_linalg.solve_triangular(cur_chol_V.T, z, lower=False, check_finite=False)
                b_sample = cur_bhat + sigma * delta
                for pos, col_j in enumerate(active):
                    beta_draws[out_i, col_j] = b_sample[pos]

    return LmSpikeFit(beta_draws=beta_draws, sigma_draws=sigma_draws, k=k)


def predict_lm_spike(fit: LmSpikeFit, X_test: np.ndarray, *, seed: int = 42) -> np.ndarray:
    """Posterior predictive draws `(horizon, n_draws)` matching `BoomSpikeSlab::predict.lm.spike`."""
    Xt = np.asarray(X_test, dtype=np.float64)
    if Xt.ndim == 1:
        Xt = Xt[None, :]
    h = Xt.shape[0]
    n_draws = fit.beta_draws.shape[0]
    rng = np.random.default_rng(int(seed) * 10_4729 + 5)
    means = Xt @ fit.beta_draws.T  # (h, n_draws)
    noise = rng.standard_normal((h, n_draws)) * fit.sigma_draws[None, :]
    return means + noise


# ── Unified Model Fit + Predict Dispatcher (All 11 QML Models) ───────────────


def _make_bsts_progress_cb():
    def _cb(_done: int, _total: int, _phase: str) -> bool:
        jasp.check_cancelled()
        return True

    return _cb


def _fit_and_predict_non_lagged(
    model_code: str,
    train_y: np.ndarray,
    train_epochs: np.ndarray,
    train_X_proc: np.ndarray,
    proc_names: list[str],
    test_epochs: np.ndarray,
    test_X_proc: np.ndarray,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Fit and forecast a non-lagged model, returning predictive draws `(horizon, n_draws)`."""
    code = normalize_model_code(model_code)
    n_tr = train_y.size
    h = test_epochs.size
    has_reg = model_uses_regressors(code) and (train_X_proc.shape[1] > 0)

    # Standardize time as numeric feature for lmSpike / bstsReg / bart
    t_mu = float(np.mean(train_epochs))
    t_sd = float(np.std(train_epochs, ddof=1)) if n_tr >= 2 else 1.0
    if not math.isfinite(t_sd) or t_sd == 0.0:
        t_sd = 1.0
    t_tr_std = ((train_epochs - t_mu) / t_sd)[:, None]
    t_te_std = ((test_epochs - t_mu) / t_sd)[:, None]

    # 1. Spike-and-slab linear regression (`lmSpike`, `lmSpikeReg`)
    if code in ("lmSpike", "lmSpikeReg"):
        if has_reg:
            X_tr = np.hstack([np.ones((n_tr, 1)), t_tr_std, train_X_proc])
            X_te = np.hstack([np.ones((h, 1)), t_te_std, test_X_proc])
        else:
            X_tr = np.hstack([np.ones((n_tr, 1)), t_tr_std])
            X_te = np.hstack([np.ones((h, 1)), t_te_std])
        fit = fit_lm_spike(X_tr, train_y, niter=600, burn=100, seed=seed)
        return predict_lm_spike(fit, X_te, seed=seed + 1)

    # 2. BSTS models (`bstsLinear`, `bstsLinearReg`, `bstsAr`, `bstsArReg`) via `jaspbayes_rs`
    if code in ("bstsLinear", "bstsLinearReg", "bstsAr", "bstsArReg"):
        is_linear = code in ("bstsLinear", "bstsLinearReg")
        comps = [{"type": "local_linear_trend"}] if is_linear else [{"type": "ar", "lags": 1}]
        niter_bsts = 500
        y_list = [None if not math.isfinite(v) else float(v) for v in train_y.tolist()]

        if has_reg:
            X_tr = np.hstack([np.ones((n_tr, 1)), t_tr_std, train_X_proc])
            X_te = np.hstack([np.ones((h, 1)), t_te_std, test_X_proc])
            k_static = int(X_tr.shape[1])
            fit = jb.fit_bsts(
                y_list,
                comps,
                x_static=np.ascontiguousarray(X_tr, dtype=np.float64).ravel().tolist(),
                k_static=k_static,
                niter=niter_bsts,
                seed=int(seed),
                remove_intercept_ambiguity=is_linear,
                progress_callback=_make_bsts_progress_cb(),
            )
            burn = min(int(fit["suggested_burn"]), max(0, int(fit["niter"]) - 50))
            pred = jb.predict_bsts(
                fit,
                horizon=h,
                burn=burn,
                seed=int(seed) + 17,
                new_x_static=np.ascontiguousarray(X_te, dtype=np.float64).ravel().tolist(),
            )
        else:
            fit = jb.fit_bsts(
                y_list,
                comps,
                niter=niter_bsts,
                seed=int(seed),
                progress_callback=_make_bsts_progress_cb(),
            )
            burn = min(int(fit["suggested_burn"]), max(0, int(fit["niter"]) - 50))
            pred = jb.predict_bsts(
                fit,
                horizon=h,
                burn=burn,
                seed=int(seed) + 17,
            )
        n_draws = int(pred["n_draws"])
        # jaspbayes_rs returns distribution flattened as (n_draws, horizon) -> transpose to (horizon, n_draws)
        dist = np.asarray(pred["distribution"], dtype=np.float64).reshape(n_draws, h).T
        return dist

    # 3. Prophet models (`prophet`, `prophetReg`) via self-contained `_prophet_engine`
    if code in ("prophet", "prophetReg"):
        reg_specs: list[RegressorSpec] = []
        reg_tr: dict[str, np.ndarray] = {}
        reg_te: dict[str, np.ndarray] = {}
        if has_reg:
            for j, cname in enumerate(proc_names):
                reg_specs.append(RegressorSpec(name=cname, prior_scale=10.0, standardize=True))
                reg_tr[cname] = train_X_proc[:, j]
                reg_te[cname] = test_X_proc[:, j]
        pfit = fit_prophet_map(
            train_epochs,
            train_y,
            regressors=reg_specs,
            regressor_values=reg_tr,
            auto_seasonalities=True,
            check_cancelled=jasp.check_cancelled,
        )
        return predict_prophet_samples(
            pfit,
            test_epochs,
            regressor_values=reg_te,
            n_samples=500,
            seed=seed,
            check_cancelled=jasp.check_cancelled,
        )

    # 4. BART / DART regression (`bartReg`) via `jaspbayes_rs.fit_bart`
    if code == "bartReg":
        X_tr = np.hstack([t_tr_std, train_X_proc]) if has_reg else t_tr_std
        X_te = np.hstack([t_te_std, test_X_proc]) if has_reg else t_te_std
        bart_fit = jb.fit_bart(
            np.ascontiguousarray(X_tr, dtype=np.float64),
            np.ascontiguousarray(train_y, dtype=np.float64),
            sparse=True,
            nkeeptreedraws=100,
            ndpost=500,
            nskip=100,
            seed=int(seed),
            progress_callback=_make_bsts_progress_cb(),
        )
        pred = bart_fit.predict(np.ascontiguousarray(X_te, dtype=np.float64), include_noise=True, seed=int(seed) + 29)
        y_pred = np.asarray(pred["y_pred_test"], dtype=np.float64)  # (n_kept_trees, h)
        return y_pred.T  # (h, n_kept_trees)

    raise ValueError(f"Unsupported non-lagged model code: '{model_code}'.")


def _fit_and_predict_lagged(
    model_code: str,
    train_y: np.ndarray,
    train_epochs: np.ndarray,
    train_X_exog: np.ndarray,
    exog_names: list[str],
    train_lags: np.ndarray,
    lag_names: list[str],
    test_epochs: np.ndarray,
    test_X_exog: np.ndarray,
    n_lags: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Fit `lmSpikeRegLag` or `bartRegLag` and run exact recursive forecasting matching `.recursivePredict`."""
    code = normalize_model_code(model_code)
    n_tr = train_y.size
    h = test_epochs.size

    # Drop any leading training rows with missing lag values (e.g. if slice starts inside lag warmup)
    valid_tr = np.isfinite(train_y) & np.all(np.isfinite(train_lags), axis=1)
    if train_X_exog.shape[1] > 0:
        valid_tr &= np.all(np.isfinite(train_X_exog), axis=1)
    y_fit = train_y[valid_tr]
    ep_fit = train_epochs[valid_tr]
    ex_fit = train_X_exog[valid_tr]
    lg_fit = train_lags[valid_tr]

    if y_fit.size < 2 or float(np.var(y_fit, ddof=1)) == 0.0:
        raise ValueError(
            f"Attempted to fit prediction model {code}, but training window has insufficient variance or valid lagged rows."
        )

    all_tr_X = np.hstack([ex_fit, lg_fit]) if ex_fit.shape[1] > 0 else lg_fit
    all_names = list(exog_names) + list(lag_names)
    prep = Preprocessor.fit(all_tr_X, all_names)
    X_tr_proc = prep.transform(all_tr_X)

    t_mu = float(np.mean(ep_fit))
    t_sd = float(np.std(ep_fit, ddof=1)) if ep_fit.size >= 2 else 1.0
    if not math.isfinite(t_sd) or t_sd == 0.0:
        t_sd = 1.0
    t_tr_std = ((ep_fit - t_mu) / t_sd)[:, None]
    t_te_std = ((test_epochs - t_mu) / t_sd)[:, None]

    # Fit model once on training window
    if code == "lmSpikeRegLag":
        X_design = np.hstack([np.ones((y_fit.size, 1)), t_tr_std, X_tr_proc])
        lm_fit = fit_lm_spike(X_design, y_fit, niter=600, burn=100, seed=seed)
        n_draws = lm_fit.beta_draws.shape[0]
        pred_arr = np.empty((h, n_draws), dtype=np.float64)
    elif code == "bartRegLag":
        X_design = np.hstack([t_tr_std, X_tr_proc])
        bart_fit = jb.fit_bart(
            np.ascontiguousarray(X_design, dtype=np.float64),
            np.ascontiguousarray(y_fit, dtype=np.float64),
            sparse=True,
            nkeeptreedraws=100,
            ndpost=500,
            nskip=100,
            seed=int(seed),
            progress_callback=_make_bsts_progress_cb(),
        )
        n_draws = int(bart_fit.n_kept_trees)
        pred_arr = np.empty((h, n_draws), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported lagged model code: '{model_code}'.")

    # Recursive horizon loop (strictly no future leakage!)
    history = list(train_y.tolist())
    for i in range(h):
        jasp.check_cancelled()
        # Construct [y_{t-1}, y_{t-2}, ..., y_{t-L}] from end of history
        lag_row = np.array([history[-k] for k in range(1, n_lags + 1)], dtype=np.float64).reshape(1, n_lags)
        if test_X_exog.shape[1] > 0:
            raw_row = np.hstack([test_X_exog[i : i + 1, :], lag_row])
        else:
            raw_row = lag_row
        proc_row = prep.transform(raw_row)
        t_row = t_te_std[i : i + 1, :]

        if code == "lmSpikeRegLag":
            x_step = np.hstack([np.ones((1, 1)), t_row, proc_row])
            step_draws = predict_lm_spike(lm_fit, x_step, seed=seed + 100 + i)[0]
        else:
            x_step = np.hstack([t_row, proc_row])
            p_out = bart_fit.predict(
                np.ascontiguousarray(x_step, dtype=np.float64),
                include_noise=True,
                seed=int(seed) + 100 + i,
            )
            step_draws = np.asarray(p_out["y_pred_test"], dtype=np.float64)[:, 0]

        pred_arr[i, :] = step_draws
        history.append(float(np.mean(step_draws)))

    return pred_arr


def fit_and_predict_model(
    model_code: str,
    train_y: np.ndarray,
    train_epochs: np.ndarray,
    train_exog: np.ndarray,
    exog_names: list[str],
    train_lags: np.ndarray,
    lag_names: list[str],
    test_epochs: np.ndarray,
    test_exog: np.ndarray,
    n_lags: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Unified entry point fitting any of the 11 QML models and returning `(horizon, n_draws)` predictive draws."""
    code = normalize_model_code(model_code)
    y_tr = np.asarray(train_y, dtype=np.float64)
    finite_y = y_tr[np.isfinite(y_tr)]
    if finite_y.size < 2 or float(np.var(finite_y, ddof=1)) == 0.0:
        raise ValueError(
            f"Attempted to fit prediction model {code}, but this model requires that the variance of the "
            "dependent variable is larger than zero. Either increase the training window or choose a different "
            "prediction model."
        )

    if model_uses_lags(code) and n_lags > 0:
        return _fit_and_predict_lagged(
            code,
            y_tr,
            np.asarray(train_epochs, dtype=np.float64),
            np.asarray(train_exog, dtype=np.float64),
            exog_names,
            np.asarray(train_lags, dtype=np.float64),
            lag_names,
            np.asarray(test_epochs, dtype=np.float64),
            np.asarray(test_exog, dtype=np.float64),
            n_lags,
            seed=seed,
        )

    # Non-lagged path: preprocess exogenous covariates/factors/time-features with zv+center+scale
    if model_uses_regressors(code) and train_exog.shape[1] > 0:
        prep = Preprocessor.fit(train_exog, exog_names)
        X_tr_proc = prep.transform(train_exog)
        X_te_proc = prep.transform(test_exog)
        kept = prep.kept_names
    else:
        X_tr_proc = np.empty((y_tr.size, 0), dtype=np.float64)
        X_te_proc = np.empty((len(test_epochs), 0), dtype=np.float64)
        kept = []

    return _fit_and_predict_non_lagged(
        code,
        y_tr,
        np.asarray(train_epochs, dtype=np.float64),
        X_tr_proc,
        kept,
        np.asarray(test_epochs, dtype=np.float64),
        X_te_proc,
        seed=seed,
    )
