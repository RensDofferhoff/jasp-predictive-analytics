"""Self-contained pure-Python/NumPy/SciPy Meta Prophet MAP & posterior predictive engine.

Vendored and adapted cleanly from `jasp_prophet._prophet_engine` so `jasp-predictive-analytics`
has zero cross-module runtime dependency. Implements exact `prophet.stan` linear trend,
changepoints, automatic yearly/weekly/daily Fourier seasonalities (matching `prophet::prophet()`),
extra regressors, split-variable L-BFGS-B MAP optimization, and `predictive_samples` draw
simulation returning shape `(horizon, n_samples)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy import optimize as sp_opt

import jasp


@dataclass(frozen=True)
class SeasonalitySpec:
    name: str
    period_days: float
    fourier_order: int
    prior_scale: float = 10.0


@dataclass(frozen=True)
class RegressorSpec:
    name: str
    prior_scale: float = 10.0
    standardize: bool = True


@dataclass
class ProphetMapFit:
    start: float
    t_scale: float
    y_scale: float
    changepoints_t: np.ndarray
    has_dummy_changepoint: bool
    seasonalities: list[SeasonalitySpec]
    regressors: list[RegressorSpec]
    regressor_stats: dict[str, tuple[float, float]]
    k: float
    m: float
    sigma_obs: float
    delta: np.ndarray
    beta: np.ndarray


def fourier_series(ds_epochs: np.ndarray, period_days: float, series_order: int) -> np.ndarray:
    """Exact port of `prophet:::fourier_series` (t in days since 1970-01-01 UTC)."""
    t_days = np.asarray(ds_epochs, dtype=np.float64) / 86400.0
    n = len(t_days)
    features = np.empty((n, 2 * series_order), dtype=np.float64)
    base = (2.0 * math.pi / period_days) * t_days
    for i in range(1, series_order + 1):
        angle = i * base
        features[:, 2 * i - 2] = np.sin(angle)
        features[:, 2 * i - 1] = np.cos(angle)
    return features


def _auto_seasonalities(ds_epochs: np.ndarray) -> list[SeasonalitySpec]:
    """Match `prophet:::set_auto_seasonalities` defaults for yearly, weekly, and daily Fourier blocks."""
    if ds_epochs.size < 2:
        return []
    span_days = float(np.max(ds_epochs) - np.min(ds_epochs)) / 86400.0
    diffs = np.diff(np.sort(ds_epochs))
    pos_diffs = diffs[diffs > 0.0]
    min_dt_days = float(np.min(pos_diffs)) / 86400.0 if pos_diffs.size > 0 else span_days

    specs: list[SeasonalitySpec] = []
    if span_days >= 730.0:
        specs.append(SeasonalitySpec(name="yearly", period_days=365.25, fourier_order=10, prior_scale=10.0))
    if span_days >= 14.0 and min_dt_days < 7.0:
        specs.append(SeasonalitySpec(name="weekly", period_days=7.0, fourier_order=3, prior_scale=10.0))
    if span_days >= 2.0 and min_dt_days < 1.0:
        specs.append(SeasonalitySpec(name="daily", period_days=1.0, fourier_order=4, prior_scale=10.0))
    return specs


def _changepoint_matrix(t: np.ndarray, t_change: np.ndarray) -> np.ndarray:
    return (t[:, None] >= t_change[None, :]).astype(np.float64)


def _piecewise_linear(
    t: np.ndarray,
    deltas: np.ndarray,
    k: float,
    m: float,
    t_change: np.ndarray,
) -> np.ndarray:
    if t_change.size == 0 or deltas.size == 0:
        return k * t + m
    A = _changepoint_matrix(t, t_change)
    gammas = -t_change * deltas
    return (k + A @ deltas) * t + (m + A @ gammas)


def _build_design(
    ds_epochs: np.ndarray,
    seasonalities: Sequence[SeasonalitySpec],
    regressors: Sequence[RegressorSpec],
    regressor_values: dict[str, np.ndarray],
    regressor_stats: dict[str, tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(ds_epochs)
    cols: list[np.ndarray] = []
    sigmas: list[float] = []

    for seas in seasonalities:
        mat = fourier_series(ds_epochs, seas.period_days, seas.fourier_order)
        cols.append(mat)
        sigmas.extend([seas.prior_scale] * mat.shape[1])

    for reg in regressors:
        xv = np.asarray(regressor_values[reg.name], dtype=np.float64)
        mu, sd = regressor_stats[reg.name]
        cols.append(((xv - mu) / sd).reshape(n, 1))
        sigmas.append(reg.prior_scale)

    if not cols:
        return np.zeros((n, 1), dtype=np.float64), np.array([1.0], dtype=np.float64)
    return np.hstack(cols), np.asarray(sigmas, dtype=np.float64)


def fit_prophet_map(
    ds_epochs: np.ndarray,
    y: np.ndarray,
    *,
    regressors: Sequence[RegressorSpec] = (),
    regressor_values: dict[str, np.ndarray] | None = None,
    n_changepoints: int = 25,
    changepoint_range: float = 0.8,
    changepoint_prior_scale: float = 0.05,
    auto_seasonalities: bool = True,
) -> ProphetMapFit:
    """Fit Meta Prophet linear-trend MAP model matching `prophet::fit.prophet`."""
    ds_all = np.asarray(ds_epochs, dtype=np.float64)
    y_all = np.asarray(y, dtype=np.float64)
    reg_in = regressor_values or {}

    valid = np.isfinite(ds_all) & np.isfinite(y_all)
    if int(np.sum(valid)) < 2:
        raise ValueError("Prophet requires at least 2 finite observations.")
    order = np.argsort(ds_all[valid], kind="mergesort")
    v_idx = np.flatnonzero(valid)[order]

    hist_ds = ds_all[v_idx]
    hist_y = y_all[v_idx]
    T = len(hist_ds)

    y_scale = float(np.max(np.abs(hist_y)))
    if y_scale == 0.0 or not math.isfinite(y_scale):
        y_scale = 1.0
    start = float(hist_ds[0])
    t_scale = float(hist_ds[-1] - start)
    if t_scale == 0.0:
        t_scale = 1.0

    t = (hist_ds - start) / t_scale
    y_scaled = hist_y / y_scale

    seasonalities = _auto_seasonalities(hist_ds) if auto_seasonalities else []

    hist_regs: dict[str, np.ndarray] = {}
    reg_stats: dict[str, tuple[float, float]] = {}
    for reg in regressors:
        xv = np.asarray(reg_in[reg.name], dtype=np.float64)[v_idx]
        hist_regs[reg.name] = xv
        uniq = np.unique(xv[np.isfinite(xv)])
        if reg.standardize and uniq.size >= 2:
            mu = float(np.mean(xv))
            sd = float(np.std(xv, ddof=1))
            if not math.isfinite(sd) or sd == 0.0:
                sd = 1.0
            reg_stats[reg.name] = (mu, sd)
        else:
            reg_stats[reg.name] = (0.0, 1.0)

    X, sigmas = _build_design(hist_ds, seasonalities, regressors, hist_regs, reg_stats)
    K = X.shape[1]
    has_features = bool(seasonalities or regressors)

    # Automatic changepoint placement matching `prophet:::set_changepoints`
    hist_size = int(math.floor(T * changepoint_range))
    eff_n_cp = int(n_changepoints)
    if eff_n_cp + 1 > hist_size:
        eff_n_cp = max(0, hist_size - 1)
    if eff_n_cp > 0 and hist_size >= 2:
        cp_idx_1 = np.rint(np.linspace(1.0, float(hist_size), eff_n_cp + 1)[1:]).astype(np.int64)
        cp_idx = np.clip(cp_idx_1 - 1, 0, T - 1)
        cp_t = np.sort((hist_ds[cp_idx] - start) / t_scale)
        has_dummy = False
    else:
        cp_t = np.array([0.0], dtype=np.float64)
        has_dummy = True

    S = len(cp_t)
    use_delta = (not has_dummy) and (changepoint_prior_scale > 0.0) and (S > 0)

    if float(np.ptp(hist_y)) == 0.0:
        return ProphetMapFit(
            start=start,
            t_scale=t_scale,
            y_scale=y_scale,
            changepoints_t=cp_t,
            has_dummy_changepoint=has_dummy,
            seasonalities=seasonalities,
            regressors=list(regressors),
            regressor_stats=reg_stats,
            k=0.0,
            m=float(y_scaled[0]),
            sigma_obs=1e-6,
            delta=np.zeros(S, dtype=np.float64),
            beta=np.zeros(K, dtype=np.float64),
        )

    i0, i1 = int(np.argmin(t)), int(np.argmax(t))
    dt_span = float(t[i1] - t[i0])
    k0 = float(y_scaled[i1] - y_scaled[i0]) / dt_span if dt_span != 0.0 else 0.0
    m0 = float(y_scaled[i0]) - k0 * float(t[i0])

    A = _changepoint_matrix(t, cp_t)
    B = A * (t[:, None] - cp_t[None, :])
    inv_sig2_prior = 1.0 / (sigmas * sigmas)

    idx_b0 = 3
    idx_b1 = 3 + K
    idx_dp0 = idx_b1
    idx_dp1 = idx_dp0 + (S if use_delta else 0)
    idx_dn0 = idx_dp1
    idx_dn1 = idx_dn0 + (S if use_delta else 0)
    n_vars = idx_dn1

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        k = float(theta[0])
        m = float(theta[1])
        sigma = float(theta[2])
        beta = theta[idx_b0:idx_b1]
        if use_delta:
            dp = theta[idx_dp0:idx_dp1]
            dn = theta[idx_dn0:idx_dn1]
            delta = dp - dn
            g = k * t + m + B @ delta
        else:
            dp = dn = np.empty(0, dtype=np.float64)
            g = k * t + m

        mu = g + (X @ beta if has_features else 0.0)
        resid = mu - y_scaled
        inv_s2 = 1.0 / (sigma * sigma)
        rss = float(np.dot(resid, resid))

        nll = (
            T * math.log(sigma)
            + 0.5 * rss * inv_s2
            + 0.5 * (k * k + m * m) / 25.0
            + 0.5 * (sigma * sigma) / 0.25
            + 0.5 * float(np.dot(beta * beta, inv_sig2_prior))
        )
        if use_delta:
            nll += float(np.sum(dp) + np.sum(dn)) / changepoint_prior_scale

        dmu = resid * inv_s2
        grad = np.empty(n_vars, dtype=np.float64)
        grad[0] = float(np.dot(dmu, t)) + k / 25.0
        grad[1] = float(np.sum(dmu)) + m / 25.0
        grad[2] = T / sigma - rss / (sigma * sigma * sigma) + sigma / 0.25
        grad[idx_b0:idx_b1] = beta * inv_sig2_prior + (X.T @ dmu if has_features else 0.0)

        if use_delta:
            gd = B.T @ dmu
            inv_tau = 1.0 / changepoint_prior_scale
            grad[idx_dp0:idx_dp1] = gd + inv_tau
            grad[idx_dn0:idx_dn1] = -gd + inv_tau

        return nll, grad

    bounds: list[tuple[float | None, float | None]] = [(None, None), (None, None), (1e-7, None)]
    bounds.extend([(None, None)] * K)
    bounds.extend([(0.0, None)] * (2 * S if use_delta else 0))

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[0] = k0
    x0[1] = m0
    x0[2] = 1.0

    iters = [0]

    def _cb(_xk: np.ndarray) -> None:
        iters[0] += 1
        if (iters[0] & 31) == 0:
            jasp.check_cancelled()

    res = sp_opt.minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        callback=_cb,
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 5000, "maxfun": 15000, "maxcor": 25},
    )
    th = res.x
    k_hat = float(th[0])
    m_hat = float(th[1])
    sig_hat = max(1e-6, float(th[2]))
    beta_hat = th[idx_b0:idx_b1].copy()
    delta_hat = (th[idx_dp0:idx_dp1] - th[idx_dn0:idx_dn1]).copy() if use_delta else np.zeros(S, dtype=np.float64)

    if has_dummy:
        k_hat += float(delta_hat[0])
        delta_hat = np.zeros_like(delta_hat)

    return ProphetMapFit(
        start=start,
        t_scale=t_scale,
        y_scale=y_scale,
        changepoints_t=cp_t,
        has_dummy_changepoint=has_dummy,
        seasonalities=seasonalities,
        regressors=list(regressors),
        regressor_stats=reg_stats,
        k=k_hat,
        m=m_hat,
        sigma_obs=sig_hat,
        delta=delta_hat,
        beta=beta_hat,
    )


def predict_prophet_samples(
    fit: ProphetMapFit,
    ds_epochs: np.ndarray,
    *,
    regressor_values: dict[str, np.ndarray] | None = None,
    n_samples: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """Simulate posterior predictive draws `yhat` of shape `(horizon, n_samples)` matching `prophet::predictive_samples`."""
    ds_arr = np.asarray(ds_epochs, dtype=np.float64)
    n = ds_arr.size
    if n == 0:
        return np.empty((0, n_samples), dtype=np.float64)

    t_pred = (ds_arr - fit.start) / fit.t_scale
    reg_in = regressor_values or {}
    X, _ = _build_design(ds_arr, fit.seasonalities, fit.regressors, reg_in, fit.regressor_stats)
    has_features = bool(fit.seasonalities or fit.regressors)
    x_add = (X @ fit.beta) * fit.y_scale if has_features else np.zeros(n, dtype=np.float64)

    rng = np.random.default_rng(int(seed) * 31_337 + 101)
    T_max = float(np.max(t_pred))
    S_cp = len(fit.changepoints_t)
    sig_obs = float(fit.sigma_obs) * fit.y_scale
    lam = float(np.mean(np.abs(fit.delta))) + 1e-8

    base_trend = _piecewise_linear(t_pred, fit.delta, fit.k, fit.m, fit.changepoints_t)
    sim_yhat = np.empty((n, n_samples), dtype=np.float64)

    for s in range(n_samples):
        if T_max > 1.0 and not fit.has_dummy_changepoint:
            n_changes = int(rng.poisson(S_cp * (T_max - 1.0)))
        else:
            n_changes = 0

        if n_changes > 0:
            cp_new = np.sort(1.0 + rng.random(n_changes) * (T_max - 1.0))
            deltas_new = rng.laplace(loc=0.0, scale=lam, size=n_changes)
            cp_all = np.concatenate([fit.changepoints_t, cp_new])
            d_all = np.concatenate([fit.delta, deltas_new])
            tr_s = _piecewise_linear(t_pred, d_all, fit.k, fit.m, cp_all)
        else:
            tr_s = base_trend

        noise = rng.normal(0.0, sig_obs, size=n) if sig_obs > 0.0 else 0.0
        sim_yhat[:, s] = tr_s * fit.y_scale + x_add + noise

    return sim_yhat
