"""Probabilistic & deterministic forecast scoring rules (`scoringRules 1.1.3` /
`scoringutils 1.2.2` parity) and Ensemble Bayesian Model Averaging (`EBMAforecast 1.0.32` parity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy import special as sp_special
from scipy import stats as sp_stats

import jasp
from jasp_stats import r_quantile

_SQRT_2 = math.sqrt(2.0)
_SQRT_PI = math.sqrt(math.pi)
_LOG_2PI = math.log(2.0 * math.pi)


# ── Exact `scoringRules 1.1.3` Sample & Normal Scoring Rules ─────────────────


def crps_sample(y: np.ndarray | Sequence[float], dat: np.ndarray) -> np.ndarray:
    """Exact empirical CDF CRPS matching `scoringRules::crps_sample(..., method = 'edf')`."""
    y_arr = np.asarray(y, dtype=np.float64)
    mat = np.asarray(dat, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n, m = mat.shape
    out = np.full(n, np.nan, dtype=np.float64)
    if m == 0:
        return out
    c_1n = 1.0 / m
    a = (np.arange(m, dtype=np.float64) + 0.5) * c_1n
    for i in range(n):
        yi = float(y_arr[i])
        row = mat[i]
        row = row[np.isfinite(row)]
        if not math.isfinite(yi) or row.size == 0:
            continue
        if row.size == m:
            x = np.sort(row)
            a_use = a
            c_use = c_1n
        else:
            x = np.sort(row)
            c_use = 1.0 / x.size
            a_use = (np.arange(x.size, dtype=np.float64) + 0.5) * c_use
        ind = (yi < x).astype(np.float64)
        out[i] = 2.0 * c_use * float(np.sum((ind - a_use) * (x - yi)))
    return out


def dss_sample(y: np.ndarray | Sequence[float], dat: np.ndarray) -> np.ndarray:
    """Exact Dawid-Sebastiani score matching `scoringRules::dss_sample` (population variance)."""
    y_arr = np.asarray(y, dtype=np.float64)
    mat = np.asarray(dat, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n = mat.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        yi = float(y_arr[i])
        row = mat[i]
        row = row[np.isfinite(row)]
        if not math.isfinite(yi) or row.size == 0:
            continue
        m = float(np.mean(row))
        v = float(np.mean((row - m) ** 2))
        if v <= 0.0 or not math.isfinite(v):
            continue
        out[i] = ((yi - m) ** 2) / v + math.log(v)
    return out


def _bw_nrd(x: np.ndarray) -> float:
    """Exact R `stats::bw.nrd` bandwidth rule."""
    n = x.size
    if n < 2:
        return math.nan
    q25, q75 = r_quantile(x, [0.25, 0.75], qtype=7)
    h = float(q75 - q25) / 1.34
    sd = float(np.std(x, ddof=1))
    scale = min(sd, h)
    if scale <= 0.0:
        scale = max(sd, h)
    return 1.06 * scale * (n ** (-0.2))


def logs_sample(y: np.ndarray | Sequence[float], dat: np.ndarray) -> np.ndarray:
    """Exact Gaussian-KDE logarithmic score matching `scoringRules::logs_sample` (`bw.nrd`)."""
    y_arr = np.asarray(y, dtype=np.float64)
    mat = np.asarray(dat, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n = mat.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        yi = float(y_arr[i])
        row = mat[i]
        row = row[np.isfinite(row)]
        if not math.isfinite(yi) or row.size < 2:
            continue
        bw = _bw_nrd(row)
        if not math.isfinite(bw) or bw <= 0.0:
            continue
        z = (yi - row) / bw
        log_k = -0.5 * (z * z)
        lse = float(sp_special.logsumexp(log_k))
        out[i] = math.log(row.size) + math.log(bw) + 0.5 * _LOG_2PI - lse
    return out


def crps_norm(
    y: np.ndarray | Sequence[float],
    mean: np.ndarray | Sequence[float],
    sd: np.ndarray | Sequence[float] | float,
) -> np.ndarray:
    """Exact Gaussian CRPS matching `scoringRules::crps_norm`."""
    y_arr = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    s = np.broadcast_to(np.asarray(sd, dtype=np.float64), y_arr.shape).copy()
    d = y_arr - mu
    out = np.full(y_arr.shape, np.nan, dtype=np.float64)
    for i in range(y_arr.size):
        di = float(d.flat[i])
        si = float(s.flat[i])
        if not (math.isfinite(di) and math.isfinite(si)) or si < 0.0:
            continue
        if si == 0.0:
            out.flat[i] = abs(di)
        else:
            z = di / si
            phi_cdf = float(sp_special.ndtr(z))
            out.flat[i] = di * (2.0 * phi_cdf - 1.0) + si * (_SQRT_2 * math.exp(-0.5 * z * z) - 1.0) / _SQRT_PI
    return out


def dss_norm(
    y: np.ndarray | Sequence[float],
    mean: np.ndarray | Sequence[float],
    sd: np.ndarray | Sequence[float] | float,
) -> np.ndarray:
    """Exact Gaussian Dawid-Sebastiani score matching `scoringRules::dss_norm`."""
    y_arr = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    s = np.broadcast_to(np.asarray(sd, dtype=np.float64), y_arr.shape).astype(np.float64)
    valid = np.isfinite(y_arr) & np.isfinite(mu) & np.isfinite(s) & (s > 0.0)
    out = np.full(y_arr.shape, np.nan, dtype=np.float64)
    out[valid] = ((y_arr[valid] - mu[valid]) / s[valid]) ** 2 + 2.0 * np.log(s[valid])
    return out


def logs_norm(
    y: np.ndarray | Sequence[float],
    mean: np.ndarray | Sequence[float],
    sd: np.ndarray | Sequence[float] | float,
) -> np.ndarray:
    """Exact Gaussian negative log-likelihood matching `scoringRules::logs_norm`."""
    y_arr = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    s = np.broadcast_to(np.asarray(sd, dtype=np.float64), y_arr.shape).astype(np.float64)
    valid = np.isfinite(y_arr) & np.isfinite(mu) & np.isfinite(s) & (s > 0.0)
    out = np.full(y_arr.shape, np.nan, dtype=np.float64)
    out[valid] = 0.5 * _LOG_2PI + np.log(s[valid]) + 0.5 * (((y_arr[valid] - mu[valid]) / s[valid]) ** 2)
    return out


# ── Exact `scoringutils 1.2.2` Bias, PIT & Coverage ──────────────────────────


def bias_sample(true_values: np.ndarray | Sequence[float], predictions: np.ndarray) -> np.ndarray:
    """Exact port of `scoringutils::bias_sample`."""
    y_arr = np.asarray(true_values, dtype=np.float64)
    mat = np.asarray(predictions, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n_pred = mat.shape[1]
    if n_pred == 0:
        return np.full(y_arr.shape, np.nan, dtype=np.float64)
    p_x = np.sum(mat <= y_arr[:, None], axis=1) / float(n_pred)
    finite_mat = mat[np.isfinite(mat)]
    is_int = finite_mat.size > 0 and bool(np.all(np.isclose(finite_mat, np.rint(finite_mat), atol=1e-12)))
    if not is_int:
        return 1.0 - 2.0 * p_x
    p_xm1 = np.sum(mat <= (y_arr[:, None] - 1.0), axis=1) / float(n_pred)
    return 1.0 - (p_x + p_xm1)


def pit_sample(true_values: np.ndarray | Sequence[float], predictions: np.ndarray) -> np.ndarray:
    """Exact port of `scoringutils::pit_sample` (continuous predictive draws)."""
    y_arr = np.asarray(true_values, dtype=np.float64)
    mat = np.asarray(predictions, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    n_pred = mat.shape[1]
    if n_pred == 0:
        return np.full(y_arr.shape, np.nan, dtype=np.float64)
    return np.sum(mat <= y_arr[:, None], axis=1) / float(n_pred)


def quant_inv(distr: np.ndarray | Sequence[float], value: float) -> float:
    """Exact port of upstream `quantInv`: empirical CDF P(X <= value)."""
    arr = np.asarray(distr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or not math.isfinite(value):
        return math.nan
    if np.all(arr < value):
        return 1.0
    if np.all(arr > value):
        return 0.0
    return float(np.mean(arr <= value))


def score_predictions(
    pred: np.ndarray,
    real: np.ndarray,
    *,
    sd: float | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute all 9 forecast evaluation metrics matching upstream `.scorePred`.

    If `pred` is 2D `(horizon, n_draws)`, evaluates sample-based scoring rules.
    If `pred` is 1D `(horizon,)` with `sd` provided, evaluates exact Gaussian scoring rules.
    """
    y = np.asarray(real, dtype=np.float64)
    n = y.size
    arr = np.asarray(pred, dtype=np.float64)

    out: dict[str, np.ndarray] = {}
    if arr.ndim == 2:
        out["crps"] = crps_sample(y, arr)
        out["dss"] = dss_sample(y, arr)
        out["log"] = logs_sample(y, arr)
        q25 = np.empty(n, dtype=np.float64)
        q75 = np.empty(n, dtype=np.float64)
        for i in range(n):
            row = arr[i]
            row = row[np.isfinite(row)]
            if row.size > 0:
                lo, hi = r_quantile(row, [0.25, 0.75], qtype=7)
                q25[i], q75[i] = float(lo), float(hi)
            else:
                q25[i], q75[i] = math.nan, math.nan
        out["coverage"] = ((q25 < y) & (y < q75)).astype(np.float64)
        out["bias"] = bias_sample(y, arr)
        out["pit"] = pit_sample(y, arr)
        point_pred = np.nanmean(arr, axis=1)
    else:
        point_pred = arr
        assert sd is not None
        s_arr = np.broadcast_to(np.asarray(sd, dtype=np.float64), (n,)).astype(np.float64)
        out["crps"] = crps_norm(y, point_pred, s_arr)
        out["dss"] = dss_norm(y, point_pred, s_arr)
        out["log"] = logs_norm(y, point_pred, s_arr)
        q25 = sp_stats.norm.ppf(0.25, loc=point_pred, scale=np.maximum(s_arr, 1e-12))
        q75 = sp_stats.norm.ppf(0.75, loc=point_pred, scale=np.maximum(s_arr, 1e-12))
        out["coverage"] = ((q25 < y) & (y < q75)).astype(np.float64)
        z = (y - point_pred) / np.maximum(s_arr, 1e-12)
        cdf_vals = sp_special.ndtr(z)
        out["bias"] = 1.0 - 2.0 * cdf_vals
        out["pit"] = cdf_vals

    valid = np.isfinite(y) & np.isfinite(point_pred)
    if int(np.sum(valid)) == 0:
        rmse_v = mae_v = rsq_v = math.nan
    else:
        diff = y[valid] - point_pred[valid]
        rmse_v = float(math.sqrt(float(np.mean(diff * diff))))
        mae_v = float(np.mean(np.abs(diff)))
        if int(np.sum(valid)) >= 2 and float(np.std(y[valid])) > 0.0 and float(np.std(point_pred[valid])) > 0.0:
            r = float(np.corrcoef(point_pred[valid], y[valid])[0, 1])
            rsq_v = r * r if math.isfinite(r) else math.nan
        else:
            rsq_v = math.nan

    out["rmse"] = np.full(n, rmse_v, dtype=np.float64)
    out["mae"] = np.full(n, mae_v, dtype=np.float64)
    out["rsq"] = np.full(n, rsq_v, dtype=np.float64)
    return out


# ── Ensemble Bayesian Model Averaging (`EBMAforecast 1.0.32` parity) ─────────


@dataclass
class EbmaFit:
    model_names: list[str]
    weights: np.ndarray            # (K,)
    variance: float                # sigma^2
    log_lik: float
    iterations: int
    method: Literal["EM", "gibbs"]
    posterior_weights: np.ndarray | None = None   # (n_keep, K) for Gibbs
    posterior_sigma2: np.ndarray | None = None    # (n_keep,) for Gibbs


def fit_ebma_em(
    preds_cal: np.ndarray,
    y_cal: np.ndarray,
    model_names: Sequence[str],
    *,
    tol: float = 0.05,
    max_iter: int = 10_000,
    zero_thresh: float = 1e-4,
    initial_sigma2: float = 1.0,
) -> EbmaFit:
    """Exact port of `EBMAforecast::calibrateEnsemble(..., model='normal', method='EM', useModelParams=FALSE)`.

    Fits Gaussian mixture $y_i \\sim \\sum_{k=1}^K w_k \\mathcal{N}(f_{ik}, \\sigma^2)$ via EM.
    """
    F = np.asarray(preds_cal, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    y = np.asarray(y_cal, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(F), axis=1)
    F = F[valid]
    y = y[valid]
    n, k = F.shape
    names = [str(m) for m in model_names]

    if k == 0 or n == 0:
        return EbmaFit(names, np.ones(k) / max(1, k), 1.0, math.nan, 0, "EM")

    res2 = (y[:, None] - F) ** 2
    if k == 1:
        sig2 = max(1e-12, float(np.mean(res2)))
        ll = float(np.sum(sp_stats.norm.logpdf(y, loc=F[:, 0], scale=math.sqrt(sig2))))
        return EbmaFit(names, np.array([1.0], dtype=np.float64), sig2, ll, 1, "EM")

    W = np.full(k, 1.0 / k, dtype=np.float64)
    sig2 = max(1e-8, float(initial_sigma2))
    prev_ll = -math.inf
    ll = -math.inf
    it = 0

    for it in range(1, max_iter + 1):
        if (it & 127) == 0:
            jasp.check_cancelled()
        # Log component densities: log w_k + log N(y_i | F_ik, sig2)
        log_w = np.where(W > 0.0, np.log(np.maximum(W, 1e-300)), -math.inf)
        log_comp = log_w[None, :] - 0.5 * (_LOG_2PI + math.log(sig2)) - 0.5 * res2 / sig2
        log_mix = sp_special.logsumexp(log_comp, axis=1)
        ll = float(np.sum(log_mix))

        # E-step responsibilities
        z = np.exp(log_comp - log_mix[:, None])

        # M-step updates (matching EBMAforecast:::emNorm)
        W_new = np.mean(z, axis=0)
        W_new[W_new < zero_thresh] = 0.0
        w_sum = float(np.sum(W_new))
        if w_sum > 0.0:
            W_new /= w_sum
        else:
            W_new = np.full(k, 1.0 / k, dtype=np.float64)

        sig2_new = max(1e-12, float(np.sum(z * res2)) / float(n))

        W = W_new
        sig2 = sig2_new
        if it > 1 and abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return EbmaFit(names, W, sig2, ll, it, "EM")


def fit_ebma_gibbs(
    preds_cal: np.ndarray,
    y_cal: np.ndarray,
    model_names: Sequence[str],
    *,
    iterations: int = 8000,
    burn: int = 3000,
    thin: int = 5,
    prior_alpha: np.ndarray | None = None,
    seed: int = 42,
) -> EbmaFit:
    """Dirichlet-Categorical-InvGamma Gibbs sampler matching `EBMAforecast::calibrateEnsemble(..., method='gibbs')`.

    Hierarchical model:
      - $w \\sim \\mathrm{Dirichlet}(\\alpha_1, \\dots, \\alpha_K)$ (default $\\alpha_k = 1$)
      - $z_i \\mid w, \\sigma^2 \\sim \\mathrm{Cat}(\\propto w_k \\mathcal{N}(y_i \\mid f_{ik}, \\sigma^2))$
      - $\\sigma^2 \\mid z, y \\sim \\mathrm{InvGamma}(n/2, \\tfrac{1}{2}\\sum_i (y_i - f_{i, z_i})^2)$
    """
    F = np.asarray(preds_cal, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    y = np.asarray(y_cal, dtype=np.float64)
    valid = np.isfinite(y) & np.all(np.isfinite(F), axis=1)
    F = F[valid]
    y = y[valid]
    n, k = F.shape
    names = [str(m) for m in model_names]

    if k == 0 or n == 0:
        return EbmaFit(names, np.ones(k) / max(1, k), 1.0, math.nan, 0, "gibbs")

    res2 = (y[:, None] - F) ** 2
    if k == 1:
        sig2 = max(1e-12, float(np.mean(res2)))
        ll = float(np.sum(sp_stats.norm.logpdf(y, loc=F[:, 0], scale=math.sqrt(sig2))))
        return EbmaFit(names, np.array([1.0], dtype=np.float64), sig2, ll, 1, "gibbs")

    alpha = np.ones(k, dtype=np.float64) if prior_alpha is None else np.asarray(prior_alpha, dtype=np.float64)
    rng = np.random.default_rng(int(seed) * 1009 + 7)
    W = np.full(k, 1.0 / k, dtype=np.float64)
    sig2 = max(1e-6, float(np.mean(res2)))

    keep_w: list[np.ndarray] = []
    keep_s2: list[float] = []
    row_idx = np.arange(n)

    shape = max(0.5, 0.5 * n)
    for it in range(iterations):
        if (it & 255) == 0:
            jasp.check_cancelled()
        # Sample component assignments z_i
        log_w = np.log(np.maximum(W, 1e-300))
        log_p = log_w[None, :] - 0.5 * res2 / sig2
        log_p -= sp_special.logsumexp(log_p, axis=1, keepdims=True)
        probs = np.exp(log_p)
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        u = rng.random((n, 1))
        z = np.argmax(u <= cdf, axis=1)

        # Sample weights W | z ~ Dirichlet(alpha + counts)
        counts = np.bincount(z, minlength=k).astype(np.float64)
        W = rng.dirichlet(alpha + counts)

        # Sample variance sigma^2 | z, y ~ InvGamma(n/2, 0.5 * SS)
        ss = float(np.sum(res2[row_idx, z]))
        rate = max(1e-10, 0.5 * ss)
        tau = float(rng.gamma(shape, 1.0 / rate))
        sig2 = max(1e-12, 1.0 / max(tau, 1e-300))

        if it >= burn and ((it - burn) % max(1, thin) == 0):
            keep_w.append(W.copy())
            keep_s2.append(sig2)

    w_mat = np.asarray(keep_w, dtype=np.float64)
    s2_vec = np.asarray(keep_s2, dtype=np.float64)
    w_mean = np.mean(w_mat, axis=0)
    w_mean /= float(np.sum(w_mean))
    s2_mean = float(np.mean(s2_vec))

    log_comp = np.log(np.maximum(w_mean, 1e-300))[None, :] - 0.5 * (_LOG_2PI + math.log(s2_mean)) - 0.5 * res2 / s2_mean
    ll = float(np.sum(sp_special.logsumexp(log_comp, axis=1)))

    return EbmaFit(
        model_names=names,
        weights=w_mean,
        variance=s2_mean,
        log_lik=ll,
        iterations=iterations,
        method="gibbs",
        posterior_weights=w_mat,
        posterior_sigma2=s2_vec,
    )


def ebma_predict(fit: EbmaFit, preds_new: np.ndarray) -> np.ndarray:
    """Compute weighted ensemble point forecast `F_new @ W` matching `EBMAforecast::EBMApredict`."""
    F = np.asarray(preds_new, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    w = fit.weights
    valid = np.isfinite(F)
    num = np.sum(np.where(valid, F * w[None, :], 0.0), axis=1)
    den = np.sum(np.where(valid, w[None, :], 0.0), axis=1)
    return np.where(den > 0.0, num / den, np.nan)


def ebma_sample_draws(
    fit: EbmaFit,
    preds_new: np.ndarray,
    *,
    n_draws: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """Sample predictive mixture draws of shape `(horizon, n_draws)` from the calibrated normal eBMA."""
    F = np.asarray(preds_new, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
    h, k = F.shape
    rng = np.random.default_rng(int(seed) * 4099 + 13)
    w = np.maximum(fit.weights, 0.0)
    w = w / float(np.sum(w)) if float(np.sum(w)) > 0.0 else np.full(k, 1.0 / k)
    sd = math.sqrt(max(1e-12, fit.variance))

    comp_idx = rng.choice(k, size=(h, n_draws), p=w)
    row_idx = np.arange(h)[:, None]
    means = F[row_idx, comp_idx]
    return means + rng.normal(0.0, sd, size=(h, n_draws))
