"""Thin compatibility facade delegating Prophet MAP & posterior predictive draws to `jasp_stats.prophet`."""

from __future__ import annotations

from jasp_stats.prophet import (
    ProphetModel,
    RegressorSpec,
    SeasonalitySpec,
    fit_prophet_map,
    fourier_series,
    predict_prophet_samples,
)

ProphetMapFit = ProphetModel

__all__ = [
    "ProphetMapFit",
    "ProphetModel",
    "RegressorSpec",
    "SeasonalitySpec",
    "fit_prophet_map",
    "fourier_series",
    "predict_prophet_samples",
]
