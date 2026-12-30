"""Standalone NEO JASP Python Predictive Analytics module (`jaspPredictiveAnalyticsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .predictive_analytics import (
    PredictiveAnalyticsOptions,
    predictive_analytics,
)

_UI_DIR = Path(str(files("jasp_predictive_analytics") / "jaspPredictiveAnalyticsNeo"))

MODULE = jasp.JaspModule(
    name="jaspPredictiveAnalyticsNeo",
    version="0.1.0",
    analyses={
        "predictiveAnalytics": predictive_analytics,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "PredictiveAnalyticsOptions",
    "predictive_analytics",
]
