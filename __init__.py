# __init__.py  (project root)

"""
Top-level package exports for the SmartPAL metrics engine.
"""

from .engine.base_metric import BaseMetric, MetricResult
from .engine.smart_metrics_engine import (
    SmartMetricsEngine,
    compute_all_metrics,
    DEFAULT_METRIC_REGISTRY,
)

__all__ = [
    "BaseMetric",
    "MetricResult",
    "SmartMetricsEngine",
    "compute_all_metrics",
    "DEFAULT_METRIC_REGISTRY",
]
