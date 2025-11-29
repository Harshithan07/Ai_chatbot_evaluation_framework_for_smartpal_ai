# engine/__init__.py

"""
Core engine package:
- BaseMetric / MetricResult
- SmartMetricsEngine
- Metric registry + all metric classes
"""

from .base_metric import BaseMetric, MetricResult
from .smart_metrics_engine import (
    SmartMetricsEngine,
    compute_all_metrics,
    DEFAULT_METRIC_REGISTRY,
)
from . import metrics  # expose the metrics subpackage

__all__ = [
    "BaseMetric",
    "MetricResult",
    "SmartMetricsEngine",
    "compute_all_metrics",
    "DEFAULT_METRIC_REGISTRY",
    "metrics",
]
