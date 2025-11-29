# engine/core.py

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Type

import pandas as pd

from .base_metric import BaseMetric, MetricResult

# Import the metrics you actually want to run.
# Commented-out ones are the embedding-heavy ones you said to skip for now.
from .metrics.active_user_ratio import ActiveUserRatioMetric
from .metrics.error_rate import ErrorRateMetric
from .metrics.fallback_rate import FallbackRateMetric
from .metrics.response_length import ResponseLengthMetric
from .metrics.session_length import SessionLengthMetric
# from .metrics.qa_similarity import QASimilarityMetric
# from .metrics.repeat_query_rate import RepeatQueryRateMetric


# Register all metric classes here.
METRIC_CLASSES: List[Type[BaseMetric]] = [
    ActiveUserRatioMetric,
    ErrorRateMetric,
    FallbackRateMetric,
    ResponseLengthMetric,
    SessionLengthMetric,
    # QASimilarityMetric,
    # RepeatQueryRateMetric,
]


def run_all_metrics_on_frame(
    df: pd.DataFrame,
    metric_configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, MetricResult]:
    metric_configs = dict(metric_configs or {})
    results: Dict[str, MetricResult] = {}

    for metric_cls in METRIC_CLASSES:
        metric_name = getattr(metric_cls, "metric_name", metric_cls.__name__)
        cfg: Mapping[str, Any] = metric_configs.get(metric_name, {})

        metric: BaseMetric = metric_cls(config=cfg)
        res: MetricResult = metric.calculate(df)

        # NOTE: MetricResult.name is a STRING ATTRIBUTE, not a method.
        results[res.name] = res

    return results
