# engine/smart_metrics_engine.py

from __future__ import annotations

from typing import (
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Type,
    Union,
)

import pandas as pd

from .base_metric import BaseMetric, MetricResult

# Import concrete metric classes
from .metrics.active_user_ratio import ActiveUserRatioMetric
from .metrics.response_length import ResponseLengthMetric
from .metrics.qa_similarity import QASimilarityMetric
from .metrics.error_rate import ErrorRateMetric
from .metrics.fallback_rate import FallbackRateMetric
from .metrics.repeat_query_rate import RepeatQueryRateMetric
from .metrics.session_length import SessionLengthMetric


# -------------------------------------------------------------------
# Default registry: metric_name -> MetricClass
# -------------------------------------------------------------------

DEFAULT_METRIC_REGISTRY: Dict[str, Type[BaseMetric]] = {
    ActiveUserRatioMetric.name(): ActiveUserRatioMetric,
    ResponseLengthMetric.name(): ResponseLengthMetric,
    QASimilarityMetric.name(): QASimilarityMetric,
    ErrorRateMetric.name(): ErrorRateMetric,
    FallbackRateMetric.name(): FallbackRateMetric,
    RepeatQueryRateMetric.name(): RepeatQueryRateMetric,
    SessionLengthMetric.name(): SessionLengthMetric,
}


class SmartMetricsEngine:
    """
    Orchestrator for running SmartPAL metrics on a pandas DataFrame.

    Responsibilities:
      - Maintain a registry of metric_name -> MetricClass.
      - Instantiate metrics with optional per-metric config.
      - Run one, some, or all metrics on a given DataFrame.
      - Return results as MetricResult objects or as a tidy DataFrame.

    This class is intentionally agnostic:
      - It does NOT know about SQL, files, Airflow, or dashboards.
      - It only operates on in-memory DataFrames.
    """

    def __init__(
        self,
        metric_registry: Optional[Mapping[str, Type[BaseMetric]]] = None,
    ) -> None:
        """
        Args:
            metric_registry:
                Optional override mapping of metric_name -> MetricClass.
                If not provided, uses DEFAULT_METRIC_REGISTRY.
        """
        self._registry: Dict[str, Type[BaseMetric]] = (
            dict(metric_registry) if metric_registry is not None else dict(DEFAULT_METRIC_REGISTRY)
        )

    # --------------------------------------------------------------
    # Introspection helpers
    # --------------------------------------------------------------

    def list_metric_names(self) -> List[str]:
        """Return all registered metric names (sorted for stability)."""
        return sorted(self._registry.keys())

    def describe_metrics(self) -> pd.DataFrame:
        """
        Return a small DataFrame describing available metrics:
        - metric_name
        - class_name
        - description
        """
        records = []
        for name, cls in self._registry.items():
            records.append(
                {
                    "metric_name": name,
                    "class_name": cls.__name__,
                    "description": getattr(cls, "description", ""),
                }
            )
        return pd.DataFrame(records)

    # --------------------------------------------------------------
    # Internal helpers
    # --------------------------------------------------------------

    def _get_metric_class(self, metric_name: str) -> Type[BaseMetric]:
        """
        Fetch the metric class for a given metric_name.

        Raises KeyError if not found.
        """
        try:
            return self._registry[metric_name]
        except KeyError:
            available = ", ".join(sorted(self._registry.keys()))
            raise KeyError(
                f"Unknown metric '{metric_name}'. Available metrics: {available}"
            ) from None

    def _create_metric_instance(
        self,
        metric_name: str,
        config: Optional[Mapping[str, object]] = None,
    ) -> BaseMetric:
        """
        Instantiate a metric by name with an optional config mapping.
        """
        cls = self._get_metric_class(metric_name)
        return cls(config=config)

    # --------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------

    def run_metric(
        self,
        df: pd.DataFrame,
        metric_name: str,
        config: Optional[Mapping[str, object]] = None,
    ) -> MetricResult:
        """
        Run a single metric on the given DataFrame.

        Args:
            df: Input data (already filtered to the desired time window).
            metric_name: Name as registered in the registry
                         (e.g. 'error_rate_pct', 'qa_similarity_avg').
            config: Optional per-metric config (thresholds, column names, etc.).

        Returns:
            MetricResult
        """
        metric = self._create_metric_instance(metric_name, config=config)
        return metric(df)

    def run_metrics(
        self,
        df: pd.DataFrame,
        metric_names: Optional[Sequence[str]] = None,
        config_by_metric: Optional[Mapping[str, Mapping[str, object]]] = None,
        as_dataframe: bool = True,
    ) -> Union[pd.DataFrame, List[MetricResult]]:
        """
        Run one or more metrics on the given DataFrame.

        Args:
            df:
                Input data (already filtered to the desired time window).
            metric_names:
                Sequence of metric names to run. If None, run all registered metrics.
            config_by_metric:
                Optional mapping from metric_name -> config dict for that metric.
                Any metric not present in this mapping gets no extra config.
            as_dataframe:
                If True, return a pandas DataFrame where each row is a metric
                (using MetricResult.to_dict()). If False, return a list of
                MetricResult instances.

        Returns:
            pd.DataFrame or List[MetricResult]
        """
        if metric_names is None:
            names = self.list_metric_names()
        else:
            names = list(metric_names)

        config_by_metric = config_by_metric or {}

        results: List[MetricResult] = []
        for name in names:
            cfg = config_by_metric.get(name)
            metric = self._create_metric_instance(name, config=cfg)
            result = metric(df)
            results.append(result)

        if not as_dataframe:
            return results

        records = [r.to_dict() for r in results]
        return pd.DataFrame(records)


# -------------------------------------------------------------------
# Convenience top-level helpers
# -------------------------------------------------------------------

def compute_all_metrics(
    df: pd.DataFrame,
    config_by_metric: Optional[Mapping[str, Mapping[str, object]]] = None,
) -> pd.DataFrame:
    """
    Convenience function for the common case:
      - Instantiate a default engine.
      - Run all registered metrics.
      - Return a DataFrame of results.

    Args:
        df: Input data (already filtered to the desired period, e.g. one week).
        config_by_metric: Optional mapping from metric_name -> config dict.

    Returns:
        pd.DataFrame with one row per metric.
    """
    engine = SmartMetricsEngine()
    return engine.run_metrics(
        df,
        metric_names=None,  # all metrics
        config_by_metric=config_by_metric,
        as_dataframe=True,
    )
