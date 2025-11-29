# engine/base_metric.py

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd


@dataclass(frozen=True)
class MetricResult:
    """
    Canonical output for any metric.

    `value` can be a float, int, dict, or even a small DataFrame summary,
    as long as the engine and dashboard know how to handle it.
    """
    name: str
    value: Any
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convenience method for turning results into a flat dict, useful for
        logging, JSON, or building a metrics DataFrame.
        """
        out = {"metric_name": self.name, "value": self.value}
        if self.metadata:
            out.update(self.metadata)
        return out


class BaseMetric(ABC):
    """
    Abstract base class that all metrics must inherit from.

    Contract:
      - Implement `calculate(self, df: pd.DataFrame) -> MetricResult`
      - Declare `metric_name`, `description`, and `required_columns`
    """

    # Short ID used by the engine and dashboards
    metric_name: str = ""

    # One-line human-readable explanation
    description: str = ""

    # Columns this metric expects in the input DataFrame
    required_columns: List[str] = []

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config allows per-metric tuning (thresholds, min session length, etc.)
        without changing the engine.
        """
        self.config: Dict[str, Any] = dict(config) if config is not None else {}

    # ---------- Class-level metadata helpers ----------

    @classmethod
    def name(cls) -> str:
        """
        Canonical name for this metric.
        Defaults to `metric_name` if set, otherwise the class name.
        """
        return cls.metric_name or cls.__name__

    @classmethod
    def requires(cls) -> List[str]:
        """
        Columns required in the input DataFrame for this metric to work.
        """
        return list(cls.required_columns)

    # ---------- Common utilities for all metrics ----------

    def validate_input(self, df: pd.DataFrame) -> None:
        """
        Validates that the input DataFrame has all required columns.
        Raises a clear error if something is missing.
        """
        missing = [col for col in self.requires() if col not in df.columns]
        if missing:
            raise ValueError(
                f"Metric '{self.name()}' is missing required columns: {missing}. "
                f"Available columns: {list(df.columns)}"
            )

    def __call__(self, df: pd.DataFrame) -> MetricResult:
        """
        Allow metric instances to be used like functions: metric(df).
        This just forwards to `calculate`.
        """
        return self.calculate(df)

    # ---------- Core contract ----------

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> MetricResult:
        """
        Compute the metric on the given DataFrame.

        Implementations should:
          - Assume `df` is already filtered to the correct time window (e.g. one week)
          - Call `self.validate_input(df)` before relying on required columns
          - Return a `MetricResult` with:
              - name: self.name()
              - value: the main scalar/summary
              - metadata: any extra fields (counts, denominators, debug info)
        """
        raise NotImplementedError
