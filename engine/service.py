# engine/service.py

from __future__ import annotations

from typing import Any, Dict, Mapping

from .base_metric import MetricResult
from .core import run_all_metrics_on_frame
from .data_sources.base import CourseWeekDataSource


def run_metrics_for_course_week(
    course_id: str,
    week_id: str,
    data_source: CourseWeekDataSource,
    metric_configs: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, MetricResult]:
    """
    High-level entrypoint: load data for (course_id, week_id) and
    run all metrics on it.

    This is what your API / Lambda should call.

    Args:
        course_id: Logical course identifier.
        week_id: Logical week identifier (e.g. "2025-W03").
        data_source: Implementation of CourseWeekDataSource that knows
                     how to fetch the raw logs for this course+week.
        metric_configs: Optional per-metric configuration.

    Returns:
        Dict mapping metric_name -> MetricResult.
    """
    df = data_source.load_course_week(course_id, week_id)
    return run_all_metrics_on_frame(df, metric_configs=metric_configs)
