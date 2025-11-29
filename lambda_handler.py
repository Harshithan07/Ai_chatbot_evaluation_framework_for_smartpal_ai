# lambda_handler.py

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from engine.data_sources.csv_source import CSVCourseWeekDataSource
from engine.service import run_metrics_for_course_week
from engine.base_metric import MetricResult


def _metric_result_to_dict(res: MetricResult) -> Dict[str, Any]:
    """
    Convert MetricResult into a plain dict for JSON serialization.
    """
    return {
        "name": res.name,
        "value": res.value,
        "metadata": res.metadata,
    }


def _extract_course_and_week(event: Dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """
    Try to pull course_id and week_id from different shapes of Lambda events.

    Supports:
      1) Direct invocation / Step Function:
         { "course_id": "...", "week_id": "..." }

      2) API Gateway (REST / HTTP API) path parameters:
         { "pathParameters": { "course_id": "...", "week_id": "..." } }

      3) API Gateway query string:
         { "queryStringParameters": { "course_id": "...", "week_id": "..." } }
    """
    course_id = None
    week_id = None

    # Case 1: direct event
    if isinstance(event, dict):
        if "course_id" in event and "week_id" in event:
            course_id = event.get("course_id")
            week_id = event.get("week_id")

    # Case 2: pathParameters (API Gateway)
    if (course_id is None or week_id is None) and "pathParameters" in event:
        path_params = event.get("pathParameters") or {}
        if isinstance(path_params, dict):
            course_id = course_id or path_params.get("course_id")
            week_id = week_id or path_params.get("week_id")

    # Case 3: queryStringParameters (API Gateway)
    if (course_id is None or week_id is None) and "queryStringParameters" in event:
        qs_params = event.get("queryStringParameters") or {}
        if isinstance(qs_params, dict):
            course_id = course_id or qs_params.get("course_id")
            week_id = week_id or qs_params.get("week_id")

    return course_id, week_id


def handler(event, context):
    """
    AWS Lambda entrypoint.

    This is intentionally flexible about the event shape.

    Expected to find course_id + week_id in one of:
      - event["course_id"], event["week_id"]
      - event["pathParameters"]["course_id"], ["week_id"]
      - event["queryStringParameters"]["course_id"], ["week_id"]
    """
    # 1) Extract identifiers
    course_id, week_id = _extract_course_and_week(event)

    if not course_id or not week_id:
        body = {
            "error": "Missing course_id or week_id",
            "received_event_keys": list(event.keys()) if isinstance(event, dict) else str(type(event)),
        }
        return {
            "statusCode": 400,
            "body": json.dumps(body),
            "headers": {"Content-Type": "application/json"},
        }

    # 2) Build data source – currently file-based; swap for S3/DB later
    source = CSVCourseWeekDataSource(root_dir="data")

    try:
        results = run_metrics_for_course_week(
            course_id=course_id,
            week_id=week_id,
            data_source=source,
            metric_configs=None,  # plug in configs later if needed
        )
    except FileNotFoundError as e:
        body = {
            "error": "Data not found for given course_id/week_id",
            "details": str(e),
            "course_id": course_id,
            "week_id": week_id,
        }
        return {
            "statusCode": 404,
            "body": json.dumps(body),
            "headers": {"Content-Type": "application/json"},
        }
    except Exception as e:
        # Failsafe: don't leak full trace in prod, just message
        body = {
            "error": "Internal error while computing metrics",
            "details": str(e),
        }
        return {
            "statusCode": 500,
            "body": json.dumps(body),
            "headers": {"Content-Type": "application/json"},
        }

    # 3) Convert MetricResult objects to simple JSON
    metrics_out: Dict[str, Any] = {
        name: _metric_result_to_dict(res) for name, res in results.items()
    }

    body = {
        "course_id": course_id,
        "week_id": week_id,
        "metrics": metrics_out,
    }

    return {
        "statusCode": 200,
        "body": json.dumps(body),
        "headers": {"Content-Type": "application/json"},
    }
