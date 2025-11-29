

# engine/examples/run_weekly_metrics.py

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from engine.data_sources.csv_source import CSVCourseWeekDataSource
from engine.service import run_metrics_for_course_week
from engine.base_metric import MetricResult


def _metric_result_to_dict(res: MetricResult) -> Dict[str, Any]:
    """
    Convert MetricResult into a plain dict that is JSON serializable.
    """
    return {
        "name": res.name,
        "value": res.value,
        "metadata": res.metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SmartPAL weekly metrics for a given (course_id, week_id)."
    )
    parser.add_argument(
        "--course-id",
        required=True,
        help="Logical course identifier (e.g., 'COURSE123').",
    )
    parser.add_argument(
        "--week-id",
        required=True,
        help="Logical week identifier (e.g., '2025-W03').",
    )
    parser.add_argument(
        "--root-dir",
        default="data",
        help="Root directory where course/week files live (default: ./data).",
    )
    parser.add_argument(
        "--file-template",
        default="{course_id}/{week_id}.csv",
        help=(
            "Relative file pattern under root_dir. Must contain {course_id} and {week_id}. "
            "Can point to .csv or .xlsx (e.g. '{course_id}/{week_id}.xlsx'). "
            "Default: '{course_id}/{week_id}.csv'"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write metrics JSON (default: ./outputs).",
    )

    args = parser.parse_args()

    # Prepare data source for this run
    source = CSVCourseWeekDataSource(
        root_dir=args.root_dir,
        file_template=args.file_template,
    )

    # Run all metrics for this course/week
    results = run_metrics_for_course_week(
        course_id=args.course_id,
        week_id=args.week_id,
        data_source=source,
        metric_configs=None,  # or pass per-metric configs later
    )

    # Convert to plain dict for JSON
    results_dict: Dict[str, Any] = {
        name: _metric_result_to_dict(res) for name, res in results.items()
    }

    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Output file name: metrics_{course_id}_{week_id}.json
    safe_course = args.course_id.replace("/", "_")
    safe_week = args.week_id.replace("/", "_")
    out_path = output_dir / f"metrics_{safe_course}_{safe_week}.json"

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"Metrics written to: {out_path}")


if __name__ == "__main__":
    main()
