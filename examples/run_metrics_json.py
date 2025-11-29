# from __future__ import annotations

# import os
# import sys
# import json
# from typing import Optional, List, Dict, Any

# import numpy as np
# import pandas as pd

# # --- Make project root importable when running as a script ---

# CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.dirname(CURRENT_DIR)  # .../smartpal_metric_engine/smartpal_metrics
# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from engine.smart_metrics_engine import SmartMetricsEngine  # now works as a top-level import


# def load_weekly_dataframe(excel_path: str) -> pd.DataFrame:
#     """
#     Load a weekly SmartPAL chat export from an Excel file.

#     NOTE: In this sheet, the second row contains the column names,
#     so we use header=1 (0-based index).
#     """
#     if not os.path.exists(excel_path):
#         raise FileNotFoundError(f"Excel file not found: {excel_path}")

#     df = pd.read_excel(excel_path, header=1)
#     return df


# def build_default_metric_config() -> dict:
#     """
#     Central place to define column mappings / thresholds for all metrics.

#     Adjust this if your sheet uses different column names.
#     """
#     return {
#         # Active user ratio: user + timestamp
#         "active_user_ratio_pct": {
#             "user_col": "user_id",
#             "time_col": "asked_at",
#         },

#         # Session length: user + timestamp + question text
#         "session_length_avg_turns": {
#             "user_col": "user_id",
#             "time_col": "asked_at",
#             "question_col": "question",
#             "gap_minutes": 10,
#         },

#         # QA similarity: question + bot reply
#         "qa_similarity_avg": {
#             "q_col": "question",
#             "a_col": "bot_reply",
#         },

#         # Semantic repeat query rate: per-user questions
#         "repeat_query_rate_pct": {
#             "user_col": "user_id",
#             "question_col": "question",
#             "threshold": 0.90,
#         },

#         # Response length, error rate, fallback rate: bot reply column
#         "response_length_avg_words": {
#             "text_col": "bot_reply",
#         },
#         "error_rate_pct": {
#             "text_col": "bot_reply",
#         },
#         "fallback_rate_pct": {
#             "text_col": "bot_reply",
#         },
#     }


# def _round_float_columns(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
#     """
#     Round float columns so the output looks clean.
#     """
#     if df.empty:
#         return df

#     df = df.copy()
#     float_cols = df.select_dtypes(include="float").columns
#     if len(float_cols) > 0:
#         df[float_cols] = df[float_cols].round(decimals)
#     return df


# def df_to_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
#     """
#     Convert a metrics DataFrame to a list of dicts, dropping:
#       - NaN / empty-string values
#       - non-scalar values (lists, dicts, ndarrays, etc.)

#     So each metric JSON only contains the fields it actually produced
#     and only for scalar fields.
#     """
#     records: List[Dict[str, Any]] = []

#     for _, row in df.iterrows():
#         record: Dict[str, Any] = {}

#         for col, val in row.items():
#             # Skip non-scalar stuff like arrays, lists, dicts (embeddings, etc.)
#             if isinstance(val, (list, tuple, dict, set)):
#                 continue
#             if isinstance(val, np.ndarray):
#                 continue

#             # Now we only have scalar-like things: numbers, strings, timestamps...
#             # Drop true "missing" values
#             if pd.isna(val):
#                 continue
#             if isinstance(val, str) and val.strip() == "":
#                 continue

#             record[col] = val

#         records.append(record)

#     return records


# def main(excel_path: Optional[str] = None) -> None:
#     # If no path given, assume SmartPal_Chat_New.xlsx inside this package (smartpal_metrics)
#     if excel_path is None:
#         excel_path = os.path.join(PROJECT_ROOT, "SmartPal_Chat_New.xlsx")

#     print(f"Using Excel file: {excel_path}")

#     df = load_weekly_dataframe(excel_path)
#     engine = SmartMetricsEngine()
#     metric_config = build_default_metric_config()

#     # 1) Run all registered metrics
#     all_results = engine.run_metrics(
#         df,
#         metric_names=None,              # all metrics
#         config_by_metric=metric_config, # per-metric config
#         as_dataframe=True,
#     )
#     all_results = _round_float_columns(all_results)

#     all_json = df_to_json_records(all_results)

#     print("\n=== All Metrics (JSON) ===")
#     print(json.dumps(all_json, indent=2, default=str))

#     # 2) Run a focused subset (e.g., reliability / QA signals)
#     subset_names = [
#         "error_rate_pct",
#         "fallback_rate_pct",
#         "qa_similarity_avg",
#     ]

#     subset_results = engine.run_metrics(
#         df,
#         metric_names=subset_names,
#         config_by_metric=metric_config,
#         as_dataframe=True,
#     )
#     subset_results = _round_float_columns(subset_results)

#     subset_json = df_to_json_records(subset_results)

#     print("\n=== Subset (Reliability / QA) - JSON ===")
#     print(json.dumps(subset_json, indent=2, default=str))


# if __name__ == "__main__":
#     # Optional CLI arg:
#     #   python examples/run_weekly_metrics.py path/to/SmartPal_Chat_New.xlsx
#     arg_path = sys.argv[1] if len(sys.argv) > 1 else None
#     main(arg_path)








# engine/examples/run_metrics_json.py

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from engine.base_metric import MetricResult
from engine.data_sources.csv_source import CSVCourseWeekDataSource
from engine.service import run_metrics_for_course_week


def _metric_result_to_dict(res: MetricResult) -> Dict[str, Any]:
    """
    Convert MetricResult into a plain dict that is JSON serializable.
    """
    return {
        "name": res.name(),
        "value": res.value,
        "metadata": res.metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run SmartPAL metrics for a given (course_id, week_id) and output JSON."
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
        "--output",
        default=None,
        help=(
            "Optional path to write metrics JSON. "
            "If not provided, JSON is printed to stdout."
        ),
    )

    args = parser.parse_args()

    # Build the data source (CSV / Excel based for now)
    source = CSVCourseWeekDataSource(
        root_dir=args.root_dir,
        file_template=args.file_template,
    )

    # Run all metrics
    results = run_metrics_for_course_week(
        course_id=args.course_id,
        week_id=args.week_id,
        data_source=source,
        metric_configs=None,  # plug in per-metric configs later if needed
    )

    # Convert to plain dict
    results_dict: Dict[str, Any] = {
        name: _metric_result_to_dict(res) for name, res in results.items()
    }

    json_str = json.dumps(results_dict, indent=2, ensure_ascii=False)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_str, encoding="utf-8")
        print(f"Metrics JSON written to: {out_path}")
    else:
        # Print to stdout
        print(json_str)


if __name__ == "__main__":
    main()
