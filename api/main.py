from __future__ import annotations

import json
import os
import sys
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates

# -------------------------
# Path + imports setup
# -------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))   # .../smartpal_metric_engine/smartpal_metrics/api
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)                # .../smartpal_metric_engine/smartpal_metrics

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.smart_metrics_engine import SmartMetricsEngine  # now importable

# Default Excel path (same as your script)
DEFAULT_EXCEL_PATH = os.path.join(PROJECT_ROOT, "SmartPal_Chat_Old.xlsx")

# FastAPI app
app = FastAPI()

# Templates directory (api/templates)
templates = Jinja2Templates(directory=os.path.join(CURRENT_DIR, "templates"))


# -------------------------
# Metric engine helpers
# -------------------------

def load_weekly_dataframe(excel_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load a weekly SmartPAL chat export from an Excel file.

    NOTE: In this sheet, the second row contains the column names,
    so we use header=1 (0-based index).
    """
    if excel_path is None:
        excel_path = DEFAULT_EXCEL_PATH

    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Excel file not found: {excel_path}")

    df = pd.read_excel(excel_path, header=1)
    return df


def build_default_metric_config() -> dict:
    """
    Central place to define column mappings / thresholds for all metrics.

    Adjust this if your sheet uses different column names.
    """
    return {
        # Active user ratio: user + timestamp
        "active_user_ratio_pct": {
            "user_col": "user_id",
            "time_col": "asked_at",
        },

        # Session length: user + timestamp + question text
        "session_length_avg_turns": {
            "user_col": "user_id",
            "time_col": "asked_at",
            "question_col": "question",
            "gap_minutes": 10,
        },

        # QA similarity: question + bot reply
        "qa_similarity_avg": {
            "q_col": "question",
            "a_col": "bot_reply",
        },

        # Semantic repeat query rate: per-user questions
        "repeat_query_rate_pct": {
            "user_col": "user_id",
            "question_col": "question",
            "threshold": 0.90,
        },

        # Response length, error rate, fallback rate: bot reply column
        "response_length_avg_words": {
            "text_col": "bot_reply",
        },
        "error_rate_pct": {
            "text_col": "bot_reply",
        },
        "fallback_rate_pct": {
            "text_col": "bot_reply",
        },
    }


def _round_float_columns(df: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """
    Round float columns so the output looks clean.
    """
    if df.empty:
        return df

    df = df.copy()
    float_cols = df.select_dtypes(include="float").columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].round(decimals)
    return df


def df_to_json_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Convert a metrics DataFrame to a list of dicts, dropping:
      - NaN / empty-string values
      - non-scalar values (lists, dicts, ndarrays, etc.)

    So each metric JSON only contains the fields it actually produced
    and only for scalar fields.
    """
    records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        record: Dict[str, Any] = {}

        for col, val in row.items():
            # Skip non-scalar stuff like arrays, lists, dicts (embeddings, etc.)
            if isinstance(val, (list, tuple, dict, set)):
                continue
            if isinstance(val, np.ndarray):
                continue

            # Now we only have scalar-like things: numbers, strings, timestamps...
            # Drop true "missing" values
            if pd.isna(val):
                continue
            if isinstance(val, str) and val.strip() == "":
                continue

            record[col] = val

        records.append(record)

    return records


def compute_all_metrics(excel_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Full pipeline:
    - Load Excel
    - Run all registered metrics
    - Round floats
    - Convert to JSON-friendly list[dict]
    """
    df = load_weekly_dataframe(excel_path)
    engine = SmartMetricsEngine()
    metric_config = build_default_metric_config()

    all_results = engine.run_metrics(
        df,
        metric_names=None,              # all metrics
        config_by_metric=metric_config, # per-metric config
        as_dataframe=True,
    )
    all_results = _round_float_columns(all_results)
    all_json = df_to_json_records(all_results)
    return all_json


def compute_subset_metrics(excel_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Optional: subset of reliability / QA metrics.
    """
    df = load_weekly_dataframe(excel_path)
    engine = SmartMetricsEngine()
    metric_config = build_default_metric_config()

    subset_names = [
        "error_rate_pct",
        "fallback_rate_pct",
        "qa_similarity_avg",
    ]

    subset_results = engine.run_metrics(
        df,
        metric_names=subset_names,
        config_by_metric=metric_config,
        as_dataframe=True,
    )
    subset_results = _round_float_columns(subset_results)
    subset_json = df_to_json_records(subset_results)
    return subset_json


# -------------------------
# FastAPI endpoints
# -------------------------

@app.get("/metrics")
def get_metrics():
    """
    Compute metrics from the Excel file and return as JSON.
    This runs the engine on each call (simple + always fresh).
    """
    data = compute_all_metrics()
    return JSONResponse(content=data)


@app.get("/metrics/subset")
def get_metrics_subset():
    """
    Optional endpoint: only reliability / QA metrics.
    Not used by the dashboard yet, but handy for debugging.
    """
    data = compute_subset_metrics()
    return JSONResponse(content=data)


@app.get("/dashboard")
def dashboard(request: Request):
    """
    Render the HTML dashboard.
    """
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.get("/")
def root(request: Request):
    """
    Redirect root to the dashboard for convenience.
    """
    return templates.TemplateResponse("dashboard.html", {"request": request})
