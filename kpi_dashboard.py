# from __future__ import annotations

# import os
# import sys
# from typing import List, Dict, Any

# import numpy as np
# import pandas as pd
# import streamlit as st

# # -------------------------
# # Path + imports setup
# # -------------------------

# CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))   # .../smartpal_metric_engine/smartpal_metrics
# PROJECT_ROOT = CURRENT_DIR

# if PROJECT_ROOT not in sys.path:
#     sys.path.insert(0, PROJECT_ROOT)

# from engine.smart_metrics_engine import SmartMetricsEngine  # your engine


# # -------------------------
# # Metric engine helpers
# # -------------------------

# def build_default_metric_config() -> dict:
#     """
#     Central place to define column mappings / thresholds for all metrics.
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

#             # Drop true "missing" values
#             if pd.isna(val):
#                 continue
#             if isinstance(val, str) and val.strip() == "":
#                 continue

#             record[col] = val

#         records.append(record)

#     return records


# @st.cache_data(show_spinner=False)
# def compute_all_metrics_from_df(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Full pipeline:
#     - Run all registered metrics on a DataFrame
#     - Round floats
#     - Return as DataFrame indexed by metric_name
#     """
#     engine = SmartMetricsEngine()
#     metric_config = build_default_metric_config()

#     all_results = engine.run_metrics(
#         df,
#         metric_names=None,              # all metrics
#         config_by_metric=metric_config, # per-metric config
#         as_dataframe=True,
#     )
#     all_results = _round_float_columns(all_results)

#     # Convert to list[dict] then back to DF just to clean non-scalar cols
#     records = df_to_json_records(all_results)
#     df_metrics = pd.DataFrame(records)

#     if "metric_name" in df_metrics.columns:
#         df_metrics.set_index("metric_name", inplace=True)

#     return df_metrics


# # -------------------------
# # Streamlit UI
# # -------------------------

# def main():
#     st.set_page_config(
#         page_title="SmartPAL KPI Dashboard",
#         layout="wide",
#     )

#     st.title("SmartPAL KPI Dashboard")
#     st.caption("Powered by the SmartMetricsEngine")

#     st.markdown("### 1. Upload weekly SmartPAL export")

#     uploaded_file = st.file_uploader(
#         "Upload Excel file (weekly SmartPAL chat export)",
#         type=["xlsx", "xls"]
#     )

#     # Optional: fallback to default file on disk
#     default_excel = os.path.join(PROJECT_ROOT, "SmartPal_Chat_New.xlsx")
#     use_default = False

#     if uploaded_file is None:
#         st.info(f"No file uploaded yet. You can also use the default file: `{default_excel}`.")
#         if os.path.exists(default_excel):
#             if st.button("Use default Excel file"):
#                 use_default = True
#         else:
#             st.stop()
#     else:
#         st.success("File uploaded. Metrics will be computed from this file.")

#     # Load DataFrame
#     if uploaded_file is not None:
#         df_week = pd.read_excel(uploaded_file, header=1)
#     elif use_default:
#         df_week = pd.read_excel(default_excel, header=1)
#     else:
#         st.stop()

#     # Compute metrics
#     df_metrics = compute_all_metrics_from_df(df_week)

#     if df_metrics.empty:
#         st.warning("No metrics computed.")
#         return

#     if "value" not in df_metrics.columns:
#         st.error("Engine output does not contain a 'value' column.")
#         st.dataframe(df_metrics)
#         return

#     # Helper to get metric value safely
#     def mv(name: str, default: float = 0.0) -> float:
#         if name in df_metrics.index:
#             v = df_metrics.loc[name, "value"]
#             try:
#                 return float(v)
#             except Exception:
#                 return default
#         return default

#     st.markdown("### 2. Key Weekly KPIs")

#     col1, col2, col3, col4 = st.columns(4)

#     with col1:
#         st.metric(
#             label="Active User Ratio (%)",
#             value=f"{mv('active_user_ratio_pct', 0):.2f}"
#         )
#     with col2:
#         st.metric(
#             label="Error Rate (%)",
#             value=f"{mv('error_rate_pct', 0):.2f}"
#         )
#     with col3:
#         st.metric(
#             label="Fallback Rate (%)",
#             value=f"{mv('fallback_rate_pct', 0):.2f}"
#         )
#     with col4:
#         st.metric(
#             label="QA Similarity (0–1)",
#             value=f"{mv('qa_similarity_avg', 0):.3f}"
#         )

#     st.markdown("---")
#     st.markdown("### 3. Individual Metric Dashboards")

#     # Utility to render a single-metric "dashboard" section
#     def render_single_metric_section(
#         metric_key: str,
#         title: str,
#         unit: str = "",
#         y_max: float | None = None
#     ):
#         if metric_key not in df_metrics.index:
#             st.info(f"{title}: metric not found.")
#             return

#         value = mv(metric_key)
#         st.subheader(title)

#         # Single-value bar chart
#         chart_df = pd.DataFrame(
#             {"metric": [metric_key], "value": [value]}
#         ).set_index("metric")

#         st.bar_chart(chart_df, height=200)

#         # Show metric value in text
#         if unit:
#             st.write(f"**Value:** {value:.4f} {unit}")
#         else:
#             st.write(f"**Value:** {value:.4f}")

#         # Show raw row with metadata
#         row_df = df_metrics.loc[[metric_key]]
#         st.expander("Show raw metric row").dataframe(row_df)

#         st.markdown("---")

#     # Separate "dashboards" for each metric

#     # 1) Active User Ratio
#     render_single_metric_section(
#         "active_user_ratio_pct",
#         "Active User Ratio (%)",
#         unit="%",
#     )

#     # 2) Error Rate
#     render_single_metric_section(
#         "error_rate_pct",
#         "Error Rate (%)",
#         unit="%",
#     )

#     # 3) Fallback Rate
#     render_single_metric_section(
#         "fallback_rate_pct",
#         "Fallback Rate (%)",
#         unit="%",
#     )

#     # 4) Repeat Query Rate
#     render_single_metric_section(
#         "repeat_query_rate_pct",
#         "Repeat Query Rate (%)",
#         unit="%",
#     )

#     # 5) Response Length
#     render_single_metric_section(
#         "response_length_avg_words",
#         "Average Response Length (words)",
#         unit="words",
#     )

#     # 6) Session Length
#     render_single_metric_section(
#         "session_length_avg_turns",
#         "Average Session Length (turns)",
#         unit="turns",
#     )

#     # 7) QA Similarity
#     render_single_metric_section(
#         "qa_similarity_avg",
#         "QA Similarity (0–1)",
#         unit="score",
#     )

#     st.markdown("### 4. Full Metrics Table")
#     st.dataframe(df_metrics)


# if __name__ == "__main__":
#     main()





from __future__ import annotations

import os
import sys
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# -------------------------
# Path + imports setup
# -------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))   # .../smartpal_metric_engine/smartpal_metrics
PROJECT_ROOT = CURRENT_DIR

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.smart_metrics_engine import SmartMetricsEngine  # your engine


# -------------------------
# Metric engine helpers
# -------------------------

def build_default_metric_config() -> dict:
    """
    Central place to define column mappings / thresholds for all metrics.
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

            # Drop true "missing" values
            if pd.isna(val):
                continue
            if isinstance(val, str) and val.strip() == "":
                continue

            record[col] = val

        records.append(record)

    return records


@st.cache_data(show_spinner=False)
def compute_all_metrics_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline:
    - Run all registered metrics on a DataFrame
    - Round floats
    - Return as DataFrame indexed by metric_name
    """
    engine = SmartMetricsEngine()
    metric_config = build_default_metric_config()

    all_results = engine.run_metrics(
        df,
        metric_names=None,              # all metrics
        config_by_metric=metric_config, # per-metric config
        as_dataframe=True,
    )
    all_results = _round_float_columns(all_results)

    # Convert to list[dict] then back to DF just to clean non-scalar cols
    records = df_to_json_records(all_results)
    df_metrics = pd.DataFrame(records)

    if "metric_name" in df_metrics.columns:
        df_metrics.set_index("metric_name", inplace=True)

    return df_metrics


# -------------------------
# UI helpers
# -------------------------

def metric_value(df_metrics: pd.DataFrame, name: str, default: float = 0.0) -> float:
    if name in df_metrics.index and "value" in df_metrics.columns:
        v = df_metrics.loc[name, "value"]
        try:
            return float(v)
        except Exception:
            return default
    return default


def single_metric_chart_df(name: str, value: float) -> pd.DataFrame:
    return pd.DataFrame({"metric": [name], "value": [value]})


def render_single_metric_section(
    container,
    df_metrics: pd.DataFrame,
    metric_key: str,
    title: str,
    unit: str = "",
    max_value: float | None = None,
    is_percentage: bool = False,
    is_similarity: bool = False,
):
    if metric_key not in df_metrics.index:
        container.info(f"{title}: metric not found.")
        return

    value = metric_value(df_metrics, metric_key)

    container.markdown(f"**{title}**")

    chart_df = single_metric_chart_df(metric_key, value)

    # Build a compact horizontal bar with Altair for better alignment
    base = alt.Chart(chart_df).mark_bar().encode(
        x=alt.X("value:Q")
    )

    if is_similarity:
        x_scale = alt.Scale(domain=[0, 1])
    elif is_percentage:
        # clamp to [0, 100] for display
        x_scale = alt.Scale(domain=[0, 100])
    elif max_value is not None:
        x_scale = alt.Scale(domain=[0, max_value])
    else:
        x_scale = alt.Scale(nice=True)

    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", title="", scale=x_scale),
            y=alt.Y("metric:N", title=""),
            tooltip=["metric", "value"],
        )
        .properties(height=80)
    )

    container.altair_chart(chart, use_container_width=True)

    # Text value
    if unit:
        container.markdown(f"Value: **{value:.4f} {unit}**")
    else:
        container.markdown(f"Value: **{value:.4f}**")

    # Raw row
    row_df = df_metrics.loc[[metric_key]]
    with container.expander("Show raw metric row"):
        container.dataframe(row_df)


# -------------------------
# Streamlit UI
# -------------------------

def main():
    st.set_page_config(
        page_title="SmartPAL KPI Dashboard",
        layout="wide",
    )

    st.title("SmartPAL KPI Dashboard")
    st.caption("Powered by the SmartMetricsEngine")

    st.markdown("### 1. Upload weekly SmartPAL export")

    uploaded_file = st.file_uploader(
        "Upload Excel file (weekly SmartPAL chat export)",
        type=["xlsx", "xls"]
    )

    default_excel = os.path.join(PROJECT_ROOT, "SmartPal_Chat_New.xlsx")
    use_default = False

    if uploaded_file is None:
        st.info(f"No file uploaded yet. You can also use the default file: `{default_excel}`.")
        if os.path.exists(default_excel):
            if st.button("Use default Excel file"):
                use_default = True
        else:
            st.stop()
    else:
        st.success("File uploaded. Metrics will be computed from this file.")

    # Load DataFrame
    if uploaded_file is not None:
        df_week = pd.read_excel(uploaded_file, header=1)
    elif use_default:
        df_week = pd.read_excel(default_excel, header=1)
    else:
        st.stop()

    # Compute metrics
    df_metrics = compute_all_metrics_from_df(df_week)

    if df_metrics.empty:
        st.warning("No metrics computed.")
        return

    if "value" not in df_metrics.columns:
        st.error("Engine output does not contain a 'value' column.")
        st.dataframe(df_metrics)
        return

    st.markdown("### 2. Key Weekly KPIs")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Active User Ratio (%)",
            value=f"{metric_value(df_metrics, 'active_user_ratio_pct', 0):.2f}"
        )
    with col2:
        st.metric(
            label="Error Rate (%)",
            value=f"{metric_value(df_metrics, 'error_rate_pct', 0):.2f}"
        )
    with col3:
        st.metric(
            label="Fallback Rate (%)",
            value=f"{metric_value(df_metrics, 'fallback_rate_pct', 0):.2f}"
        )
    with col4:
        st.metric(
            label="QA Similarity (0–1)",
            value=f"{metric_value(df_metrics, 'qa_similarity_avg', 0):.3f}"
        )

    st.markdown("---")
    st.markdown("### 3. Individual Metric Dashboards")

    # Grid layout: 2 columns × 3 rows, then one full-width row for QA similarity

    # Row 1
    row1_col1, row1_col2 = st.columns(2)
    render_single_metric_section(
        row1_col1,
        df_metrics,
        "active_user_ratio_pct",
        "Active User Ratio (%)",
        unit="%",
        is_percentage=True,
    )
    render_single_metric_section(
        row1_col2,
        df_metrics,
        "error_rate_pct",
        "Error Rate (%)",
        unit="%",
        is_percentage=True,
    )

    # Row 2
    row2_col1, row2_col2 = st.columns(2)
    render_single_metric_section(
        row2_col1,
        df_metrics,
        "fallback_rate_pct",
        "Fallback Rate (%)",
        unit="%",
        is_percentage=True,
    )
    render_single_metric_section(
        row2_col2,
        df_metrics,
        "repeat_query_rate_pct",
        "Repeat Query Rate (%)",
        unit="%",
        is_percentage=True,
    )

    # Row 3
    row3_col1, row3_col2 = st.columns(2)
    render_single_metric_section(
        row3_col1,
        df_metrics,
        "response_length_avg_words",
        "Average Response Length (words)",
        unit="words",
    )
    render_single_metric_section(
        row3_col2,
        df_metrics,
        "session_length_avg_turns",
        "Average Session Length (turns)",
        unit="turns",
    )

    # Row 4 – QA similarity full width
    st.markdown("#### QA Similarity")
    render_single_metric_section(
        st.container(),
        df_metrics,
        "qa_similarity_avg",
        "QA Similarity (0–1)",
        unit="score",
        is_similarity=True,
    )

    st.markdown("### 4. Full Metrics Table")
    st.dataframe(df_metrics)


if __name__ == "__main__":
    main()
