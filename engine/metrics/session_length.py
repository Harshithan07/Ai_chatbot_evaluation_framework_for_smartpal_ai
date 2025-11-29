# engine/metrics/session_length.py

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from ..base_metric import BaseMetric, MetricResult


# ---------- Helpers ----------

def sessionize(
    df: pd.DataFrame,
    user_col: str,
    time_col: str,
    gap_minutes: int = 10,
) -> pd.DataFrame:
    """
    Sessionize by user with inactivity gap (in minutes).

    Assumes user_col and time_col exist in df.
    Returns a DataFrame with 'session_id' per row (may be empty).
    """
    s = df.copy()
    s[time_col] = pd.to_datetime(s[time_col], errors="coerce")
    s = s.dropna(subset=[time_col]).sort_values([user_col, time_col])

    if s.empty:
        return s

    s["prev_ts"] = s.groupby(user_col)[time_col].shift()
    delta = (s[time_col] - s["prev_ts"]).dt.total_seconds() / 60.0
    s["new_session"] = s["prev_ts"].isna() | (delta > gap_minutes)
    s["session_id"] = s.groupby(user_col)["new_session"].cumsum()
    return s


# ---------- Metric implementation ----------

class SessionLengthMetric(BaseMetric):
    """
    Average Session Length in Turns

    Primary behavior:
      - Try to sessionize by user using a 10-minute inactivity gap.
      - Compute average number of turns per (user, session_id).

    Fallback:
      - If timestamps are missing / unusable, compute average number of turns
        per user (question count per user).

    Output:
      - value = session_length_avg_turns
      - metadata includes:
          * method_used: 'sessionized' | 'per_user_turns_fallback' | 'insufficient_columns'
          * gap_minutes
          * num_sessions_or_users
          * user/time/question columns actually used
    """

    metric_name: str = "session_length_avg_turns"
    description: str = (
        "Average number of turns per session using a 10-minute inactivity gap, "
        "falling back to average turns per user when sessionization is not possible."
    )

    required_columns: list[str] = []  # we resolve via case-insensitive lookup

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - user_col: logical user column name (default: 'user_id')
          - time_col: logical timestamp column name (default: 'timestamp')
          - question_col: logical question column name (default: 'question')
          - gap_minutes: inactivity gap for sessionization (default: 10)
        """
        super().__init__(config=config)

        self._user_col_logical = str(self.config.get("user_col", "user_id")).lower()
        self._time_col_logical = str(self.config.get("time_col", "timestamp")).lower()
        self._question_col_logical = str(
            self.config.get("question_col", "question")
        ).lower()
        self._gap_minutes = int(self.config.get("gap_minutes", 10))

    @staticmethod
    def _resolve_column_case_insensitive(
        df: pd.DataFrame,
        logical_name: str,
    ) -> Optional[str]:
        """
        Return the actual DataFrame column name that matches `logical_name`
        in a case-insensitive way, or None if not found.
        """
        cols_lower: Dict[str, str] = {c.lower(): c for c in df.columns}
        return cols_lower.get(logical_name)

    def calculate(self, df: pd.DataFrame) -> MetricResult:
        """
        Mirrors the logic of `compute_session_length_turns`:

        1) Try to sessionize if we have user + timestamp.
        2) If that fails, fall back to average turns per user (using question_col).
        3) If even that fails (missing cols), return NaN with reason.
        """
        tmp = df.copy()
        cols_lower = {c.lower(): c for c in tmp.columns}

        user_col_actual = cols_lower.get(self._user_col_logical)
        time_col_actual = cols_lower.get(self._time_col_logical)
        question_col_actual = cols_lower.get(self._question_col_logical)

        method_used = "insufficient_columns"
        value = float("nan")
        num_entities = 0  # sessions or users depending on method

        session_df: Optional[pd.DataFrame] = None

        # 1) Try sessionization if we have user + time columns
        if user_col_actual is not None and time_col_actual is not None:
            session_df = sessionize(
                tmp,
                user_col=user_col_actual,
                time_col=time_col_actual,
                gap_minutes=self._gap_minutes,
            )

        if session_df is not None and not session_df.empty:
            # Use sessionized view: average turns per (user, session_id)
            turns = session_df.groupby([user_col_actual, "session_id"]).size()
            if not turns.empty:
                value = float(turns.mean())
                num_entities = int(turns.shape[0])
                method_used = "sessionized"
            else:
                # No sessions with size; keep value as NaN and fall through to fallback
                method_used = "sessionized_no_turns"

        # 2) Fallback: average turns per user (question count per user)
        if method_used in ("insufficient_columns", "sessionized_no_turns"):
            if user_col_actual is not None and question_col_actual is not None:
                counts = tmp.groupby(user_col_actual)[question_col_actual].count()
                if not counts.empty:
                    value = float(counts.mean())
                    num_entities = int(counts.shape[0])
                    method_used = "per_user_turns_fallback"
                else:
                    method_used = "per_user_turns_no_data"
            else:
                method_used = "insufficient_columns"

        return MetricResult(
            name=self.name(),
            value=value,
            metadata={
                "method_used": method_used,
                "gap_minutes": self._gap_minutes,
                "num_sessions_or_users": num_entities,
                "user_column": user_col_actual,
                "time_column": time_col_actual,
                "question_column": question_col_actual,
                "available_columns": list(df.columns),
            },
        )
