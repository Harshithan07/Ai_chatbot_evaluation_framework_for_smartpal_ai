# engine/metrics/active_user_ratio.py

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from ..base_metric import BaseMetric, MetricResult


class ActiveUserRatioMetric(BaseMetric):
    """
    Active User Ratio (AUR)

    Definition:
        AUR (%) = avg(DAU) / total_unique_users_in_period * 100

    Where:
        - DAU = number of unique users per calendar day
        - total_unique_users_in_period = unique users across the entire period
    """

    # This is the key ID the engine / dashboards will use
    metric_name: str = "active_user_ratio_pct"
    description: str = (
        "Average daily active users divided by total unique users in the period, as a percentage."
    )

    # We resolve the actual columns dynamically (case-insensitive), so we keep
    # this empty instead of relying on BaseMetric.validate_input.
    required_columns = []

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - user_col: logical user column name (default: 'user_id')
          - time_col: logical timestamp column name (default: 'timestamp')
        """
        super().__init__(config=config)

        # Logical names (we will case-match against actual df columns)
        self._user_col_logical = str(self.config.get("user_col", "user_id")).lower()
        self._time_col_logical = str(self.config.get("time_col", "timestamp")).lower()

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
        Compute AUR on the given DataFrame.

        Expects a user column and a timestamp-like column. Both are resolved
        case-insensitively based on config (user_col / time_col).
        """
        # Resolve columns with case-insensitive mapping
        user_col_actual = self._resolve_column_case_insensitive(df, self._user_col_logical)
        time_col_actual = self._resolve_column_case_insensitive(df, self._time_col_logical)

        missing_cols = []
        if user_col_actual is None:
            missing_cols.append(self._user_col_logical)
        if time_col_actual is None:
            missing_cols.append(self._time_col_logical)

        if missing_cols:
            # Stay graceful and return NaN, plus reason in metadata
            return MetricResult(
                name=self.name(),
                value=float("nan"),
                metadata={
                    "reason": "missing_required_columns",
                    "missing_columns": missing_cols,
                    "available_columns": list(df.columns),
                },
            )

        # Work on a copy so we don't mutate caller's DataFrame
        s = df.copy()

        # Parse timestamps
        s[time_col_actual] = pd.to_datetime(s[time_col_actual], errors="coerce")
        s = s.dropna(subset=[time_col_actual])

        if s.empty:
            value = float("nan")
            n_days = 0
            total_unique = 0
            mean_dau = float("nan")
        else:
            # Calendar date level
            s["date"] = s[time_col_actual].dt.date

            # DAU series: index=date, value=unique users that day
            dau = s.groupby("date")[user_col_actual].nunique()

            total_unique = int(s[user_col_actual].nunique())
            n_days = int(dau.shape[0])

            if total_unique == 0 or dau.empty:
                value = float("nan")
                mean_dau = float("nan")
            else:
                mean_dau = float(dau.mean())
                value = float(mean_dau / float(total_unique) * 100.0)

        return MetricResult(
            name=self.name(),
            value=value,
            metadata={
                "definition": "avg(DAU) / total_unique_users_in_period * 100",
                "total_unique_users": int(total_unique),
                "num_days": int(n_days),
                "mean_dau": mean_dau,
                "user_column": user_col_actual,
                "time_column": time_col_actual,
            },
        )
