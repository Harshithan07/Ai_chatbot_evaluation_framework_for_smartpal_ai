# engine/metrics/error_rate.py

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd
import re

from ..base_metric import BaseMetric, MetricResult

# ---------- Globals / helpers ----------

# Non-capturing groups to keep it clean
ERROR_PAT = re.compile(
    r"\b(?:"
    r"server.*(?:error|down)|"
    r"system\s*(?:error|busy)|"
    r"please\s*try\s*again|"
    r"failed\s*to\s*fetch|"
    r"cannot\s*load|"
    r"something\s*went\s*wrong|"
    r"unavailable|"
    r"error\s*occurred|"
    r"internal\s*error|"
    r"exception|"
    r"timeout"
    r")\b",
    re.IGNORECASE,
)


def norm_series(s: pd.Series) -> pd.Series:
    """Normalize text: NaN-safe and trimmed."""
    return s.fillna("").astype(str).str.strip()


class ErrorRateMetric(BaseMetric):
    """
    Error Rate (%)

    Based on ERROR_PAT regex over bot replies.

    error_rate_pct = (# replies matching ERROR_PAT) / (total replies) * 100
    """

    metric_name: str = "error_rate_pct"
    description: str = (
        "Percentage of bot replies that contain system or server error patterns."
    )

    # Using case-insensitive resolution instead of BaseMetric.validate_input.
    required_columns: list[str] = []

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - text_col: logical reply column name (default: 'bot_reply')
        """
        super().__init__(config=config)
        self._text_col_logical = str(self.config.get("text_col", "bot_reply")).lower()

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
        Compute error rate (%) on the given DataFrame.

        Mirrors the logic of `compute_error_rate`:
        - resolves text column case-insensitively
        - normalizes text
        - applies ERROR_PAT
        - returns percentage + counts
        """
        text_col_actual = self._resolve_column_case_insensitive(
            df, self._text_col_logical
        )

        if text_col_actual is None:
            # Graceful failure instead of raising
            return MetricResult(
                name=self.name(),
                value=float("nan"),
                metadata={
                    "reason": "missing_required_column",
                    "missing_column": self._text_col_logical,
                    "available_columns": list(df.columns),
                },
            )

        # Work on a copy, normalize column names to lowercase
        tmp = df.copy()
        tmp = tmp.rename(columns={c: c.lower() for c in tmp.columns})
        canonical_col = self._text_col_logical  # lowercase

        texts = norm_series(tmp[canonical_col])
        flags = texts.str.contains(ERROR_PAT, na=False)

        denom = int(flags.shape[0])
        num_errors = int(flags.sum())

        if denom == 0:
            value = float("nan")
        else:
            value = float(num_errors / denom * 100.0)

        return MetricResult(
            name=self.name(),
            value=value,
            metadata={
                "num_error_replies": num_errors,
                "num_total_replies": denom,
                "text_column": text_col_actual,
                "pattern": "ERROR_PAT",
            },
        )
