# engine/metrics/fallback_rate.py

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd
import re

from ..base_metric import BaseMetric, MetricResult

# ---------- Globals / helpers ----------

# Non-capturing groups to keep regex clean and avoid group warnings
FALLBACK_PAT = re.compile(
    r"(?:"
    r"\bi\s*'?m\s*not\s*sure\b|"
    r"\bi\s*do\s*not\s*understand\b|"
    r"\bi\s*don[’']?t\s*understand\b|"
    r"\bplease\s*rephrase\b|"
    r"\bcould\s*you\s*clarify\b|"
    r"\blet\s*me\s*check\b|"
    r"\bno\s*information\s*available\b|"
    r"\bnot\s*found\b|"
    r"\bcannot\s*answer\b|"
    r"\bi\s*don[’']?t\s*know\b|"
    r"\bi\s*am\s*still\s*learning\b|"
    r"\bno\s*data\b|"
    r"\bsorry[, ]?\s*i\s*couldn[’']?t\b"
    r")",
    re.IGNORECASE,
)


def norm_series(s: pd.Series) -> pd.Series:
    """Normalize text: NaN-safe and trimmed."""
    return s.fillna("").astype(str).str.strip()


class FallbackRateMetric(BaseMetric):
    """
    Fallback Rate (%)

    Based on FALLBACK_PAT regex over bot replies.

    fallback_rate_pct = (# replies matching FALLBACK_PAT) / (total replies) * 100
    """

    metric_name: str = "fallback_rate_pct"
    description: str = (
        "Percentage of bot replies that contain fallback-style responses "
        "such as 'I am not sure', 'please rephrase', or 'no information available'."
    )

    # Using case-insensitive resolution instead of BaseMetric.validate_input.
    required_columns: list[str] = []

    def __init__(self, config: Optional[Mapping[str, object]] = None) -> None:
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
        Compute fallback rate (%) on the given DataFrame.

        Mirrors the logic of `compute_fallback_rate`:
        - resolves text column case-insensitively
        - normalizes text
        - applies FALLBACK_PAT
        - returns percentage + counts
        """
        text_col_actual = self._resolve_column_case_insensitive(
            df, self._text_col_logical
        )

        if text_col_actual is None:
            # Graceful failure: NaN + explanation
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
        flags = texts.str.contains(FALLBACK_PAT, na=False)

        denom = int(flags.shape[0])
        num_fallbacks = int(flags.sum())

        if denom == 0:
            value = float("nan")
        else:
            value = float(num_fallbacks / denom * 100.0)

        return MetricResult(
            name=self.name(),
            value=value,
            metadata={
                "num_fallback_replies": num_fallbacks,
                "num_total_replies": denom,
                "text_column": text_col_actual,
                "pattern": "FALLBACK_PAT",
            },
        )
