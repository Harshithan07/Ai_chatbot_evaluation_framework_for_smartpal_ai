# engine/metrics/response_length.py

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd
import re

from ..base_metric import BaseMetric, MetricResult

# --- Globals / helpers (scoped to this metric) ---

# Non-capturing group to avoid the pandas warning about regex groups
ERROR_PAT = re.compile(
    r"(?:server\s*down|try\s*again|error|failed\s*to\s*fetch|please\s*refresh)",
    re.IGNORECASE,
)

# Word regex: alphabetic tokens, allow apostrophes
WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z']*\b", re.UNICODE)


def normalize_text(series: pd.Series) -> pd.Series:
    """
    Safely normalize a text Series:
    - fill NaN to avoid 'nan' strings
    - strip leading/trailing whitespace
    - collapse multiple whitespace/newlines into a single space
    """
    series = series.fillna("")
    series = series.astype(str).str.strip()
    series = series.str.replace(r"\s+", " ", regex=True)
    return series


def word_count(text: str) -> int:
    """Count words using the stricter WORD_RE."""
    if not isinstance(text, str) or not text:
        return 0
    return len(WORD_RE.findall(text))


class ResponseLengthMetric(BaseMetric):
    """
    Response Length Stats

    Computes:
      - response_length_avg_words (main KPI, returned as value)
      - response_length_std_words (metadata)
      - response_length_sample_size (metadata)

    Only counts non-empty, non-whitespace replies.
    """

    metric_name: str = "response_length_avg_words"
    description: str = (
        "Average response length in words for non-empty bot replies, "
        "with std dev and sample size in metadata."
    )

    # We resolve the text column case-insensitively, so we don't use
    # BaseMetric.required_columns / validate_input here.
    required_columns: list[str] = []

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        """
        Optional config keys:
          - text_col: logical text column name (default: 'bot_reply')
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
        Compute response length stats on the given DataFrame.

        Mirrors the logic of `compute_response_length_stats`:
        - case-insensitive column resolution
        - normalize text
        - drop empty/whitespace-only replies
        - compute word counts, mean, std (sample), and sample size
        """
        text_col_actual = self._resolve_column_case_insensitive(
            df, self._text_col_logical
        )

        if text_col_actual is None:
            # Graceful failure: NaN + explanation instead of raising
            return MetricResult(
                name=self.name(),
                value=float("nan"),
                metadata={
                    "reason": "missing_required_column",
                    "missing_column": self._text_col_logical,
                    "available_columns": list(df.columns),
                },
            )

        # 1) Work on a copy; normalize column names to lowercase for consistency
        tmp = df.copy()
        tmp = tmp.rename(columns={c: c.lower() for c in tmp.columns})
        canonical_col = self._text_col_logical  # lowercase logical name

        # 2) Normalize text
        tmp[canonical_col] = normalize_text(tmp[canonical_col])

        # 3) Error flag (useful for cross-metric analysis, even if not used here)
        tmp["is_error_reply"] = tmp[canonical_col].str.contains(ERROR_PAT)

        # 4) Filter out empty/whitespace-only replies
        valid = tmp[~tmp[canonical_col].str.fullmatch(r"\s*")].copy()

        if valid.empty:
            mean_len = float("nan")
            std_len = float("nan")
            n_valid = 0
        else:
            # 5) Compute word counts
            valid["response_length"] = valid[canonical_col].apply(word_count)

            # 6) Aggregate stats
            mean_len = float(valid["response_length"].mean())
            std_len = float(valid["response_length"].std(ddof=1))  # sample std
            n_valid = int(valid["response_length"].shape[0])

        # Main KPI is the mean length; the rest lives in metadata
        return MetricResult(
            name=self.name(),
            value=mean_len,
            metadata={
                "response_length_std_words": std_len,
                "response_length_sample_size": n_valid,
                "text_column": text_col_actual,
                "uses_error_flag": True,
            },
        )
