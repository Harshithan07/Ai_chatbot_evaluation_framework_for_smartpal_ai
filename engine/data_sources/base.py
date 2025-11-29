# engine/data_sources/base.py

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

import pandas as pd


class CourseWeekDataSource(ABC):
    """
    Abstract data source for loading chat / event logs for a given
    (course_id, week_id) pair.

    Concrete implementations can pull from:
      - CSV / Parquet in local disk or S3
      - SQL databases
      - Data warehouse / analytics API
      - Anything else that can return a pandas DataFrame

    The metric engine only cares that:
      - load_course_week(...) returns a DataFrame
      - the DataFrame has the expected columns for metrics
        (question, bot_reply, user_id, timestamps, etc.).
    """

    @abstractmethod
    def load_course_week(
        self,
        course_id: str,
        week_id: str,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """
        Load data for a given (course_id, week_id).

        Args:
            course_id: Logical course identifier.
            week_id: Logical week identifier (could be "2025-W03",
                     "2025-01-15_to_2025-01-21", etc.).
            options: Optional extra parameters for concrete sources
                     (e.g., filters, file patterns, schema hints).

        Returns:
            A pandas DataFrame containing all rows for that course/week.
        """
        raise NotImplementedError
