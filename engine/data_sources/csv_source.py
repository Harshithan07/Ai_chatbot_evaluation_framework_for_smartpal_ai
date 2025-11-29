# engine/data_sources/csv_source.py

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .base import CourseWeekDataSource


class CSVCourseWeekDataSource(CourseWeekDataSource):
    """
    Simple file-based data source for (course_id, week_id).

    It resolves a file path using a template, then loads it with pandas.
    This is meant as a thin adapter so you can later swap the storage
    (e.g., S3, DB) without changing the metric engine.

    Default pattern:
        {root_dir}/{course_id}/{week_id}.csv

    Examples:
        root_dir = "data"
        course_id = "COURSE123"
        week_id = "2025-W03"

        -> data/COURSE123/2025-W03.csv
    """

    def __init__(
        self,
        root_dir: str = "data",
        file_template: str = "{course_id}/{week_id}.csv",
    ) -> None:
        """
        Args:
            root_dir: Base directory where course/week files live.
            file_template: Relative pattern under root_dir. Must contain
                           '{course_id}' and '{week_id}'.
                           Can also be changed to .xlsx, etc.
        """
        self._root = Path(root_dir)
        self._file_template = file_template

    def _resolve_path(self, course_id: str, week_id: str) -> Path:
        rel = self._file_template.format(course_id=course_id, week_id=week_id)
        return self._root / rel

    def load_course_week(
        self,
        course_id: str,
        week_id: str,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """
        Load data for (course_id, week_id) from a CSV or Excel file.

        Args:
            course_id: Logical course identifier.
            week_id: Logical week identifier (e.g., "2025-W03").
            options: Optional extra kwargs passed through to pandas reader
                     (e.g., {"dtype": {...}, "usecols": [...]}).

        Returns:
            pandas.DataFrame with all rows for that course/week.

        Raises:
            FileNotFoundError: if the resolved path does not exist.
            ValueError: if the file extension is unsupported.
        """
        options = dict(options or {})

        path = self._resolve_path(course_id, week_id)
        if not path.exists():
            raise FileNotFoundError(
                f"No data file found for course_id={course_id!r}, "
                f"week_id={week_id!r} at {path}"
            )

        suffix = path.suffix.lower()

        if suffix in {".csv", ".txt"}:
            df = pd.read_csv(path, **options)
        elif suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(path, **options)
        else:
            raise ValueError(
                f"Unsupported file extension {suffix!r} for path {path}. "
                "Supported: .csv, .txt, .xlsx, .xls"
            )

        return df
