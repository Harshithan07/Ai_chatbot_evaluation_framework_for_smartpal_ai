# engine/data_sources/sqlite_source.py

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from .base import CourseWeekDataSource


class SQLiteCourseWeekDataSource(CourseWeekDataSource):
    """
    SQLite-based data source for (course_id, week_id).

    Expects a table with at least:
      - course_id (TEXT)
      - week_id (TEXT)
      - user_id
      - question
      - bot_reply
      - timestamp
      - is_error
      - is_fallback
    """

    def __init__(
        self,
        db_path: str = "metrics_demo.db",
        table_name: str = "logs",
    ) -> None:
        self._db_path = Path(db_path)
        self._table_name = table_name

    def load_course_week(
        self,
        course_id: str,
        week_id: str,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """
        Load all rows for (course_id, week_id) from SQLite.
        """
        if not self._db_path.exists():
            raise FileNotFoundError(f"SQLite DB not found at {self._db_path}")

        conn = sqlite3.connect(self._db_path)
        try:
            query = f"""
                SELECT
                    user_id,
                    question,
                    bot_reply,
                    timestamp,
                    is_error,
                    is_fallback,
                    course_id,
                    week_id
                FROM {self._table_name}
                WHERE course_id = ? AND week_id = ?
            """
            df = pd.read_sql_query(
                query,
                conn,
                params=(course_id, week_id),
            )
        finally:
            conn.close()

        return df
