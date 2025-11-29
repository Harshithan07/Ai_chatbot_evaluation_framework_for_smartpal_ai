# examples/create_sqlite_demo.py

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def main() -> None:
    # Path to your CSV that we already used for testing
    csv_path = Path("data/COURSE123/2025-W03.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found at {csv_path}. Make sure it exists.")

    # Load the CSV
    df = pd.read_csv(csv_path)

    # Add course_id and week_id columns so we can filter in SQL
    df["course_id"] = "COURSE123"
    df["week_id"] = "2025-W03"

    # Path to SQLite DB file
    db_path = Path("metrics_demo.db")

    # Connect and write the table
    conn = sqlite3.connect(db_path)
    try:
        # You can tune types later; for now, this is fine
        df.to_sql("logs", conn, if_exists="replace", index=False)
    finally:
        conn.close()

    print(f"Wrote {len(df)} rows to {db_path} in table 'logs'.")


if __name__ == "__main__":
    main()
