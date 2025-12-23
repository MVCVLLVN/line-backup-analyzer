from __future__ import annotations
import sqlite3
from pathlib import Path
import pandas as pd

def connect_ro(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    # read-only режим SQLite
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn

def read_df(conn: sqlite3.Connection, query: str, params: tuple | None = None) -> pd.DataFrame:
    if params is None:
        params = ()
    return pd.read_sql_query(query, conn, params=params)
