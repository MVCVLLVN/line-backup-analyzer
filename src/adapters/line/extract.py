from __future__ import annotations
import pandas as pd
from src.core.sqlite import connect_ro, read_df
from src.core.timeutils import to_datetime_guess_epoch


def extract_chats(naver_line_db: str) -> pd.DataFrame:
    with connect_ro(naver_line_db) as conn:
        df = read_df(conn, """
            SELECT
              chat_id,
              owner_mid,
              type,
              last_message,
              last_created_time,
              message_count,
              read_message_count,
              is_archived
            FROM chat
        """)
    df["last_created_dt"] = to_datetime_guess_epoch(df["last_created_time"])
    return df

def extract_messages(naver_line_db: str, chat_id: str) -> pd.DataFrame:
    with connect_ro(naver_line_db) as conn:
        df = read_df(conn, """
            SELECT
              id              AS local_id,
              server_id       AS server_id,
              type            AS event_type,
              chat_id,
              from_mid        AS sender_mid,
              content,
              created_time,
              delivered_time,
              status,
              location_address,
              location_latitude,
              location_longitude,
              attachement_image,
              attachement_type,
              parameter
            FROM chat_history
            WHERE chat_id = ?
            ORDER BY created_time ASC
        """, (chat_id,))
    df["created_dt"] = to_datetime_guess_epoch(df["created_time"])
    df["delivered_dt"] = to_datetime_guess_epoch(df["delivered_time"])
    return df

def extract_calls(call_history_db: str) -> pd.DataFrame:
    with connect_ro(call_history_db) as conn:
        # В этой БД может быть таблица с другим именем.
        # Поэтому сначала узнаем список таблиц.
        tables = read_df(conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")["name"].tolist()

        # самые вероятные варианты имён таблицы звонков
        candidates = ["call_history", "calls", "call", "call_log"]
        table = next((t for t in candidates if t in tables), None)

        if table is None:
            # если не угадали — просто вернём список таблиц (для дебага)
            return pd.DataFrame({"_tables_found": tables})

        df = read_df(conn, f"""
            SELECT *
            FROM {table}
            ORDER BY start_time DESC
        """)

    # Преобразуем время, если колонки существуют
    if "start_time" in df.columns:
        df["start_dt"] = to_datetime_guess_epoch(df["start_time"])
    if "end_time" in df.columns:
        df["end_dt"] = to_datetime_guess_epoch(df["end_time"])
    return df

