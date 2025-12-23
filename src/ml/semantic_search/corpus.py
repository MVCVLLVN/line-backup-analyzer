# src/ml/semantic_search/corpus.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from src.core.sqlite import connect_ro, read_df


@dataclass(frozen=True)
class CorpusConfig:
    min_text_len: int = 3          # отсекаем совсем короткое
    max_rows: int | None = None    # для дебага можно ограничить (например 20000)


def build_message_corpus(naver_line_db: str, cfg: CorpusConfig = CorpusConfig()) -> pd.DataFrame:
    """
    Возвращает DataFrame документов для поиска.
    Стартовый вариант: 1 сообщение = 1 документ.

    Ожидаемые поля в результате:
      doc_id, chat_id, message_id, created_time, from_mid, text
    """
    query = """
    SELECT
        CAST(id AS TEXT) AS message_id,
        CAST(chat_id AS TEXT) AS chat_id,
        CAST(from_mid AS TEXT) AS from_mid,
        created_time,
        COALESCE(content, '') AS text
    FROM chat_history
    """

    with connect_ro(naver_line_db) as conn:
        df = read_df(conn, query)

    # базовая очистка
    df["text"] = df["text"].astype(str).fillna("").str.strip()
    df = df[df["text"].str.len() >= cfg.min_text_len].copy()

    if cfg.max_rows is not None:
        df = df.head(int(cfg.max_rows)).copy()

    # doc_id = message_id (в дальнейшем можно будет делать чанки)
    df.insert(0, "doc_id", df["message_id"].astype(str))

    return df.reset_index(drop=True)
