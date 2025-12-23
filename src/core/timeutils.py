from __future__ import annotations
import pandas as pd

def to_datetime_guess_epoch(s: pd.Series) -> pd.Series:
    # если значение похоже на миллисекунды (13+ цифр) — считаем ms
    # иначе — sec
    s_num = pd.to_numeric(s, errors="coerce")
    is_ms = s_num > 1_000_000_000_000  # ~2001-09-09 в ms
    out = pd.to_datetime(s_num.where(~is_ms), unit="s", errors="coerce", utc=True)
    out_ms = pd.to_datetime(s_num.where(is_ms), unit="ms", errors="coerce", utc=True)
    return out.fillna(out_ms)
