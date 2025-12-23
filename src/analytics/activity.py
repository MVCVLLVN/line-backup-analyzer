from __future__ import annotations
import pandas as pd

def hourly_weekday_heatmap(messages: pd.DataFrame) -> pd.DataFrame:
    dt = messages["created_dt"].dropna()
    tmp = pd.DataFrame({"dt": dt})
    tmp["weekday"] = tmp["dt"].dt.day_name()
    tmp["hour"] = tmp["dt"].dt.hour
    pivot = (
        tmp.groupby(["weekday", "hour"])
           .size()
           .reset_index(name="count")
           .pivot(index="weekday", columns="hour", values="count")
           .fillna(0)
    )
    # Упорядочим дни недели
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = pivot.reindex([d for d in order if d in pivot.index])
    return pivot
