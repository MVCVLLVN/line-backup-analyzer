# src/ui/app.py
from __future__ import annotations

from pathlib import Path
import streamlit as st
import pandas as pd

from src.core.paths import resolve_line_paths
from src.adapters.line.extract import (
    extract_chats,
    extract_messages,
    extract_calls,
)

from src.ml.semantic_search.pipeline import SemanticSearch
from src.ml.semantic_search.corpus import CorpusConfig
from src.ml.semantic_search.embedder import EmbedConfig

# Optional plotting (если plotly не стоит — будет fallback)
try:
    import plotly.express as px
except Exception:  # pragma: no cover
    px = None


st.set_page_config(
    page_title="LINE Backup Analyzer (v1)",
    layout="wide",
)

st.title("LINE Backup Analyzer (v1)")


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.header("Input")
    root = st.text_input("Путь к root дампа (папка выше data/data/...)", value="")
    auto_load = st.checkbox("Автозагрузка при вводе пути", value=True)
    load_btn = st.button("Загрузить", type="primary")


# ----------------------------
# Cached loaders
# ----------------------------
@st.cache_data(show_spinner=False)
def _load_paths(root_str: str):
    return resolve_line_paths(root_str)


@st.cache_data(show_spinner=False)
def _load_chats(naver_line_db: str) -> pd.DataFrame:
    return extract_chats(naver_line_db)


@st.cache_data(show_spinner=False)
def _load_messages(naver_line_db: str, chat_id: str) -> pd.DataFrame:
    return extract_messages(naver_line_db, chat_id)


@st.cache_data(show_spinner=False)
def _load_calls(call_db: str) -> pd.DataFrame:
    return extract_calls(call_db)


# ----------------------------
# Helpers
# ----------------------------
def _safe_sort_messages(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if "created_dt" in df.columns:
        return df.sort_values("created_dt", ascending=False)
    if "created_time" in df.columns:
        return df.sort_values("created_time", ascending=False)
    return df


def _activity_by_day(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "messages"])

    if "created_dt" in df.columns:
        dt = pd.to_datetime(df["created_dt"], errors="coerce")
    elif "created_time" in df.columns:
        dt = pd.to_datetime(df["created_time"], unit="ms", errors="coerce")
    else:
        return pd.DataFrame(columns=["date", "messages"])

    out = (
        pd.DataFrame({"date": dt.dt.date})
        .dropna()
        .groupby("date", as_index=False)
        .size()
        .rename(columns={"size": "messages"})
    )
    return out


def _activity_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    if "created_dt" in df.columns:
        dt = pd.to_datetime(df["created_dt"], errors="coerce")
    elif "created_time" in df.columns:
        dt = pd.to_datetime(df["created_time"], unit="ms", errors="coerce")
    else:
        return pd.DataFrame()

    tmp = pd.DataFrame({"dt": dt}).dropna()
    tmp["weekday"] = tmp["dt"].dt.day_name()
    tmp["hour"] = tmp["dt"].dt.hour

    piv = (
        tmp.groupby(["weekday", "hour"])
        .size()
        .reset_index(name="messages")
        .pivot(index="weekday", columns="hour", values="messages")
        .fillna(0)
    )

    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    piv = piv.reindex([d for d in order if d in piv.index])
    return piv


# ----------------------------
# Load flow
# ----------------------------
should_load = (load_btn or (auto_load and root.strip()))
if not should_load:
    st.info("Укажи путь к root дампа в сайдбаре и нажми **Загрузить**.")
    st.stop()

if not root.strip():
    st.warning("Путь пустой.")
    st.stop()

with st.spinner("Ищу базы LINE внутри root..."):
    paths = _load_paths(root)

st.success(f"Нашёл naver_line: {paths.naver_line_db}")


# ----------------------------
# Chats
# ----------------------------
st.subheader("Chats")
with st.spinner("Загружаю список чатов..."):
    chats = _load_chats(str(paths.naver_line_db))

st.caption(f"Chats rows: {len(chats)}")
st.dataframe(chats, use_container_width=True, hide_index=True, height=320)

if "chat_id" not in chats.columns:
    st.error("В таблице chats нет колонки chat_id — проверь extract_chats().")
    st.stop()

chat_ids = chats["chat_id"].dropna().astype(str).unique().tolist()
if not chat_ids:
    st.error("Список chat_id пуст — возможно, дамп без чатов или ошибка парсинга.")
    st.stop()

selected_chat_id = st.selectbox("Выбери chat_id", options=chat_ids, index=0)


# ----------------------------
# Messages
# ----------------------------
st.subheader("Messages")
with st.spinner("Загружаю сообщения выбранного чата..."):
    msgs = _load_messages(str(paths.naver_line_db), str(selected_chat_id))

msgs = _safe_sort_messages(msgs)
st.caption(f"Messages rows in selected chat: {len(msgs)}")

# Фильтр по отправителю
sender_col = None
for c in ["sender_mid", "from_mid", "from"]:
    if c in msgs.columns:
        sender_col = c
        break

if sender_col and not msgs.empty:
    sender_values = msgs[sender_col].fillna("None").astype(str).unique().tolist()
    sender_values = ["(all)"] + sorted(sender_values)
    sender_pick = st.selectbox(f"Sender ({sender_col})", sender_values, index=0)
    if sender_pick != "(all)":
        msgs = msgs[msgs[sender_col].fillna("None").astype(str) == sender_pick]

# --- Пагинация (ВАРИАНТ 1) ---
total = len(msgs)

col1, col2, col3 = st.columns([1, 1, 2])
with col1:
    page_size = st.selectbox("Page size", [100, 500, 1000, 5000], index=1)
with col2:
    max_pages = max(1, (total + page_size - 1) // page_size)
    page = st.number_input("Page", min_value=1, max_value=max_pages, value=1, step=1)
with col3:
    st.caption(f"Rows after filters: {total}")

start = (page - 1) * page_size
end = min(start + page_size, total)

if total == 0:
    st.info("Нет сообщений после фильтров.")
else:
    st.caption(f"Showing rows {start + 1}–{end} of {total}")
    st.dataframe(msgs.iloc[start:end].copy(), use_container_width=True, hide_index=True, height=600)


# ----------------------------
# Activity
# ----------------------------
st.subheader("Activity")
left, right = st.columns([1, 1])

with left:
    st.markdown("**By day**")
    daily = _activity_by_day(msgs)
    if daily.empty:
        st.info("Недостаточно данных для графика активности.")
    else:
        if px is not None:
            fig = px.line(daily, x="date", y="messages")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.line_chart(daily.set_index("date")["messages"])

with right:
    st.markdown("**Heatmap (weekday × hour)**")
    hm = _activity_heatmap(msgs)
    if hm.empty:
        st.info("Недостаточно данных для heatmap.")
    else:
        if px is not None:
            hm_long = hm.reset_index().melt(id_vars="weekday", var_name="hour", value_name="messages")
            fig = px.density_heatmap(hm_long, x="hour", y="weekday", z="messages")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.dataframe(hm, use_container_width=True, height=260)


# ----------------------------
# Calls
# ----------------------------
st.subheader("Calls")
call_db = getattr(paths, "call_history_db", None)

if call_db is None:
    st.info("База звонков call_history не найдена рядом с naver_line (ожидал databases/call_history).")
else:
    with st.spinner("Загружаю звонки..."):
        calls = _load_calls(str(call_db))
    st.caption(f"Calls rows: {len(calls)}")
    st.dataframe(calls, use_container_width=True, hide_index=True, height=320)


# ----------------------------
# Semantic Search
# ----------------------------
st.subheader("Semantic Search (Embeddings + FAISS)")

project_root = Path(__file__).resolve().parents[2]

embed_cfg = EmbedConfig(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    batch_size=64,
    normalize=True,
    device=None,  # пусть сам выберет доступный
)

searcher = SemanticSearch(project_root, embed_cfg=embed_cfg)

colA, colB = st.columns([1, 2])

with colA:
    if st.button("Build / Rebuild index", type="primary"):
        with st.spinner("Building corpus -> embeddings -> FAISS index..."):
            searcher.build(
                naver_line_db=str(paths.naver_line_db),
                corpus_cfg=CorpusConfig(min_text_len=3, max_rows=None),
            )
        st.success("Index built!")

with colB:
    if st.button("Load index from disk"):
        with st.spinner("Loading index..."):
            searcher.load()
        st.success("Index loaded!")

q = st.text_input("Query", value="")
top_k = st.slider("top_k", min_value=3, max_value=50, value=10, step=1)

if q.strip():
    if not searcher.is_ready():
        try:
            searcher.load()
        except Exception:
            st.warning("Index not found. Нажми Build / Rebuild index.")
            st.stop()

    res = searcher.query(q.strip(), top_k=top_k)

    # безопасный список колонок: показываем только те, что реально есть
    wanted = ["score", "chat_id", "message_id", "from_mid", "created_time", "text"]
    cols = [c for c in wanted if c in res.columns]
    st.dataframe(res[cols], use_container_width=True, height=400)
