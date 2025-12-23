from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os

@dataclass(frozen=True)
class LinePaths:
    root: Path
    naver_line_db: Path
    contact_db: Path | None = None
    call_history_db: Path | None = None

def resolve_line_paths(root: str | Path) -> LinePaths:
    root = Path(root)

    # 1) Быстрые, типовые места (чтобы не ходить по всему дереву)
    fast_candidates = [
        root / "data" / "data" / "jp.naver.line.android" / "databases",
        root / "data" / "data" / "network.loki.messenger" / "databases",
        root / "jp.naver.line.android" / "databases",
        root / "databases",
    ]

    def pick_db(db_dir: Path) -> LinePaths | None:
        # Основная БД LINE в твоём дампе = naver_line (без расширения)
        naver = db_dir / "naver_line"
        if not naver.exists():
            # на всякий случай поддержим варианты
            for name in ("naver_line.db", "naver_line.sqlite", "naver_line.sqlite3"):
                p = db_dir / name
                if p.exists():
                    naver = p
                    break
        if not naver.exists():
            return None

        # contact у тебя тоже без расширения (contact), но иногда бывает contact.db
        contact = None
        for name in ("contact", "contact.db"):
            p = db_dir / name
            if p.exists():
                contact = p
                break

        call_db = None
        for name in ("call_history", "call_history.db"):
            p = db_dir / name
            if p.exists():
                call_db = p
                break

        return LinePaths(root=root, naver_line_db=naver, contact_db=contact, call_history_db=call_db)



    for db_dir in fast_candidates:
        if db_dir.exists() and db_dir.is_dir():
            picked = pick_db(db_dir)
            if picked:
                return picked

    # 2) Надёжный fallback: ищем папки "databases" через os.walk и игнорируем ошибки
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, onerror=lambda e: None):
        # чтобы не бродить по webview кэшам (они у тебя как раз ломаются)
        dirnames[:] = [d for d in dirnames if d.lower() not in ("cache", "cachestorage")]

        if os.path.basename(dirpath).lower() != "databases":
            continue

        db_dir = Path(dirpath)
        picked = pick_db(db_dir)
        if picked:
            return picked

    raise FileNotFoundError(
        "Не нашёл naver_line внутри указанного root. "
        "Проверь, что в дампе есть .../data/data/jp.naver.line.android/databases/naver_line"
    )
