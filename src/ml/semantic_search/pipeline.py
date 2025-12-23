# src/ml/semantic_search/pipeline.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from .corpus import build_message_corpus, CorpusConfig
from .embedder import Embedder, EmbedConfig
from .index_faiss import build_index, save_index, load_index, search, FaissConfig


@dataclass(frozen=True)
class StoragePaths:
    base_dir: Path

    @property
    def corpus_path(self) -> Path:
        return self.base_dir / "data" / "processed" / "line_docs.parquet"

    @property
    def emb_path(self) -> Path:
        return self.base_dir / "data" / "processed" / "embeddings.npy"

    @property
    def index_path(self) -> Path:
        return self.base_dir / "data" / "index" / "faiss.index"


class SemanticSearch:
    def __init__(self, base_dir: str | Path, embed_cfg: EmbedConfig = EmbedConfig(), faiss_cfg: FaissConfig = FaissConfig()):
        self.base_dir = Path(base_dir)
        self.paths = StoragePaths(self.base_dir)
        self.embed_cfg = embed_cfg
        self.faiss_cfg = faiss_cfg

        self.embedder = Embedder(embed_cfg)
        self.index = None
        self.docs: pd.DataFrame | None = None

    def build(self, naver_line_db: str, corpus_cfg: CorpusConfig = CorpusConfig()) -> None:
        # 1) corpus
        docs = build_message_corpus(naver_line_db, corpus_cfg)
        self.paths.corpus_path.parent.mkdir(parents=True, exist_ok=True)
        docs.to_parquet(self.paths.corpus_path, index=False)

        # 2) embeddings
        texts = docs["text"].astype(str).tolist()
        emb = self.embedder.encode(texts)
        np.save(self.paths.emb_path, emb)

        # 3) faiss index
        index = build_index(emb, self.faiss_cfg)
        save_index(index, self.paths.index_path)

        self.docs = docs
        self.index = index

    def load(self) -> None:
        self.docs = pd.read_parquet(self.paths.corpus_path)
        self.index = load_index(self.paths.index_path)

    def is_ready(self) -> bool:
        return self.docs is not None and self.index is not None

    def query(self, text: str, top_k: int = 10) -> pd.DataFrame:
        if not self.is_ready():
            raise RuntimeError("Index not loaded. Call build() or load().")

        q_vec = self.embedder.encode([text])
        scores, ids = search(self.index, q_vec, top_k=top_k)

        # ids -> строки docs
        idxs = ids[0].tolist()
        scrs = scores[0].tolist()

        out = self.docs.iloc[idxs].copy()
        out.insert(0, "score", scrs)
        out = out.sort_values("score", ascending=False).reset_index(drop=True)
        return out
