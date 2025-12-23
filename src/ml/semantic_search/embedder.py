# src/ml/semantic_search/embedder.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbedConfig:
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    batch_size: int = 64
    normalize: bool = True
    device: str | None = None  # None -> авто (cuda, если доступна)


class Embedder:
    def __init__(self, cfg: EmbedConfig):
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.model_name, device=cfg.device)

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize,
        )
        # shape: (N, D), dtype float32
        if emb.dtype != np.float32:
            emb = emb.astype(np.float32)
        return emb
