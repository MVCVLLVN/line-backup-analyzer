# src/ml/semantic_search/index_faiss.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import faiss


@dataclass(frozen=True)
class FaissConfig:
    metric: str = "ip"  # ip (inner product) = cosine при normalize_embeddings=True


def build_index(vectors: np.ndarray, cfg: FaissConfig = FaissConfig()):
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2D array (N, D)")
    n, d = vectors.shape

    if cfg.metric.lower() == "ip":
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexFlatL2(d)

    index.add(vectors)
    return index


def save_index(index, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: str | Path):
    return faiss.read_index(str(path))


def search(index, q_vectors: np.ndarray, top_k: int = 10):
    """
    Возвращает (scores, ids) где:
      scores: (Q, top_k)
      ids: (Q, top_k)
    """
    if q_vectors.ndim == 1:
        q_vectors = q_vectors.reshape(1, -1)
    if q_vectors.dtype != np.float32:
        q_vectors = q_vectors.astype(np.float32)

    scores, ids = index.search(q_vectors, top_k)
    return scores, ids
