"""
Step 3 - Embedding.
Turns text into dense vectors with a Sentence-Transformers model
(all-MiniLM-L6-v2 by default: 384 dimensions, fast on CPU).
Vectors are L2-normalised so inner product == cosine similarity.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np

DEFAULT_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=32, show_progress_bar=len(texts) > 32, normalize_embeddings=True
        )
        return np.asarray(vecs, dtype="float32")
