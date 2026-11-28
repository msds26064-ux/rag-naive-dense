"""
Step 4 - Indexing and retrieval with FAISS.
Stores chunk embeddings in a FAISS IndexFlatIP (exact inner-product search).
Because embeddings are normalised, the score is cosine similarity in [-1, 1].
The index and the chunk texts are saved to disk so ingestion runs only once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np


class FaissStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: List[Dict] = []

    def add(self, vectors: np.ndarray, chunks: List[Dict]) -> None:
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int = 4) -> List[Dict]:
        scores, ids = self.index.search(query_vec.reshape(1, -1), k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            hit = dict(self.chunks[idx])
            hit["score"] = float(score)
            results.append(hit)
        return results

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(json.dumps(self.chunks, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "FaissStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "index.faiss"))
        store = cls(index.d)
        store.index = index
        store.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return store
