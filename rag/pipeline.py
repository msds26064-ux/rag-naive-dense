"""
Ties the steps together:

  INDEXING:  load -> chunk -> embed -> store in FAISS -> save to disk
  QUERYING:  embed question -> FAISS top-k -> build prompt -> LLM answer
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from .chunker import chunk_documents
from .embedder import Embedder
from .generator import Generator
from .loader import load_documents
from .vector_store import FaissStore


class NaiveRAG:
    def __init__(self, index_dir: str = "index", embedder: Embedder | None = None,
                 generator: Generator | None = None):
        self.index_dir = Path(index_dir)
        self.embedder = embedder or Embedder()
        self._generator = generator
        self.store: FaissStore | None = None

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    # ---------- indexing ----------
    def ingest(self, data_dir: str, chunk_size: int = 500, overlap: int = 120) -> Dict:
        docs = load_documents(data_dir)
        chunks = chunk_documents(docs, chunk_size, overlap)
        vectors = self.embedder.encode([c["text"] for c in chunks])
        self.store = FaissStore(vectors.shape[1])
        self.store.add(vectors, chunks)
        self.store.save(self.index_dir)
        return {"documents": len(docs), "chunks": len(chunks), "dim": vectors.shape[1]}

    # ---------- querying ----------
    def _ensure_loaded(self):
        if self.store is None:
            if not (self.index_dir / "index.faiss").exists():
                raise RuntimeError("No index found. Run:  python main.py ingest")
            self.store = FaissStore.load(self.index_dir)

    def retrieve(self, question: str, k: int = 4):
        self._ensure_loaded()
        q_vec = self.embedder.encode([question])[0]
        return self.store.search(q_vec, k)

    def ask(self, question: str, k: int = 4) -> Dict:
        hits = self.retrieve(question, k)
        answer = self.generator.generate(question, hits)
        return {"question": question, "answer": answer, "sources": hits}
