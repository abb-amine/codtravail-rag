"""Base vectorielle FAISS (cosinus) avec repli NumPy et persistance disque."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ingest import Chunk

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int
    source: str = "dense"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class VectorStore:
    """Index ``IndexFlatIP`` sur vecteurs normalisés == similarité cosinus."""

    def __init__(self, chunks: list[Chunk], index, dim: int, meta: dict | None = None):
        self.chunks = chunks
        self.index = index
        self.dim = dim
        self.meta = meta or {}

    @classmethod
    def build(
        cls, chunks: list[Chunk], vectors: np.ndarray, model_name: str
    ) -> "VectorStore":
        vectors = _l2_normalize(np.asarray(vectors, dtype=np.float32))
        if vectors.shape[0] != len(chunks):
            raise ValueError("Nombre de vecteurs != nombre de chunks")
        try:
            import faiss

            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            backend = "faiss"
        except Exception as exc:  # noqa: BLE001 - repli NumPy
            log.warning("FAISS indisponible (%s), repli NumPy", exc)
            index = vectors
            backend = "numpy"
        meta = {
            "backend": backend,
            "model": model_name,
            "dim": int(vectors.shape[1]),
            "count": len(chunks),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return cls(chunks, index, int(vectors.shape[1]), meta)

    # -- persistance ----------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.meta.get("backend") == "faiss":
            import faiss

            faiss.write_index(self.index, str(directory / "index.faiss"))
        else:
            np.save(directory / "index.npy", self.index)
        (directory / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        return directory

    @classmethod
    def load(cls, directory: str | Path, chunks: list[Chunk] | None = None) -> "VectorStore":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if chunks is None:
            chunks = []
            with open(directory / "chunks.jsonl", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        chunks.append(Chunk(**json.loads(line)))
        if meta["backend"] == "faiss":
            import faiss

            index = faiss.read_index(str(directory / "index.faiss"))
        else:
            index = np.load(directory / "index.npy")
        return cls(chunks, index, int(meta["dim"]), meta)

    # -- recherche ------------------------------------------------------
    def search(self, query_vector: np.ndarray, k: int = 8) -> list[Hit]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        q = _l2_normalize(q)
        k = min(k, len(self.chunks))
        if self.meta.get("backend") == "faiss":
            scores, indices = self.index.search(q, k)
            scores, indices = scores[0], indices[0]
        else:
            scores_all = (self.index @ q[0]).astype(np.float32)
            indices = np.argsort(-scores_all)[:k]
            scores = scores_all[indices]
        hits: list[Hit] = []
        for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
            if idx < 0:
                continue
            hits.append(Hit(chunk=self.chunks[int(idx)], score=float(score), rank=rank))
        return hits

    def stats(self) -> dict:
        return {**self.meta, "chunks": len(self.chunks)}
