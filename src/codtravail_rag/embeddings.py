"""Embeddings multilingues avec cache disque.

Trois backends :
- ``ollama``  : bge-m3 en local (1024 dims, 100+ langues, arabe inclus) ;
- ``openai``  : toute API compatible OpenAI (``/v1/embeddings``) ;
- ``hashing`` : repli déterministe hors-ligne (tests/CI), purement lexical.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol, Sequence

import httpx
import numpy as np

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    @property
    def dim(self) -> int: ...


class EmbeddingCache:
    """Cache SQLite ``sha1 -> vecteur float32`` (réindexation incrémentale)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
        )
        self._conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                batch = keys[i : i + 500]
                marks = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"SELECT key, vec FROM embeddings WHERE key IN ({marks})", batch
                ).fetchall()
                for key, blob in rows:
                    out[key] = np.frombuffer(blob, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?, ?, ?)",
                [
                    (k, int(v.shape[0]), v.astype(np.float32).tobytes())
                    for k, v in items.items()
                ],
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\x00{text}".encode("utf-8")).hexdigest()


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "bge-m3",
        base_url: str = "http://localhost:11434",
        batch_size: int = 16,
        timeout: float = 300.0,
        cache_path: str | Path | None = None,
        retries: int = 3,
    ):
        self.name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self.timeout = timeout
        self.retries = retries
        self._dim = 0
        self.cache = EmbeddingCache(cache_path) if cache_path else None

    @property
    def dim(self) -> int:
        if self._dim == 0:
            self._dim = int(self.embed_query("dimension").shape[0])
        return self._dim

    def _post(self, texts: list[str]) -> np.ndarray:
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": texts, "truncate": True},
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                vectors = data.get("embeddings")
                if not vectors:
                    raise RuntimeError(f"Réponse d'embedding vide: {data}")
                return np.asarray(vectors, dtype=np.float32)
            except Exception as exc:  # noqa: BLE001 - on retente tout échec réseau
                last_exc = exc
                wait = 2**attempt
                log.warning("Embedding Ollama échoué (%s), retry dans %ss", exc, wait)
                time.sleep(wait)
        raise RuntimeError(
            f"Service d'embedding indisponible sur {self.base_url} "
            f"(modèle {self.model}). Lancez `ollama serve` et `ollama pull {self.model}`."
        ) from last_exc

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        result: list[np.ndarray | None] = [None] * len(texts)
        keys = [_key(self.model, t) for t in texts]
        cached = self.cache.get_many(keys) if self.cache else {}
        todo: list[tuple[int, str, str]] = []
        for i, (text, key) in enumerate(zip(texts, keys)):
            vec = cached.get(key)
            if vec is not None:
                result[i] = vec
            else:
                todo.append((i, key, text))
        if cached:
            log.debug("Cache embeddings : %d/%d réutilisés", len(texts) - len(todo), len(texts))

        fresh: dict[str, np.ndarray] = {}
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            vectors = self._post([t for _, _, t in batch])
            for (i, key, _), vec in zip(batch, vectors):
                result[i] = vec
                fresh[key] = vec
            log.info(
                "Embeddings %d/%d", min(start + self.batch_size, len(todo)), len(todo)
            )
        if self.cache and fresh:
            self.cache.put_many(fresh)
        arr = np.vstack([r for r in result if r is not None]).astype(np.float32)
        self._dim = int(arr.shape[1])
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class OpenAIEmbedder:
    """API compatible OpenAI (utile pour comparer voie API vs voie locale)."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        batch_size: int = 64,
        timeout: float = 120.0,
        cache_path: str | Path | None = None,
    ):
        self.name = f"openai:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.batch_size = batch_size
        self.timeout = timeout
        self._dim = 0
        self.cache = EmbeddingCache(cache_path) if cache_path else None

    @property
    def dim(self) -> int:
        if self._dim == 0:
            self._dim = int(self.embed_query("dimension").shape[0])
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY absente : impossible d'utiliser la voie API.")
        texts = list(texts)
        keys = [_key(self.model, t) for t in texts]
        cached = self.cache.get_many(keys) if self.cache else {}
        out: list[np.ndarray | None] = [cached.get(k) for k in keys]
        todo = [(i, k, t) for i, (k, t) in enumerate(zip(keys, texts)) if out[i] is None]
        fresh: dict[str, np.ndarray] = {}
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            resp = httpx.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": [t for _, _, t in batch]},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors = np.asarray([d["embedding"] for d in data], dtype=np.float32)
            for (i, k, _), vec in zip(batch, vectors):
                out[i] = vec
                fresh[k] = vec
        if self.cache and fresh:
            self.cache.put_many(fresh)
        arr = np.vstack([v for v in out if v is not None]).astype(np.float32)
        self._dim = int(arr.shape[1])
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """Repli 100 % hors-ligne : n-grammes de caractères hachés + L2.

    Ce n'est **pas** un modèle sémantique : il sert uniquement aux tests et aux
    démonstrations sans Ollama. Il est explicitement étiqueté comme tel dans les
    résultats.
    """

    def __init__(self, dim: int = 1024, ngrams: tuple[int, ...] = (3, 4, 5)):
        self.name = f"hashing:{dim}"
        self._dim = dim
        self.ngrams = ngrams

    @property
    def dim(self) -> int:
        return self._dim

    def _encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        words = text.lower().split()
        grams = words + [
            w[i : i + n]
            for w in words
            for n in self.ngrams
            for i in range(max(0, len(w) - n + 1))
        ]
        for gram in grams:
            h = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self._dim
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text)


def get_embedder(cfg) -> Embedder:
    """Instancie l'embedder configuré."""
    c = cfg.embedding
    cache = c.cache_path if c.provider in {"ollama", "openai"} else None
    if c.provider == "ollama":
        return OllamaEmbedder(
            model=c.model,
            base_url=c.base_url,
            batch_size=c.batch_size,
            timeout=c.timeout,
            cache_path=cache,
        )
    if c.provider == "openai":
        return OpenAIEmbedder(
            model=c.model,
            api_key_env=c.api_key_env,
            batch_size=c.batch_size,
            timeout=c.timeout,
            cache_path=cache,
        )
    if c.provider == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Provider d'embedding inconnu : {c.provider}")


def health_check(base_url: str, model: str, timeout: float = 10.0) -> dict:
    """Vérifie qu'Ollama répond et que le modèle est présent."""
    try:
        tags = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout).json()
        names = [m.get("name", "") for m in tags.get("models", [])]
        return {"ok": True, "models": names, "has_model": any(model in n for n in names)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "models": [], "has_model": False}
