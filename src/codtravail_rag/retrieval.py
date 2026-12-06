"""Récupération : dense, BM25, fusion RRF et reranking."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

from .bm25 import BM25
from .ingest import Chunk
from .tracing import StageTimer
from .vectorstore import VectorStore

log = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int = 0
    source: str = "dense"
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None

    @property
    def article(self) -> int:
        return self.chunk.article

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "article": self.chunk.article,
            "article_label": self.chunk.article_label,
            "section_path": self.chunk.section_path,
            "page": self.chunk.page_start,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_score": None if self.dense_score is None else round(self.dense_score, 4),
            "bm25_score": None if self.bm25_score is None else round(self.bm25_score, 4),
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 4),
            "source": self.source,
        }


class Reranker(Protocol):
    name: str

    def rerank(
        self, query: str, hits: list[RetrievedChunk], top_n: int, timer: StageTimer
    ) -> list[RetrievedChunk]: ...


class NoReranker:
    name = "none"

    def rerank(self, query, hits, top_n, timer):
        for rank, hit in enumerate(hits, start=1):
            hit.rank = rank
        return hits[:top_n]


RERANK_PROMPT = """Classe les extraits suivants du plus pertinent au moins pertinent pour répondre à la question.

Question : {question}

{candidates}

Réponds uniquement par les numéros des 5 extraits les plus pertinents, du plus pertinent au moins pertinent, séparés par des virgules. Aucun autre texte, aucun crochet, aucun JSON.
Format exact attendu : 3,1,5,2,4"""


class LLMReranker:
    """Reranking listwise par le LLM (pas de modèle cross-encoder à télécharger)."""

    name = "llm-listwise"

    def __init__(self, llm, max_candidates: int = 10):
        self.llm = llm
        self.max_candidates = max_candidates

    def rerank(self, query, hits, top_n, timer):
        candidates = hits[: self.max_candidates]
        if len(candidates) <= 1:
            return candidates[:top_n]
        listing = "\n".join(
            f"[{i}] {h.chunk.article_label} : {h.chunk.text[:600]}"
            for i, h in enumerate(candidates, start=1)
        )
        prompt = RERANK_PROMPT.format(question=query, candidates=listing)
        with timer.stage("rerank", candidates=len(candidates)):
            try:
                resp = self.llm.chat(
                    [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=60
                )
                order = self._parse_order(resp.text, len(candidates))
            except Exception as exc:  # noqa: BLE001
                log.warning("Reranking LLM échoué (%s) : ordre initial conservé", exc)
                order = list(range(1, len(candidates) + 1))
        if not order:
            order = list(range(1, len(candidates) + 1))
        # Les candidats non cités par le reranker sont ajoutés à la fin
        order += [i for i in range(1, len(candidates) + 1) if i not in order]
        reranked: list[RetrievedChunk] = []
        for rank, idx in enumerate(order[: max(top_n, len(candidates))], start=1):
            hit = candidates[idx - 1]
            hit.rerank_score = float(len(order) - rank)
            hit.rank = rank
            hit.source = f"{hit.source}+rerank"
            reranked.append(hit)
        return reranked[:top_n]

    @staticmethod
    def _parse_order(text: str, n: int) -> list[int]:
        """Extrait l'ordre des indices, tolérant JSON, crochets ou liste nue."""
        matches = re.findall(r"\[([\d,\s]*)\]", text or "")
        for raw in reversed(matches):
            nums = [int(x) for x in re.findall(r"\d+", raw)]
            nums = [x for x in nums if 1 <= x <= n]
            if nums:
                return list(dict.fromkeys(nums))
        # Format demandé : "3,1,5,2,4" éventuellement entouré de texte
        for line in (text or "").splitlines():
            nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", line)]
            nums = [x for x in nums if 1 <= x <= n]
            if len(nums) >= 2:
                return list(dict.fromkeys(nums))
        nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", text or "")]
        return list(dict.fromkeys(x for x in nums if 1 <= x <= n))


class CrossEncoderReranker:
    """Reranker cross-encoder optionnel (``sentence-transformers`` requis)."""

    name = "cross-encoder"

    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3"):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - dépendance lourde
            raise RuntimeError(
                "sentence-transformers requis pour le reranker cross-encoder "
                "(pip install sentence-transformers)."
            ) from exc
        self.model = CrossEncoder(model)

    def rerank(self, query, hits, top_n, timer):
        with timer.stage("rerank", candidates=len(hits)):
            pairs = [(query, h.chunk.text[:512]) for h in hits]
            scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        ordered = sorted(zip(hits, scores), key=lambda x: -float(x[1]))
        out = []
        for rank, (hit, score) in enumerate(ordered[:top_n], start=1):
            hit.rerank_score = float(score)
            hit.rank = rank
            hit.source = f"{hit.source}+rerank"
            out.append(hit)
        return out


def get_reranker(cfg, llm) -> Reranker:
    rc = cfg.retrieval.rerank
    if not rc.enabled or rc.provider == "none":
        return NoReranker()
    if rc.provider == "cross-encoder":
        try:
            return CrossEncoderReranker(rc.model or "BAAI/bge-reranker-v2-m3")
        except Exception as exc:  # noqa: BLE001 - repli automatique
            log.warning(
                "Cross-encoder indisponible (%s) : repli sur le reranker LLM.", exc
            )
            return LLMReranker(llm, max_candidates=rc.candidates)
    if rc.provider == "llm":
        return LLMReranker(llm, max_candidates=rc.candidates)
    raise ValueError(f"Reranker inconnu : {rc.provider}")


@dataclass
class RetrievalResult:
    hits: list[RetrievedChunk] = field(default_factory=list)
    mode: str = "dense"
    debug: dict = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        bm25: BM25 | None,
        embedder,
        cfg,
        reranker: Reranker | None = None,
    ):
        self.store = store
        self.bm25 = bm25
        self.embedder = embedder
        self.cfg = cfg
        self.reranker = reranker or NoReranker()
        self._id_to_pos = {c.chunk_id: i for i, c in enumerate(store.chunks)}

    # -- briques de base ------------------------------------------------
    def dense(self, query: str, k: int, timer: StageTimer) -> list[RetrievedChunk]:
        with timer.stage("query_embedding"):
            qvec = self.embedder.embed_query(query)
        with timer.stage("dense_search", k=k):
            hits = self.store.search(qvec, k)
        return [
            RetrievedChunk(
                chunk=h.chunk,
                score=h.score,
                rank=h.rank,
                source="dense",
                dense_score=h.score,
            )
            for h in hits
        ]

    def lexical(self, query: str, k: int, timer: StageTimer) -> list[RetrievedChunk]:
        if self.bm25 is None:
            return []
        with timer.stage("bm25_search", k=k):
            raw = self.bm25.search(query, k)
        out: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(raw, start=1):
            chunk_id = self.bm25.chunk_ids[idx]
            pos = self._id_to_pos.get(chunk_id)
            if pos is None:
                continue
            out.append(
                RetrievedChunk(
                    chunk=self.store.chunks[pos],
                    score=score,
                    rank=rank,
                    source="bm25",
                    bm25_score=score,
                )
            )
        return out

    @staticmethod
    def rrf(
        dense_hits: list[RetrievedChunk],
        lexical_hits: list[RetrievedChunk],
        k: int = 8,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}
        scores: dict[str, float] = {}
        best_rank: dict[str, int] = {}
        for hits in (dense_hits, lexical_hits):
            for hit in hits:
                cid = hit.chunk.chunk_id
                if cid not in merged:
                    merged[cid] = RetrievedChunk(
                        chunk=hit.chunk,
                        score=0.0,
                        source="hybrid",
                        dense_score=hit.dense_score,
                        bm25_score=hit.bm25_score,
                    )
                else:
                    if hit.dense_score is not None:
                        merged[cid].dense_score = hit.dense_score
                    if hit.bm25_score is not None:
                        merged[cid].bm25_score = hit.bm25_score
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + hit.rank)
                best_rank[cid] = min(best_rank.get(cid, 10**6), hit.rank)
        # Départage des égalités de RRF : meilleur rang obtenu, puis score dense
        ordered = sorted(
            scores.items(),
            key=lambda kv: (
                -kv[1],
                best_rank[kv[0]],
                -(merged[kv[0]].dense_score or 0.0),
            ),
        )[:k]
        out: list[RetrievedChunk] = []
        for rank, (cid, score) in enumerate(ordered, start=1):
            hit = merged[cid]
            hit.score = score
            hit.rank = rank
            out.append(hit)
        return out

    # -- pipeline complet -----------------------------------------------
    def search(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        timer: StageTimer | None = None,
    ) -> RetrievalResult:
        mode = mode or self.cfg.retrieval.mode
        timer = timer or StageTimer()
        top_k = top_k or self.cfg.retrieval.top_k_final
        rc = self.cfg.retrieval
        debug: dict = {"mode": mode, "query": query}

        pool = max(top_k, rc.top_k_final, rc.rerank.candidates if rc.rerank.enabled else 0)

        if mode == "dense":
            hits = self.dense(query, pool, timer)
            debug.update({"dense": len(hits)})
        elif mode == "bm25":
            hits = self.lexical(query, pool, timer)
            debug.update({"bm25": len(hits)})
        elif mode in {"hybrid", "hybrid+rerank"}:
            dense_hits = self.dense(query, rc.top_k_dense, timer)
            lexical_hits = self.lexical(query, rc.top_k_bm25, timer)
            with timer.stage("fusion_rrf"):
                hits = self.rrf(dense_hits, lexical_hits, k=pool, rrf_k=rc.rrf_k)
            debug.update(
                {"dense": len(dense_hits), "bm25": len(lexical_hits), "fused": len(hits)}
            )
        else:
            raise ValueError(f"Mode de récupération inconnu : {mode}")

        if mode.endswith("+rerank"):
            hits = self.reranker.rerank(query, hits, top_k, timer)
        else:
            hits = hits[:top_k]
            for rank, hit in enumerate(hits, start=1):
                hit.rank = rank

        for rank, hit in enumerate(hits, start=1):
            hit.rank = rank
        debug["top_articles"] = [h.article for h in hits]
        debug["scores"] = [round(h.score, 4) for h in hits]
        return RetrievalResult(hits=hits, mode=mode, debug=debug)


def hits_to_debug_json(result: RetrievalResult) -> str:
    return json.dumps(
        {"mode": result.mode, "debug": result.debug, "hits": [h.to_dict() for h in result.hits]},
        ensure_ascii=False,
        indent=2,
    )
