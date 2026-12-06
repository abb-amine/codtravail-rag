"""Orchestration du pipeline RAG : retrieval -> prompt -> génération -> citations."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .bm25 import BM25
from .citations import CitationReport, build_citation_report, is_refusal
from .config import Config, load_config
from .embeddings import get_embedder
from .generate import build_messages, generate
from .ingest import load_chunks
from .llm import get_llm
from .memory import ConversationMemory, rewrite_query
from .retrieval import Retriever, RetrievedChunk, get_reranker
from .textnorm import detect_lang
from .tracing import StageTimer, flush_tracing, get_tracer, setup_tracing
from .vectorstore import VectorStore

log = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    lang: str = "fr"
    refusal: bool = False
    forced_refusal: bool = False
    rewritten_question: str | None = None
    citations: dict = field(default_factory=dict)
    contexts: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    total_ms: float = 0.0
    llm: dict = field(default_factory=dict)
    retrieval_debug: dict = field(default_factory=dict)

    @property
    def articles(self) -> list[int]:
        return [c["article"] for c in self.contexts]

    @property
    def context_texts(self) -> list[str]:
        return [c["text"] for c in self.contexts]

    def to_dict(self) -> dict:
        data = asdict(self)
        # Champs dérivés pratiques pour l'API et les exports JSON.
        data["articles"] = self.articles
        data["context_texts"] = self.context_texts
        return data


# Ligne finale « Sources : Article 12, Article 45 » (FR/AR).
SOURCES_LINE_RE = re.compile(r"^[ \t]*(?:sources?|المصادر|المراجع)[ \t]*:.*$", re.I | re.M)


def _strip_sources_line(text: str) -> str:
    """Retire la ligne « Sources : … » (un refus ne cite aucune source)."""
    cleaned = SOURCES_LINE_RE.sub("", text)
    return re.sub(r"\n{2,}", "\n", cleaned).strip()


class RAGPipeline:
    """Pipeline réutilisable (API, CLI, évaluation)."""

    def __init__(
        self,
        cfg: Config | None = None,
        embedder=None,
        llm=None,
        store: VectorStore | None = None,
        bm25: BM25 | None = None,
        reranker=None,
        traces: bool = True,
    ):
        self.cfg = cfg or load_config()
        if traces:
            setup_tracing(self.cfg)
        self.embedder = embedder or get_embedder(self.cfg)
        self.llm = llm or get_llm(self.cfg)
        self.store = store or self._load_store()
        self.bm25 = bm25 if bm25 is not None else self._load_bm25()
        self.reranker = reranker or get_reranker(self.cfg, self.llm)
        self.retriever = Retriever(
            self.store, self.bm25, self.embedder, self.cfg, self.reranker
        )

    # -- chargement -----------------------------------------------------
    def _load_store(self) -> VectorStore:
        index_dir = self.cfg.index_path
        if not (index_dir / "meta.json").exists():
            raise FileNotFoundError(
                f"Index introuvable dans {index_dir}. Lancez `python -m codtravail_rag.cli build`."
            )
        return VectorStore.load(index_dir)

    def _load_bm25(self) -> BM25 | None:
        path = self.cfg.index_path / "bm25.pkl"
        if path.exists():
            try:
                return BM25.load(path)
            except Exception as exc:  # noqa: BLE001
                log.warning("BM25 illisible (%s), reconstruction", exc)
        try:
            bm25 = BM25.from_chunks(self.store.chunks)
            bm25.save(path)
            return bm25
        except Exception as exc:  # noqa: BLE001
            log.warning("BM25 indisponible: %s", exc)
            return None

    # -- requête --------------------------------------------------------
    def ask(
        self,
        question: str,
        mode: str | None = None,
        top_k: int | None = None,
        memory: ConversationMemory | None = None,
        rewrite: bool = True,
    ) -> Answer:
        question = (question or "").strip()
        timer = StageTimer(get_tracer(), attrs={"mode": mode or self.cfg.retrieval.mode})
        lang = detect_lang(question)
        search_query = question
        rewritten: str | None = None
        if memory is not None and rewrite:
            search_query, did = rewrite_query(self.llm, question, memory, timer)
            if did and search_query.strip() != question.strip():
                rewritten = search_query

        result = self.retriever.search(
            search_query, mode=mode, top_k=top_k, timer=timer
        )

        if not result.hits:
            answer_text = (
                self.cfg.refusal_string_ar if lang == "ar" else self.cfg.refusal_string_fr
            )
            answer = Answer(
                question=question,
                answer=answer_text,
                mode=result.mode,
                lang=lang,
                refusal=True,
                rewritten_question=rewritten,
                citations=CitationReport().to_dict(),
                contexts=[],
                timings=timer.timings,
                total_ms=timer.total_ms(),
                retrieval_debug=result.debug,
            )
            flush_tracing()
            return answer

        with timer.stage("prompt_build", contexts=len(result.hits)):
            messages = build_messages(
                search_query,
                result.hits,
                lang,
                self.cfg.refusal_string_fr,
                self.cfg.refusal_string_ar,
            )

        resp = generate(
            self.llm,
            messages,
            timer,
            temperature=self.cfg.llm.temperature,
            max_tokens=self.cfg.llm.max_tokens,
        )
        text = resp.text.strip()
        refusal = is_refusal(text)
        if refusal:
            # Un refus ne doit jamais porter de ligne « Sources : … » : elle
            # ferait croire à une réponse sourcée (cf. question « contexte
            # insuffisant » du TP).
            text = _strip_sources_line(text)
        with timer.stage("citation_check"):
            report = build_citation_report(text, [h.article for h in result.hits])

        forced = False
        if not refusal and self.cfg.require_citation and not report.supported:
            forced = True
            refusal = True
            text = (
                self.cfg.refusal_string_ar if lang == "ar" else self.cfg.refusal_string_fr
            )

        answer = Answer(
            question=question,
            answer=text,
            mode=result.mode,
            lang=lang,
            refusal=refusal,
            forced_refusal=forced,
            rewritten_question=rewritten,
            citations=report.to_dict(),
            contexts=[h.to_dict() for h in result.hits],
            timings=timer.timings,
            total_ms=timer.total_ms(),
            llm={
                "model": resp.model,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "duration_s": round(resp.duration_s, 3),
                **resp.meta,
            },
            retrieval_debug=result.debug,
        )
        flush_tracing()
        return answer

    def ask_with_history(
        self, question: str, memory: ConversationMemory, mode: str | None = None
    ) -> Answer:
        answer = self.ask(question, mode=mode, memory=memory)
        memory.add(question, answer.answer)
        return answer

    # -- introspection --------------------------------------------------
    def stats(self) -> dict:
        return {
            "embedding": getattr(self.embedder, "name", "?"),
            "llm": getattr(self.llm, "name", "?"),
            "reranker": getattr(self.reranker, "name", "?"),
            "mode": self.cfg.retrieval.mode,
            "top_k": self.cfg.retrieval.top_k_final,
            "vector_store": self.store.stats(),
            "bm25_docs": len(self.bm25.chunk_ids) if self.bm25 else 0,
            "articles_indexed": len({c.article for c in self.store.chunks}),
        }


def pipeline_from_config(path: str | Path | None = None, **kwargs) -> RAGPipeline:
    return RAGPipeline(load_config(path), **kwargs)
