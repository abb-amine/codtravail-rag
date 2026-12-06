"""Test d'intégration du pipeline complet, sans Ollama ni réseau.

Embeddings hachés (déterministes) + générateur extractif : on vérifie le
câblage retrieval -> prompt -> citations -> refus, pas la qualité linguistique.
"""

from codtravail_rag.bm25 import BM25
from codtravail_rag.config import load_config
from codtravail_rag.embeddings import HashingEmbedder
from codtravail_rag.ingest import Chunk
from codtravail_rag.llm import ExtractiveLLM
from codtravail_rag.rag import RAGPipeline
from codtravail_rag.retrieval import NoReranker
from codtravail_rag.vectorstore import VectorStore


def _chunk(number: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"doc:a{number:03d}:p01",
        doc_id="doc",
        lang="fr",
        article=number,
        article_label=f"Article {number}",
        text=text,
        embed_text=f"Code du travail. Article {number}.\n{text}",
        section_path="Livre premier > Titre premier",
        page_start=number,
        page_end=number,
        part=1,
        n_parts=1,
        n_chars=len(text),
        source_file="doc.pdf",
        title="Code du travail",
    )


def _pipeline():
    chunks = [
        _chunk(62, "Avant le licenciement, le salarié doit pouvoir se défendre et être entendu "
                   "par l'employeur dans un délai ne dépassant pas huit jours."),
        _chunk(231, "Tout salarié a droit à un congé annuel payé d'un jour et demi de travail "
                    "effectif par mois de service."),
        _chunk(184, "La durée normale de travail est fixée à 44 heures par semaine."),
    ]
    cfg = load_config()
    cfg.llm.provider = "extractive"
    cfg.retrieval.mode = "hybrid"
    embedder = HashingEmbedder(dim=512)
    store = VectorStore.build(
        chunks, embedder.embed_documents([c.embed_text for c in chunks]), embedder.name
    )
    return RAGPipeline(
        cfg,
        embedder=embedder,
        llm=ExtractiveLLM(cfg.refusal_string_fr, cfg.refusal_string_ar),
        store=store,
        bm25=BM25.from_chunks(chunks),
        reranker=NoReranker(),
        traces=False,
    )


def test_pipeline_answers_with_citation():
    pipe = _pipeline()
    answer = pipe.ask("Quel est le délai pour être entendu avant le licenciement ?", mode="hybrid")
    assert not answer.refusal
    assert 62 in answer.articles
    assert answer.citations["supported"]
    assert all(art in answer.articles for art in answer.citations["supported"])
    assert "Article 62" in answer.answer
    assert answer.timings["generation"] >= 0
    assert answer.total_ms > 0


def test_pipeline_refuses_out_of_corpus_question():
    pipe = _pipeline()
    answer = pipe.ask("Quelle est la recette du couscous aux légumes ?", mode="hybrid")
    assert answer.refusal
    assert answer.citations.get("supported") in ([], None) or not answer.citations["supported"]


def test_pipeline_reports_retrieval_debug_and_stats():
    pipe = _pipeline()
    answer = pipe.ask("Quelle est la durée normale du travail ?", mode="dense")
    assert answer.retrieval_debug["mode"] == "dense"
    assert answer.retrieval_debug["top_articles"]
    stats = pipe.stats()
    assert stats["articles_indexed"] == 3
    assert stats["bm25_docs"] == 3
