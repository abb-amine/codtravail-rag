"""Tests BM25 et fusion RRF."""

import numpy as np

from codtravail_rag.bm25 import BM25, tokenize
from codtravail_rag.ingest import Chunk
from codtravail_rag.retrieval import Retriever, RetrievedChunk
from codtravail_rag.vectorstore import VectorStore


def _chunk(cid: str, article: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="doc",
        lang="fr",
        article=article,
        article_label=f"Article {article}",
        text=text,
        embed_text=text,
        section_path="Livre premier",
        page_start=1,
        page_end=1,
        part=1,
        n_parts=1,
        n_chars=len(text),
        source_file="doc.pdf",
        title="Code du travail",
    )


def test_tokenizer_removes_accents_and_stopwords():
    tokens = tokenize("Le délai de préavis est fixé par la convention collective")
    assert "delai" in tokens
    # pluriel/« s » final retiré de façon cohérente à l'indexation et à la requête
    assert "preavi" in tokens
    assert "le" not in tokens and "de" not in tokens


def test_tokenizer_arabic():
    tokens = tokenize("مدة الشغل العادية هي 44 ساعة في الأسبوع")
    assert "مده" in tokens
    assert "ساعه" in tokens  # ة normalisée en ه
    assert "في" not in tokens  # stopword


def test_bm25_ranks_relevant_article_first():
    chunks = [
        _chunk("a1", 1, "Le congé annuel payé est de un jour et demi par mois."),
        _chunk("a2", 2, "La durée du travail est de 44 heures par semaine."),
        _chunk("a3", 3, "Le certificat de travail est délivré dans huit jours."),
    ]
    bm25 = BM25.from_chunks(chunks)
    hits = bm25.search("congé annuel payé", k=2)
    assert hits[0][0] == 0
    assert bm25.search("xyzzy", k=2) == []


def test_rrf_favours_documents_present_in_both_lists():
    chunks = [_chunk(f"a{i}", i, f"texte {i}") for i in range(1, 5)]
    dense = [RetrievedChunk(chunks[0], 0.9, 1, "dense", dense_score=0.9),
             RetrievedChunk(chunks[1], 0.8, 2, "dense", dense_score=0.8),
             RetrievedChunk(chunks[2], 0.7, 3, "dense", dense_score=0.7)]
    lexical = [RetrievedChunk(chunks[3], 12.0, 1, "bm25", bm25_score=12.0),
               RetrievedChunk(chunks[0], 9.0, 2, "bm25", bm25_score=9.0)]
    fused = Retriever.rrf(dense, lexical, k=4, rrf_k=60)
    assert fused[0].chunk.chunk_id == "a1"
    assert fused[0].source == "hybrid"
    assert len(fused) == 4


def test_rrf_tie_break_uses_best_rank():
    chunks = [_chunk(f"a{i}", i, f"texte {i}") for i in range(1, 3)]
    dense = [RetrievedChunk(chunks[0], 0.5, 1, "dense", dense_score=0.5)]
    lexical = [RetrievedChunk(chunks[1], 3.0, 1, "bm25", bm25_score=3.0)]
    fused = Retriever.rrf(dense, lexical, k=2, rrf_k=60)
    assert len(fused) == 2  # égalité parfaite : ordre stable, aucun doublon perdu


def test_vector_store_cosine_search():
    chunks = [_chunk("a1", 1, "congé annuel"), _chunk("a2", 2, "durée du travail")]
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store = VectorStore.build(chunks, vectors, "test")
    hits = store.search(np.asarray([2.0, 0.1], dtype=np.float32), k=1)
    assert hits[0].chunk.chunk_id == "a1"
    assert 0.9 < hits[0].score <= 1.0
