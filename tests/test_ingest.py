"""Tests du découpage par article."""

from codtravail_rag.ingest import (
    Article,
    _resolve_article_number,
    chunk_articles,
    split_long_text,
)


def _article(number: int, text: str) -> Article:
    return Article(
        doc_id="doc",
        lang="fr",
        number=number,
        text=text,
        page_start=1,
        page_end=1,
        section_path="Livre premier > Titre premier",
        title="Code du travail",
        source_file="doc.pdf",
    )


def test_resolve_article_number_with_footnote():
    assert _resolve_article_number("35", 35) == 35
    assert _resolve_article_number("25635", 256) == 256
    assert _resolve_article_number("32748", 327) == 327
    assert _resolve_article_number("premier", 1) == 1


def test_chunk_articles_one_chunk_per_short_article():
    articles = [_article(1, "Texte de l'article un."), _article(2, "Texte deux.")]
    chunks = chunk_articles(articles, max_chars=1400, overlap_chars=100)
    assert len(chunks) == 2
    assert chunks[0].article == 1
    assert chunks[0].article_label == "Article premier"
    assert chunks[1].chunk_id == "doc:a002:p01"
    assert "Livre premier" in chunks[0].embed_text
    assert chunks[0].n_parts == 1


def test_split_long_text_overlaps():
    text = " ".join(f"Phrase numéro {i} avec du contenu juridique." for i in range(40))
    parts = split_long_text(text, max_chars=300, overlap_chars=80)
    assert len(parts) > 1
    assert all(len(p) <= 400 for p in parts)
    assert parts[0].startswith("Phrase numéro 0")


def test_article_metadata_preserved_for_subchunks():
    long_text = " ".join(f"Alinéa {i} du même article." for i in range(60))
    chunks = chunk_articles([_article(35, long_text)], max_chars=200, overlap_chars=40)
    assert len(chunks) > 1
    assert all(c.article == 35 for c in chunks)
    assert [c.part for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.n_parts == len(chunks) for c in chunks)
