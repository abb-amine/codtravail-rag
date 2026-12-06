"""Tests du prompt (désambiguïsation des citations) et du nettoyage des refus."""

from codtravail_rag.generate import build_messages
from codtravail_rag.rag import _strip_sources_line


def test_prompt_disambiguates_article_number_vs_extract_number():
    messages = build_messages("Quelle est la durée du congé ?", [], "fr", "REFUS", "رفض")
    system = messages[0]["content"]
    assert "[Article N]" in system
    assert "numéro de l'article" in system
    # L'exemple doit être explicite : c'est le correctif de la partie D.
    assert "[2] Article 336" in system and "[Article 2]" in system


def test_arabic_prompt_mentions_article_number():
    messages = build_messages("ما هي مدة العطلة؟", [], "ar", "REFUS", "رفض")
    system = messages[0]["content"]
    assert "[المادة N]" in system
    assert "336" in system


def test_strip_sources_line_on_refusal():
    text = "Je ne peux pas répondre.\n\nSources : Article 12, Article 45"
    assert _strip_sources_line(text) == "Je ne peux pas répondre."
    arabic = "لا يمكنني الإجابة.\n\nالمصادر: المادة 12"
    assert _strip_sources_line(arabic) == "لا يمكنني الإجابة."


def test_strip_sources_line_keeps_body_when_no_sources():
    text = "Le congé est de dix-huit jours [Article 231]."
    assert _strip_sources_line(text) == text
