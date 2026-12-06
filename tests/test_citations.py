"""Tests d'extraction et de vérification des citations."""

from codtravail_rag.citations import build_citation_report, extract_citations, is_refusal


def test_extract_simple_citations():
    assert extract_citations("Le délai est de 8 jours [Article 62].") == [62]
    assert extract_citations("Voir article 231 du Code.") == [231]
    assert extract_citations("Conformément à l'art. 53, alinéa 2.") == [53]


def test_extract_multiple_and_deduplicate():
    text = "Selon les articles 52 et 53, puis [Article 231] et encore l'article 53."
    assert extract_citations(text) == [52, 53, 231]


def test_extract_arabic_citations():
    assert extract_citations("تحدد المدة في 44 ساعة [المادة 184].") == [184]
    assert extract_citations("حسب المادة 231، يستفيد الأجير.") == [231]


def test_extract_ignores_out_of_range():
    assert extract_citations("Voir l'article 9999.") == []


def test_refusal_detection():
    assert is_refusal("Je ne peux pas répondre à cette question à partir des extraits.")
    assert is_refusal("لا يمكنني الإجابة على هذا السؤال.")
    assert not is_refusal("Le congé est de dix-huit jours [Article 231].")


def test_citation_report_precision_and_coverage():
    answer = "Le délai est de 8 jours [Article 62]. Voir aussi [Article 71] et [Article 63]."
    report = build_citation_report(answer, retrieved_articles=[62, 63], relevant=[62, 64])
    assert report.cited == [62, 71, 63]
    assert report.supported == [62, 63]
    assert report.unsupported == [71]
    assert report.precision == 2 / 3
    assert report.coverage == 0.5
    assert report.missing_relevant == [64]
