"""Tests de normalisation et de nettoyage des pages."""

from codtravail_rag.textnorm import (
    clean_page,
    detect_lang,
    join_lines,
    normalize_arabic,
    normalize_text,
)


def test_ligatures_and_spaces():
    assert normalize_text("e\ufb03cacit\u00e9") == "efficacité"
    assert normalize_text("a\u00a0b   c") == "a b c"
    assert normalize_text("œuvre") == "oeuvre"


def test_detect_lang():
    assert detect_lang("Quelle est la durée du congé ?") == "fr"
    assert detect_lang("ما هي مدة العطلة السنوية؟") == "ar"
    assert detect_lang("Article 231") == "fr"


def test_normalize_arabic():
    assert normalize_arabic("الْأَجِير") == "الاجير"
    assert normalize_arabic("إجازة") == "اجازه"


def test_clean_page_removes_page_number_and_footnotes():
    raw = """ -34 -
Section II : Des modes de cessation
Article 61
En cas de faute grave, le salarié peut être licencié.
34 - Loi n° 48-06 portant suppression du service militaire.
35 - Bulletin Officiel n° 5210 du 6 mai 2004, p. 600.
"""
    lines = clean_page(raw)
    assert "-34 -" not in lines
    assert any("faute grave" in line for line in lines)
    assert not any("Loi n° 48-06" in line for line in lines)


def test_join_lines_keeps_hyphenated_compounds():
    assert join_lines(["dommages-", "intérêts versés"]) == "dommages-intérêts versés"
    assert join_lines(["Le contrat est", "conclu."]) == "Le contrat est conclu."
