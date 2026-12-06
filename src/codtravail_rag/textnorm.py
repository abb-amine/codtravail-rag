"""Normalisation de texte (français / arabe) et nettoyage des pages PDF."""

from __future__ import annotations

import re
import unicodedata

LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u0153": "oe",
    "\u0152": "OE",
    "\u00e6": "ae",
    "\u00c6": "AE",
}

# Numéros de page isolés, dans toutes les mises en forme observées
PAGE_NUMBER_RE = re.compile(r"^[\s\-–—]*\d{1,3}[\s\-–—]*$")

# Début d'un bloc de notes de bas de page : "35 - Loi n° 48-06 ..."
FOOTNOTE_START_RE = re.compile(
    r"^(?P<num>\d{1,2})\s*[-–—]\s*(?P<rest>[A-ZÉÈÀÂÎÔÛÇ«\"(].*)$"
)
FOOTNOTE_KEYWORDS = (
    "loi",
    "voir",
    "bulletin",
    "dahir",
    "arrêté",
    "arrete",
    "cf",
    "convention",
    "décret",
    "decret",
    "code",
    "ministère",
    "ministere",
    "journal",
    "b.o",
    "circulaire",
    "comparer",
    "sous réserve",
)

# --- Détection de structure (partagée avec l'ingestion) ----------------------
ARTICLE_HEADING_RE = re.compile(
    r"^Article\s+(?P<num>premier|1er|\d{1,6})\s*[:.]?$", re.I
)

# Un en-tête commence toujours par une majuscule dans le PDF source. On
# n'utilise donc PAS ``re.I`` sur le mot-clé : sans cela, une ligne de
# continuation comme « livre II de la présente loi. » (fin d'un titre replié sur
# la ligne suivante) serait prise pour un nouveau « Livre » et polluerait le fil
# d'Ariane de tous les articles suivants.
_ORD = r"premier|Premier|PREMIER"
_ROMAN_OR_DIGIT = r"[IVXLC]+|\d+"

STRUCTURE_HEADERS = (
    (1, re.compile(rf"^(?:Livre|LIVRE)\s+(?:préliminaire|{_ORD}|{_ROMAN_OR_DIGIT})\b")),
    (2, re.compile(rf"^(?:Titre|TITRE)\s+(?:{_ORD}|{_ROMAN_OR_DIGIT})\b")),
    (3, re.compile(rf"^(?:Chapitre|CHAPITRE)\s+(?:{_ORD}|{_ROMAN_OR_DIGIT})\b")),
    (4, re.compile(rf"^(?:Section|SECTION)\s+(?:{_ROMAN_OR_DIGIT})\b")),
    (5, re.compile(rf"^(?:Sous-section|SOUS-SECTION)\s+(?:{_ROMAN_OR_DIGIT})\b")),
    (6, re.compile(rf"^(?:Paragraphe|PARAGRAPHE)\s+(?:{_ORD}|{_ROMAN_OR_DIGIT})\b")),
)


def fix_ligatures(text: str) -> str:
    for src, dst in LIGATURES.items():
        text = text.replace(src, dst)
    return text


def normalize_text(text: str) -> str:
    """Normalisation douce : NFC, ligatures, espaces insécables, espaces multiples."""
    text = unicodedata.normalize("NFC", text)
    text = fix_ligatures(text)
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    text = text.replace("\u00ad", "")  # trait d'union conditionnel
    text = re.sub(r"[ \t]+", " ", text)
    return text


def strip_footnote_block(lines: list[str]) -> list[str]:
    """Tronque une page au début de son bloc de notes de bas de page.

    Les notes du Code (PDF Word d'adala) commencent par ``<n> - <Texte>`` et
    occupent le bas de page. On ne tronque qu'à partir de la seconde moitié de
    la page, pour ne jamais couper un alinéa numéroté légitime, et on exige soit
    un mot-clé juridique, soit une numérotation croissante de notes.
    """
    if len(lines) < 3:
        return lines
    halfway = len(lines) * 0.5
    for idx, line in enumerate(lines):
        if idx < halfway:
            continue
        m = FOOTNOTE_START_RE.match(line.strip())
        if not m:
            continue
        rest = m.group("rest").strip().lower()
        starts_keyword = any(rest.startswith(k) for k in FOOTNOTE_KEYWORDS)
        # Une note de bas de page ne commence jamais par "Article"/un en-tête
        looks_like_body = bool(ARTICLE_HEADING_RE.match(line.strip())) or any(
            rx.match(line.strip()) for _, rx in STRUCTURE_HEADERS
        )
        if looks_like_body:
            continue
        if starts_keyword or idx >= len(lines) - 4:
            return lines[:idx]
    return lines


def clean_page(raw: str) -> list[str]:
    """Nettoie le texte brut d'une page et renvoie ses lignes utiles."""
    text = normalize_text(raw)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    # Numéros de page en tête ou en pied
    while lines and PAGE_NUMBER_RE.match(lines[0]):
        lines.pop(0)
    while lines and PAGE_NUMBER_RE.match(lines[-1]):
        lines.pop()
    lines = strip_footnote_block(lines)
    return lines


def join_lines(lines: list[str]) -> str:
    """Recolle les lignes d'un même article en un paragraphe fluide.

    Les césures du PDF coupent au niveau des traits d'union réels
    (``dommages-\\nintérêts``) : on conserve donc le trait d'union.
    """
    if not lines:
        return ""
    buf: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if buf and buf[-1].endswith("-"):
            buf[-1] = buf[-1] + line
        else:
            buf.append(line)
    text = " ".join(buf)
    text = normalize_text(text)
    text = re.sub(r"\s+([,.;:!?%»])", r"\1", text)
    text = re.sub(r"([«])\s+", r"\1", text)
    return text.strip()


# --------------------------------------------------------------------------
# Détection de langue (FR / AR) — suffisant pour router le prompt
# --------------------------------------------------------------------------
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def detect_lang(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "fr"
    ar = sum(1 for c in letters if ARABIC_RE.match(c))
    return "ar" if ar / len(letters) > 0.3 else "fr"


# --------------------------------------------------------------------------
# Normalisation arabe (utilisée par BM25 et le tokenizer)
# --------------------------------------------------------------------------
AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_TATWEEL_RE = re.compile(r"\u0640")


def normalize_arabic(text: str) -> str:
    """Supprime diacritiques/tatweel et unifie les variantes de lettres.

    Cette normalisation est *uniquement* destinée à l'indexation lexicale
    (BM25) ; le texte affiché et les embeddings gardent la forme d'origine.
    """
    text = AR_DIACRITICS_RE.sub("", text)
    text = AR_TATWEEL_RE.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    text = text.replace("ة", "ه")
    return text
