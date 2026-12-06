"""Extraction et vérification des citations d'articles.

Une réponse n'est acceptée que si chaque article cité provient bien du contexte
récupéré. C'est le garde-fou anti-hallucination du système.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_ARTICLE = 589

# « [Article 35] », « articles 34 et 35 », « art. 35 », « [المادة 35] », « المواد 34 و35 »
CITATION_RE = re.compile(
    r"(?:articles?|art\.|الماد(?:ة|تين)|المواد|مادة|الفصل)"
    r"\s*(?:n\s*[°º]?\s*)?"
    r"((?:\d{1,3})(?:\s*(?:,|;|/|et|ou|à|a|و|-|–|—)\s*\d{1,3})*)",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"\d{1,3}")

REFUSAL_MARKERS = (
    "je ne peux pas répondre",
    "je ne peut pas répondre",
    "je ne dispose pas",
    "ne permet pas de répondre",
    "ne permettent pas de répondre",
    "ne contient pas d'information",
    "ne contiennent pas d'information",
    "ne contient pas la réponse",
    "pas d'information à ce sujet",
    "aucun extrait",
    "les extraits fournis ne",
    "لا يمكنني الإجابة",
    "لا أستطيع الإجابة",
    "لا تتوفر",
    "لا تتيح",
    "لا تسمح المقتطفات",
)


def extract_citations(text: str) -> list[int]:
    """Renvoie la liste ordonnée et dédupliquée des numéros d'articles cités."""
    found: list[int] = []
    for match in CITATION_RE.finditer(text or ""):
        for raw in NUMBER_RE.findall(match.group(1)):
            number = int(raw)
            if 1 <= number <= MAX_ARTICLE and number not in found:
                found.append(number)
    return found


def is_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(marker in low for marker in REFUSAL_MARKERS)


@dataclass
class CitationReport:
    cited: list[int] = field(default_factory=list)
    supported: list[int] = field(default_factory=list)
    unsupported: list[int] = field(default_factory=list)
    relevant: list[int] = field(default_factory=list)
    missing_relevant: list[int] = field(default_factory=list)

    @property
    def precision(self) -> float:
        """Part des articles cités qui existent réellement dans le contexte."""
        if not self.cited:
            return 0.0
        return len(self.supported) / len(self.cited)

    @property
    def coverage(self) -> float:
        """Part des articles attendus (golden set) effectivement cités."""
        if not self.relevant:
            return 0.0
        return len([a for a in self.supported if a in self.relevant]) / len(self.relevant)

    @property
    def hallucinated(self) -> bool:
        return bool(self.unsupported)

    def to_dict(self) -> dict:
        return {
            "cited": self.cited,
            "supported": self.supported,
            "unsupported": self.unsupported,
            "relevant": self.relevant,
            "missing_relevant": self.missing_relevant,
            "citation_precision": round(self.precision, 4),
            "citation_coverage": round(self.coverage, 4),
        }


def build_citation_report(
    answer: str, retrieved_articles: list[int], relevant: list[int] | None = None
) -> CitationReport:
    cited = extract_citations(answer)
    retrieved = set(retrieved_articles)
    supported = [a for a in cited if a in retrieved]
    unsupported = [a for a in cited if a not in retrieved]
    relevant = list(relevant or [])
    missing = [a for a in relevant if a not in supported]
    return CitationReport(
        cited=cited,
        supported=supported,
        unsupported=unsupported,
        relevant=relevant,
        missing_relevant=missing,
    )
