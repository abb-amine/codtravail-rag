"""Partie A — Ingestion offline : PDF -> articles -> chunks avec métadonnées.

Le Code du travail est structuré en **articles numérotés** (1 à 589), eux-mêmes
rangés dans une hiérarchie Livre > Titre > Chapitre > Section. On découpe donc
le texte *par article* (l'unité de sens du texte juridique), puis on ne
sous-découpe que les articles trop longs, en conservant l'étiquette d'article
sur chaque sous-chunk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from .textnorm import (
    ARTICLE_HEADING_RE as ARTICLE_RE,
    STRUCTURE_HEADERS as HEADER_RES,
    clean_page,
    join_lines,
    normalize_text,
)

log = logging.getLogger(__name__)

MAX_ARTICLE = 589
#: Article abrogé par la loi n° 48-06 (suppression du service militaire) : le
#: PDF ne contient que son intitulé, sans corps de texte.
ABROGATED_ARTICLES = {256}
STOP_MARKERS = ("TABLE DES MATIÈRES", "TABLE DES MATIERES")

_SENT_SPLIT_RE = re.compile(r"(?<=[.;:!?])\s+")


@dataclass
class Article:
    doc_id: str
    lang: str
    number: int
    text: str
    page_start: int
    page_end: int
    section_path: str = ""
    title: str = ""
    source_file: str = ""

    @property
    def label(self) -> str:
        return "Article premier" if self.number == 1 else f"Article {self.number}"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    lang: str
    article: int
    article_label: str
    text: str
    embed_text: str
    section_path: str
    page_start: int
    page_end: int
    part: int
    n_parts: int
    n_chars: int
    source_file: str
    title: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestReport:
    documents: list[dict] = field(default_factory=list)
    n_articles: int = 0
    n_chunks: int = 0
    n_chars: int = 0
    missing_articles: list[int] = field(default_factory=list)
    abrogated_articles: list[int] = field(default_factory=list)
    duplicate_articles: list[int] = field(default_factory=list)
    longest_articles: list[dict] = field(default_factory=list)
    per_lang: dict[str, int] = field(default_factory=dict)


def _resolve_article_number(raw: str, expected: int) -> int:
    """Résout ``Article 25635`` (numéro + appel de note collé) en 256."""
    if raw.lower() in {"premier", "1er"}:
        return 1
    digits = raw
    candidate = int(digits)
    if 1 <= candidate <= MAX_ARTICLE and candidate >= max(1, expected - 2):
        return candidate
    for cut in range(1, len(digits)):
        candidate = int(digits[:-cut])
        if 1 <= candidate <= MAX_ARTICLE and candidate >= max(1, expected - 2):
            return candidate
    return int(digits[:3]) if len(digits) > 3 else int(digits)


def _update_sections(stack: list[tuple[int, str]], line: str) -> None:
    for level, regex in HEADER_RES:
        if regex.match(line):
            # Un appel de note collé au titre (« des salariés37 ») n'a rien à
            # faire dans le fil d'Ariane ; les vrais numéros sont précédés d'un
            # espace (« Chapitre 12 »).
            title = re.sub(r"(?<=[^\W\d_])\d{1,3}$", "", line.strip())
            if len(title) > 120:
                return
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            return


def parse_pdf(
    path: str | Path, doc_id: str, lang: str = "fr", title: str = ""
) -> tuple[list[Article], dict]:
    """Extrait les articles d'un PDF et renvoie (articles, statistiques)."""
    path = Path(path)
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # pragma: no cover - PDF corrompu marginal
            log.warning("Extraction impossible page %s: %s", len(pages) + 1, exc)
            pages.append("")

    articles: list[Article] = []
    stack: list[tuple[int, str]] = []
    current: dict | None = None
    expected = 1
    stopped = False
    skipped_preamble_lines = 0
    skip_wrapped_header = False

    def flush() -> None:
        nonlocal current
        if not current:
            return
        text = join_lines(current["lines"])
        number = current["number"]
        if number is not None and len(text) >= 10:
            articles.append(
                Article(
                    doc_id=doc_id,
                    lang=lang,
                    number=number,
                    text=text,
                    page_start=current["page_start"],
                    page_end=current["page_end"],
                    section_path=current["section_path"],
                    title=title,
                    source_file=path.name,
                )
            )
        current = None

    for page_idx, raw in enumerate(pages, start=1):
        lines = clean_page(raw)
        for line in lines:
            if any(marker in line.upper() for marker in STOP_MARKERS):
                stopped = True
                break
            m = ARTICLE_RE.match(line)
            if m:
                flush()
                number = _resolve_article_number(m.group("num"), expected)
                expected = max(expected, number + 1)
                current = {
                    "number": number,
                    "lines": [],
                    "page_start": page_idx,
                    "page_end": page_idx,
                    # La hiérarchie est figée à l'ouverture de l'article : les
                    # en-têtes rencontrés ensuite appartiennent à l'article suivant.
                    "section_path": " > ".join(t for _, t in stack),
                }
                continue
            if current is None:
                skipped_preamble_lines += 1
                _update_sections(stack, line)
                skip_wrapped_header = False
                continue
            is_header = any(rx.match(line) for _, rx in HEADER_RES)
            if is_header and not line[0].islower():
                _update_sections(stack, line)
                # Un en-tête de structure clôt le corps de l'article précédent
                current["page_end"] = page_idx
                current["lines"].append("")
                # Le titre peut être replié sur la ligne suivante : on ignore
                # cette continuation (« livre II de la présente loi. ») pour ne
                # pas l'ajouter au corps de l'article courant.
                skip_wrapped_header = True
                continue
            if skip_wrapped_header:
                skip_wrapped_header = False
                if line[:1].islower() and len(line) < 90:
                    # Continuation du titre : elle complète le fil d'Ariane mais
                    # n'appartient pas au corps de l'article.
                    if stack:
                        stack[-1] = (stack[-1][0], f"{stack[-1][1]} {line}".strip())
                    continue
            _update_sections(stack, line)
            current["lines"].append(line)
            current["page_end"] = page_idx
        if stopped:
            break
    flush()

    # Dédoublonnage (un même article peut apparaître dans un sommaire)
    seen: set[int] = set()
    unique: list[Article] = []
    duplicates: list[int] = []
    for art in articles:
        if art.number in seen:
            duplicates.append(art.number)
            continue
        seen.add(art.number)
        unique.append(art)
    unique.sort(key=lambda a: a.number)

    stats = {
        "file": path.name,
        "doc_id": doc_id,
        "pages": len(pages),
        "chars": sum(len(p) for p in pages),
        "articles": len(unique),
        "duplicates": duplicates,
        "skipped_preamble_lines": skipped_preamble_lines,
        "sha256": sha256_file(path),
    }
    return unique, stats


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Découpe un article long en fenêtres de phrases avec recouvrement."""
    if len(text) <= max_chars:
        return [text]
    sentences = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:  # phrase démesurée : coupe dure
            if current:
                chunks.append(current.strip())
                current = ""
            for i in range(0, len(sentence), max_chars):
                chunks.append(sentence[i : i + max_chars].strip())
            continue
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current.strip())
            tail = current[-overlap_chars:]
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = f"{tail} {sentence}".strip()
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]


def chunk_articles(
    articles: Iterable[Article], max_chars: int = 1400, overlap_chars: int = 180
) -> list[Chunk]:
    """Transforme les articles en chunks prêts pour l'indexation."""
    chunks: list[Chunk] = []
    for art in articles:
        parts = split_long_text(art.text, max_chars, overlap_chars)
        n_parts = len(parts)
        for idx, part in enumerate(parts, start=1):
            breadcrumb = (
                f"{art.title}. {art.section_path}." if art.section_path else f"{art.title}."
            )
            embed_text = (
                f"{breadcrumb} {art.label}.\n{part}" if breadcrumb else f"{art.label}.\n{part}"
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{art.doc_id}:a{art.number:03d}:p{idx:02d}",
                    doc_id=art.doc_id,
                    lang=art.lang,
                    article=art.number,
                    article_label=art.label,
                    text=part,
                    embed_text=embed_text,
                    section_path=art.section_path,
                    page_start=art.page_start,
                    page_end=art.page_end,
                    part=idx,
                    n_parts=n_parts,
                    n_chars=len(part),
                    source_file=art.source_file,
                    title=art.title,
                )
            )
    return chunks


def build_corpus(cfg) -> tuple[list[Chunk], IngestReport]:
    """Pipeline complet d'ingestion : PDF(s) -> chunks.jsonl + rapport."""
    report = IngestReport()
    all_chunks: list[Chunk] = []
    for idx, corpus_file in enumerate(cfg.corpus):
        pdf_path = cfg.corpus_paths[idx]
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Corpus introuvable : {pdf_path}. Lancez `python scripts/download_corpus.py`."
            )
        articles, stats = parse_pdf(
            pdf_path, corpus_file.doc_id, corpus_file.lang, corpus_file.title
        )
        if corpus_file.sha256 and stats["sha256"] != corpus_file.sha256:
            log.warning(
                "SHA256 différent de la référence pour %s (attendu %s, obtenu %s)",
                pdf_path.name,
                corpus_file.sha256,
                stats["sha256"],
            )
        chunks = chunk_articles(
            articles, cfg.chunking.max_chars, cfg.chunking.overlap_chars
        )
        all_chunks.extend(chunks)
        found = {a.number for a in articles}
        missing = [
            n
            for n in range(1, max(found) + 1)
            if n not in found and n not in ABROGATED_ARTICLES
        ]
        report.documents.append({**stats, "chunks": len(chunks), "missing": missing})
        report.n_articles += len(articles)
        report.n_chunks += len(chunks)
        report.n_chars += sum(a.n_chars for a in chunks)
        report.missing_articles.extend(missing)
        abrogated = sorted(
            n for n in ABROGATED_ARTICLES if n not in found and n <= max(found)
        )
        report.abrogated_articles.extend(abrogated)
        report.duplicate_articles.extend(stats["duplicates"])
        report.per_lang[corpus_file.lang] = (
            report.per_lang.get(corpus_file.lang, 0) + len(chunks)
        )
        longest = sorted(articles, key=lambda a: len(a.text), reverse=True)[:5]
        report.longest_articles.extend(
            {"article": a.number, "chars": len(a.text), "parts": len(split_long_text(a.text, cfg.chunking.max_chars, cfg.chunking.overlap_chars))}
            for a in longest
        )

    chunks_path = Path(cfg.chunks_path)
    if not chunks_path.is_absolute():
        from .config import _path

        chunks_path = _path(cfg.chunks_path)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    report_path = Path(cfg.ingest_report)
    if not report_path.is_absolute():
        from .config import _path

        report_path = _path(cfg.ingest_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return all_chunks, report


def load_chunks(path: str | Path) -> list[Chunk]:
    """Recharge les chunks depuis ``chunks.jsonl``."""
    chunks: list[Chunk] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks


def chunks_to_langchain_documents(chunks: list[Chunk]):
    """Convertit les chunks en ``Document`` LangChain (métadonnées exploitables)."""
    from langchain_core.documents import Document

    return [
        Document(
            page_content=c.text,
            metadata={
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "lang": c.lang,
                "article": c.article,
                "article_label": c.article_label,
                "section_path": c.section_path,
                "page": c.page_start,
                "source_file": c.source_file,
            },
        )
        for c in chunks
    ]
