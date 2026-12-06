"""Télécharge et vérifie le corpus officiel (Code du travail, loi 65-99).

Le PDF de référence est la version consolidée au 26 octobre 2011 du portail
Adala (ministère de la Justice). Le même fichier est publié par plusieurs
miroirs institutionnels ; on essaie les sources dans l'ordre et on vérifie le
SHA-256 pour garantir la reproductibilité.

Usage :
    python scripts/download_corpus.py            # télécharge si absent
    python scripts/download_corpus.py --force    # force le téléchargement
    python scripts/download_corpus.py --check    # vérifie seulement
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import httpx
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

#: (nom du fichier, [(label source, url), ...], sha256 attendu)
CORPUS = [
    (
        "code_travail_fr.pdf",
        [
            (
                "Adala — portail juridique du ministère de la Justice (source officielle)",
                "https://adala.justice.gov.ma/api/uploads/2024/04/30/code%20du%20travail-1714463246806.pdf",
            ),
            (
                "CRPOS — miroir institutionnel (texte identique)",
                "https://www.crpos.ma/textes-loi/pdf/code_travail_fr.pdf",
            ),
            (
                "Casa Invest — miroir institutionnel (texte identique)",
                "https://casainvest.ma/sites/default/files/Code%20du%20travail.pdf",
            ),
        ],
        "f5766901e5ae5c4f8b6c52152aad95676ebc07322e852b0d2b96dc189be8b0ef",
    ),
]

#: Version arabe (bonus) : même code, texte officiel qui fait foi. Le calque
#: texte de ce PDF est mal kerné (espaces à l'intérieur des mots) ; il faut un
#: OCR pour l'exploiter proprement. URL conservée pour la traçabilité.
ARABIC_URL = "https://dreamjob.ma/wp-content/uploads/2026/05/code-du-travail-maroc-arabe.pdf"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    report = []
    for filename, sources, expected in CORPUS:
        target = RAW / filename
        used_source = None
        if target.exists() and not args.force:
            used_source = "fichier local existant"
        elif not args.check:
            for label, url in sources:
                print(f"Téléchargement : {label}\n  {url}")
                try:
                    with httpx.stream(
                        "GET", url, follow_redirects=True, timeout=120.0
                    ) as resp:
                        resp.raise_for_status()
                        tmp = target.with_suffix(".part")
                        with open(tmp, "wb") as fh:
                            for chunk in resp.iter_bytes():
                                fh.write(chunk)
                    if tmp.stat().st_size < 100_000:
                        raise RuntimeError(f"fichier trop petit ({tmp.stat().st_size} o)")
                    tmp.replace(target)
                    used_source = label
                    break
                except Exception as exc:  # noqa: BLE001
                    print(f"  échec : {exc}")
            if not target.exists():
                print(f"ERREUR : impossible de récupérer {filename}", file=sys.stderr)
                return 1

        actual = sha256(target)
        pages = len(PdfReader(str(target)).pages)
        status = "OK" if actual == expected else "SHA256 DIFFÉRENT"
        print(f"{filename}: {pages} pages, {target.stat().st_size} o, sha256={actual} [{status}]")
        report.append(
            {
                "file": filename,
                "source": used_source or "non téléchargé",
                "url": dict(sources).get(used_source, ""),
                "pages": pages,
                "bytes": target.stat().st_size,
                "sha256": actual,
                "sha256_expected": expected,
                "match": actual == expected,
            }
        )

    (RAW / "PROVENANCE.json").write_text(
        json.dumps({"corpus": report, "arabic_reference_url": ARABIC_URL}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Provenance du corpus",
        "",
        "| Fichier | Pages | Octets | SHA-256 | Source |",
        "|---|---|---|---|---|",
    ]
    for item in report:
        lines.append(
            f"| `{item['file']}` | {item['pages']} | {item['bytes']} | `{item['sha256']}` | {item['source']} |"
        )
    lines += [
        "",
        f"Version arabe de référence (non indexée, OCR nécessaire) : {ARABIC_URL}",
        "",
        "Sources officielles : adala.justice.gov.ma (ministère de la Justice, Maroc).",
    ]
    (RAW / "PROVENANCE.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nProvenance écrite dans {RAW / 'PROVENANCE.md'}")
    return 0 if all(item["match"] for item in report) else 2


if __name__ == "__main__":
    raise SystemExit(main())
