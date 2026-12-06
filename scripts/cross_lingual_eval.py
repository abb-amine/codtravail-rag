"""Expérience : le choix d'un embedding multilingue est-il justifié ?

On compare trois systèmes de récupération sur **cinq questions arabes** dont la
réponse se trouve dans le corpus **français** :

1. ``bge-m3`` (multilingue, utilisé par le système) ;
2. ``sentence-camembert-base`` (modèle français monolingue) ;
3. BM25 (lexical, sans aucun alignement cross-lingue).

Métriques : hit@1, hit@5 et MRR au niveau *article* (le premier chunk dont
l'article appartient à l'ensemble des articles pertinents).

Sortie : ``results/cross_lingual.json`` + tableau Markdown sur stdout.

Usage :
    python scripts/cross_lingual_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from codtravail_rag.bm25 import BM25
from codtravail_rag.config import _path, load_config
from codtravail_rag.embeddings import get_embedder
from codtravail_rag.vectorstore import VectorStore

ROOT = Path(__file__).resolve().parents[1]

# (question arabe, articles pertinents, article de référence pour le rapport)
ARABIC_QUESTIONS: list[tuple[str, list[int]]] = [
    ("ما هي المدة القانونية للعمل الأسبوعية بالنسبة للأجراء في الأنشطة غير الفلاحية؟", [184]),
    ("كم يوما يستفيد الأجير من العطلة السنوية المؤدى عنها عن كل شهر من الشغل؟", [231]),
    ("ما هي مدة عطلة الأمومة التي تستفيد منها الأجيرة؟", [152]),
    ("ما هي مدة فترة الاختبار بالنسبة للإطار في عقد الشغل غير محدد المدة؟", [14]),
    ("ما هو السن الأدنى لقبول الأجراء القاصرين في المقاولات؟", [143]),
]


class SentenceTransformerEmbedder:
    """Adaptateur minimal pour comparer un modèle HuggingFace local."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = f"st:{model_name}"
        self.model = SentenceTransformer(model_name)
        self._dim = int(self.model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts):
        return np.asarray(
            self.model.encode(
                list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )

    def embed_query(self, text: str):
        return self.model.encode([text], normalize_embeddings=True)[0]


def article_ranks(hits, targets: list[int]) -> list[int]:
    """Rang (1-based) de chaque article pertinent, au niveau article."""
    ranks: dict[int, int] = {}
    for position, hit in enumerate(hits, start=1):
        art = hit.chunk.article
        if art in targets and art not in ranks:
            ranks[art] = position
    return sorted(ranks.values())


def score(ranks: list[int]) -> dict:
    if not ranks:
        return {"hit@1": 0.0, "hit@5": 0.0, "mrr": 0.0}
    return {
        "hit@1": 1.0 if ranks[0] == 1 else 0.0,
        "hit@5": 1.0 if ranks[0] <= 5 else 0.0,
        "mrr": round(1.0 / ranks[0], 4),
    }


def evaluate_system(name: str, search_fn) -> dict:
    per_question = []
    for question, targets in ARABIC_QUESTIONS:
        hits = search_fn(question, 10)
        ranks = article_ranks(hits, targets)
        row = {
            "question": question,
            "targets": targets,
            "first_rank": ranks[0] if ranks else None,
            "top5_articles": [h.chunk.article for h in hits[:5]],
            **score(ranks),
        }
        per_question.append(row)
        print(f"  {name}: {question[:50]}… -> rang {row['first_rank']}", flush=True)
    agg = {
        metric: round(float(np.mean([q[metric] for q in per_question])), 4)
        for metric in ("hit@1", "hit@5", "mrr")
    }
    return {"system": name, "aggregate": agg, "questions": per_question}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    cfg = load_config()
    store = VectorStore.load(_path(cfg.index_dir))
    chunks = store.chunks
    print(f"{len(chunks)} chunks chargés ({store.meta['model']}, {store.dim} dims)")

    results: list[dict] = []

    # 1. bge-m3 : on réutilise les vecteurs de l'index principal.
    embedder = get_embedder(cfg)
    results.append(
        evaluate_system(
            "bge-m3 (multilingue, 1024d)",
            lambda q, k: store.search(embedder.embed_query(q), k),
        )
    )

    # 2. Modèle français monolingue : nécessite de recalculer les vecteurs.
    try:
        camembert = SentenceTransformerEmbedder("dangvantuan/sentence-camembert-base")
        vectors = camembert.embed_documents([c.embed_text for c in chunks])
        fr_store = VectorStore.build(chunks, vectors, camembert.name)
        results.append(
            evaluate_system(
                "sentence-camembert (français seul, 768d)",
                lambda q, k: fr_store.search(camembert.embed_query(q), k),
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Comparaison camembert ignorée : {exc}", flush=True)

    # 3. BM25 : alignement lexical nul entre l'arabe et le français.
    bm25_path = _path(cfg.index_dir) / "bm25.pkl"
    if bm25_path.exists():
        bm25 = BM25.load(bm25_path)

        def bm25_search(query: str, k: int):
            return [SimpleNamespace(chunk=chunks[idx]) for idx, _ in bm25.search(query, k)]

        results.append(evaluate_system("BM25 (lexical, aucun alignement)", bm25_search))

    table = ["| Système | hit@1 | hit@5 | MRR |", "|---|---|---|---|"]
    for res in results:
        agg = res["aggregate"]
        table.append(
            f"| {res['system']} | {agg['hit@1']:.2f} | {agg['hit@5']:.2f} | {agg['mrr']:.3f} |"
        )
    markdown = "\n".join(table)
    print("\n" + markdown)

    out = ROOT / "results" / "cross_lingual.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "corpus": [str(p) for p in cfg.corpus_paths],
                "results": results,
                "markdown": markdown,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nRésultats écrits dans {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
