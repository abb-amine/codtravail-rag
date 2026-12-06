"""Partie C — Évaluation : golden set, métriques de récupération et RAGAS.

Trois familles de mesures :
1. **récupération** : hit@k, rappel@k, MRR (calculées sans LLM) ;
2. **citation** : précision des citations (article cité ∈ contexte) et
   couverture (articles attendus effectivement cités) ;
3. **RAGAS** : fidélité, pertinence de la réponse, précision et rappel du
   contexte, jugées par un LLM local (qwen3:8b).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import Config, _path
from .citations import build_citation_report

warnings.filterwarnings("ignore", category=DeprecationWarning)

RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


@dataclass
class GoldenItem:
    id: str
    question: str
    ground_truth: str
    relevant_articles: list[int]
    lang: str = "fr"
    category: str = "factual"
    notes: str = ""


def load_golden_set(path: str | Path) -> list[GoldenItem]:
    path = _path(path)
    items: list[GoldenItem] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            data = json.loads(line)
            data.setdefault("id", f"q{line_no:02d}")
            data.setdefault("lang", "fr")
            data.setdefault("category", "factual")
            data.setdefault("relevant_articles", [])
            data["relevant_articles"] = [int(a) for a in data["relevant_articles"]]
            items.append(GoldenItem(**{k: data[k] for k in GoldenItem.__dataclass_fields__ if k in data}))
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants dupliqués dans le golden set")
    return items


# ---------------------------------------------------------------------------
# Exécution du pipeline sur le golden set
# ---------------------------------------------------------------------------
def run_golden(
    cfg: Config, modes: Iterable[str], pipeline=None, limit: int | None = None
) -> dict[str, list[dict]]:
    from .rag import RAGPipeline

    pipe = pipeline or RAGPipeline(cfg)
    golden = load_golden_set(cfg.evaluation.golden_set)
    if limit:
        golden = golden[:limit]
    # Préchauffage : on calcule une fois les embeddings des questions pour éviter
    # d'alterner les modèles (embedding <-> LLM) à chaque requête sur Ollama.
    try:
        pipe.embedder.embed_documents([g.question for g in golden])
    except Exception as exc:  # noqa: BLE001
        print(f"Préchauffage des embeddings ignoré : {exc}")
    out: dict[str, list[dict]] = {}
    for mode in modes:
        records: list[dict] = []
        for item in golden:
            answer = pipe.ask(item.question, mode=mode, top_k=cfg.evaluation.top_k)
            citations = build_citation_report(
                answer.answer, answer.articles, item.relevant_articles
            ).to_dict()
            records.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "ground_truth": item.ground_truth,
                    "relevant_articles": item.relevant_articles,
                    "lang": item.lang,
                    "category": item.category,
                    "mode": mode,
                    "answer": answer.answer,
                    "refusal": answer.refusal,
                    "forced_refusal": answer.forced_refusal,
                    "citations": citations,
                    "retrieved_articles": answer.articles,
                    "contexts": answer.context_texts,
                    "timings": answer.timings,
                    "total_ms": answer.total_ms,
                    "llm": answer.llm,
                }
            )
            print(
                f"[{mode}] {item.id} -> articles={answer.articles} "
                f"cités={citations.get('supported')} "
                f"(couverture {citations.get('citation_coverage'):.2f}, {answer.total_ms:.0f} ms)",
                flush=True,
            )
        out[mode] = records
    return out


# ---------------------------------------------------------------------------
# Métriques déterministes (sans LLM)
# ---------------------------------------------------------------------------
def _mean(values: list[float]) -> float:
    return round(float(np.mean(values)), 4) if values else 0.0


def retrieval_metrics(records: list[dict], k: int = 5) -> dict:
    """hit@k, recall@k, MRR et taux de refus, sur les questions répondables."""
    answerable = [r for r in records if r["category"] != "insufficient"]
    hits, recalls, mrrs = [], [], []
    for rec in answerable:
        relevant = set(rec["relevant_articles"])
        retrieved = rec["retrieved_articles"][:k]
        found = relevant & set(retrieved)
        hits.append(1.0 if found else 0.0)
        recalls.append(len(found) / len(relevant) if relevant else 0.0)
        rank = next(
            (i for i, art in enumerate(retrieved, start=1) if art in relevant), None
        )
        mrrs.append(1.0 / rank if rank else 0.0)

    citation_prec = [r["citations"].get("citation_precision", 0.0) for r in records]
    citation_cov = [r["citations"].get("citation_coverage", 0.0) for r in records]
    unsupported = [1.0 if r["citations"].get("unsupported") else 0.0 for r in records]
    false_refusals = [1.0 if r["refusal"] else 0.0 for r in answerable]
    insufficient = [r for r in records if r["category"] == "insufficient"]
    correct_refusals = [1.0 if r["refusal"] else 0.0 for r in insufficient]

    latencies = [r["total_ms"] for r in records if r.get("total_ms")]
    return {
        "n": len(records),
        "n_answerable": len(answerable),
        f"hit@{k}": _mean(hits),
        f"recall@{k}": _mean(recalls),
        "mrr": _mean(mrrs),
        "citation_precision": _mean(citation_prec),
        "citation_coverage": _mean(citation_cov),
        "unsupported_citation_rate": _mean(unsupported),
        "false_refusal_rate": _mean(false_refusals),
        "refusal_accuracy": _mean(correct_refusals),
        "mean_latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1) if latencies else 0.0,
    }


def stage_breakdown(records: list[dict]) -> dict[str, dict]:
    """Durée moyenne par étape du pipeline (à partir des timings par requête)."""
    agg: dict[str, list[float]] = {}
    for rec in records:
        for stage, ms in (rec.get("timings") or {}).items():
            agg.setdefault(stage, []).append(float(ms))
    return {
        stage: {
            "mean_ms": round(float(np.mean(values)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
            "share_pct": 0.0,
        }
        for stage, values in sorted(agg.items(), key=lambda kv: -np.mean(kv[1]))
    }


def compute_shares(breakdown: dict[str, dict]) -> dict[str, dict]:
    total = sum(v["mean_ms"] for v in breakdown.values()) or 1.0
    for value in breakdown.values():
        value["share_pct"] = round(100.0 * value["mean_ms"] / total, 1)
    return breakdown


# ---------------------------------------------------------------------------
# RAGAS
# ---------------------------------------------------------------------------
def _ragas_llm(cfg: Config):
    from langchain_ollama import ChatOllama

    if cfg.evaluation.judge_provider != "ollama":
        raise ValueError("Seul le juge Ollama est implémenté (voie locale).")
    return ChatOllama(
        model=cfg.evaluation.judge_model,
        base_url=cfg.evaluation.judge_base_url,
        temperature=0,
        num_ctx=cfg.llm.num_ctx,
        reasoning=False,
    )


def _ragas_embeddings(cfg: Config):
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=cfg.embedding.model, base_url=cfg.embedding.base_url
    )


def ragas_evaluate(records: list[dict], cfg: Config) -> dict:
    """Calcule les 4 métriques RAGAS sur les questions répondables."""
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )
    from ragas.run_config import RunConfig

    usable = [r for r in records if r["category"] != "insufficient" and not r["refusal"]]
    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        for r in usable
    ]
    if not samples:
        return {"scores": {}, "per_sample": [], "n": 0, "skipped": "aucun échantillon"}

    started = time.perf_counter()
    result = evaluate(
        EvaluationDataset(samples=samples),
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=LangchainLLMWrapper(_ragas_llm(cfg)),
        embeddings=LangchainEmbeddingsWrapper(_ragas_embeddings(cfg)),
        run_config=RunConfig(
            max_workers=cfg.evaluation.ragas_max_workers,
            timeout=cfg.evaluation.ragas_timeout,
        ),
        show_progress=True,
        raise_exceptions=False,
    )
    df = result.to_pandas()
    scores = {}
    for metric in RAGAS_METRICS:
        if metric in df.columns:
            scores[metric] = round(float(np.nanmean(df[metric].astype(float))), 4)

    per_sample = []
    for i, row in df.iterrows():
        rec = usable[int(i)]
        entry = {"id": rec["id"], "question": rec["question"]}
        for metric in RAGAS_METRICS:
            if metric in df.columns:
                value = row[metric]
                entry[metric] = None if value is None or (
                    isinstance(value, float) and math.isnan(value)
                ) else round(float(value), 4)
        per_sample.append(entry)

    return {
        "scores": scores,
        "per_sample": per_sample,
        "n": len(usable),
        "excluded_refusals": [r["id"] for r in records if r["refusal"]],
        "duration_s": round(time.perf_counter() - started, 1),
        "judge": f"{cfg.evaluation.judge_provider}:{cfg.evaluation.judge_model}",
        "embedding": cfg.embedding.model,
    }


# ---------------------------------------------------------------------------
# Sauvegarde et restitution
# ---------------------------------------------------------------------------
def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def save_records_csv(path: Path, records: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "id", "question", "category", "relevant_articles", "retrieved_articles",
        "refusal", "answer", "citation_precision", "citation_coverage",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "id": rec["id"],
                    "question": rec["question"],
                    "category": rec["category"],
                    "relevant_articles": "|".join(map(str, rec["relevant_articles"])),
                    "retrieved_articles": "|".join(map(str, rec["retrieved_articles"])),
                    "refusal": rec["refusal"],
                    "answer": rec["answer"],
                    "citation_precision": rec["citations"].get("citation_precision", 0),
                    "citation_coverage": rec["citations"].get("citation_coverage", 0),
                }
            )


def comparison_table(results: dict[str, dict], key_metric: str = "hit@5") -> str:
    """Tableau Markdown de comparaison des modes (ablation)."""
    modes = list(results.keys())
    metric_names = [
        key_metric, "recall@5", "mrr", "citation_precision",
        "citation_coverage", "unsupported_citation_rate", "mean_latency_ms",
    ]
    header = "| Métrique | " + " | ".join(f"`{m}`" for m in modes) + " |"
    sep = "|---" * (len(modes) + 1) + "|"
    lines = [header, sep]
    for metric in metric_names:
        row = [f"**{metric}**"]
        for mode in modes:
            value = results[mode].get(metric)
            row.append("—" if value is None else str(value))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
