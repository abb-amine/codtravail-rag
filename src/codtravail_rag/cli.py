"""CLI du projet : build | ask | chat | eval | ablate | stats | serve | golden-check | traces."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .bm25 import BM25
from .config import Config, _path, load_config
from .evaluate import (
    comparison_table,
    compute_shares,
    load_golden_set,
    ragas_evaluate,
    retrieval_metrics,
    run_golden,
    save_json,
    save_records_csv,
    stage_breakdown,
)
from .ingest import build_corpus
from .rag import RAGPipeline
from .tracing import flush_tracing, setup_tracing, summarize_traces
from .vectorstore import VectorStore

MODES = ["dense", "bm25", "hybrid", "hybrid+rerank"]


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _results_dir(cfg: Config) -> Path:
    return _path(cfg.evaluation.results_dir)


# ---------------------------------------------------------------------------
def cmd_build(args) -> int:
    from .embeddings import get_embedder

    cfg = load_config(args.config)
    if args.max_chars:
        cfg.chunking.max_chars = args.max_chars
    if args.overlap:
        cfg.chunking.overlap_chars = args.overlap
    print(f"Ingestion de {len(cfg.corpus)} document(s)…")
    chunks, report = build_corpus(cfg)
    print(
        f"{report.n_articles} articles -> {report.n_chunks} chunks "
        f"({report.n_chars} caractères)"
    )
    if report.missing_articles:
        print(f"Articles manquants : {report.missing_articles}")
    embedder = get_embedder(cfg)
    print(f"Embeddings avec {embedder.name}…")
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    store = VectorStore.build(chunks, vectors, embedder.name)
    store.save(cfg.index_path)
    bm25 = BM25.from_chunks(chunks)
    bm25.save(cfg.index_path / "bm25.pkl")
    payload = {
        "timestamp": _stamp(),
        "index_dir": str(cfg.index_path),
        "embedding": embedder.name,
        "vector_store": store.stats(),
        "bm25_docs": len(bm25.chunk_ids),
        "ingest": report.__dict__,
    }
    save_json(_results_dir(cfg) / "build_report.json", payload)
    print(json.dumps(store.stats(), indent=2, ensure_ascii=False))
    print(f"Index écrit dans {cfg.index_path}")
    return 0


def cmd_ask(args) -> int:
    cfg = load_config(args.config)
    pipe = RAGPipeline(cfg)
    answer = pipe.ask(args.question, mode=args.mode, top_k=args.top_k)
    if args.json:
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
        return 0
    _print_answer(answer)
    return 0


def _print_answer(answer) -> None:
    print("\n" + "=" * 78)
    print(f"QUESTION : {answer.question}")
    if answer.rewritten_question:
        print(f"REQUÊTE RÉÉCRITE : {answer.rewritten_question}")
    print("-" * 78)
    print(answer.answer)
    print("-" * 78)
    print(f"Citations vérifiées : {answer.citations.get('supported')}")
    if answer.citations.get("unsupported"):
        print(f"Citations NON présentes dans le contexte : {answer.citations['unsupported']}")
    print(f"Articles récupérés : {answer.articles}")
    print(f"Refus : {answer.refusal} (forcé: {answer.forced_refusal})")
    print(f"Latence : {answer.total_ms:.0f} ms | étapes : {answer.timings}")
    print("=" * 78 + "\n")


def cmd_chat(args) -> int:
    from .memory import ConversationMemory

    cfg = load_config(args.config)
    pipe = RAGPipeline(cfg)
    memory = ConversationMemory(max_turns=cfg.serving.max_history_turns)
    print("Chat conversationnel (Ctrl+C pour quitter).")
    while True:
        try:
            question = input("\nVous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in {"quit", "exit", ":q"}:
            break
        answer = pipe.ask_with_history(question, memory, mode=args.mode)
        _print_answer(answer)
    return 0


def cmd_stats(args) -> int:
    cfg = load_config(args.config)
    pipe = RAGPipeline(cfg)
    print(json.dumps(pipe.stats(), ensure_ascii=False, indent=2))
    return 0


def cmd_golden_check(args) -> int:
    cfg = load_config(args.config)
    golden = load_golden_set(cfg.evaluation.golden_set)
    chunks_path = cfg.index_path / "chunks.jsonl"
    if not chunks_path.exists():
        chunks_path = _path(cfg.chunks_path)
    from .ingest import load_chunks

    articles = {c.article for c in load_chunks(chunks_path)}
    problems = []
    for item in golden:
        missing = [a for a in item.relevant_articles if a not in articles]
        if missing:
            problems.append((item.id, missing))
    print(f"{len(golden)} questions ; {len(articles)} articles indexés")
    if problems:
        for qid, missing in problems:
            print(f"  ! {qid}: articles absents {missing}")
        return 1
    print("Golden set cohérent avec l'index.")
    return 0


def cmd_ablate(args) -> int:
    cfg = load_config(args.config)
    modes = args.modes.split(",") if args.modes else MODES
    setup_tracing(cfg)
    pipe = RAGPipeline(cfg)
    results: dict[str, dict] = {}
    stamp = _stamp()
    for mode in modes:
        records = run_golden(cfg, [mode], pipe, limit=args.limit)[mode]
        metrics = retrieval_metrics(records, k=cfg.evaluation.top_k)
        metrics["stage_breakdown"] = compute_shares(stage_breakdown(records))
        results[mode] = metrics
        save_json(_results_dir(cfg) / f"eval_{mode.replace('+', '_')}_{stamp}.json",
                  {"metrics": metrics, "records": records})
        save_records_csv(_results_dir(cfg) / f"answers_{mode.replace('+', '_')}_{stamp}.csv", records)
    save_json(_results_dir(cfg) / f"ablation_{stamp}.json", results)
    table = comparison_table(results)
    print("\n" + table + "\n")
    (_results_dir(cfg) / f"ablation_{stamp}.md").write_text(table, encoding="utf-8")
    return 0


def cmd_eval(args) -> int:
    cfg = load_config(args.config)
    modes = args.modes.split(",") if args.modes else [cfg.retrieval.mode]
    ragas_modes = [m for m in (args.ragas_modes or "").split(",") if m]
    setup_tracing(cfg)
    pipe = RAGPipeline(cfg)
    stamp = _stamp()
    records_by_mode = run_golden(cfg, modes, pipe, limit=args.limit)

    summary: dict[str, dict] = {}
    for mode, records in records_by_mode.items():
        metrics = retrieval_metrics(records, k=cfg.evaluation.top_k)
        metrics["stage_breakdown"] = compute_shares(stage_breakdown(records))
        summary[mode] = metrics
        safe = mode.replace("+", "_")
        save_json(_results_dir(cfg) / f"eval_{safe}_{stamp}.json",
                  {"metrics": metrics, "records": records})
        save_records_csv(_results_dir(cfg) / f"answers_{safe}_{stamp}.csv", records)

    ragas_results: dict[str, dict] = {}
    for mode in ragas_modes:
        records = records_by_mode.get(mode)
        if records is None:
            continue
        print(f"\nRAGAS sur {len(records)} questions (mode {mode})…", flush=True)
        ragas_results[mode] = ragas_evaluate(records, cfg)
        save_json(
            _results_dir(cfg) / f"ragas_{mode.replace('+', '_')}_{stamp}.json",
            ragas_results[mode],
        )

    traces = summarize_traces(_path(cfg.tracing.jsonl_path))
    payload = {
        "timestamp": stamp,
        "config": {
            "llm": f"{cfg.llm.provider}:{cfg.llm.model}",
            "embedding": f"{cfg.embedding.provider}:{cfg.embedding.model}",
            "top_k": cfg.evaluation.top_k,
            "judge": cfg.evaluation.judge_model,
        },
        "metrics": summary,
        "ragas": ragas_results,
        "traces": traces,
    }
    save_json(_results_dir(cfg) / f"summary_{stamp}.json", payload)
    save_json(_results_dir(cfg) / "latest_summary.json", payload)
    flush_tracing()

    lines = ["# Résultats d'évaluation", "", f"Généré : {stamp}", "",
             comparison_table(summary), ""]
    for mode, res in ragas_results.items():
        scores = res.get("scores", {})
        lines += [f"## RAGAS — `{mode}` ({res.get('n')} questions)", "",
                  "| Métrique | Valeur |", "|---|---|"]
        for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            lines.append(f"| {name} | {scores.get(name, '—')} |")
        lines.append("")
    if traces:
        lines += ["## Traçage — étapes les plus lentes (moyenne)", "",
                  "| Span | n | moyenne (ms) | max (ms) |", "|---|---|---|---|"]
        for name, info in traces.items():
            lines.append(f"| {name} | {info['count']} | {info['mean_ms']} | {info['max_ms']} |")
    report_path = _results_dir(cfg) / f"summary_{stamp}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nRapport : {report_path}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    cfg = load_config(args.config)
    uvicorn.run(
        "codtravail_rag.api:app",
        host=args.host or cfg.serving.host,
        port=args.port or cfg.serving.port,
        log_level="info",
    )
    return 0


def cmd_traces(args) -> int:
    cfg = load_config(args.config)
    summary = summarize_traces(_path(cfg.tracing.jsonl_path))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codtravail-rag", description=__doc__)
    parser.add_argument("--config", default=None, help="chemin de config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="ingestion + embeddings + index FAISS + BM25")
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--overlap", type=int, default=None)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("ask", help="poser une question")
    p.add_argument("question")
    p.add_argument("--mode", choices=MODES, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="chat conversationnel en terminal")
    p.add_argument("--mode", choices=MODES, default=None)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("stats", help="statistiques de l'index")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("golden-check", help="vérifie le golden set vs l'index")
    p.set_defaults(func=cmd_golden_check)

    p = sub.add_parser("ablate", help="compare les modes de récupération (sans RAGAS)")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_ablate)

    p = sub.add_parser("eval", help="évaluation golden set + RAGAS")
    p.add_argument("--modes", default=None)
    p.add_argument("--ragas-modes", default=None, help="modes évalués par RAGAS, ex. hybrid+rerank")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("serve", help="lance l'API FastAPI")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("traces", help="résumé des traces OpenTelemetry")
    p.set_defaults(func=cmd_traces)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:  # console Windows : autorise l'arabe et les accents
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
