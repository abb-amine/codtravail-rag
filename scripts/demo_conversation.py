"""Démonstration du RAG conversationnel : mémoire + réécriture de requête.

Exécute trois tours de parole où les questions de suivi (« Et si... ? ») ne sont
compréhensibles qu'avec l'historique, puis enregistre la trace complète dans
``results/conversation_demo.json``.

Usage :
    python scripts/demo_conversation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from codtravail_rag.config import load_config
from codtravail_rag.memory import ConversationMemory
from codtravail_rag.rag import RAGPipeline

TURNS = [
    "Dans quels cas le délai de préavis est-il suspendu ?",
    "Et quelle indemnité est due si ce préavis n'est pas respecté ?",
    "Et en cas de faute grave, le préavis est-il toujours dû ?",
]

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    cfg = load_config()
    pipe = RAGPipeline(cfg)
    memory = ConversationMemory(max_turns=cfg.serving.max_history_turns)
    records = []
    for turn in TURNS:
        answer = pipe.ask_with_history(turn, memory)
        records.append(
            {
                "question": turn,
                "rewritten_question": answer.rewritten_question,
                "answer": answer.answer,
                "cited_articles": answer.citations.get("supported"),
                "retrieved_articles": answer.articles,
                "refusal": answer.refusal,
                "timings": answer.timings,
            }
        )
        print(f"\nQ: {turn}")
        if answer.rewritten_question:
            print(f"   (réécrite: {answer.rewritten_question})")
        print(f"R: {answer.answer}")
    out = ROOT / "results" / "conversation_demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nEnregistré dans {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
