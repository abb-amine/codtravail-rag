"""Mémoire conversationnelle + réécriture de requête (RAG conversationnel)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .tracing import StageTimer


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class ConversationMemory:
    max_turns: int = 3
    turns: list[Turn] = field(default_factory=list)

    def add(self, question: str, answer: str) -> None:
        self.turns.append(Turn(question=question, answer=answer))
        self.turns = self.turns[-self.max_turns :]

    def history_text(self, max_chars: int = 1200) -> str:
        lines: list[str] = []
        for turn in self.turns:
            answer = turn.answer.split("Sources :")[0].strip()
            lines.append(f"Q: {turn.question}\nR: {answer[:400]}")
        text = "\n\n".join(lines)
        return text[-max_chars:]

    def reset(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)


REWRITE_PROMPT = """Tu reformules des questions de suivi en une question autonome, en te basant sur l'historique.

Historique de la conversation :
{history}

Question de suivi : {question}

Règles :
- la question reformulée doit être compréhensible seule : remplace les « Et… », « cela », « ce délai » par le sujet explicite dont on parle ;
- conserve la langue d'origine ;
- ne réponds pas à la question, ne commente pas : écris uniquement la question reformulée, sur une seule ligne.
"""


def rewrite_query(
    llm, question: str, memory: ConversationMemory | None, timer: StageTimer
) -> tuple[str, bool]:
    """Renvoie (question_réécrite, réécriture_effectuée)."""
    if not memory or len(memory) == 0:
        return question, False
    prompt = REWRITE_PROMPT.format(history=memory.history_text(), question=question)
    try:
        with timer.stage("query_rewrite", model=llm.name):
            resp = llm.chat(
                [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120
            )
        rewritten = resp.text.strip().strip('"').strip("«»").split("\n")[0].strip()
        if not rewritten or len(rewritten) > 400:
            return question, False
        return rewritten, True
    except Exception:  # noqa: BLE001 - la conversation doit continuer coûte que coûte
        return question, False
