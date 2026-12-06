"""Partie B — Composition du prompt et génération avec citations.

Le prompt impose trois contraintes : répondre *uniquement* depuis les extraits,
citer chaque règle par ``[Article N]``, et refuser explicitement quand le
contexte est insuffisant.
"""

from __future__ import annotations

from typing import Sequence

from .llm import LLMResponse, Message
from .retrieval import RetrievedChunk
from .tracing import StageTimer

MAX_CONTEXT_CHARS = 7000

SYSTEM_FR = """Tu es un assistant juridique spécialisé dans le Code du travail marocain (loi n° 65-99).

RÈGLES ABSOLUES :
1. Réponds UNIQUEMENT à partir des extraits fournis ci-dessous. N'utilise aucune connaissance extérieure.
2. Chaque règle de droit doit être suivie de la citation de l'ARTICLE, sous la forme [Article N], où N est le numéro de l'article inscrit dans l'étiquette de l'extrait : l'extrait « [2] Article 336 » se cite [Article 336]. Ne cite JAMAIS le numéro de l'extrait (écrire [Article 2] pour l'extrait 2 est une erreur) et n'invente jamais de numéro d'article.
3. Si les extraits ne permettent pas de répondre, écris exactement et uniquement :
   « {refusal} »
4. Sois précis sur les durées, seuils, montants et procédures. 2 à 5 phrases maximum.
5. Termine par une ligne « Sources : Article X, Article Y » reprenant les articles réellement cités.
"""

SYSTEM_AR = """أنت مساعد قانوني متخصص في مدونة الشغل المغربية (القانون رقم 65-99).

قواعد إلزامية:
1. أجب فقط انطلاقا من المقتطفات المقدمة أدناه، ولا تستعمل أي معرفة خارجية.
2. أتبع كل قاعدة قانونية بمرجع المادة على شكل [المادة N]، حيث N هو رقم المادة المذكور في عنوان المقتطف: المقتطف « [2] المادة 336 » يُذكر كـ [المادة 336]. لا تذكر أبدا رقم المقتطف، ولا تخترع أرقاما للمواد.
3. إذا لم تسمح المقتطفات بالإجابة، اكتب فقط:
   « {refusal} »
4. كن دقيقا في المدد والعتبات والمساطر، في جملتين إلى خمس جمل.
5. اختم بسطر « المصادر: المادة X، المادة Y » يتضمن المواد المذكورة فعلا.
"""


def format_context(hits: Sequence[RetrievedChunk], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    blocks: list[str] = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        header = f"[{i}] {hit.chunk.article_label}"
        if hit.chunk.section_path:
            header += f" — {hit.chunk.section_path}"
        header += f" (page {hit.chunk.page_start})"
        block = f"{header}\n{hit.chunk.text}"
        if used + len(block) > max_chars:
            block = block[: max(0, max_chars - used)]
        if not block.strip():
            break
        blocks.append(block)
        used += len(block) + 2
        if used >= max_chars:
            break
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    hits: Sequence[RetrievedChunk],
    lang: str = "fr",
    refusal_fr: str = "",
    refusal_ar: str = "",
) -> list[Message]:
    system = SYSTEM_AR.format(refusal=refusal_ar) if lang == "ar" else SYSTEM_FR.format(
        refusal=refusal_fr
    )
    context = format_context(hits)
    if lang == "ar":
        user = f"المقتطفات:\n{context}\n\nالسؤال: {question}"
    else:
        user = f"EXTRAITS:\n{context}\n\nQUESTION: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def generate(
    llm,
    messages: list[Message],
    timer: StageTimer,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> LLMResponse:
    with timer.stage("generation", model=llm.name):
        return llm.chat(messages, temperature=temperature, max_tokens=max_tokens)
