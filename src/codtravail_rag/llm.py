"""Clients LLM : Ollama (local), API compatible OpenAI, et mode extractif.

Le mode ``extractive`` ne fait appel à aucun modèle : il sélectionne les
phrases du contexte les plus proches lexicalement de la question. Il sert de
repli hors-ligne (tests, CI) et de témoin pour distinguer les erreurs de
récupération des erreurs de génération.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import httpx

from .bm25 import tokenize

log = logging.getLogger(__name__)

Message = dict[str, str]


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_s: float = 0.0
    meta: dict = field(default_factory=dict)


class LLM(Protocol):
    name: str

    def chat(
        self, messages: Sequence[Message], temperature: float | None = None, max_tokens: int | None = None
    ) -> LLMResponse: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        top_p: float = 0.9,
        num_ctx: int = 8192,
        max_tokens: int = 700,
        seed: int = 42,
        think: bool = False,
        timeout: float = 600.0,
        retries: int = 2,
    ):
        self.name = f"ollama:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.seed = seed
        self.think = think
        self.timeout = timeout
        self.retries = retries

    def chat(
        self,
        messages: Sequence[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "top_p": self.top_p,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens if max_tokens is None else max_tokens,
                "seed": self.seed,
            },
        }
        started = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
                )
                resp.raise_for_status()
                data = resp.json()
                return LLMResponse(
                    text=(data.get("message") or {}).get("content", "").strip(),
                    model=data.get("model", self.model),
                    prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
                    completion_tokens=int(data.get("eval_count", 0) or 0),
                    duration_s=time.perf_counter() - started,
                    meta={
                        "total_duration_s": round(
                            float(data.get("total_duration", 0) or 0) / 1e9, 3
                        ),
                        "load_duration_s": round(
                            float(data.get("load_duration", 0) or 0) / 1e9, 3
                        ),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(
            f"LLM local indisponible sur {self.base_url} (modèle {self.model}). "
            f"Lancez `ollama serve` puis `ollama pull {self.model}`."
        ) from last_exc


class OpenAILLM:
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 700,
        seed: int = 42,
        timeout: float = 120.0,
    ):
        self.name = f"openai:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout = timeout

    def chat(
        self,
        messages: Sequence[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY absente : voie API non configurée.")
        started = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": list(messages),
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
                "seed": self.seed,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        return LLMResponse(
            text=data["choices"][0]["message"]["content"].strip(),
            model=data.get("model", self.model),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            duration_s=time.perf_counter() - started,
            meta={"usage": usage},
        )


CONTEXT_BLOCK_RE = re.compile(
    r"^\[(\d+)\]\s*(Article[^\n]*|المادة[^\n]*)\n(.*?)(?=\n\[\d+\]\s*(?:Article|المادة)|\n\nQUESTION:|\n\nالسؤال:|\Z)",
    re.S | re.M,
)
QUESTION_RE = re.compile(r"(?:QUESTION|السؤال)\s*:\s*(.+?)\s*$", re.M | re.S)


class ExtractiveLLM:
    """Générateur sans modèle : phrases du contexte les plus proches de la question."""

    def __init__(self, refusal_fr: str, refusal_ar: str, max_sentences: int = 3):
        self.name = "extractive"
        self.refusal_fr = refusal_fr
        self.refusal_ar = refusal_ar
        self.max_sentences = max_sentences

    def chat(
        self,
        messages: Sequence[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        prompt = "\n".join(m.get("content", "") for m in messages)
        question_match = QUESTION_RE.search(prompt)
        question = question_match.group(1).strip() if question_match else prompt[-300:]
        lang = "ar" if re.search(r"[\u0600-\u06FF]", question) else "fr"
        refusal = self.refusal_ar if lang == "ar" else self.refusal_fr
        q_tokens = set(tokenize(question))
        blocks = CONTEXT_BLOCK_RE.findall(prompt)
        scored: list[tuple[float, str, str]] = []
        for _idx, header, body in blocks:
            label = header.strip()
            for sentence in re.split(r"(?<=[.;!?])\s+", body.strip()):
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                tokens = set(tokenize(sentence))
                if not tokens:
                    continue
                overlap = len(q_tokens & tokens) / (len(q_tokens) or 1)
                if overlap > 0:
                    scored.append((overlap, label, sentence))
        if not scored:
            return LLMResponse(text=refusal, model="extractive")
        scored.sort(key=lambda x: -x[0])
        picked = scored[: self.max_sentences]
        if lang == "ar":
            body = " ".join(f"{s} [{lbl.replace('Article', 'المادة')}]" for _, lbl, s in picked)
            text = f"انطلاقا من المقتطفات: {body}"
        else:
            body = " ".join(f"« {s} » {lbl}." for _, lbl, s in picked)
            text = f"D'après les extraits : {body}"
        return LLMResponse(text=text, model="extractive")


def get_llm(cfg) -> LLM:
    """Instancie le LLM configuré (local par défaut)."""
    c = cfg.llm
    if c.provider == "ollama":
        return OllamaLLM(
            model=c.model,
            base_url=c.base_url,
            temperature=c.temperature,
            top_p=c.top_p,
            num_ctx=c.num_ctx,
            max_tokens=c.max_tokens,
            seed=c.seed,
            think=c.think,
            timeout=c.timeout,
        )
    if c.provider == "openai":
        return OpenAILLM(
            model=c.model,
            api_key_env=c.api_key_env,
            temperature=c.temperature,
            max_tokens=c.max_tokens,
            seed=c.seed,
            timeout=120.0,
        )
    if c.provider == "extractive":
        return ExtractiveLLM(cfg.refusal_string_fr, cfg.refusal_string_ar)
    raise ValueError(f"Provider LLM inconnu : {c.provider}")
