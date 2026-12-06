"""API FastAPI de l'assistant documentaire.

Lancement :
    python -m codtravail_rag.cli serve
    # ou
    uvicorn codtravail_rag.api:app --host 127.0.0.1 --port 8000

Endpoints :
    GET  /health                 état du service, des modèles et de l'index
    GET  /stats                  statistiques d'index
    POST /ask                    question autonome (avec citations)
    POST /chat                   question conversationnelle (mémoire + réécriture)
    POST /chat/{session}/reset   réinitialise une session
    GET  /sessions/{session}     contenu d'une session
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import load_config
from .embeddings import health_check
from .memory import ConversationMemory
from .rag import RAGPipeline

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question en français ou en arabe")
    mode: str | None = Field(
        default=None, description="dense | bm25 | hybrid | hybrid+rerank"
    )
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatRequest(AskRequest):
    session_id: str = Field(default="default", max_length=64)


_state: dict = {}
_sessions: dict[str, ConversationMemory] = {}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    _state["cfg"] = cfg
    _state["pipeline"] = RAGPipeline(cfg)
    _state["health"] = health_check(cfg.llm.base_url, cfg.llm.model)
    log.info("Pipeline chargé : %s", _state["pipeline"].stats())
    yield
    _state.clear()
    _sessions.clear()


app = FastAPI(
    title="Assistant Code du travail (RAG)",
    description="RAG sur la loi 65-99 avec citations d'articles, évalué par RAGAS.",
    version="1.0.0",
    lifespan=lifespan,
)


def _pipeline() -> RAGPipeline:
    pipe = _state.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail="Pipeline non initialisé")
    return pipe


@app.get("/health")
def health() -> dict:
    pipe = _pipeline()
    cfg = _state["cfg"]
    ollama = health_check(cfg.llm.base_url, cfg.llm.model)
    return {
        "status": "ok" if ollama.get("ok") else "degraded",
        "llm": cfg.llm.model,
        "embedding": cfg.embedding.model,
        "ollama": ollama,
        "index": pipe.store.stats(),
        "mode": cfg.retrieval.mode,
    }


@app.get("/stats")
def stats() -> dict:
    return _pipeline().stats()


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    pipe = _pipeline()
    try:
        answer = pipe.ask(request.question, mode=request.mode, top_k=request.top_k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return answer.to_dict()


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    pipe = _pipeline()
    with _lock:
        memory = _sessions.setdefault(
            request.session_id,
            ConversationMemory(max_turns=pipe.cfg.serving.max_history_turns),
        )
    try:
        answer = pipe.ask_with_history(request.question, memory, mode=request.mode)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    payload = answer.to_dict()
    payload["session_id"] = request.session_id
    payload["history_turns"] = len(memory)
    return payload


@app.post("/chat/{session_id}/reset")
def reset(session_id: str) -> dict:
    with _lock:
        _sessions.pop(session_id, None)
    return {"session_id": session_id, "reset": True}


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    with _lock:
        memory = _sessions.get(session_id)
    if memory is None:
        return {"session_id": session_id, "turns": []}
    return {
        "session_id": session_id,
        "turns": [{"question": t.question, "answer": t.answer} for t in memory.turns],
    }
