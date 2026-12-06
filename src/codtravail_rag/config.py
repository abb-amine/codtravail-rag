"""Configuration centralisée (YAML + variables d'environnement).

Toutes les valeurs par défaut du projet sont définies ici ; ``config.yaml``
surcharge ces valeurs, puis les variables d'environnement surchargent le YAML
(pratique pour la CI ou pour basculer API <-> local sans éditer de fichier).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Any) -> Any:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    if isinstance(default, bool):
        return value.strip().lower() in {"1", "true", "yes", "oui", "on"}
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def _path(value: str | Path) -> Path:
    """Résout un chemin relativement à la racine du projet."""
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass
class CorpusFile:
    path: str
    doc_id: str
    lang: str = "fr"
    title: str = ""
    sha256: str = ""


@dataclass
class ChunkingConfig:
    max_chars: int = 1400
    overlap_chars: int = 180
    min_chars: int = 40


@dataclass
class EmbeddingConfig:
    provider: str = "ollama"  # ollama | openai | hashing
    model: str = "bge-m3"
    base_url: str = "http://localhost:11434"
    api_key_env: str = "OPENAI_API_KEY"
    batch_size: int = 16
    timeout: float = 300.0
    cache_path: str = "data/processed/embedding_cache.sqlite"


@dataclass
class LLMConfig:
    provider: str = "ollama"  # ollama | openai | extractive
    model: str = "qwen3:8b"
    base_url: str = "http://localhost:11434"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    top_p: float = 0.9
    num_ctx: int = 8192
    max_tokens: int = 700
    seed: int = 42
    think: bool = False
    timeout: float = 600.0


@dataclass
class RerankConfig:
    enabled: bool = True
    provider: str = "llm"  # llm | cross-encoder | none
    model: str = ""  # cross-encoder: ex. BAAI/bge-reranker-v2-m3
    candidates: int = 10
    top_n: int = 5


@dataclass
class RetrievalConfig:
    mode: str = "hybrid+rerank"  # dense | bm25 | hybrid | hybrid+rerank
    top_k_dense: int = 8
    top_k_bm25: int = 8
    top_k_final: int = 5
    rrf_k: int = 60
    min_score: float = 0.0  # garde-fou optionnel sur la similarité cosinus
    rerank: RerankConfig = field(default_factory=RerankConfig)


@dataclass
class TracingConfig:
    enabled: bool = True
    exporter: str = "jsonl"  # jsonl | console | otlp | none
    jsonl_path: str = "results/traces.jsonl"
    otlp_endpoint: str = "http://localhost:4318/v1/traces"
    service_name: str = "codtravail-rag"


@dataclass
class EvalConfig:
    golden_set: str = "data/golden_set.jsonl"
    top_k: int = 5
    ragas_max_workers: int = 1
    ragas_timeout: int = 600
    judge_provider: str = "ollama"
    judge_model: str = "qwen3:8b"
    judge_base_url: str = "http://localhost:11434"
    results_dir: str = "results"


@dataclass
class ServingConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_history_turns: int = 3


@dataclass
class Config:
    corpus: list[CorpusFile]
    index_dir: str = "data/index"
    chunks_path: str = "data/processed/chunks.jsonl"
    ingest_report: str = "data/processed/ingest_report.json"
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    tracing: TracingConfig = field(default_factory=TracingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    require_citation: bool = True
    refusal_string_fr: str = (
        "Je ne peux pas répondre à cette question à partir des extraits du "
        "Code du travail fournis."
    )
    refusal_string_ar: str = (
        "لا يمكنني الإجابة على هذا السؤال انطلاقا من مقتطفات مدونة الشغل المتوفرة."
    )
    config_path: str = ""

    # -- helpers ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("config_path", None)
        return data

    @property
    def index_path(self) -> Path:
        return _path(self.index_dir)

    @property
    def corpus_paths(self) -> list[Path]:
        return [_path(c.path) for c in self.corpus]


def _filter(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Ne garde que les clés connues du dataclass (tolère les commentaires YAML)."""
    names = set(getattr(cls, "__dataclass_fields__", {}))
    return {k: v for k, v in (data or {}).items() if k in names}


def _build_rerank(data: dict[str, Any]) -> RerankConfig:
    return RerankConfig(**_filter(RerankConfig, data))


def _build_retrieval(data: dict[str, Any]) -> RetrievalConfig:
    data = dict(data or {})
    rerank = _build_rerank(data.pop("rerank", {}))
    return RetrievalConfig(rerank=rerank, **_filter(RetrievalConfig, data))


def load_config(path: str | Path | None = None) -> Config:
    """Charge la configuration depuis ``config.yaml`` puis applique l'environnement."""
    cfg_path = _path(path or os.environ.get("RAG_CONFIG", "config.yaml"))
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    corpus_raw = raw.get("corpus", [])
    corpus = [
        CorpusFile(**_filter(CorpusFile, {**c, "path": c.get("path", "")}))
        for c in corpus_raw
        if c.get("path")
    ]
    if not corpus:
        corpus = [
            CorpusFile(
                path="data/raw/code_travail_fr.pdf",
                doc_id="code_travail_fr",
                lang="fr",
                title="Code du travail marocain — loi 65-99 (consolidé 2011)",
            )
        ]

    cfg = Config(
        corpus=corpus,
        index_dir=raw.get("index_dir", "data/index"),
        chunks_path=raw.get("chunks_path", "data/processed/chunks.jsonl"),
        ingest_report=raw.get("ingest_report", "data/processed/ingest_report.json"),
        chunking=ChunkingConfig(**_filter(ChunkingConfig, raw.get("chunking", {}))),
        embedding=EmbeddingConfig(
            **_filter(EmbeddingConfig, raw.get("embedding", {}))
        ),
        llm=LLMConfig(**_filter(LLMConfig, raw.get("llm", {}))),
        retrieval=_build_retrieval(raw.get("retrieval", {})),
        tracing=TracingConfig(**_filter(TracingConfig, raw.get("tracing", {}))),
        evaluation=EvalConfig(**_filter(EvalConfig, raw.get("evaluation", {}))),
        serving=ServingConfig(**_filter(ServingConfig, raw.get("serving", {}))),
        require_citation=bool(raw.get("require_citation", True)),
        refusal_string_fr=raw.get("refusal_string_fr", Config.refusal_string_fr),
        refusal_string_ar=raw.get("refusal_string_ar", Config.refusal_string_ar),
        config_path=str(cfg_path),
    )

    # ---- surcharges par variables d'environnement ----------------------
    cfg.embedding.provider = _env("RAG_EMBED_PROVIDER", cfg.embedding.provider)
    cfg.embedding.model = _env("RAG_EMBED_MODEL", cfg.embedding.model)
    cfg.embedding.base_url = _env("OLLAMA_BASE_URL", cfg.embedding.base_url)
    cfg.llm.provider = _env("RAG_LLM_PROVIDER", cfg.llm.provider)
    cfg.llm.model = _env("RAG_LLM_MODEL", cfg.llm.model)
    cfg.llm.base_url = _env("OLLAMA_BASE_URL", cfg.llm.base_url)
    cfg.llm.temperature = _env("RAG_TEMPERATURE", cfg.llm.temperature)
    cfg.retrieval.mode = _env("RAG_MODE", cfg.retrieval.mode)
    cfg.retrieval.top_k_final = _env("RAG_TOP_K", cfg.retrieval.top_k_final)
    cfg.tracing.enabled = _env("RAG_TRACING", cfg.tracing.enabled)
    cfg.index_dir = _env("RAG_INDEX_DIR", cfg.index_dir)
    cfg.chunks_path = _env("RAG_CHUNKS", cfg.chunks_path)
    cfg.evaluation.judge_model = _env("RAG_JUDGE_MODEL", cfg.evaluation.judge_model)
    cfg.evaluation.judge_provider = _env(
        "RAG_JUDGE_PROVIDER", cfg.evaluation.judge_provider
    )
    return cfg
