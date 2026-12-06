# Assistant documentaire RAG — Code du travail marocain (loi 65-99)

Système RAG **100 % local** qui répond en français ou en arabe à des questions sur
le Code du travail marocain, **en citant l'article de loi** utilisé, avec :

- ingestion structurée par article (588 articles, 610 chunks) ;
- embeddings multilingues `bge-m3` (1024 d) + FAISS + BM25 ;
- quatre modes de récupération comparés : `dense`, `bm25`, `hybrid` (RRF), `hybrid+rerank` (cross-encoder) ;
- génération locale `qwen3:8b` via Ollama, avec **garde-fou de citation** et **refus explicite** ;
- évaluation RAGAS (fidélité, pertinence, précision & rappel du contexte) sur un golden set de 15 questions ;
- traçage OpenTelemetry par étape (embedding, recherche, fusion, rerank, génération, vérification des citations) ;
- API FastAPI (`/ask`, `/chat`, `/health`, `/docs`) et chat conversationnel en terminal avec mémoire + réécriture de requête.

> Cas d'usage 2 du TP (Code du travail, loi 65-99), corpus **français** de 206 pages.
> Le cas d'usage 1 (« PDF du module ») n'était pas fourni dans le dépôt.

## Sommaire

- [Démarrage rapide](#démarrage-rapide)
- [Architecture](#architecture)
- [Commandes](#commandes)
- [Résultats](#résultats)
- [Structure du dépôt](#structure-du-dépôt)
- [Choix techniques](#choix-techniques)
- [Limites](#limites)

## Démarrage rapide

Prérequis : Python ≥ 3.10 (testé sur 3.13.3), [Ollama](https://ollama.com) ≥ 0.4.

```powershell
# 1. Environnement
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .

# 2. Modèles locaux (~6 Go au total, une seule fois)
ollama pull bge-m3        # embeddings multilingues, 1024 d
ollama pull qwen3:8b      # génération + juge RAGAS

# 3. Corpus (téléchargement reproductible + empreinte SHA-256)
.\.venv\Scripts\python.exe scripts\download_corpus.py

# 4. Index (articles -> chunks -> embeddings -> FAISS + BM25)
.\.venv\Scripts\python.exe -m codtravail_rag.cli build

# 5. Question
.\.venv\Scripts\python.exe -m codtravail_rag.cli ask "Quelle est la durée du congé annuel payé ?"
```

Raccourcis équivalents sous PowerShell : `.\run.ps1 setup|models|corpus|build|ask|eval|serve|test`.

> **Ce qui n'est pas versionné** (et comment le régénérer) :
> `data/raw/code_travail_fr.pdf` — étape 3, téléchargement vérifié par SHA-256 ;
> `data/index/` et `data/processed/` — étape 4, `codtravail-rag build` ;
> `.venv/` et `.cache/`. Les rapports d'évaluation de `results/`, eux, sont versionnés.

Aucune clé d'API n'est nécessaire : tout tourne en local. `config.yaml` permet de
basculer vers une API compatible OpenAI (`llm.provider: openai`,
`embedding.provider: openai`) sans changer une ligne de code.

## Architecture

```
PDF (Code du travail)
   │  pypdf
   ▼
Nettoyage des pages (numéros, notes de bas de page, ligatures, césures)
   │  détection « Article N » + fil d'Ariane Livre > Titre > Chapitre > Section
   ▼
588 articles ──► 610 chunks (sous-découpe aux frontières de phrases si > 1400 c)
   │
   ├──► bge-m3 (Ollama) ──► FAISS IndexFlatIP (cosinus)
   └──► tokenizer FR/AR ──► BM25 Okapi (pickle)
                              │
Question ──► [réécriture conversationnelle] ──► embed ──► dense ┐
                                                            ├─► RRF (k=60) ─► [cross-encoder] ─► top-5
Question ─────────────────────────────────────► BM25 ──────┘                        │
                                                                                    ▼
                              prompt FR/AR strict (extraits numérotés + consigne de citation)
                                                                                    │
                                                                                    ▼
                                                    qwen3:8b ──► réponse citée [Article N]
                                                                                    │
                                          vérification : citations ⊆ contexte ? sinon refus
                                                                                    │
                                                                                    ▼
                                              réponse + sources + latences + spans OTel
```

## Commandes

| Commande | Rôle |
|---|---|
| `build` | ingestion, embeddings, index FAISS + BM25, `results/build_report.json` |
| `ask "question" [--mode M] [--top-k K] [--json]` | réponse citée + latences par étape |
| `chat` | conversation multi-tours (mémoire + réécriture de requête) |
| `golden-check` | vérifie que chaque article du golden set existe dans l'index |
| `ablate --modes dense,bm25,hybrid,hybrid+rerank` | comparaison des modes (sans RAGAS) |
| `eval --modes ... --ragas-modes ...` | golden set + RAGAS + traçage, écrit `results/latest_summary.*` |
| `traces` | résumé agrégé des spans OpenTelemetry |
| `stats` | statistiques de l'index |
| `serve` | API FastAPI (`/docs` pour Swagger) |

Tests : `.\.venv\Scripts\python.exe -m pytest -q` (28 tests, aucun appel réseau ni LLM).

## Résultats

Tous les artefacts sont dans `results/` :

- `latest_summary.json` / `latest_summary.md` — métriques de récupération, scores RAGAS, spans ;
- `summary_*.md` — tableau comparatif des quatre modes de récupération ;
- `answers_*.csv` — une ligne par question (réponse, articles récupérés, citations, latences) ;
- `ragas_*.json` — scores détaillés par question ;
- `cross_lingual.json` — expérience arabe → corpus français (bge-m3 vs modèle français seul vs BM25) ;
- `traces.jsonl` — spans OpenTelemetry bruts (un JSON par ligne).

Synthèse commentée : [`RAPPORT_TECHNIQUE.md`](RAPPORT_TECHNIQUE.md) ;
schéma visuel du pipeline : [`VISUALISATION.html`](VISUALISATION.html).

## Structure du dépôt

```
config.yaml                  # tous les réglages (chunking, retrieval, LLM, eval, tracing)
data/raw/                    # PDF source + PROVENANCE.md (URL, SHA-256)
data/golden_set.jsonl        # 15 questions/réponses de référence
data/index/                  # FAISS + chunks.jsonl + bm25.pkl (régénérables)
src/codtravail_rag/
  config.py                  # dataclasses + YAML + variables d'environnement
  textnorm.py                # normalisation FR/AR, nettoyage des pages, en-têtes
  ingest.py                  # PDF -> articles -> chunks (métadonnées complètes)
  embeddings.py              # Ollama / OpenAI / hachage + cache SQLite
  vectorstore.py             # FAISS IndexFlatIP (repli NumPy), persistance
  bm25.py                    # BM25 Okapi, tokenizer FR/AR
  retrieval.py               # dense, BM25, RRF, rerank LLM et cross-encoder
  citations.py               # extraction/vérification des citations, refus
  generate.py                # prompts FR/AR, assemblage du contexte
  llm.py                     # Ollama / OpenAI / extractif (tests)
  rag.py                     # orchestration + Answer
  memory.py                  # mémoire conversationnelle + réécriture
  tracing.py                 # spans OTel, export JSONL, StageTimer
  evaluate.py                # golden set, métriques retrieval, RAGAS
  api.py                     # FastAPI
  cli.py                     # CLI
scripts/download_corpus.py   # téléchargement reproductible
scripts/cross_lingual_eval.py# expérience AR -> FR
scripts/demo_conversation.py # démonstration du RAG conversationnel
tests/                       # 28 tests unitaires + intégration hors-ligne
```

## Choix techniques

| Décision | Justification |
|---|---|
| Chunking **par article**, sous-découpe seulement au-delà de 1400 caractères | L'article est l'unité de sens et de citation du Code ; couper au milieu d'un article casse les renvois (« l'article 45 ci-dessus »). |
| `bge-m3` | Multilingue (100+ langues, arabe inclus), 1024 d, tourne en local via Ollama. |
| FAISS `IndexFlatIP` sur vecteurs normalisés | 610 chunks : la recherche exacte est instantanée (< 1 ms), aucun approximation nécessaire. |
| RRF (k=60) pour l'hybride | Fusionne des scores non comparables (cosinus ∈ [-1,1] vs BM25 ∈ [0, ~30]) sans normalisation arbitraire. |
| Cross-encoder `BAAI/bge-reranker-v2-m3` | Bien meilleur que le reranker LLM (qui tronquait les extraits) et ~2× plus rapide ; repli automatique sur le LLM s'il est absent. |
| Garde-fou de citation | Toute réponse sans citation présente dans le contexte est remplacée par un refus standard : impossible d'halluciner une source. |
| RAGAS avec `qwen3:8b` (`think=false`) | Évaluation locale reproductible, sans clé d'API ; température 0. |
| Traçage JSONL maison (SDK OTel) | Aucun collecteur à installer ; export OTLP activable par variable d'environnement. |

## Limites

- Corpus **français uniquement** : les questions arabes fonctionnent (embedding multilingue, réponse en arabe) mais les citations pointent vers les articles français, sans texte arabe officiel.
- Le PDF ne contient pas l'article 256 (abrogé par la loi 48-06) ; l'ingestion le signale explicitement.
- Le reranking cross-encoder ajoute plusieurs secondes par requête sur CPU (7,9 s en moyenne sur la campagne) : à réserver à l'usage interactif, pas au batch massif.
- RAGAS mesure la qualité par LLM-juge : les scores sont relatifs (même juge, même prompt) et non absolus.
- Pas d'authentification sur l'API : destinée à une démonstration locale.
