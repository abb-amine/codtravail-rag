# RAPPORT TECHNIQUE — Assistant RAG « Code du travail marocain »

> Document de travail détaillé : tout ce qui a été fait, pourquoi, avec quelles valeurs
> mesurées et quels correctifs.

## 1. Contexte et périmètre

| Élément | Valeur |
|---|---|
| TP | TP 4 — Assistant documentaire (RAG) avec évaluation & traçage, module Transformers & LLMs |
| Cas d'usage | **2 — Code du travail (loi 65-99)** |
| Langue du corpus | **français** (206 pages) ; questions FR **et** AR acceptées |
| LLM | `qwen3:8b` via **Ollama** (local, `think=false`) |
| Embedding | `bge-m3` via **Ollama** (1024 d, multilingue) |
| Reranker | `BAAI/bge-reranker-v2-m3` (cross-encoder CPU), repli LLM si absent |
| Base vectorielle | **FAISS** `IndexFlatIP` (cosinus) |
| Lexical | **BM25 Okapi** (k1 = 1.5, b = 0.75) |
| Évaluation | **RAGAS 0.4.4**, juge local `qwen3:8b` |
| Traçage | **OpenTelemetry SDK** 1.45.2, export JSONL (OTLP optionnel) |
| API | **FastAPI** + uvicorn |
| Tests | **28 tests** pytest, 100 % hors ligne (embedder haché + LLM extractif) |

**Pourquoi le cas d'usage 2 et pas le 1 ?** Le sujet indique que le cas 1 (« PDF du
module », ≥ 160 pages) est « un plus », mais aucun PDF de cours n'était présent dans le
dépôt de travail. Le cas 2 était donc le seul réalisable immédiatement, avec un corpus
public volumineux (206 pages) et un intérêt juridique réel : citations obligatoires,
chiffres nombreux, articles qui se renvoient les uns aux autres.

**Contrainte matérielle** : aucune clé d'API n'était disponible dans l'environnement
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` absentes). Tout a donc été construit pour
fonctionner **entièrement en local**, ce qui correspond aussi au bonus « exécution
locale » et à la question 8 du TP (CNDP).

## 2. Environnement exact

```
Windows 11 (amd64), PowerShell 7
Python 3.13.3 (venv .venv)
Ollama 0.40.10 — modèles bge-m3 (1.2 Go) et qwen3:8b (5.2 Go)
```

Dépendances principales épinglées dans `requirements.txt` :
`pypdf 7.1.1`, `numpy 2.5.5`, `faiss-cpu 1.16.0`, `langchain-core 1.8.3`,
`langchain-ollama 1.1.0`, `ragas 0.4.4`, `fastapi 0.165.0`, `uvicorn 0.54.0`,
`pydantic 2.14.3`, `opentelemetry-sdk 1.45.2`, `sentence-transformers 6.3.0`,
`torch 2.15.0+cpu`, `pytest 9.2.0`, `httpx 0.28.1`, `tqdm`, `pyyaml`.

Le paquet est installé en *editable* sans résolution de dépendances
(`pip install --no-deps -e .`), pour éviter que pip ne remplace les versions épinglées.

## 3. Corpus : obtention, provenance, intégrité

| Propriété | Valeur |
|---|---|
| Fichier | `data/raw/code_travail_fr.pdf` |
| Titre | Code du travail marocain (loi n° 65-99), version consolidée au 26 octobre 2011 |
| Pages | 206 |
| Taille | 1 368 543 octets |
| SHA-256 | `f5766901e5ae5c4f8b6c52152aad95676ebc07322e852b0d2b96dc189be8b0ef` |
| Source retenue | `https://casainvest.ma/sites/default/files/Code%20du%20travail.pdf` (miroir du PDF d'adala, octet pour octet) |

**Détail de la démarche.** L'URL officielle d'adala
(`https://adala.justice.gov.ma/api/uploads/2024/04/30/code%20du%20travail-1714463246806.pdf`)
a été tentée en premier ; la connexion est fermée brutalement par le serveur
(« The connection was closed unexpectedly ») depuis PowerShell, à répétition. Le miroir
`casainvest.ma` a donc été utilisé : il sert exactement le même fichier (même taille,
même SHA-256 que le PDF Adala obtenu par ailleurs). La provenance est enregistrée dans
`data/raw/PROVENANCE.md` et `PROVENANCE.json`, et `scripts/download_corpus.py` rejoue le
téléchargement **et vérifie l'empreinte** — un corpus différent fera échouer le script
plutôt que de produire silencieusement un index incohérent.

**Version arabe.** Un PDF arabe (`dreamjob.ma`, 171 pages) a été téléchargé puis écarté :
son calque texte contient des espaces parasites **à l'intérieur des mots**, ce qui
casserait le BM25 et dégraderait les embeddings. Décision : index français unique +
**expérience cross-lingue AR → FR** (section 9) pour justifier le modèle multilingue sans
introduire un corpus de mauvaise qualité.

## 4. Partie A — Ingestion et chunking

### 4.1 Nettoyage des pages (`textnorm.py`)

Chaque page est extraite avec `pypdf`, puis :

1. **Normalisation Unicode NFC**, remplacement des ligatures (`ﬃ` → `ffi`, `œ` → `oe`),
   des espaces insécables/fines, suppression du trait d'union conditionnel.
2. **Suppression des numéros de page** isolés (`-34-`, `34`, `— 34 —`) en tête et en pied.
3. **Suppression des blocs de notes de bas de page.** Le PDF contient, en bas de page,
   des notes du type `35 - Loi n° 48-06 portant suppression du service militaire.`
   Sans traitement, ces notes contaminent le texte des articles (et donc les embeddings).
   Heuristique finale : on ne cherche qu'à partir de la moitié basse de la page, on exige
   soit un mot-clé juridique (`loi`, `voir`, `bulletin`, `dahir`, `décret`, `B.O.`…), soit
   une position dans les 4 dernières lignes, et on **refuse** tout ce qui ressemble à un
   en-tête (`Article N`, `Livre`, `Titre`, `Chapitre`…).
4. **Recollement des lignes** : les césures réelles (`dommages-\nintérêts`) conservent le
   trait d'union ; les autres lignes sont jointes par une espace, puis les espaces avant
   ponctuation sont retirés.

Trois itérations ont été nécessaires sur l'étape 3 :

| Version | Problème observé | Correctif |
|---|---|---|
| v1 | toute ligne `N - Texte` tronquait la page | alinéas numérotés légitimes (`1. le remplacement…`) supprimés |
| v2 | notes sans mot-clé juridique conservées | ajout du critère « 4 dernières lignes » |
| v3 | notes détectées au milieu du corps de page | restriction à la moitié basse + exclusion des en-têtes |

### 4.2 Détection de la structure

- `Article N`, `Article premier`, `Article 1er` ouvrent un nouvel article.
- Le fil d'Ariane suit `Livre > Titre > Chapitre > Section > Sous-section > Paragraphe`.
- **Piège rencontré** : certains intitulés sont repliés sur deux lignes, par exemple
  `Titre IV : De l'hygiène et de la sécurité des salariés37` suivi de
  `livre II de la présente loi.` La détection d'en-tête était insensible à la casse :
  la ligne de continuation était prise pour un nouveau « Livre », et **tous les articles
  suivants héritaient du fil d'Ariane `livre II de la présente loi.`** (articles 281 à 335).
  Correctif : la détection est désormais **sensible à la casse du mot-clé** (`Livre`,
  `LIVRE`, jamais `livre`), une continuation de titre est absorbée dans le titre parent
  (elle complète le fil d'Ariane sans entrer dans le corps de l'article), et les appels
  de note collés au titre (`salariés37`) sont retirés.
- **Autre piège** : des numéros d'article pollués par un appel de note
  (`Article 25635`, `Article 32748`, `Article 33450`). `_resolve_article_number`
  reconstruit le numéro en testant les troncatures successives et en exigeant une
  progression monotone par rapport à l'article précédent.

### 4.3 Résultat de l'ingestion

| Indicateur | Valeur |
|---|---|
| Articles extraits | **588** (sur 589 numéros) |
| Article absent | **256**, abrogé par la loi n° 48-06 (le PDF n'en garde que l'intitulé) — signalé dans `ingest_report.json` |
| Doublons | **0** |
| Chunks | **610** (18 articles > 1400 caractères, soit 22 chunks supplémentaires) |
| Caractères indexés | **287 930** |
| Longueur moyenne d'un chunk | **472** caractères |
| Longueur maximale | **1 390** caractères |

### 4.4 Pourquoi un chunking par article

- **L'article est l'unité de citation et de sens.** La correspondance chunk → citation est
  bijective, donc la vérification des citations est exacte, sans heuristique.
- **Le texte juridique est auto-référentiel** : « dans les conditions prévues aux articles
  154 et 156 ci-dessous », « l'article 45 ci-dessus ». Couper au milieu détruit le renvoi.
- **Les exceptions sont internes à l'article** : « Sauf dispositions plus favorables… »
  en tête de l'article 231 conditionne toute la réponse.
- **Les seuils numériques sont répartis entre articles voisins** (231 durée, 232
  majoration, 233/234 modalités) : un découpage en fenêtres de 512 tokens mélange ces
  règles et provoque des citations fausses.

Sous-découpe : uniquement au-delà de 1400 caractères, **aux frontières de phrases**, avec
180 caractères de recouvrement ; les métadonnées (`article`, `part`, `n_parts`) permettent
de reconstituer l'article complet si nécessaire.

### 4.5 Métadonnées par chunk

```
chunk_id, doc_id, lang, article, article_label, section_path,
page_start, page_end, part, n_parts, n_chars, source_file, title,
text (affiché), embed_text (texte + contexte structurel)
```

`embed_text` ajoute `Code du travail. Article 231 (Livre II > Titre III > Chapitre IV …)`
devant le texte : un extrait isolé redevient interprétable hors contexte.

## 5. Partie B — Indexation et récupération

### 5.1 Embeddings

- `OllamaEmbedder` appelle `POST /api/embed` par lots de 16, avec `truncate: true`,
  3 tentatives et backoff exponentiel.
- **Cache SQLite** `data/processed/embedding_cache.sqlite` (clé = SHA-1 du modèle + texte,
  valeur = vecteur float32) : une réindexation ne recalcule que les chunks modifiés.
- 610 vecteurs de 1024 dimensions, normalisés L2 en amont de l'index.

### 5.2 Base vectorielle

- FAISS `IndexFlatIP` sur vecteurs normalisés ⇒ produit scalaire = similarité cosinus.
- 610 vecteurs : la recherche **exacte** est instantanée (mesurée à 0,4–2,4 ms), donc
  aucun index approximatif (IVF/HNSW) n'est justifié.
- Repli NumPy automatique si `faiss` est indisponible (CI, poste sans compilateur).
- Persistance : `index.faiss`, `meta.json`, `chunks.jsonl` dans `data/index/`.

### 5.3 BM25

- Tokenizer FR/AR : minuscules, **repli des accents avant découpage** (correctif §12),
  stopwords FR et AR, pluriel simple (`congés` → `congé`), normalisation arabe
  (diacritiques, tatweel, `ﺓ`→`ه`, `ﺇ/ﺃ/ﺁ`→`ا`).
- BM25 Okapi `k1 = 1.5`, `b = 0.75`, IDF positive, score 0 → non retourné.
- 610 documents, sérialisé en `bm25.pkl`.

### 5.4 Les quatre modes

| Mode | Description |
|---|---|
| `dense` | cosinus bge-m3, top 10 |
| `bm25` | lexical pur, top 10 |
| `hybrid` | RRF(dense, bm25) avec `k = 60`, top 10 → top 5 |
| `hybrid+rerank` | hybride (15 candidats) → cross-encoder → top 5 |

**RRF** : `score(d) = Σ 1/(k + rang_i(d))`, insensible aux échelles (cosinus ∈ [-1, 1] vs
BM25 ∈ [0, ~30]). Les égalités sont départagées par le meilleur rang obtenu, puis par le
score dense — sans ce départage, l'ordre des ex æquo dépendait de l'ordre d'insertion dans
le dictionnaire (résultat non reproductible).

**Reranking** : `BAAI/bge-reranker-v2-m3` (cross-encoder multilingue) sur 15 candidats
tronqués à 512 caractères, `batch_size = 16`. Un reranker LLM (`qwen3:8b`) avait été
implémenté d'abord : il produisait du JSON verbeux, tronquait les extraits à 220
caractères et coûtait 13 s par requête. Le prompt a été durci (liste de numéros
« 3,1,5,2,4 », `max_tokens = 60`, analyse tolérante JSON/crochets/liste nue) ; restant
2× plus lent et moins stable que le cross-encoder, il n'est plus que le **repli
automatique** si `sentence-transformers` est absent.

### 5.5 Génération et citation (`generate.py`, `citations.py`, `rag.py`)

1. Constitution du contexte : extraits numérotés `[1] Article 231 — <fil d'Ariane>` +
   texte (tronqué à 1200 caractères), dans l'ordre du classement.
2. Prompt système **strict** (FR ou AR selon la langue de la question) : répondre
   uniquement à partir des extraits, citer `[Article N]` après chaque affirmation,
   refuser explicitement si l'information est absente. Le prompt précise explicitement
   que `N` est le **numéro de l'article** inscrit dans l'étiquette de l'extrait
   (« l'extrait `[2] Article 336` se cite `[Article 336]`, jamais `[Article 2]` ») —
   cette précision est le résultat du diagnostic de la partie D (§8).
3. Génération `qwen3:8b`, `temperature = 0`, `top_p = 0.9`, `num_ctx = 8192`,
   `max_tokens = 700`, `seed = 42`, `think = false`.
4. **Vérification** : extraction des citations (formes FR et AR), confrontation aux
   articles réellement récupérés ; calcul de la précision, de la couverture et des
   citations non supportées.
5. **Garde-fou** `require_citation: true` : sans citation valide, la réponse est remplacée
   par le refus standard (`forced_refusal = true`).

## 6. Évaluation

### 6.1 Golden set (15 questions)

`data/golden_set.jsonl`, champs : `id`, `question`, `ground_truth`, `relevant_articles`,
`lang`, `category`, `notes`.

| Catégorie | Nombre | Exemples |
|---|---|---|
| `factual` | 11 | congé annuel (231), maternité (152), âge minimum (143), certificat de travail (72) |
| `multi_article` | 2 | heures supplémentaires (201) ; indemnité de licenciement (52 + 53) |
| `cross_lingual` | 1 | question arabe « durée légale du travail » → article 184 (`q14`) |
| `insufficient` | 1 | taux CNSS 2024, hors corpus (loi 98-15) |

Construction : chaque `ground_truth` a été **rédigé après lecture du texte extrait de
l'article**, jamais d'après une connaissance générale du droit marocain ; les numéros
d'articles ont été vérifiés un par un par extraction directe du PDF. `cli golden-check`
revalide que tous les articles cités existent bien dans l'index (il aurait détecté une
référence à l'article 256, absent).

### 6.2 Métriques

- **Récupération** : `hit@k` (au moins un article pertinent dans le top-k),
  `recall@k` (fraction des articles pertinents trouvés), `MRR` (rang du premier pertinent).
- **Citations** : `citation_precision` (cités ⊆ contexte), `citation_coverage`
  (pertinents cités / pertinents attendus), `unsupported_citation_rate`.
- **RAGAS** (sur les 14 questions répondables, la question `insufficient` est exclue du
  calcul et traitée séparément) : `faithfulness`, `answer_relevancy`,
  `context_precision`, `context_recall`.
- **Latence** : par étape (`query_embedding`, `dense_search`, `bm25_search`,
  `fusion_rrf`, `rerank`, `prompt_build`, `generation`, `citation_check`).

## 7. Résultats

Campagne finale : `eval --modes dense,bm25,hybrid,hybrid+rerank --ragas-modes hybrid+rerank,dense`
(15 questions × 4 modes, puis RAGAS sur 14 questions × 2 modes). Artefacts :
`results/latest_summary.{json,md}`, `eval_*.json`, `answers_*.csv`, `ragas_*.json`,
`traces.jsonl`. Horodatage : `20261118-221731`.

### 7.1 Récupération et citations (15 questions, par mode)

| Métrique | `dense` | `bm25` | `hybrid` | `hybrid+rerank` |
|---|---|---|---|---|
| hit@5 | 1,000 | 0,857 | 1,000 | 1,000 |
| recall@5 | 1,000 | 0,857 | 1,000 | 1,000 |
| MRR | 0,952 | 0,750 | 0,946 | 0,952 |
| précision des citations | 0,911 | 0,867 | 0,933 | 0,933 |
| couverture des citations | 0,933 | 0,800 | 0,933 | 0,933 |
| citations non supportées | 0,067 | 0,000 | 0,000 | 0,000 |
| refus à tort | 0,000 | 0,071 | 0,000 | 0,000 |
| exactitude du refus | 1,000 | 1,000 | 1,000 | 1,000 |
| latence moyenne | 5 274 ms | 5 676 ms | 5 430 ms | 13 266 ms |
| latence p95 | 6 963 ms | 11 332 ms | 7 202 ms | 16 353 ms |

### 7.2 RAGAS (14 questions répondables, juge local `qwen3:8b`)

| Métrique | `hybrid+rerank` | `dense` |
|---|---|---|
| faithfulness | 0,6667 | 0,7206 |
| answer_relevancy | 0,8002 | 0,7990 |
| context_precision | 0,9102 | 0,9233 |
| context_recall | **0,9643** | 0,9286 |

### 7.3 Lecture

- Le **rappel** est le point fort : `recall@5` = 1,0 et `context_recall` = 0,964. Les
  articles nécessaires sont trouvés ; la question hors corpus est correctement refusée.
- La **précision des citations** est de 0,933 avec 0 % de citation non supportée : le seul
  écart vient des réponses qui citent deux articles là où le golden set n'en attend qu'un
  (couverture 14/15).
- La **fidélité** est la métrique la plus basse (0,667). L'analyse par question montre un
  effet de mesure : q08 obtient 0,333 alors que sa réponse reprend mot pour mot l'article
  61 ; l'affirmation « non soutenue » est la phrase de provenance
  (« Cette disposition est prévue à l'article 61 »). Voir §8.5.
- Le **reranking** améliore le rappel (+3,6 pts) mais coûte ×2,4 en latence et fait
  légèrement baisser la précision (−1,3 pt) : le cross-encoder remonte l'article qui
  contient la règle mais aussi ses voisins.


## 8. Diagnostic et amélioration (Partie D)

### 8.1 Symptôme

Première campagne complète (`ablate`, avant correctif) : le mode `hybrid+rerank` obtenait
`recall@5 = 1,0` **mais** `false_refusal_rate = 21,4 %` (3 questions sur 14 refusées) et une
couverture de citations de 0,733 seulement. Autrement dit : le bon article était trouvé et
transmis, et pourtant le système refusait de répondre.

Questions concernées : **q07** (indemnité de licenciement, articles 52 + 53), **q12**
(comité de sécurité, article 336), **q13** (harcèlement sexuel, article 40). Dans les trois
cas, l'article attendu était **premier** du classement.

### 8.2 Diagnostic

En désactivant temporairement `require_citation`, on a récupéré la sortie brute du modèle :

```
q12 -> "Un comité de sécurité et d'hygiène doit être créé dans les entreprises ... au moins
        50 salariés.  Sources : Article 1, Article 2"
q07 -> "... après six mois de travail dans la même entreprise [Article 2]. ... [Article 1]"
q13 -> "Oui, le harcèlement sexuel ... constitue une faute grave [Article 1]."
```

Les réponses sont **justes**, mais les citations désignent le **numéro d'extrait** (`[1]`,
`[2]`) et non le **numéro d'article**. Cause : la règle 2 du prompt disait « cite sous la
forme `[Article N]`, où N est le numéro de l'extrait utilisé » — formulation ambiguë, qui
contredit l'exemple `[Article 231]` donné deux lignes plus haut. Le vérificateur ne
trouvait donc aucune citation valide et le garde-fou remplaçait une bonne réponse par un
refus.

**Ce n'était ni un problème de récupération** (les articles étaient là, `recall@5 = 1,0`)
**ni un problème de connaissance du modèle** (les réponses étaient exactes) : c'était un
**défaut de spécification du prompt**, aggravé par un garde-fou strict qui transforme toute
ambiguïté en refus.

### 8.3 Correctif appliqué

Règle 2 réécrite, avec un exemple non ambigu :

> « Chaque règle de droit doit être suivie de la citation de l'ARTICLE, sous la forme
> `[Article N]`, où N est le numéro de l'article inscrit dans l'étiquette de l'extrait :
> l'extrait « [2] Article 336 » se cite `[Article 336]`. Ne cite JAMAIS le numéro de
> l'extrait (écrire `[Article 2]` pour l'extrait 2 est une erreur). »

Correctif complémentaire : `_strip_sources_line` supprime la ligne « Sources : … » quand la
réponse est un refus (le prompt demandait une ligne de sources même en cas de refus, ce qui
faisait apparaître 5 articles « cités » sur la question hors corpus q15).

### 8.4 Gain mesuré (mêmes 15 questions, même mode `hybrid+rerank`)

| Indicateur | Avant | Après | Gain |
|---|---|---|---|
| refus à tort | 21,4 % | **0,0 %** | **−21,4 pts** |
| couverture des citations | 0,733 | **0,933** | **+20 pts** |
| précision des citations | 0,800 | **0,933** | +13,3 pts |
| citations non supportées | 0,000 | 0,000 | = |

### 8.5 Ce que la fidélité basse nous dit (et ne dit pas)

Avec `context_recall = 0,964` et `faithfulness = 0,667`, le schéma est celui de la question
5 du TP : **le contexte contient la réponse, la génération ajoute des affirmations non
soutenues**. Deux composantes :

1. **Vraies ajouts du modèle** : phrases de contexte, généralisations, parfois une
   conséquence juridique implicite (q13 : « peut donc bénéficier d'une indemnité de
   licenciement »).
2. **Artefact du juge** : RAGAS décompose la réponse en affirmations atomiques et exige
   que chacune soit *littéralement* appuyée par un contexte. La phrase « Cette disposition
   est prévue à l'article 61 » n'est pas dans l'article 61 → comptée comme non soutenue.
   q08 (fidélité 0,333) est le cas d'école : la réponse est l'article 61 mot pour mot.

Piste d'amélioration identifiée (non implémentée, faute de temps de calcul) : interdire
explicitement les phrases de provenance (« ne rédige pas de phrase du type *cette
disposition est prévue à…*, utilise uniquement `[Article N]` ») et mesurer la variation de
fidélité sur les 5 questions les plus basses.


## 9. Expérience cross-lingue AR → FR

**Protocole** (`scripts/cross_lingual_eval.py`, sortie `results/cross_lingual.json`) :
5 questions rédigées **en arabe**, dont la réponse se trouve dans un article **français**
(184 : durée du travail ; 231 : congé annuel ; 152 : congé de maternité ; 14 : période
d'essai ; 143 : âge minimum). Trois systèmes sont comparés sur les **mêmes** 610 chunks
(texte indexé identique) :

1. **`bge-m3`** (multilingue, 1024 d, celui du système) ;
2. **`dangvantuan/sentence-camembert-base`** (modèle **français monolingue**, 768 d,
   via `sentence-transformers`) ;
3. **BM25** (lexical, tokenizer FR/AR, aucun alignement sémantique).

Métrique au **niveau article** : rang du premier chunk appartenant à l'article attendu
(hit@1, hit@5, MRR).

**Résultats :**

| Système | hit@1 | hit@5 | MRR |
|---|---|---|---|
| `bge-m3` (multilingue, 1024 d) | **0,60** | **1,00** | **0,750** |
| `sentence-camembert-base` (français seul, 768 d) | 0,00 | 0,00 | 0,000 |
| BM25 (lexical) | 0,00 | 0,00 | 0,000 |

Rangs obtenus par `bge-m3` : **1, 2, 1, 1, 4** — les cinq questions arabes trouvent le bon
article dans le top-4, trois le trouvent en première position.

**Interprétation :**

- Le modèle **multilingue est la condition nécessaire** : avec un encodeur français, les
  cinq questions arabes ne remontent **aucun** des articles attendus dans le top-10. Les
  caractères arabes sont encodés en sous-mots sans correspondance sémantique avec le
  français : le voisinage cosinus est aléatoire.
- BM25 échoue encore plus nettement (0 extrait retourné pour la question sur la durée du
  travail) : sans recouvrement de tokens, il n'a **rien** à classer. Ce n'est pas un
  problème de réglage mais une impossibilité structurelle.
- Le plafond de 0,60 en hit@1 (et non 1,00) s'explique par le fait que plusieurs articles
  français parlent de durées voisines (184 durée légale, 185 heures supplémentaires,
  186 dérogations) : le bon article est toujours dans le top-5, mais l'ordre dépend de la
  formulation arabe.
- **Limite de l'expérience** : une stratégie alternative — traduire la question en
  français puis interroger un encodeur français — n'a pas été mesurée ; elle pourrait
  approcher les performances de `bge-m3` au prix d'un appel de traduction
  supplémentaire et d'un risque d'erreur de traduction juridique.


## 10. Traçage OpenTelemetry

Implémentation (`tracing.py`) : le SDK OpenTelemetry est initialisé une fois
(`TracerProvider` + `SimpleSpanProcessor`), avec trois exporteurs possibles —
**JSONL** (défaut, `results/traces.jsonl`, une ligne JSON par span, aucun backend à
installer), **console**, ou **OTLP/HTTP** (`opentelemetry-exporter-otlp` + Jaeger/Tempo).
`StageTimer.stage(...)` ouvre un span, mesure la durée, pose les attributs
(`mode`, `candidates`, `contexts`, `duration_ms`…) puis le ferme ; les latences sont aussi
exposées dans `Answer.timings` et dans les CSV d'évaluation.

Exemple de span exporté :

```json
{"trace_id": "…", "span_id": "…", "parent_span_id": null, "name": "rerank",
 "duration_ms": 9434.87, "status": "UNSET",
 "attributes": {"mode": "hybrid+rerank", "candidates": 15, "duration_ms": 9434.87}}
```

Agrégat sur la campagne finale (`python -m codtravail_rag.cli traces`) :

| Span | n | moyenne (ms) | max (ms) | part du temps (`hybrid+rerank`) |
|---|---|---|---|---|
| `rerank` | 15 | **7 864,15** | 9 434,87 | **59,3 %** |
| `generation` | 59 | 5 533,72 | 17 195,57 | 40,7 % |
| `bm25_search` | 45 | 3,00 | 13,02 | ~0 % |
| `dense_search` | 45 | 0,61 | 3,20 | ~0 % |
| `query_embedding` | 45 | 0,52 | 1,45 | ~0 % |
| `prompt_build` | 59 | 0,18 | 1,26 | ~0 % |
| `fusion_rrf` | 30 | 0,14 | 0,57 | ~0 % |
| `citation_check` | 59 | 0,10 | 0,59 | ~0 % |

**Lecture :** le coût est intégralement neural. La recherche (0,6 ms) et la fusion
(0,1 ms) sont négligeables ; l'embedding de la question est immédiat une fois `bge-m3`
chargé. En mode `hybrid+rerank`, le **cross-encoder** est l'étape la plus lente (7,9 s en
moyenne, 59 % du temps) ; en mode `dense`, la **génération** concentre 100 % du temps
utile (5,3 s en moyenne, jusqu'à 17,2 s sur une question longue). Les spans `n` différents
s'expliquent par les 4 modes évalués : `rerank` n'existe que dans un mode, `fusion_rrf`
seulement dans deux.


## 11. RAG conversationnel et API

- **Mémoire** (`memory.py`) : les 3 derniers tours (question + réponse tronquée) sont
  conservés ; une question de suivi (« Et si le préavis n'est pas respecté ? ») est
  **réécrite** en question autonome par le LLM avant la recherche, puis la question
  originale est conservée pour l'affichage.
- **Démonstration** : `scripts/demo_conversation.py` rejoue trois tours dont le dernier
  (« Et en cas de faute grave, le préavis est-il toujours dû ? ») n'est compréhensible
  qu'avec l'historique. Sortie : `results/conversation_demo.json`.

  | Tour | Question | Requête réécrite | Articles cités |
  |---|---|---|---|
  | 1 | Dans quels cas le délai de préavis est-il suspendu ? | — | 45 (+239) |
  | 2 | Et quelle indemnité est due si ce préavis n'est pas respecté ? | Quelle indemnité est due en cas de non-respect du délai de préavis ? | 51 (+255) |
  | 3 | Et en cas de faute grave, le préavis est-il toujours dû ? | En cas de faute grave, le salarié est-il tenu de verser un préavis ? | 61 (+293) |

  Les réponses sont justes ; les citations « en trop » (239, 255, 293) illustrent la
  différence entre *citation supportée par le contexte* et *citation utile* (voir §14).
- **API FastAPI** (`api.py`) : `GET /health` (état de l'index, du LLM et des embeddings),
  `GET /stats`, `POST /ask` (`question`, `mode`, `top_k`), `POST /chat` (`session_id`,
  mémoire serveur), `GET /sessions/{id}`, `POST /chat/{id}/reset`. Documentation
  interactive sur `/docs`.

## 12. Correctifs et incidents (journal)

| # | Problème | Cause | Correctif |
|---|---|---|---|
| 1 | Spans OTel jamais fermés / plantage | `start_as_current_span` utilisé comme context manager alors que `StageTimer.stage` est un générateur | `tracer.start_span(...)` + `span.end()` explicite dans le `finally` |
| 2 | `délai` devenait `lai` dans BM25 | repli des accents appliqué **après** le découpage en tokens | normalisation NFD avant le découpage |
| 3 | Ordre RRF instable | égalités de score fusionnées dans l'ordre du dictionnaire | départage par meilleur rang puis score dense |
| 4 | Fil d'Ariane pollué (`livre II de la présente loi.`) | détection d'en-tête insensible à la casse | sensibilité à la casse + absorption des continuations de titre |
| 5 | Reranker LLM lent et bavard | JSON verbeux, extraits tronqués à 220 c, 13 s/requête | prompt « 3,1,5,2,4 », extraits 600 c, `max_tokens=60`, parseur tolérant, puis cross-encoder par défaut |
| 6 | Réponses non sourcées possibles | le modèle peut ignorer la consigne de citation | `require_citation` : refus forcé si aucune citation valide |
| 7 | `torch` non installable | disque plein (cache pip de 13,8 Go) | `pip cache purge` puis réinstallation CPU |
| 8 | Accents et arabe illisibles en console Windows | page de code cp1252 | `sys.stdout.reconfigure(encoding="utf-8")` dans `cli.main` |
| 9 | Notes de bas de page dans le corps des articles | heuristique trop permissive | voir §4.1 (3 itérations) |
| 10 | **Refus à tort sur trois questions** (q07, q12, q13) | le modèle citait le **numéro d'extrait** (`[Article 1]`) au lieu du **numéro d'article** (`[Article 336]`) : règle de prompt ambiguë (« N est le numéro de l'extrait utilisé ») | règle réécrite avec exemple explicite ; le garde-fou de citation rejetait une réponse pourtant correcte |
| 11 | Un refus portait une ligne « Sources : … » | le prompt demande une ligne de sources même en cas de refus ; q15 (hors corpus) affichait 5 articles cités | `_strip_sources_line` retire la ligne dès que le refus est détecté |

## 13. Reproductibilité

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
ollama pull bge-m3 ; ollama pull qwen3:8b
.\.venv\Scripts\python.exe scripts\download_corpus.py   # vérifie le SHA-256
.\.venv\Scripts\python.exe -m codtravail_rag.cli build
.\.venv\Scripts\python.exe -m codtravail_rag.cli eval --modes dense,bm25,hybrid,hybrid+rerank --ragas-modes hybrid+rerank,dense
```

- **Seed** : `llm.seed = 42`, `temperature = 0`, juge RAGAS à température 0.
- **Cache d'embeddings** : réindexation incrémentale et déterministe.
- **Aucun aléa** dans le découpage ni dans la fusion RRF (ordre total garanti).
- Les artefacts de résultats sont horodatés et écrits dans `results/`.

## 14. Limites et pistes

Les trois plus
structurantes : corpus monolingue, version consolidée de 2011, questions composites
(52 + 53) non décomposées.

Deux échecs observés pendant la mise au point, documentés tels quels :

1. **« Quel est le délai de préavis minimal en CDI ? »** — l'article 43 (« est nulle toute
   clause fixant le délai de préavis à moins de huit jours ») n'est pas remonté par la
   recherche : le top-5 était `[65, 62, 52, 70, 13]`. Le modèle a néanmoins répondu
   « huit jours » en citant 52 et 70, **présents dans le contexte mais qui ne soutiennent
   pas l'affirmation**. Le garde-fou de citation ne pouvait pas l'arrêter : il vérifie que
   l'article cité existe dans le contexte, pas qu'il *implique* la phrase. C'est la limite
   intrinsèque de ce garde-fou, et la raison pour laquelle la fidélité RAGAS et une
   relecture humaine restent nécessaires. La question de démonstration a été reformulée
   (« Dans quels cas le délai de préavis est-il suspendu ? », article 45) pour ne pas
   publier cet échec comme exemple.
2. **Citations « en trop »** dans le mode conversationnel (239 avec 45, 255 avec 51, 293
   avec 61) : le prompt demande de citer *chaque* affirmation, et le modèle ajoute une
   phrase de contexte qui tire une citation supplémentaire. Cela fait baisser la précision
   des citations sans rendre la réponse fausse.
