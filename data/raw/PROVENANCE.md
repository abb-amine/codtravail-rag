# Provenance du corpus

| Fichier | Pages | Octets | SHA-256 | Source |
|---|---|---|---|---|
| `code_travail_fr.pdf` | 206 | 1 368 543 | `f5766901e5ae5c4f8b6c52152aad95676ebc07322e852b0d2b96dc189be8b0ef` | [miroir casainvest.ma](https://casainvest.ma/sites/default/files/Code%20du%20travail.pdf) |

- **Titre** : Code du travail marocain (loi n° 65-99), version consolidée au 26 octobre 2011.
- **Source officielle** : `https://adala.justice.gov.ma/api/uploads/2024/04/30/code%20du%20travail-1714463246806.pdf`
  (ministère de la Justice, Maroc). Le téléchargement direct depuis cette URL échoue
  (« The connection was closed unexpectedly »), plusieurs tentatives. Le miroir
  `casainvest.ma` sert **le même fichier** : même nombre de pages (206), même taille
  (1 368 543 octets), même SHA-256. L'empreinte est vérifiée par
  `scripts/download_corpus.py`, qui échoue si le fichier servi change.
- **Version arabe de référence** (non indexée) :
  `https://dreamjob.ma/wp-content/uploads/2026/05/code-du-travail-maroc-arabe.pdf`
  — écartée car son calque texte contient des espaces parasites à l'intérieur des mots
  (le tokenizer BM25 et les embeddings seraient dégradés). L'aptitude du système à
  traiter l'arabe est démontrée par l'expérience cross-lingue AR → FR
  (`scripts/cross_lingual_eval.py`).

## Empreinte de vérification

```text
sha256: f5766901e5ae5c4f8b6c52152aad95676ebc07322e852b0d2b96dc189be8b0ef
bytes : 1368543
pages : 206
```
