"""BM25 maison (Okapi) — lexical, FR + AR, sans dépendance externe.

La recherche lexicale est complémentaire de la recherche dense : elle retrouve
les numéros d'articles, les seuils (« 44 heures »), les sigles (CNSS, SMIG) et
les termes juridiques rares que les embeddings lissent.
"""

from __future__ import annotations

import math
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .ingest import Chunk
from .textnorm import normalize_arabic

FR_STOPWORDS = set(
    """
a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je la le
les leur leurs lui ma mais me même mes moi mon ne nos notre nous on ou où par pas
pour qu que qui sa se ses son sont sous sur ta te tes toi ton tu un une vos votre
vous y été étée étées étés étant étante étants étantes suis es est sommes êtes sont
serai seras sera serons serez seront serais serait serions seriez seraient étais
était étions étiez étaient fus fut fûmes fûtes furent sois soit soyons soyez soient
fusse fusses fût fussions fussiez fussent ayant ayante ayantes ayants eu eue eues eus
ai as avons avez ont aurai auras aura aurons aurez auront aurais aurait aurions
auriez auraient avait avions aviez avaient eut eûmes eûtes eurent aie aies ait ayons
ayez aient eusse eusses eût eussions eussiez eussent comme plus moins très ainsi
lorsque si donc or ni car dont quel quelle quels quelles chaque tout toute tous
toutes autre autres même aussi bien entre vers chez sans
""".split()
)

AR_STOPWORDS = set(
    """
في من على إلى عن أن إن كان كانت يكون تكون هذا هذه ذلك تلك التي الذي الذين اللذين
ما لا لم لن هو هي هم هن مع أو ثم قد كل بعض غير بين عند كما أي أيها يا به بها له لها
لهم عليه عليها إليه إليها وقد وكان وكما فإن وإن إذا حتى حيث قبل بعد فوق تحت
نفس ذات دون سوى نحو خلال عبر ضمن بشأن حسب مقابل حول
""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9\u0600-\u06FF]+")


def _fold_latin(word: str) -> str:
    word = unicodedata.normalize("NFD", word.lower())
    word = "".join(c for c in word if unicodedata.category(c) != "Mn")
    return word


def tokenize(text: str) -> list[str]:
    """Tokenizer FR/AR : minuscules, accents retirés, stopwords, pluriels."""
    text = text.lower().replace("œ", "oe").replace("æ", "ae")
    # Repliage des accents AVANT le découpage, sinon « délai » deviendrait « lai »
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        if re.match(r"[\u0600-\u06FF]", raw):
            word = normalize_arabic(raw)
            if len(word) < 2 or word in AR_STOPWORDS:
                continue
            tokens.append(word)
        else:
            word = raw
            if len(word) < 2 or word in FR_STOPWORDS:
                continue
            # pluriel simple (articles, employeurs, congés)
            if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            tokens.append(word)
    return tokens


class BM25:
    """Implémentation Okapi BM25 (k1=1.5, b=0.75) sur listes de tokens."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunk_ids: list[str] = []
        self.doc_tf: list[dict[str, int]] = []
        self.doc_len: np.ndarray = np.zeros(0, dtype=np.float32)
        self.idf: dict[str, float] = {}
        self.avgdl: float = 0.0

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], **kwargs) -> "BM25":
        bm25 = cls(**kwargs)
        docs = [tokenize(f"{c.article_label} {c.section_path} {c.text}") for c in chunks]
        bm25.fit(docs, [c.chunk_id for c in chunks])
        return bm25

    def fit(self, docs: list[list[str]], chunk_ids: list[str]) -> None:
        self.chunk_ids = list(chunk_ids)
        self.doc_tf = [dict(Counter(d)) for d in docs]
        self.doc_len = np.asarray([len(d) for d in docs], dtype=np.float32)
        n_docs = len(docs)
        self.avgdl = float(self.doc_len.mean()) if n_docs else 0.0
        df: Counter[str] = Counter()
        for tokens in docs:
            df.update(set(tokens))
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.doc_tf), dtype=np.float32)
        if not q_terms or not self.doc_tf:
            return out
        k1, b, avgdl = self.k1, self.b, self.avgdl or 1.0
        for i, tf in enumerate(self.doc_tf):
            dl = self.doc_len[i]
            score = 0.0
            for term in q_terms:
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (freq * (k1 + 1.0)) / (
                    freq + k1 * (1.0 - b + b * dl / avgdl)
                )
            out[i] = score
        return out

    def search(self, query: str, k: int = 8) -> list[tuple[int, float]]:
        scores = self.scores(query)
        if len(scores) == 0:
            return []
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    # -- persistance ----------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "chunk_ids": self.chunk_ids,
                    "doc_tf": self.doc_tf,
                    "doc_len": self.doc_len,
                    "idf": self.idf,
                    "avgdl": self.avgdl,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str | Path) -> "BM25":
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        obj = cls(k1=data["k1"], b=data["b"])
        obj.chunk_ids = data["chunk_ids"]
        obj.doc_tf = data["doc_tf"]
        obj.doc_len = data["doc_len"]
        obj.idf = data["idf"]
        obj.avgdl = data["avgdl"]
        return obj
