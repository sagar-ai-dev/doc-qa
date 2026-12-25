"""Hybrid search: BM25 on words plus TF-IDF on character n-grams.

BM25 finds exact words. Character n-grams still match when a word changes its
ending (Italian "rimborso" / "rimborsi") or has a typo. The two rankings are
joined with reciprocal rank fusion, which needs no score calibration.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk

STOPWORDS = set(
    """a an and are as at be by can do does for from how i in is it many may me much must my of on or
    our should that the their there they this to we what when where which who will with you your if
    il lo la i gli le un uno una di a da in con su per tra fra e o che chi cosa come quando dove quanto
    quanti quante quanta quale quali è sono ha ho hanno del dello della dei degli delle al allo alla ai
    agli alle dal dalla nel nella nei nelle sul sulla si mi ci non se devo posso può possono mio mia l d
    c un'""".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(d) for d in documents]
        self.lengths = [len(d) for d in documents]
        self.average = sum(self.lengths) / max(len(documents), 1) or 1.0
        seen = Counter(word for c in self.counts for word in c)
        n = len(documents)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in seen.items()}

    def scores(self, query: list[str]) -> list[float]:
        result = []
        for count, length in zip(self.counts, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            result.append(
                sum(
                    self.idf[w] * count[w] * (self.k1 + 1) / (count[w] + norm)
                    for w in query
                    if w in count
                )
            )
        return result


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float       # fused rank score, only useful to sort hits
    similarity: float  # character n-gram cosine, 0 to 1


class HybridIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No text to index")
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(" ".join(tokenize(c.text)) for c in chunks)

    def search(self, question: str, k: int = 4, mode: str = "hybrid") -> list[Hit]:
        words = tokenize(question)
        lexical = self.bm25.scores(words)
        vector = self.vectorizer.transform([" ".join(words)])
        similar = (self.matrix @ vector.T).toarray().ravel().tolist()
        rankings = {"bm25": [lexical], "chars": [similar], "hybrid": [lexical, similar]}[mode]

        fused: Counter[int] = Counter()
        for scores in rankings:
            order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
            for rank, i in enumerate(order, start=1):
                fused[i] += 1 / (60 + rank)
        return [Hit(self.chunks[i], s, similar[i]) for i, s in fused.most_common(k)]
