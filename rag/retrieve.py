"""Step 4: question -> the few passages most likely to answer it.

Two retrievers with opposite strengths:
  meaning   compares embedding vectors, so "surgery" can match "operation"
  keywords  BM25, exact words weighted by rarity, so names always match
"both" merges the two rankings.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from rag import config, index
from rag.chunk import Chunk

Mode = Literal["both", "meaning", "keywords"]


def tokenize(text: str) -> list[str]:
    """Lowercase words; drop apostrophes, since Charlie does ("Algernons")."""
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


class BM25:
    """The standard keyword-ranking formula, small enough to read."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(documents)
        containing = Counter(word for c in self.counts for word in c)
        self.idf = {
            word: math.log(1 + (len(documents) - n + 0.5) / (n + 0.5))
            for word, n in containing.items()
        }

    def scores(self, query: str) -> list[float]:
        words = set(tokenize(query)) & self.idf.keys()
        result = []
        for counts, length in zip(self.counts, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            result.append(
                sum(self.idf[w] * counts[w] * (self.k1 + 1) / (counts[w] + norm) for w in words)
            )
        return result


@dataclass
class Hit:
    chunk: Chunk
    meaning_rank: int | None  # 1 is best; None if outside the candidate list
    keyword_rank: int | None


def fuse(*rankings: list[str], k: int = config.RRF_K) -> list[str]:
    """Reciprocal rank fusion. Uses ranks because the raw scores aren't comparable."""
    scores: Counter[str] = Counter()
    for ranking in rankings:
        for rank, id in enumerate(ranking, start=1):
            scores[id] += 1 / (k + rank)
    return [id for id, _ in scores.most_common()]


class Retriever:
    def __init__(self, db=None):
        self.collection, self.chunks = index.load(db or index.client())
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.embedded_text for c in self.chunks])

    def by_meaning(self, question: str) -> list[str]:
        vector = index.embedder()([question])
        found = self.collection.query(
            query_embeddings=vector, n_results=min(config.CANDIDATES, len(self.chunks)), include=[]
        )
        return found["ids"][0]

    def by_keywords(self, question: str) -> list[str]:
        scored = zip(self.bm25.scores(question), self.chunks, strict=True)
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])
        return [chunk.id for _, chunk in ranked[: config.CANDIDATES]]

    def search(self, question: str, mode: Mode = "both", k: int = config.TOP_K) -> list[Hit]:
        meaning = self.by_meaning(question)
        keywords = self.by_keywords(question)
        ranking = {"meaning": meaning, "keywords": keywords, "both": fuse(meaning, keywords)}[mode]

        def rank(ids, id):
            return ids.index(id) + 1 if id in ids else None

        return [
            Hit(self.by_id[id], rank(meaning, id), rank(keywords, id)) for id in ranking[:k]
        ]
