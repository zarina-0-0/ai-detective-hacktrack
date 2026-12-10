"""BM25 retrieval over atomic claims (mode B)."""
from __future__ import annotations

import re
from typing import Any, Iterable

try:
    from rank_bm25 import BM25Okapi  # preferred implementation from requirements.txt
except ImportError:  # small compatible fallback for offline development/tests
    import math

    class BM25Okapi:
        def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
            self.corpus = corpus
            self.k1, self.b = k1, b
            self.doc_len = [len(doc) for doc in corpus]
            self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
            self.df = {}
            for doc in corpus:
                for term in set(doc):
                    self.df[term] = self.df.get(term, 0) + 1
            self.idf = {term: math.log(1 + (len(corpus) - freq + 0.5) / (freq + 0.5))
                        for term, freq in self.df.items()}

        def get_scores(self, query):
            scores = []
            for doc, length in zip(self.corpus, self.doc_len):
                tf = {}
                for term in doc:
                    tf[term] = tf.get(term, 0) + 1
                score = 0.0
                for term in query:
                    if term not in tf:
                        continue
                    denom = tf[term] + self.k1 * (1 - self.b + self.b * length / max(self.avgdl, 1))
                    score += self.idf.get(term, 0.0) * tf[term] * (self.k1 + 1) / denom
                scores.append(score)
            return scores


TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+")


def tokenize(text: str) -> list[str]:
    """Simple deterministic tokenizer for Russian/English mixed text."""
    return [token.lower().replace("ё", "е") for token in TOKEN_RE.findall(text or "")]


def retrieve_claims(
    question: str,
    claims: list[dict[str, Any]],
    top_k: int = 15,
) -> list[dict[str, Any]]:
    """
    Return at most top_k claims ranked by BM25.
    Stable tie-breaking uses original claims order.
    The returned records are copies enriched with retrieval_score.
    """
    if not question.strip() or not claims or top_k <= 0:
        return []

    corpus = [
        tokenize(" ".join([
            str(c.get("text", "")),
            str(c.get("evidence", "")),
            str(c.get("status", "")),
        ]))
        for c in claims
    ]
    if not any(corpus):
        return []

    model = BM25Okapi(corpus)
    scores = model.get_scores(tokenize(question))
    ranked = sorted(
        enumerate(scores),
        key=lambda item: (-float(item[1]), item[0]),
    )
    # If every score is zero, still return a deterministic top-k subset.
    return [
        {**claims[index], "retrieval_score": float(score)}
        for index, score in ranked[:min(top_k, 15, len(claims))]
    ]


def retrieve_claim_ids(question: str, claims: list[dict[str, Any]], top_k: int = 15) -> list[str]:
    return [claim["claim_id"] for claim in retrieve_claims(question, claims, top_k)]
