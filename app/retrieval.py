"""Help-centre retrieval: dense (Chroma, cosine), BM25, reciprocal-rank fusion and cross-encoder re-ranking.

Every document is indexed as the string "<doc_id>: <text>" because customers quote policy identifiers.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from src import config

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION = "help_center"
RRF_K = 60
TOP_K = 10


def tokenize(text: str) -> list[str]:
    """Split on anything that is not a letter or digit (ZPOL-GC-04 -> zpol, gc, 04)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_docs() -> list[dict]:
    docs = json.load(open(config.HELP_CENTER, encoding="utf-8"))
    for d in docs:
        d["indexed"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]  # the two letters after ZPOL-
    return docs


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def chroma_collection(reset: bool = False):
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:  # noqa: BLE001 - collection did not exist yet
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index() -> dict:
    """(Re)build the persisted Chroma collection; return facts for the report."""
    docs = load_docs()
    vecs = embed([d["indexed"] for d in docs])
    norms = np.linalg.norm(vecs, axis=1)
    assert vecs.shape[1] == 384, f"unexpected embedding dimension {vecs.shape[1]}"
    assert np.all(np.abs(norms - 1) < 1e-6), "embeddings are not unit length"
    col = chroma_collection(reset=True)
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vecs.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    return {"count": col.count(), "dim": int(vecs.shape[1]), "max_norm_error": float(np.max(np.abs(norms - 1)))}


class Retriever:
    """All four retrieval strategies over the same 18 documents."""

    def __init__(self) -> None:
        from rank_bm25 import BM25Okapi
        self.docs = load_docs()
        self.ids = [d["doc_id"] for d in self.docs]
        self.text = {d["doc_id"]: d["indexed"] for d in self.docs}
        self.bm25 = BM25Okapi([tokenize(d["indexed"]) for d in self.docs])
        self.col = chroma_collection()
        if self.col.count() == 0:
            build_index()
            self.col = chroma_collection()
        self._reranker = None

    # (a) dense
    def dense(self, query: str, k: int = TOP_K, where: dict | None = None) -> list[tuple[str, float]]:
        res = self.col.query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
        return [(i, 1 - dist) for i, dist in zip(res["ids"][0], res["distances"][0])]  # cosine similarity

    # (b) BM25
    def keyword(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [(self.ids[i], float(scores[i])) for i in order[:k] if scores[i] > 0]

    # (c) hybrid
    def hybrid(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for ranking in (self.dense(query, TOP_K), self.keyword(query, TOP_K)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]

    # (d) hybrid + cross-encoder
    def reranked(self, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL, device="cpu")
        cands = [d for d, _ in self.hybrid(query, TOP_K)]
        scores = self._reranker.predict([(query, self.text[d]) for d in cands])
        return sorted(zip(cands, map(float, scores)), key=lambda t: -t[1])[:k]

    def search(self, strategy: str, query: str, k: int = TOP_K) -> list[tuple[str, float]]:
        return {"dense": self.dense, "bm25": self.keyword, "hybrid": self.hybrid, "rerank": self.reranked}[strategy](query, k)


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
