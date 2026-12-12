"""
Step B: Semantic Representation & Scalable Candidate Retrieval.
Uses pretrained SentenceTransformer ('all-MiniLM-L6-v2') to compute dense
sentence embeddings in batches and retrieve candidate related pairs via top-k
cosine similarity + location/equipment blocking.

IMPORTANT: Candidate retrieval only narrows down candidate pairs for efficiency.
Semantic similarity is NEVER used as the final decision for whether two records
are connected.
"""

import logging
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("weak_signal_engine.candidate_retriever")

_EMBEDDER = None
_EMBEDDER_TRIED = False
_EMBEDDER_BACKEND = "uninitialized"


def get_sentence_embedder():
    """Lazily loads all-MiniLM-L6-v2 if sentence_transformers is installed and reachable."""
    global _EMBEDDER, _EMBEDDER_TRIED, _EMBEDDER_BACKEND
    if _EMBEDDER_TRIED:
        return _EMBEDDER, _EMBEDDER_BACKEND
    _EMBEDDER_TRIED = True
    try:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
        _EMBEDDER_BACKEND = "sentence_transformers/all-MiniLM-L6-v2"
    except Exception as exc:
        logger.info("SentenceTransformer all-MiniLM-L6-v2 unavailable (%s); using TF-IDF fallback for candidate retrieval.", exc)
        _EMBEDDER = None
        _EMBEDDER_BACKEND = "tfidf_fallback"
    return _EMBEDDER, _EMBEDDER_BACKEND


def compute_embeddings(sentences: List[str], batch_size: int = 64) -> Tuple[np.ndarray, str]:
    """Computes L2-normalized dense embeddings for a list of sentences."""
    if not sentences:
        return np.zeros((0, 1), dtype=np.float32), "empty"

    model, backend = get_sentence_embedder()
    if model is not None:
        vecs = model.encode(sentences, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32), backend

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
    mat = vec.fit_transform(sentences).astype(np.float32).toarray()
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms, backend


def retrieve_candidate_pairs(
    entities: List[Dict[str, Any]],
    top_k: int = 12,
    min_retrieval_sim: float = 0.18,
    use_embeddings: bool = True,
) -> Tuple[List[Tuple[int, int, float]], str]:
    """
    Efficiently retrieves candidate pairs (i, j, retrieval_sim) without blind
    all-pairs evaluation on large collections:
      1. Batched semantic top-k retrieval (all-MiniLM-L6-v2 or TF-IDF fallback).
      2. Location / equipment / energy-vector blocking to catch complementary
         pairs that have low surface similarity (e.g. 'Gas leak' + 'Poor ventilation'
         or 'Previous leakage complaints not resolved' in the same area).
    """
    n = len(entities)
    if n < 2:
        return [], "none"

    sentences = [e["sentence"] for e in entities]
    if use_embeddings:
        embeddings, backend = compute_embeddings(sentences)
        sim_matrix = cosine_similarity(embeddings)
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
        mat = vec.fit_transform(sentences)
        sim_matrix = cosine_similarity(mat)
        backend = "tfidf_fast"

    candidate_set: Set[Tuple[int, int]] = set()

    # 1. Semantic top-k per node
    k = min(top_k, n - 1)
    for i in range(n):
        row = sim_matrix[i].copy()
        row[i] = -1.0
        top_indices = np.argsort(row)[-k:][::-1]
        for j in top_indices:
            if row[j] >= min_retrieval_sim:
                a, b = (i, int(j)) if i < int(j) else (int(j), i)
                candidate_set.add((a, b))

    # 2. Entity blocking (same location, same equipment, or shared energy/substance)
    blocks: Dict[str, List[int]] = defaultdict(list)
    for i, ent in enumerate(entities):
        if ent.get("location"):
            blocks[f"loc:{ent['location'].strip().lower()}"].append(i)
        if ent.get("equipment"):
            blocks[f"eq:{ent['equipment'].strip().lower()}"].append(i)
        if ent.get("energy_source") and ent["energy_source"] not in {"UNKNOWN", "None"}:
            blocks[f"en:{ent['energy_source'].strip().lower()}"].append(i)

    # Also handle implicit same-area references ("same operating area", "nearby", "previous ... not resolved")
    implicit_refs = [
        i for i, e in enumerate(entities)
        if any(p in e["sentence"].lower() for p in ("same operating area", "same area", "nearby", "previous ", "not resolved", "unresolved"))
    ]
    for i in implicit_refs:
        for j in range(n):
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                candidate_set.add((a, b))

    for idxs in blocks.values():
        if 1 < len(idxs) <= 50:
            for idx_a in range(len(idxs)):
                for idx_b in range(idx_a + 1, len(idxs)):
                    a, b = idxs[idx_a], idxs[idx_b]
                    if a > b:
                        a, b = b, a
                    candidate_set.add((a, b))

    pairs = [(i, j, float(sim_matrix[i, j])) for (i, j) in sorted(candidate_set)]
    return pairs, backend
