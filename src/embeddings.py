import os
import hashlib
import numpy as np
import joblib

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src", "cache")
CACHE_FILE = os.path.join(CACHE_DIR, "motion_embeddings.joblib")
MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def _cache_key(motions):
    combined = "||".join(sorted(set(motions)))
    return hashlib.sha256(combined.encode()).hexdigest()


def embed_motions(motions, use_cache=True):
    """Turns motion strings into 384-dim vectors using sentence-transformers.
    Caches to disk so we don't recompute every run."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    # try loading from cache first
    if use_cache and os.path.exists(CACHE_FILE):
        cache = joblib.load(CACHE_FILE)
        key = _cache_key(motions)
        if cache.get("key") == key:
            return cache["embeddings"]

    model = _get_model()
    unique_motions = list(dict.fromkeys(motions))  # dedupe but keep order
    unique_embeddings = model.encode(unique_motions, show_progress_bar=True, batch_size=32)

    # map back so every row gets its motion's embedding
    motion_to_idx = {m: i for i, m in enumerate(unique_motions)}
    embeddings = np.array([unique_embeddings[motion_to_idx[m]] for m in motions])

    if use_cache:
        joblib.dump({"key": _cache_key(motions), "embeddings": embeddings}, CACHE_FILE)

    return embeddings


def find_similar_motions(query, motion_list, embeddings, top_k=5):
    """Finds the closest motions to a query using cosine similarity."""
    model = _get_model()
    query_emb = model.encode([query])[0]

    # cosine sim
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb)
    norms = np.where(norms == 0, 1e-10, norms)
    similarities = embeddings @ query_emb / norms

    # deduplicate (same motion shows up multiple times in dataset)
    seen = {}
    for i, motion in enumerate(motion_list):
        if motion not in seen or similarities[i] > seen[motion]:
            seen[motion] = similarities[i]

    sorted_motions = sorted(seen.items(), key=lambda x: x[1], reverse=True)
    return sorted_motions[:top_k]
