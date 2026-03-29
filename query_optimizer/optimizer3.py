import re
import json
import logging
import argparse
import numpy as np
import chromadb
import bm25s
from pathlib import Path
from collections import Counter

# -----------------------------
# CONFIG
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_PATH = "/home/suman/Documents/devai/restructure_db"
KEYWORDS_PATH = "/home/suman/Documents/devai/restructure_db/cluster_keywords.json"
CLUSTERS_PATH = "/home/suman/Documents/devai/restructure_db/deduplicated_clusters.json"
COLLECTION_NAME = "command_data_collection"
STOPWORDS = {"the", "a", "an", "to", "from", "using", "how", "do", "i"}


# -----------------------------
# TEXT PROCESSING
# -----------------------------
def normalize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    filtered = []

    for token in tokens:
        if token not in STOPWORDS:
            filtered.append(token)

    return filtered


# -----------------------------
# LOAD ARTIFACTS
# -----------------------------
def load_chroma():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)
    return collection


def load_cluster_keywords() -> dict:
    with open(KEYWORDS_PATH, "r") as f:
        return json.load(f)


def load_clusters() -> dict:
    with open(CLUSTERS_PATH, "r") as f:
        return json.load(f)


# -----------------------------
# FIND BEST MATCHING CLUSTER
# -----------------------------
def find_best_cluster(query: str, cluster_keywords: dict) -> str | None:
    query_tokens = set(normalize(query))
    best_cluster = None
    best_overlap = 0

    for cluster_id, keywords in cluster_keywords.items():
        keyword_tokens = set(normalize(" ".join(keywords)))
        overlap = len(query_tokens & keyword_tokens)

        if overlap > best_overlap:
            best_overlap = overlap
            best_cluster = cluster_id

    return best_cluster if best_overlap > 0 else None


# -----------------------------
# SCORING
# -----------------------------
def overlap_score(q_tokens: list[str], d_tokens: list[str]) -> float:
    q_counter = Counter(q_tokens)
    d_counter = Counter(d_tokens)

    intersection = sum((q_counter & d_counter).values())
    union = sum((q_counter | d_counter).values())

    if union == 0:
        return 0.0

    overlap = intersection / union
    length_ratio = min(len(q_tokens), len(d_tokens)) / max(len(q_tokens), len(d_tokens), 1)

    return (0.7 * overlap) + (0.3 * length_ratio)


def combined_score(vector_score: float, q_tokens: list[str], d_tokens: list[str]) -> float:
    overlap = overlap_score(q_tokens, d_tokens)
    return round((0.6 * vector_score) + (0.4 * overlap), 4)


# -----------------------------
# SEARCH
# -----------------------------
def vector_search(query: str, collection, top_k: int = 10) -> list[dict]:
    results = collection.query(query_texts=[query], n_results=top_k)

    hits = []
    for i, doc_id in enumerate(results["ids"][0]):
        hits.append({
            "id": doc_id,
            "document": results["documents"][0][i],
            "command": results["metadatas"][0][i]["command"],
            "source": results["metadatas"][0][i]["source"],
            "vector_score": 1 - results["distances"][0][i],  # convert distance to similarity
        })

    return hits


def cluster_search(query: str, cluster_keywords: dict, clusters: dict, top_k: int = 10) -> list[dict]:
    best_cluster = find_best_cluster(query, cluster_keywords)

    if best_cluster is None:
        return []

    logger.info(f"Matched cluster {best_cluster} with keywords: {cluster_keywords[best_cluster]}")

    items = clusters.get(best_cluster, [])

    # BM25 within the cluster
    corpus = [item["document"] for item in items]
    tokenized_corpus = bm25s.tokenize(corpus)
    bm25_model = bm25s.BM25()
    bm25_model.index(tokenized_corpus)

    tokenized_query = bm25s.tokenize([query])
    k = min(top_k, len(items))
    indices, bm25_scores = bm25_model.retrieve(tokenized_query, k=k)

    q_tokens = normalize(query)
    hits = []

    for idx, bm25_score in zip(indices[0], bm25_scores[0]):
        item = items[int(idx)]
        d_tokens = normalize(item["document"])
        score = combined_score(float(bm25_score), q_tokens, d_tokens)

        hits.append({
            "id": item["id"],
            "document": item["document"],
            "command": item["command"],
            "source": item["source"],
            "vector_score": score,
        })

    return hits


def merge_results(vector_hits: list[dict], cluster_hits: list[dict], top_k: int = 5) -> list[dict]:
    seen = {}

    for hit in vector_hits:
        seen[hit["id"]] = {"score": hit["vector_score"], **hit}

    # Boost score if also found in cluster search
    for hit in cluster_hits:
        if hit["id"] in seen:
            seen[hit["id"]]["score"] = round(seen[hit["id"]]["score"] * 1.2, 4)  # boost
        else:
            seen[hit["id"]] = {"score": hit["vector_score"], **hit}

    ranked = sorted(seen.values(), key=lambda x: x["score"], reverse=True)

    return ranked[:top_k]


def search(query: str, collection, cluster_keywords: dict, clusters: dict, top_k: int = 5) -> list[dict]:
    if not query.strip():
        raise ValueError("Query must not be empty")

    vector_hits = vector_search(query, collection, top_k=top_k * 2)
    cluster_hits = cluster_search(query, cluster_keywords, clusters, top_k=top_k * 2)
    results = merge_results(vector_hits, cluster_hits, top_k=top_k)

    return results


# -----------------------------
# OUTPUT
# -----------------------------
def format_result(result: dict) -> str:
    return f"[{result['score']:.4f}] {result['command']}\n         {result['document'][:80]}"


# -----------------------------
# MAIN
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    collection = load_chroma()
    cluster_keywords = load_cluster_keywords()
    clusters = load_clusters()

    results = search(args.query, collection, cluster_keywords, clusters, top_k=args.top_k)

    print(f"\nTop {len(results)} results for: '{args.query}'\n" + "-" * 50)
    for result in results:
        print(format_result(result))


if __name__ == "__main__":
    main()