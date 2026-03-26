import re
import json
import logging
import argparse
from pathlib import Path
from collections import Counter

import bm25s


# -----------------------------
# CONFIG
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STOPWORDS = {"the", "a", "an", "to", "from", "using", "how", "do", "i"}
SKIP_FIELDS = {"id", "text"}


# -----------------------------
# TEXT PROCESSING
# -----------------------------
def normalize(text: str) -> list[str]:
    """Clean and tokenize text."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    tokens = text.split()
    filtered_tokens = []

    for token in tokens:
        if token not in STOPWORDS:
            filtered_tokens.append(token)

    return filtered_tokens


def doc_to_text(doc: dict) -> str:
    """Convert document fields into searchable text."""
    parts = []

    for key, value in doc.items():
        if key in SKIP_FIELDS:
            continue

        if not isinstance(value, (str, int, float)):
            continue

        if not value:
            continue

        parts.append(str(value))

    return " ".join(parts)


# -----------------------------
# DATA LOADING
# -----------------------------
def load_corpus(path: str) -> list[dict]:
    """Load JSON or JSONL corpus."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    raw_text = path.read_text().strip()

    # Detect format
    if raw_text.startswith("["):
        docs = json.loads(raw_text)

    else:
        lines = raw_text.splitlines()
        docs = []

        for line in lines:
            line = line.strip()

            if not line:
                continue

            parsed = json.loads(line)
            docs.append(parsed)

    if not docs:
        raise ValueError("Corpus is empty")

    # Add derived fields
    processed_docs = []

    for i, doc in enumerate(docs):
        new_doc = dict(doc)
        new_doc["text"] = doc_to_text(doc)
        new_doc["id"] = i

        processed_docs.append(new_doc)

    return processed_docs


# -----------------------------
# SCORING
# -----------------------------
def overlap_score(q_tokens: list[str], d_tokens: list[str]) -> float:
    """Compute token overlap + length penalty."""
    q_counter = Counter(q_tokens)
    d_counter = Counter(d_tokens)

    intersection = sum((q_counter & d_counter).values())
    union = sum((q_counter | d_counter).values())

    if union == 0:
        overlap = 0.0
    else:
        overlap = intersection / union

    length_ratio = min(len(q_tokens), len(d_tokens)) / max(len(q_tokens), len(d_tokens), 1)

    return (0.7 * overlap) + (0.3 * length_ratio)


def combined_score(bm25_score: float, q_tokens: list[str], d_tokens: list[str]) -> float:
    """Combine BM25 score with overlap score."""
    overlap = overlap_score(q_tokens, d_tokens)
    final_score = (0.6 * bm25_score) + (0.4 * overlap)

    return round(final_score, 4)


# -----------------------------
# INDEX BUILDING
# -----------------------------
def build_index(documents: list[dict]):
    """Build BM25 index."""
    corpus = []

    for doc in documents:
        corpus.append(doc["text"])

    tokenized_corpus = bm25s.tokenize(corpus)

    model = bm25s.BM25()
    model.index(tokenized_corpus)

    return model, documents


# -----------------------------
# SEARCH
# -----------------------------
def search(query: str, documents: list[dict], model, top_k: int = 5) -> list[dict]:
    """Search and rank documents."""
    if not query.strip():
        raise ValueError("Query must not be empty")

    top_k = min(top_k, len(documents))

    # Normalize query
    query_tokens = normalize(query)

    # BM25 retrieval
    tokenized_query = bm25s.tokenize([query])
    indices, bm25_scores = model.retrieve(tokenized_query, k=top_k)

    results = []

    for idx, bm25_score in zip(indices[0], bm25_scores[0]):
        doc = documents[int(idx)]

        doc_tokens = normalize(doc["text"])

        score = combined_score(
            float(bm25_score),
            query_tokens,
            doc_tokens
        )

        result = {
            "score": score,
            "command": doc.get("command", ""),
            "text": doc["text"],
        }

        results.append(result)

    # Final sorting
    results.sort(key=lambda x: x["score"], reverse=True)

    return results


# -----------------------------
# OUTPUT
# -----------------------------
def format_result(result: dict) -> str:
    return f"[{result['score']:.4f}] {result['command']}"


# -----------------------------
# MAIN
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("query", type=str)
    parser.add_argument("--db", type=str, default="corpus.jsonl")
    parser.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()

    documents = load_corpus(args.db)
    model, docs = build_index(documents)

    results = search(
        args.query,
        docs,
        model,
        top_k=args.top_k
    )

    for result in results:
        print(format_result(result))


if __name__ == "__main__":
    main()