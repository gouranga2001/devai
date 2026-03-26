import re
from collections import Counter
import bm25s

def normaliser(query : str):
    query = query.lower()
    query = re.sub(r'[^a-z0-9\s]', ' ', query)
    tokens = query.split()

    return {
        "original":query,
        "tokens" : tokens
    }

# scoring functions

def keyword_overlap(q_tokens,d_tokens):
    q = Counter(q_tokens)
    d = Counter(d_tokens)

    intersection = sum((q & d).values())
    union = sum((q | d).values())


    return intersection / union if union != 0 else 0

def length_penalty(q_tokens,d_tokens):
    return min(len(q_tokens),len(d_tokens)) / max(len(q_tokens),len(d_tokens))


def score(q_tokens,d_tokens):
    overlap = keyword_overlap(q_tokens,d_tokens)
    length_score = length_penalty(q_tokens,d_tokens)

    return (0.7 * overlap) + (0.3 * length_score)


# preprocess_documents
def pre_process_documents(documents):
    processed = []

    for doc in documents:
        tokens = normaliser(doc["text"])["tokens"]
        processed.append({
            **doc,
            "tokens": tokens
        })

    return processed


# # search function
# def search(query,documents,top_k = 5):
#     norm_query = normaliser(query)
#     q_tokens = norm_query["tokens"]

#     results = []

#     for doc in documents:
#         s = score(q_tokens,doc["tokens"])
#         results.append((s,doc))

#     results.sort(key=lambda x: x[0], reverse=True)

#     return results[:top_k]

documents = [
    {
        "id": 1,
        "text": "move file from one folder to another using mv",
        "command": "mv source destination"
    },
    {
        "id": 2,
        "text": "delete file permanently using rm",
        "command": "rm file"
    },
    {
        "id": 3,
        "text": "copy file from one location to another",
        "command": "cp source destination"
    }
]


# tokenize the corpus

def build_bm25(documents):
    corpus = []
    for doc in documents:
        corpus.append(doc["text"])

        corpus_tokens = bm25s.tokenize(corpus)

        # build model
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens)
    
    print(corpus)
    return retriever,corpus


def search(query, documents, bm25_model, corpus, top_k=5):
    query_tokens = bm25s.tokenize([query])

    results, scores = bm25_model.retrieve(query_tokens, k=top_k)

    final = []
    for idx, score in zip(results[0], scores[0]):
        doc = documents[idx]   
        final.append((score, doc))

    return final


docs = pre_process_documents(documents)

bm25_model, corpus = build_bm25(docs)

query = "how to move a file to downloads"

results = search(query, docs, bm25_model, corpus, top_k=3)

for score, doc in results:
    print(score, doc["command"])

