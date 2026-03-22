# devai_query.py
import sys
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

# Models — total RAM: ~80MB bi-encoder + ~50MB cross-encoder
bi_encoder    = SentenceTransformer("Salesforce/SFR-Embedding-Code-400M_R",trust_remote_code=True)
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

client     = chromadb.PersistentClient(path="salesForceVectordb")
collection = client.get_collection("bash_commands")

CONFIDENCE_THRESHOLD = 0.0  # cross-encoder scores vary, we'll show all top 3 for now

def query_bash_agent(user_query: str):
    # Step 1: Broad retrieval
    embedding = bi_encoder.encode([user_query])
    results   = collection.query(
        query_embeddings=embedding.tolist(),
        n_results=10
    )

    raw_commands = [m["command"] for m in results["metadatas"][0]]
    raw_docs     = results["documents"][0]

    # Step 2: Rerank with CrossEncoder
    pairs  = [[user_query, doc] for doc in raw_docs]
    scores = cross_encoder.predict(pairs)

    # Step 3: Sort, deduplicate, top 3
    ranked = sorted(zip(scores, raw_commands, raw_docs), reverse=True)
    seen, top_results = set(), []
    for score, cmd, doc in ranked:
        cmd = cmd.strip()
        if cmd not in seen:
            seen.add(cmd)
            top_results.append((score, cmd, doc))
        if len(top_results) == 3:
            break

    return top_results


def display_results(query: str, results: list):
    # Normalize scores to 0-100% for display
    # cross-encoder raw scores can be any float, sigmoid brings to 0-1
    import math
    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    print(f"\n Query: {query}\n")
    print("─" * 60)

    if not results:
        print(" No results found. Try rephrasing your query.")
        return

    for i, (score, cmd, doc) in enumerate(results, 1):
        confidence = int(sigmoid(score) * 100)
        bar = "█" * (confidence // 10) + "░" * (10 - confidence // 10)
        print(f" {i}. [{confidence}%] {bar}")
        print(f"    $ {cmd}")
        print(f"    {doc}")
        print()

    print("─" * 60)
    print(" Tip: Commands may use placeholders like 'abc' or 'filename'")
    print("      Replace them with your actual values before running.\n")


if __name__ == "__main__":
    # if len(sys.argv) < 2:
    #     print("Usage: devai using retrival querry \"your query here\"")
    #     sys.exit(1)

    # query   = " ".join(sys.argv[1:])
    query = 'how to change permission of a file from read only to read and write'
    results = query_bash_agent(query)
    display_results(query, results)
