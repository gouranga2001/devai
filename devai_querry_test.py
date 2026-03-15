# devai_query.py
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from ollama import chat

# ✅ Same model as indexing — no mismatch
bi_encoder  = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base")
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")  # reranker

client     = chromadb.PersistentClient(path="vector_db/content/vectordb")
collection = client.get_collection("bash_commands")


def query_bash_agent(user_query: str) -> str:
    # Step 1: broad retrieval — cast a wide net
    embedding = bi_encoder.encode([user_query])
    results   = collection.query(
        query_embeddings=embedding.tolist(),
        n_results=10        # get 10, then rerank down to 3
    )

    # Step 2: rerank with CrossEncoder (much more accurate)
    raw_commands = [m["command"] for m in results["metadatas"][0]]
    raw_docs     = results["documents"][0]

    pairs  = [[user_query, doc] for doc in raw_docs]
    scores = cross_encoder.predict(pairs)

    # Sort by score, keep top 3, deduplicate
    ranked = sorted(zip(scores, raw_commands), reverse=True)
    seen, top_commands = set(), []
    for _, cmd in ranked:
        cmd = cmd.strip()
        if cmd not in seen:
            seen.add(cmd)
            top_commands.append(cmd)
        if len(top_commands) == 3:
            break

    context = "\n".join(f"  {cmd}" for cmd in top_commands)

    # Step 3: tight, focused prompt
    prompt = f"""You are an expert Linux/Bash engineer.

Task: {user_query}

Reference commands (use as inspiration only):
{context}

Write the single best bash command or pipeline for this task.
Output ONLY the command. No explanation, no markdown, no backticks."""

    response = chat(
        model="qwen2.5-coder:3b",   # upgrade from 3b
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1}  # ✅ low temp = less hallucination
    )

    # Strip any backticks the model adds anyway
    out = response["message"]["content"].strip()
    return out.strip("`").replace("bash\n", "").strip()


if __name__ == "__main__":
    query = "where does my ssh id reside in my local ubuntu machine"
    print("\nGenerated Command:\n")
    print(query_bash_agent(query))
    # Expected: ls ~/.ssh/  or  find ~/.ssh -name "id_*"



