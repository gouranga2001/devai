import json
import numpy as np
import chromadb

client = chromadb.PersistentClient(path="restructure_db")
collection = client.get_collection("command_data_collection")

with open("restructure_db/clusters_output.json", "r") as f:
    clusters = json.load(f)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def deduplicate_cluster(items, embeddings_map, threshold=0.95):
    kept = []
    kept_embeddings = []

    for item in items:
        embedding = np.array(embeddings_map[item["id"]])

        is_duplicate = any(
            cosine_similarity(embedding, kept_emb) >= threshold
            for kept_emb in kept_embeddings
        )

        if not is_duplicate:
            kept.append(item)
            kept_embeddings.append(embedding)

    return kept

# Fetch embeddings in batches by ID
def fetch_embeddings_by_ids(collection, ids, batch_size=500):
    embeddings_map = {}

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i : i + batch_size]
        result = collection.get(ids=batch_ids, include=["embeddings"])

        for doc_id, embedding in zip(result["ids"], result["embeddings"]):
            embeddings_map[doc_id] = embedding

        print(f"Fetched embeddings {min(i + batch_size, len(ids))}/{len(ids)}")

    return embeddings_map

all_ids = [item["id"] for items in clusters.values() for item in items]
print(f"Fetching {len(all_ids)} embeddings from ChromaDB...")
embeddings_map = fetch_embeddings_by_ids(collection, all_ids)

deduplicated_clusters = {}
total_before = 0
total_after = 0

for cluster_id, items in clusters.items():
    total_before += len(items)
    deduplicated_clusters[cluster_id] = deduplicate_cluster(items, embeddings_map)
    total_after += len(deduplicated_clusters[cluster_id])

print(f"Before: {total_before} | After: {total_after} | Removed: {total_before - total_after}")

with open("restructure_db/deduplicated_clusters.json", "w") as f:
    json.dump(deduplicated_clusters, f, indent=2)