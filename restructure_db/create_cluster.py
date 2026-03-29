import chromadb
import hdbscan
import numpy as np
import json

client = chromadb.PersistentClient(path="/home/suman/Documents/devai/restructure_db")
collection = client.get_collection("command_data_collection")

total = collection.count()
print(f"Total embeddings: {total}")

# Fetch in batches to avoid SQL variable limit
BATCH_SIZE = 500
all_embeddings = []
all_documents = []
all_metadatas = []
all_ids = []

for offset in range(0, total, BATCH_SIZE):
    batch = collection.get(
        limit=BATCH_SIZE,
        offset=offset,
        include=["embeddings", "metadatas", "documents"]
    )
    all_embeddings.extend(batch["embeddings"])
    all_documents.extend(batch["documents"])
    all_metadatas.extend(batch["metadatas"])
    all_ids.extend(batch["ids"])
    print(f"Fetched {min(offset + BATCH_SIZE, total)}/{total}")

embeddings = np.array(all_embeddings)
print(f"Embeddings shape: {embeddings.shape}")

# Run HDBSCAN clustering
clusterer = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=3, metric="euclidean")
labels = clusterer.fit_predict(embeddings)

# Group results by cluster label
clusters = {}
for i, label in enumerate(labels):
    key = int(label)  # -1 means noise/unclustered

    if key not in clusters:
        clusters[key] = []

    clusters[key].append({
        "id": all_ids[i],
        "document": all_documents[i],
        "command": all_metadatas[i]["command"],
        "source": all_metadatas[i]["source"],
    })

# Print summary
for cluster_id, items in sorted(clusters.items()):
    label = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
    print(f"\n{label} ({len(items)} items)")

    for item in items[:3]:
        print(f"  - {item['document'][:60]}...")

with open("restructure_db/clusters_output.json", "w") as f:
    json.dump(clusters, f, indent=2)

print("\nFull output saved to clusters_output.json")