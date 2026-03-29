import json
from keybert import KeyBERT

with open("restructure_db/clusters_output.json", "r") as f:
    clusters = json.load(f)

kw_model = KeyBERT()

cluster_keywords = {}
for cluster_id, items in clusters.items():
    combined_text = " ".join(item["document"] for item in items)
    
    keywords = kw_model.extract_keywords(combined_text, keyphrase_ngram_range=(1, 2), top_n=5)
    cluster_keywords[cluster_id] = [kw for kw, score in keywords]
    
    label = "Noise" if cluster_id == "-1" else f"Cluster {cluster_id}"
    print(f"{label}: {cluster_keywords[cluster_id]}")

with open("restructure_db/cluster_keywords.json", "w") as f:
    json.dump(cluster_keywords, f, indent=2)