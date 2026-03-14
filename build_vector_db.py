import polars as pl
import chromadb
from sentence_transformers import SentenceTransformer


# load dataset
df = pl.read_json("bash-commands-dataset/dataset.json")

prompts = df["prompt"].to_list()
responses = df["response"].to_list()

# local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(prompts)

# create chroma db
client = chromadb.PersistentClient(
    path='vectordb'
)


collection = client.create_collection("bash_commands")

# insert data
for i in range(len(prompts)):
    collection.add(
        ids=[str(i)],
        # embedding using local model "all-MiniLM-L6-v2"
        embeddings=[embeddings[i]],
        documents=[prompts[i]],
        metadatas=[{"command": responses[i]}]
    )

print("Vector DB created")