# import polars as pl
# import chromadb
# from sentence_transformers import SentenceTransformer


# # load dataset
# df = pl.read_json("bash-commands-dataset/dataset.json")

# prompts = df["prompt"].to_list()
# responses = df["response"].to_list()

# # local embedding model
# model = SentenceTransformer("all-MiniLM-L6-v2")

# embeddings = model.encode(prompts)

# # create chroma db
# client = chromadb.PersistentClient(
#     path='vectordb'
# )


# collection = client.create_collection("bash_commands")

# # insert data
# for i in range(len(prompts)):
#     collection.add(
#         ids=[str(i)],
#         # embedding using local model "all-MiniLM-L6-v2"
#         embeddings=[embeddings[i]],
#         documents=[prompts[i]],
#         metadatas=[{"command": responses[i]}]
#     )

# print("Vector DB created")



# import polars as pl
# import chromadb
# from sentence_transformers import SentenceTransformer
# import shutil

# # 1. Load the Jina model with trust_remote_code=True
# # We use a slightly older transformers version to maintain compatibility
# model = SentenceTransformer("jinaai/jina-embeddings-v2-base-code", trust_remote_code=True)

# # 2. Set max sequence length (Jina supports 8192, but 1024 is plenty for Bash scripts)
# model.max_seq_length = 1024 

# # 3. Load and merge your data
# multi_df = pl.read_csv("/content/sample_data/combined_commands.csv", separator="|", infer_schema_length=10000)
# nl2bash_df = pl.read_json("/content/sample_data/train.json")

# prompts = multi_df["description"].to_list() + nl2bash_df["nl_command"].to_list()
# commands = multi_df["command"].to_list() + nl2bash_df["bash_code"].to_list()

# # 4. Generate Embeddings (Use GPU!)
# # Jina is slightly heavier than MiniLM, so batch_size 32 or 64 is safe for a T4 GPU
# embeddings = model.encode(prompts, show_progress_bar=True, batch_size=64)

# # 5. Save to ChromaDB as before...
# client = chromadb.PersistentClient(path="vectordb")
# collection = client.get_or_create_collection(name="bash_commands")

# # Batch Insert for Speed
# batch_size = 5000 
# for i in range(0, len(prompts), batch_size):
#     end_idx = min(i + batch_size, len(prompts))
#     collection.add(
#         ids=[str(j) for j in range(i, end_idx)],
#         embeddings=embeddings[i:end_idx].tolist(),
#         documents=prompts[i:end_idx],
#         metadatas=[{"command": commands[j]} for j in range(i, end_idx)]
#     )

# shutil.make_archive("bash_vectordb", 'zip', "vectordb")
# print("Done! Download bash_vectordb.zip from the sidebar.")



# re_index.py
# Run this script once to rebuild your vector database

# re_index.py  — run this once to rebuild your vectordb
import chromadb, polars as pl, json, shutil
from sentence_transformers import SentenceTransformer

# This model is trained specifically for NL → code search
model = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base")

multi_df = pl.read_csv("combined_commands.csv", separator="|", infer_schema_length=10000)
with open("train.json") as f:
    nl2bash = json.load(f)

prompts = multi_df["description"].to_list()
for x in nl2bash:
    prompts.append(x["nl_command"])

commands = multi_df["command"].to_list()
for x in nl2bash:
    commands.append(x["bash_code"])

embeddings = model.encode(
    prompts,
    show_progress_bar=True,
    batch_size=128
)

shutil.rmtree("bash_vectordb", ignore_errors=True)
client = chromadb.PersistentClient(path="bash_vectordb")
collection = client.get_or_create_collection(
    name="bash_commands",
    metadata={"hnsw:space": "cosine"}   # ✅ cosine similarity, not L2
)

for i in range(0, len(prompts), 5000):
    end = min(i + 5000, len(prompts))
    collection.add(
        ids=[str(j) for j in range(i, end)],
        embeddings=embeddings[i:end].tolist(),
        documents=prompts[i:end],
        metadatas=[{"command": commands[j]} for j in range(i, end)]
    )
print(f"Indexed {len(prompts)} entries.")