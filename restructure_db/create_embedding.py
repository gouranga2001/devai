import chromadb
import json
import uuid
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

client = chromadb.PersistentClient(path="restructure_db")

# client.heartbeat()

# Load embedding model
sentence_transformer_ef = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="cpu",
    normalize_embeddings=True
)

#creating a collection
collection = client.get_or_create_collection(name="command_data_collection",embedding_function = sentence_transformer_ef)

#nl2bash_custom dataset
nl2bash_custom_dataset = "nl2bash-custom/data/train.json"

#tldr_dataset
tldr_dataset = "command.json"

#loading the nl2bash_custom dataset
try:
    with open(nl2bash_custom_dataset,'r') as file1:
        data1 = json.load(file1)
except FileNotFoundError:
    print(f"file {nl2bash_custom_dataset} was not found")

except json.JSONDecodeError as e:
    print(f"json decoding error for {nl2bash_custom_dataset} : {e}")


#loading tldr_dataset
try:
    with open(tldr_dataset,'r') as file2:
        data2 = json.load(file2)
except FileNotFoundError:
    print(f"file {tldr_dataset} was not found")

except json.JSONDecodeError as e:
    print(f"json decoding error for {tldr_dataset} : {e}")


BATCH_SIZE = 200

#making the json structure similar so both the datasets can come under 1 roof
def normalize_data(nl2bash_data,tldr_data):
    unified_data = []

    #nl2bash
    for i in nl2bash_data:
        unified_data.append({
            "user_query": i["nl_command"],
            "command" : i["bash_code"],
            "source" : "nl2bash"
        })

    #tldr
    for i in tldr_data:
        unified_data.append({
            "user_query": i["query"],
            "command" : i["command"],
            "source" : "tldr"
        })
    return unified_data

# normalize_data(file1,file2)


def upload_in_batch(unified_data):
    ids = []
    documents = []
    metadata = []

    for i in unified_data:
        ids.append(str(uuid.uuid4()))

        documents.append(i["user_query"])

        metadata.append({
            "command": i["command"],
            "source": i["source"]
        })

    collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadata
)
        

def process_data(unified_data):
    for i in range(0,len(unified_data),BATCH_SIZE):
        batch = unified_data[i:i + BATCH_SIZE]
        upload_in_batch(batch)


unified_data = normalize_data(data1, data2)
process_data(unified_data)


print(f"Success! Inserted {collection.count()} items into the collection.")