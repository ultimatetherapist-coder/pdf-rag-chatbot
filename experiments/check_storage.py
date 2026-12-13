import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="my_documents")

results = collection.get(
    include=["documents", "metadatas"]
)

print(results)
