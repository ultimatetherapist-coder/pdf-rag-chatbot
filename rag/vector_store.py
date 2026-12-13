import chromadb
from rag.config import CHROMA_DB_PATH, COLLECTION_NAME 
def get_client():
    client = chromadb.PersistentClient(
    path= CHROMA_DB_PATH
    )
    print("CLient initialized successfully")
    return client
def get_or_create_collection(client):
    collection = client.get_or_create_collection(
    name = COLLECTION_NAME,
    embedding_function = None
    )
    print("Collection initialized successfully")
    return collection

def get_collection(client):
    collection = client.get_collection(
        name = COLLECTION_NAME,
        embedding_function = None
    )
    if collection.count() == 0:
         raise ValueError("Collection is empty run ingest.py first")
    return collection

def store_embeddings(collection, chunks, embeddings, source):
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    metadatas = [
    {
        "source": source,
        "chunk_number": i
    }
    for i in range(len(chunks))
]
    collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
    )
    print("Embeddings stored successfully!")
    print("Total documents:", collection.count())
