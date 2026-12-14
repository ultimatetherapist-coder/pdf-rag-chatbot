import chromadb
from rag.config import CHROMA_DB_PATH, COLLECTION_NAME 
from rag.logger import get_logger
logger = get_logger(__name__)
def get_client():
    client = chromadb.PersistentClient(
    path= CHROMA_DB_PATH
    )
    logger.info("Client initialized successfully")
    return client
def get_or_create_collection(client):
    collection = client.get_or_create_collection(
    name = COLLECTION_NAME,
    embedding_function = None
    )
    logger.info("Collection initialized successfully")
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
    logger.info("Embeddings stored successfully!")
    logger.info("Total documents: %d", collection.count())