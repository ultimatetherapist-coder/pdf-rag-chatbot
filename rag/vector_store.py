
import chromadb
from chromadb.errors import ChromaError
from rag.config import CHROMA_DB_PATH, COLLECTION_NAME
from rag.logger import get_logger
from rag.exceptions import VectorStoreError

logger = get_logger(__name__)


def get_client():
    try:
        client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH
        )

    except (ChromaError, OSError, RuntimeError, ValueError) as e:
        raise VectorStoreError(
            "Failed to initialize ChromaDB client"
        ) from e

    logger.info("Client initialized successfully")
    return client


def get_or_create_collection(client):
    try:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None
        )

    except (ChromaError, RuntimeError, ValueError) as e:
        raise VectorStoreError(
            "Failed to create or retrieve collection"
        ) from e

    logger.info("Collection initialized successfully")
    return collection


def get_collection(client):
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=None
        )

        document_count = collection.count()

    except (ChromaError, RuntimeError, ValueError) as e:
        raise VectorStoreError(
            "Failed to retrieve collection. Run ingest.py first."
        ) from e

    if document_count == 0:
        raise VectorStoreError(
            "Collection is empty. Run ingest.py first."
        )

    logger.info("Collection retrieved successfully")
    return collection


def store_embeddings(collection, chunks, embeddings, source):

    if not chunks:
        raise VectorStoreError("Chunks cannot be empty")

    if len(embeddings) == 0:
        raise VectorStoreError("Embeddings cannot be empty")

    if len(chunks) != len(embeddings):
        raise VectorStoreError(
            "Number of chunks and embeddings must match"
        )

    ids = [
        f"chunk_{i}" for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": source,
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]

    try:
        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        document_count = collection.count()

    except (ChromaError, RuntimeError, ValueError, TypeError) as e:
        raise VectorStoreError(
            "Failed to store embeddings"
        ) from e

    logger.info("Embeddings stored successfully")
    logger.info("Total documents: %d", document_count)
