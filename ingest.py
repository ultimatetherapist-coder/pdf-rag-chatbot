from rag.config import PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP

from rag.chunking import extract_text, chunk_text

from rag.embeddings import load_model, generate_embeddings

from rag.vector_store import (
    get_client,
    get_or_create_collection,
    store_embeddings
)
from rag.logger import setup_logging, get_logger

logger = get_logger(__name__)

def main():
    setup_logging()
    logger.info("Ingestion Pipeline Started")
    full_text = extract_text(PDF_PATH)
    chunks = chunk_text(full_text , CHUNK_SIZE , CHUNK_OVERLAP)

    model = load_model()
    embeddings = generate_embeddings(model,chunks)

    client = get_client()

    collection = get_or_create_collection(client)

    store_embeddings(collection , chunks , embeddings , PDF_PATH)
    logger.info("Ingestion Pipeline Completed Successfully")

if __name__ == "__main__":
    main()