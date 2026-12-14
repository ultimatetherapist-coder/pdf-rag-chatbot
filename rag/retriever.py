from rag.embeddings import generate_embeddings
from rag.config import TOP_K, RELEVANCE_THRESHOLD
from rag.logger import get_logger

logger = get_logger(__name__)


def retrieve_documents(collection, model, question):
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty!")

    logger.info("Document retrieval started")

    query_embedding = generate_embeddings(model, question)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(TOP_K, collection.count())
    )

    retrieved_documents = results["documents"][0]

    if not retrieved_documents:
        raise ValueError("No relevant documents were retrieved!")

    logger.info("Retrieved %d documents", len(retrieved_documents))

    return results


def build_context(results):
    context = "\n\n".join(results["documents"][0])

    logger.debug("Context built successfully")

    return context


def is_relevant(results):
    first_distance = results["distances"][0][0]

    logger.debug("First distance: %.4f", first_distance)

    threshold = RELEVANCE_THRESHOLD

    if first_distance > threshold:
        logger.warning("Low relevance detected")
        return False
    else:
        return True