
from rag.embeddings import generate_embeddings
from rag.config import TOP_K, RELEVANCE_THRESHOLD
from rag.logger import get_logger
from rag.exceptions import EmptyQuestionError, RetrievalError
from chromadb.errors import ChromaError

logger = get_logger(__name__)


def retrieve_documents(collection, model, question):

    question = question.strip()

    if not question:
        raise EmptyQuestionError("Question cannot be empty")

    logger.info("Document retrieval started")

    query_embedding = generate_embeddings(model, question)

    try:
        document_count = collection.count()

        if document_count == 0:
            raise RetrievalError("Collection is empty")

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(TOP_K, document_count)
        )

    except (ChromaError, RuntimeError, ValueError) as e:
        raise RetrievalError(
            "Failed to retrieve documents"
        ) from e

    try:
        retrieved_documents = results["documents"][0]

    except (KeyError, IndexError, TypeError) as e:
        raise RetrievalError(
            "Invalid document retrieval results"
        ) from e

    if not retrieved_documents:
        raise RetrievalError("No documents were retrieved")

    logger.info(
        "Retrieved %d documents", len(retrieved_documents)
    )

    return results


def build_context(results):

    try:
        context = "\n\n".join(results["documents"][0])

    except (KeyError, IndexError, TypeError) as e:
        raise RetrievalError(
            "Failed to build context"
        ) from e

    if not context.strip():
        raise RetrievalError("Retrieved context is empty")

    logger.debug("Context built successfully")

    return context


def is_relevant(results):

    try:
        first_distance = results["distances"][0][0]

        is_relevant_result = (
            first_distance <= RELEVANCE_THRESHOLD
        )

    except (KeyError, IndexError, TypeError) as e:
        raise RetrievalError(
            "Invalid retrieval distance"
        ) from e

    logger.debug("First distance: %.4f", first_distance)

    if not is_relevant_result:
        logger.warning("Low relevance detected")
        return False

    return True
