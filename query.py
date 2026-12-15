
from rag.embeddings import load_model

from rag.vector_store import get_client, get_collection

from rag.retriever import (
    retrieve_documents,
    build_context,
    is_relevant
)

from rag.generator import (
    get_gemini_client,
    build_prompt,
    generate_answer
)

from rag.logger import setup_logging, get_logger
from rag.exceptions import RAGError, EmptyQuestionError

logger = get_logger(__name__)


def main():

    setup_logging()

    logger.info("Question answering pipeline started")

    try:

        question = input("\nEnter your question: ").strip()

        if not question:
            raise EmptyQuestionError(
                "Question cannot be empty"
            )

        model = load_model()

        client = get_client()

        collection = get_collection(client)

        results = retrieve_documents(
            collection, model, question
        )

        if not is_relevant(results):

            print(
                "The retrieved documents are not relevant enough."
            )

            print("Gemini will not be called.")

            return 0

        context = build_context(results)

        gemini_client = get_gemini_client()

        prompt = build_prompt(context, question)

        response = generate_answer(
            gemini_client, prompt
        )

        print("\n========== FINAL RAG ANSWER ==========\n")

        print(response)

        logger.info(
            "Question answering pipeline completed successfully"
        )

    except RAGError as e:

        logger.error("Question answering failed: %s", e)

        return 1

    except (KeyboardInterrupt, EOFError):

        logger.info("Question answering cancelled")

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
