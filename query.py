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

logger = get_logger(__name__)
def main():
    setup_logging()
    logger.info("Question Answering Pipeline Started")
    model = load_model()

    client = get_client()

    collection = get_collection(client)

    question = input("\nEnter Your Question").strip()
    results = retrieve_documents(collection , model , question)

    if not is_relevant(results):
      print("The retrieved documents are not relevant enough.")
      print("Gemini will not be called.")
      return
    context = build_context(results)

    gemini_client = get_gemini_client()

    prompt = build_prompt(context , question)

    response = generate_answer(gemini_client , prompt)
    print("\n========== FINAL RAG ANSWER ==========\n")
    print(response)
    logger.info("Question Answering Pipeline Has Completed Successfully")

if __name__ == "__main__":
    main()