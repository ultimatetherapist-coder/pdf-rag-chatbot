from rag.embeddings import generate_embeddings
from rag.config import TOP_K, RELEVANCE_THRESHOLD
def retrieve_documents(collection, model, question):
    question = question.strip()

    if not question:
       raise ValueError("Question cannot be empty!")

    query_embedding = generate_embeddings(model,question)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(TOP_K, collection.count())
    )
    retrieved_documents = results["documents"][0]

    if not retrieved_documents:
        raise ValueError("No relevant documents were retrieved!")
    return results

def build_context(results):
    context = "\n\n".join(results["documents"][0])
    return context
    
def is_relevant(results):
    first_distance = results["distances"][0][0]

    threshold = RELEVANCE_THRESHOLD
    if first_distance <= threshold:
        return True
    else:
        return False