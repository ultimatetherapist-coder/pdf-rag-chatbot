from dotenv import load_dotenv
from google import genai
import os
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded successfully")

client = chromadb.PersistentClient(
    path = "./manual_pdf_chroma_db"
)
collection = client.get_collection(
    name = "pdf_manual_embeddings",
    embedding_function = None
)
print("Collection initialized successfully")
if collection.count() == 0:
    raise ValueError("Collection is empty. Run ingest.py first.")

print("Total documents:", collection.count())

question = input("\nEnter your question: ").strip()

if not question:
    raise ValueError("Question cannot be empty!")

query_embedding = model.encode(question)

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=min(2, collection.count())
)
retrieved_documents = results["documents"][0]

if not retrieved_documents:
    raise ValueError("No relevant documents were retrieved!")

context = "\n\n".join(retrieved_documents)

print("\nRetrieved documents:")

for i, document in enumerate(retrieved_documents, start=1):
    print(f"\nChunk {i}:")
    print(document)

print("\nDistances:")
print(results["distances"])

print("\nMetadata:")
print(results["metadatas"])
first_distance = results["distances"][0][0]

threshold = 1.5

if first_distance > threshold:

    print("\nThe retrieved document is not relevant enough.")
    print("Gemini will not be called.")

else:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found! Check your .env file.")

    print("\nRelevant document found!")
    prompt = f"""
    You are a question-answering assistant.

    Answer the question using ONLY the context provided below.

    If the answer is not present in the context,
    clearly say: "I don't know based on the provided document."

    Do not use outside knowledge or make up information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    gemini_client = genai.Client(api_key=api_key)

    print("Gemini client initialized successfully!")

    response = gemini_client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config={
            "http_options": {
                "timeout": 120000
            }
        }
    )

    print("\n========== FINAL RAG ANSWER ==========\n")

    if response.text:
        print(response.text)
    else:
        print("Gemini returned an empty response.")