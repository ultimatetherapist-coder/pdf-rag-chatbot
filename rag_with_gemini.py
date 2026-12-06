
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
from google import genai
import os

# 1. Load PDF

reader = PdfReader("sample.pdf")

full_text = ""

for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"

if not full_text.strip():
    raise ValueError("No text could be extracted from the PDF!")

print("PDF loaded successfully!")

# 2. Chunk the extracted text

words = full_text.split()

chunk_size = 50
overlap = 10

chunks = []

for word in range(0, len(words), chunk_size - overlap):
    chunk = " ".join(words[word:word + chunk_size])

    if chunk.strip():
        chunks.append(chunk)

print("Total chunks:", len(chunks))

# 3. Generate embeddings

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")

embeddings = model.encode(chunks)

print("Embedding shape:", embeddings.shape)

# 4. Store in ChromaDB

client = chromadb.PersistentClient(
    path="./manual_pdf_chroma_db"
)

collection = client.get_or_create_collection(
    name="pdf_manual_embeddings",
    embedding_function=None
)

ids = [f"chunk_{i}" for i in range(len(chunks))]

metadatas = [
    {
        "source": "sample.pdf",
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

# 5. Take user question

question = input("\nEnter your question: ").strip()

if not question:
    raise ValueError("Question cannot be empty!")

# 6. Retrieve relevant chunks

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

# 7. Similarity threshold check

first_distance = results["distances"][0][0]

threshold = 1.5

# 8. Load Gemini API key

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found! Check your .env file.")

# 9. Check relevance and generate answer

if first_distance > threshold:

    print("\nThe retrieved document is not relevant enough.")
    print("Gemini will not be called.")

else:

    print("\nRelevant document found!")

    # Prepare Gemini prompt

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

    # Initialize Gemini client

    gemini_client = genai.Client(api_key=api_key)

    print("Gemini client initialized successfully!")

    # Generate answer

    response = gemini_client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config={
            "http_options": {
                "timeout": 120000
            }
        }
    )

    # Display final answer

    print("\n========== FINAL RAG ANSWER ==========\n")

    if response.text:
        print(response.text)
    else:
        print("Gemini returned an empty response.")
