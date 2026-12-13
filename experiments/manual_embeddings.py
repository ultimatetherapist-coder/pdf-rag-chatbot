
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

reader = PdfReader("sample.pdf")

full_text = ""

for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"

words = full_text.split()

chunk_size = 50
overlap = 10

chunks = []

for word in range(0, len(words), chunk_size - overlap):
    chunk = " ".join(words[word:word + chunk_size])
    chunks.append(chunk)

print("Total chunks:", len(chunks))

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded successfully!")

embeddings = model.encode(chunks)

print("Embedding shape:", embeddings.shape)

import chromadb

client = chromadb.PersistentClient(path="./manual_pdf_chroma_db")

collection = client.get_or_create_collection(
    name="pdf_manual_embeddings",
    embedding_function=None
)

ids = [f"chunk_{i}" for i in range(len(chunks))]

metadatas = [
    {"source": "sample.pdf", "chunk_number": i}
    for i in range(len(chunks))
]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)

print("Manual embeddings stored successfully!")
print("Total documents:", collection.count())

question = "What is Retrieval-Augmented Generation?"

query_embedding = model.encode(question)

results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=2
)

print("Retrieved documents:")
print(results["documents"])

print("\nDistances:")
print(results["distances"])

print("\nMetadata:")
print(results["metadatas"])

