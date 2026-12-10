from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
reader = PdfReader("sample.pdf")
full_text = ""
for page in reader.pages:
    text = page.extract_text() or ""
    full_text += text + "\n"

if not full_text.strip():
    raise ValueError("No text can be extracted from pdf")
print("Pdf extracted successfully")

words = full_text.split()

chunk_size = 50
overlap = 10

chunks = []

for word in range(0, len(words), chunk_size - overlap):
    chunk = " ".join(words[word:word + chunk_size])

    if chunk.strip():
        chunks.append(chunk)

print("Total chunks:", len(chunks))

model = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded successfully")
embeddings = model.encode(chunks)
print("Embedding Shape" , embeddings.shape)

client = chromadb.PersistentClient(
    path = "./manual_pdf_chroma_db"
)
collection = client.get_or_create_collection(
    name = "pdf_manual_embeddings",
    embedding_function = None
)
print("Collection initialized successfully")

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